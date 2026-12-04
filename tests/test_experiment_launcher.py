"""Explicit run-plan validation and Slurm preparation without submitting jobs."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("manifest_launcher", ROOT / "scripts/launch_experiments.py")
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)
CONFIG = "configs/cucker_smale/ct_ddpg_mfc_h1e-3.yaml"


def plan_file(tmp_path, *, references=False, wrapped=False):
    rows = [{"config": CONFIG, "seed": seed} for seed in (17, 23)]
    if references:
        for index, row in enumerate(rows):
            checkpoint = tmp_path / "references" / f"run-{index}.pt"
            checkpoint.parent.mkdir(exist_ok=True)
            checkpoint.touch()
            row["original_checkpoint"] = str(checkpoint.relative_to(tmp_path))
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"runs": rows} if wrapped else rows))
    return path


@pytest.mark.parametrize("wrapped", [False, True])
def test_training_only_plan_and_verified_source_snapshot(tmp_path, wrapped):
    plan = plan_file(tmp_path, wrapped=wrapped)
    experiment, count, training, comparison = launcher.create_experiment(
        tmp_path / "experiment", plan, "test-partition", 4, "/usr/bin/python3")
    assert count == 2 and comparison is None
    manifest = json.loads((experiment / "manifest.json").read_text())
    assert [row["seed"] for row in manifest] == [17, 23]
    assert all("original_checkpoint" not in row for row in manifest)
    assert [Path(row["new_run_dir"]).name for row in manifest] == [
        "000-ct_ddpg_mfc_h1e-3-seed17", "001-ct_ddpg_mfc_h1e-3-seed23"]
    assert all(row["expected_episodes"] == 300 for row in manifest)
    hashes = json.loads((experiment / "source_hashes.json").read_text())
    for name, digest in hashes.items():
        assert hashlib.sha256((experiment / "source" / name).read_bytes()).hexdigest() == digest
    assert (experiment / "source" / manifest[0]["config"]).is_file()
    assert "SLURM_ARRAY_TASK_ID" in training.read_text()
    assert not (experiment / "comparison.sbatch").exists()
    assert not (experiment / "jobs.json").exists()


def test_reference_plan_resolves_paths_and_prepares_completion_check(tmp_path):
    plan = plan_file(tmp_path, references=True)
    experiment, count, _, comparison = launcher.create_experiment(
        tmp_path / "experiment", plan, "test", 2, "python")
    manifest = json.loads((experiment / "manifest.json").read_text())
    assert count == 2
    assert all(Path(row["original_checkpoint"]).is_absolute() for row in manifest)
    assert all(Path(row["original_checkpoint"]).is_file() for row in manifest)
    assert all(row["reference_eval_frequency"] == 4 for row in manifest)
    assert "all_runs_complete" in comparison.read_text()
    assert "--allow-incomplete" in comparison.read_text()


def test_custom_configs_with_same_filename_have_independent_snapshots(tmp_path):
    settings = yaml.safe_load((ROOT / CONFIG).read_text())
    rows = []
    for index in (0, 1):
        config = tmp_path / str(index) / "custom.yaml"
        config.parent.mkdir()
        settings["model"]["policy"]["hidden_dim"] = 8 + index
        config.write_text(yaml.safe_dump(settings))
        rows.append({"config": str(config), "seed": 17})
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(rows))
    experiment, _, _, _ = launcher.create_experiment(
        tmp_path / "experiment", plan, "test", 1, "python")
    manifest = json.loads((experiment / "manifest.json").read_text())
    assert len({row["new_run_dir"] for row in manifest}) == 2
    assert len({row["config"] for row in manifest}) == 2
    copied = [yaml.safe_load((experiment / "source" / row["config"]).read_text()) for row in manifest]
    assert [row["model"]["policy"]["hidden_dim"] for row in copied] == [8, 9]


@pytest.mark.parametrize("rows", [
    None, {}, [], {"runs": []}, [None], [{"seed": 17}],
    [{"config": CONFIG}], [{"config": CONFIG, "seed": True}],
    [{"config": CONFIG, "seed": -1}], [{"config": CONFIG, "seed": 1.2}],
    [{"config": CONFIG, "seed": "17"}],
    [{"config": CONFIG, "seed": 17, "original_checkpoint": None}],
])
def test_invalid_plan_does_not_create_experiment(tmp_path, rows):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(rows))
    output = tmp_path / "experiment"
    with pytest.raises(ValueError):
        launcher.create_experiment(output, plan, "test", 4, "python")
    assert not output.exists()


def test_duplicate_resolved_configuration_and_seed_is_rejected(tmp_path):
    rows = [{"config": CONFIG, "seed": 17},
            {"config": str(ROOT / CONFIG), "seed": 17}]
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(rows))
    output = tmp_path / "experiment"
    with pytest.raises(ValueError, match="duplicate"):
        launcher.create_experiment(output, plan, "test", 4, "python")
    assert not output.exists()


@pytest.mark.parametrize("missing", ["config", "reference"])
def test_missing_files_do_not_create_experiment(tmp_path, missing):
    row = {"config": CONFIG, "seed": 17}
    if missing == "config":
        row["config"] = str(tmp_path / "missing.yaml")
    else:
        row["original_checkpoint"] = "missing.pt"
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([row]))
    output = tmp_path / "experiment"
    with pytest.raises(FileNotFoundError):
        launcher.create_experiment(output, plan, "test", 4, "python")
    assert not output.exists()


def test_mixed_reference_presence_is_rejected_before_creating_output(tmp_path):
    plan = plan_file(tmp_path, references=True)
    rows = json.loads(plan.read_text())
    del rows[1]["original_checkpoint"]
    plan.write_text(json.dumps(rows))
    output = tmp_path / "experiment"
    with pytest.raises(ValueError, match="every run or no runs"):
        launcher.create_experiment(output, plan, "test", 4, "python")
    assert not output.exists()


@pytest.mark.parametrize("key,value", [("n_episodes", 299), ("eval_freq", 3),
                                       ("exploration_space", "parameter")])
def test_launcher_rejects_settings_incompatible_with_worker(tmp_path, key, value):
    settings = yaml.safe_load((ROOT / CONFIG).read_text())
    settings["training"][key] = value
    config = tmp_path / "custom.yaml"
    config.write_text(yaml.safe_dump(settings))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([{"config": str(config), "seed": 17}]))
    output = tmp_path / "experiment"
    with pytest.raises(ValueError):
        launcher.create_experiment(output, plan, "test", 4, "python")
    assert not output.exists()


def test_existing_experiment_is_preserved(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(FileExistsError):
        launcher.create_experiment(output, tmp_path / "missing.json", "test", 4, "python")
    assert sentinel.read_text() == "keep"


def test_prepare_only_does_not_submit_jobs(tmp_path, monkeypatch, capsys):
    plan = plan_file(tmp_path)
    def refuse_submission(*args, **kwargs):
        pytest.fail("prepare-only must not submit jobs")
    monkeypatch.setattr(launcher.subprocess, "check_output", refuse_submission)
    output = tmp_path / "experiment"
    launcher.main(["--manifest", str(plan), "--output", str(output), "--prepare-only"])
    assert json.loads(capsys.readouterr().out)["status"] == "prepared"
    assert not (output / "jobs.json").exists()


@pytest.mark.parametrize("references", [False, True])
@pytest.mark.parametrize("typed", [False, True])
def test_cli_submits_comparison_only_when_references_are_provided(tmp_path, monkeypatch, references, typed):
    plan = plan_file(tmp_path, references=references)
    calls = []
    def submit(command, **kwargs):
        calls.append(command)
        return "123;test-cluster\n" if len(calls) == 1 else "456\n"
    monkeypatch.setattr(launcher.subprocess, "check_output", submit)
    output = tmp_path / "experiment"
    resources = ["--partition", "test-partition", "--gpu-type", "example"] if typed else []
    launcher.main(["--manifest", str(plan), "--output", str(output),
                   "--max-parallel", "2"] + resources)
    assert len(calls) == (2 if references else 1)
    assert "--array=0-1%2" in calls[0]
    assert f"--gpus={'example:1' if typed else '1'}" in calls[0]
    assert "--cpus-per-task=4" in calls[0]
    assert "--mem=16G" in calls[0]
    assert "--time=24:00:00" in calls[0]
    for call in calls:
        assert ("--partition" in call) == typed
        if typed:
            assert call[call.index("--partition") + 1] == "test-partition"
    if references:
        assert not any(arg.startswith("--gpus") for arg in calls[1])
    specification = json.loads((output / "experiment.json").read_text())
    assert specification["partition"] == ("test-partition" if typed else None)
    assert specification["gpu_type"] == ("example" if typed else None)
    assert specification["gpu_request"] == ("example:1" if typed else "1")
    if references:
        assert "--dependency=afterany:123" in calls[1]
    jobs = json.loads((output / "jobs.json").read_text())
    assert jobs["training_array"] == "123"
    assert jobs["comparison_job"] == ("456" if references else None)


@pytest.mark.parametrize("gpu_type", ["", " ", "example:2", "example gpu", " example", "example/8"])
def test_cli_rejects_invalid_gpu_type_before_creating_output(tmp_path, gpu_type):
    output = tmp_path / "experiment"
    with pytest.raises(SystemExit) as error:
        launcher.main(["--manifest", str(tmp_path / "unused.json"),
                       "--output", str(output), "--gpu-type", gpu_type])
    assert error.value.code == 2
    assert not output.exists()


def test_direct_preparation_validates_gpu_type_before_creating_output(tmp_path):
    plan = plan_file(tmp_path)
    output = tmp_path / "experiment"
    with pytest.raises(ValueError, match="GPU type"):
        launcher.create_experiment(output, plan, None, 4, "python", gpu_type="example:8")
    assert not output.exists()
