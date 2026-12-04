"""Worker recovery retains prior attempts and restarts requeued experiments."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


SPEC = importlib.util.spec_from_file_location(
    "experiment_worker", Path(__file__).parents[1] / "scripts" / "run_experiment.py")
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


def manifest(tmp_path):
    path = tmp_path / "manifest.json"
    output = tmp_path / "run"
    path.write_text(json.dumps([{"config": "configs/preset.yaml", "seed": 42,
                                "new_run_dir": str(output)}]))
    return path, output, tmp_path / "status" / "00.json"


def previous_status(path, **overrides):
    status = {"index": 0, "slurm_job_id": "12345", "status": "running",
              "attempt": 1, "restart_count": 0, "preserved_run_dirs": [],
              "started_utc": "2026-12-03T10:00:00+00:00"}
    status.update(overrides)
    worker.save(path, status)
    return status


def complete_run(output):
    output.mkdir(exist_ok=False)
    (output / "history.json").write_text(json.dumps({"episode": list(range(4, 301, 4))}))
    (output / "checkpoint.pt").write_bytes(b"checkpoint marker; no torch import required")


def test_requeue_preserves_partial_output_and_restarts_same_seed_from_scratch(monkeypatch, tmp_path):
    path, output, status_path = manifest(tmp_path)
    output.mkdir()
    (output / "history.json").write_text(json.dumps({"episode": [4, 8]}))
    (output / "partial-marker").write_text("preserve me")
    previous_status(status_path)
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    calls = []

    def train(command, **kwargs):
        calls.append(command)
        assert not output.exists()
        complete_run(output)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(worker.subprocess, "run", train)
    result = worker.main(["--manifest", str(path), "--index", "0", "--source", str(tmp_path)])
    assert result["status"] == "completed" and result["attempt"] == 2
    assert result["restart_count"] == 1
    assert len(result["preserved_run_dirs"]) == 1
    preserved = Path(result["preserved_run_dirs"][0])
    assert preserved.parent == output.parent and preserved.name.startswith("run.attempt-01")
    assert (preserved / "partial-marker").read_text() == "preserve me"
    assert calls[0][calls[0].index("--seed") + 1] == "42"
    assert calls[0][calls[0].index("--episodes") + 1] == "300"
    assert "--resume" not in calls[0]
    assert json.loads(status_path.read_text())["attempt_history"][0]["attempt"] == 1


@pytest.mark.parametrize("prior,job,restart", [
    ({"index": 1}, "12345", "1"),
    ({"slurm_job_id": "other"}, "12345", "1"),
    ({}, "12345", "0"),
    ({"slurm_job_id": None}, None, "1"),
])
def test_existing_output_requires_matching_ownership_and_actual_requeue(monkeypatch, tmp_path, prior, job, restart):
    path, output, status_path = manifest(tmp_path)
    output.mkdir()
    marker = output / "untouched"
    marker.write_text("keep")
    previous_status(status_path, **prior)
    original_status = status_path.read_text()
    if job is None:
        monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    else:
        monkeypatch.setenv("SLURM_JOB_ID", job)
    monkeypatch.setenv("SLURM_RESTART_COUNT", restart)
    monkeypatch.setattr(worker.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not train"))
    with pytest.raises(FileExistsError, match="Refusing"):
        worker.main(["--manifest", str(path), "--index", "0", "--source", str(tmp_path)])
    assert marker.read_text() == "keep"
    assert status_path.read_text() == original_status
    assert not list(tmp_path.glob("run.attempt-*"))


def test_completed_owned_output_is_skipped_without_gpu_import_or_subprocess(monkeypatch, tmp_path):
    path, output, status_path = manifest(tmp_path)
    complete_run(output)
    previous_status(status_path, elapsed_seconds=123.0, returncode=0)
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "2")
    monkeypatch.setattr(worker.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not train"))
    result = worker.main(["--manifest", str(path), "--index", "0", "--source", str(tmp_path)])
    assert result["status"] == "completed" and result["completed_episodes"] == 300
    assert result["evaluations"] == 75 and result["skipped_completed_run"]
    assert result["attempt"] == 1 and result["restart_count"] == 2
    assert result["elapsed_seconds"] == 123.0
    assert not list(tmp_path.glob("run.attempt-*"))


def test_attempt_names_are_unique_and_prior_preserved_paths_are_retained(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    old = tmp_path / "old-attempt"
    old.mkdir()
    collision = tmp_path / "run.attempt-02-job-12345"
    collision.mkdir()
    (collision / "marker").write_text("keep older attempt")
    prior = {"index": 0, "slurm_job_id": "12345", "attempt": 2, "restart_count": 1,
             "preserved_run_dirs": [str(old)]}
    result = worker.prepare_output(output, 0, prior,
                                   {"SLURM_JOB_ID": "12345", "SLURM_RESTART_COUNT": "2"})
    assert result["attempt"] == 3 and result["restart_count"] == 2
    assert result["preserved_run_dirs"] == [str(old), str(collision) + ".1"]
    assert (collision / "marker").read_text() == "keep older attempt"
    assert Path(result["preserved_run_dirs"][-1]).is_dir() and not output.exists()


def test_partial_history_or_missing_checkpoint_is_not_completion(tmp_path):
    output = tmp_path / "run"
    complete_run(output)
    assert worker.completed_output(output)
    (output / "history.json").write_text(json.dumps({"episode": list(range(0, 300, 4))}))
    assert not worker.completed_output(output)
    (output / "history.json").write_text(json.dumps({"episode": list(range(4, 301, 4))}))
    (output / "checkpoint.pt").unlink()
    assert not worker.completed_output(output)
