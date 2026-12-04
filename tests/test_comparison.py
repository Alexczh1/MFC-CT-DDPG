"""Comparison must align actual evaluation episodes and identify partial runs."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


SPEC = importlib.util.spec_from_file_location("curve_comparison", Path(__file__).parents[1] / "scripts" / "compare_runs.py")
comparison = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(comparison)


def test_comparison_uses_exact_matched_episodes_and_no_invented_initial_return():
    archived = comparison.parse_series({"avg_reward": [1, 2, 3]}, reference_frequency=4)
    new = comparison.parse_series({"episode": [4, 6, 12], "avg_reward": [2, 99, 5]})
    result = comparison.compare_series(archived, new, expected_episodes=300)
    assert result["matched_evaluations"] == 2
    assert result["matched_last_episode"] == 12
    assert result["reference_auc"] == 16
    assert result["new_auc"] == 28
    assert result["auc_difference"] == 12
    assert result["tail_evaluations"] == 2
    assert result["final_return_difference"] is None


def test_reference_loader_always_requests_safe_cpu_loading(monkeypatch, tmp_path):
    calls = []
    def safe_load(path, **kwargs):
        calls.append(kwargs)
        return {"infos": {"avg_reward": [-3, -2]}}
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=safe_load))
    assert comparison.load_reference(tmp_path / "archive.pt")["episode"] == [4, 8]
    assert calls == [{"map_location": "cpu", "weights_only": True}]


def test_incomplete_group_uses_same_available_seeds_and_marks_pending(monkeypatch, tmp_path):
    monkeypatch.setattr(comparison, "load_reference", lambda *args: {"episode": [4, 8, 300], "avg_reward": [0, 1, 2]})
    run = tmp_path / "run1"
    run.mkdir()
    (run / "history.json").write_text(json.dumps({"episode": [4, 8], "avg_reward": [2, 3]}))
    records = [{"task": str(seed), "config": "preset.yaml", "seed": seed,
                "original_checkpoint": str(tmp_path / "archive.pt"),
                "new_run_dir": str(tmp_path / f"run{seed}")} for seed in (1, 2)]
    runs, groups = comparison.collect_runs(records, allow_incomplete=True)
    assert [run["status"] for run in runs] == ["incomplete", "pending"]
    assert groups[0]["compared_seeds"] == [1]
    assert groups[0]["complete_runs"] == 0
    assert groups[0]["metrics"]["matched_last_episode"] == 8
    assert not groups[0]["completed_expected_episodes"]
    comparison.write_report(tmp_path / "report", runs, groups, manifest=tmp_path / "manifest.json",
                            expected_episodes=300, tail_evaluations=10)
    report = json.loads((tmp_path / "report" / "comparison.json").read_text())
    assert not report["all_runs_complete"]
    assert report["expected_runs"] == 2
    with pytest.raises(ValueError, match="no evaluation at episode 300"):
        comparison.collect_runs(records)


def test_manifest_resolves_paths_and_rejects_duplicate_seeds(tmp_path):
    path = tmp_path / "manifest.json"
    record = {"config": "test.yaml", "seed": 2, "original_checkpoint": "archive.pt", "new_run_dir": "runs/new"}
    path.write_text(json.dumps([record]))
    loaded = comparison.load_manifest(path)[0]
    assert loaded["original_checkpoint"] == str(tmp_path / "archive.pt")
    assert loaded["new_run_dir"] == str(tmp_path / "runs/new")
    path.write_text(json.dumps([record, record]))
    with pytest.raises(ValueError, match="duplicate"):
        comparison.load_manifest(path)


def test_new_history_cannot_infer_axes_or_accept_duplicate_episodes():
    with pytest.raises(ValueError, match="explicit"):
        comparison.parse_series({"avg_reward": [1]})
    with pytest.raises(ValueError, match="strictly increasing"):
        comparison.parse_series({"episode": [4, 4], "avg_reward": [1, 2]})


def test_full_horizon_final_and_tail_metrics_keep_their_distinct_meanings():
    archived = {"episode": [4 * index for index in range(1, 76)], "avg_reward": [float(index) for index in range(75)]}
    new = {"episode": list(archived["episode"]), "avg_reward": [value + 2 for value in archived["avg_reward"]]}
    result = comparison.compare_series(archived, new)
    assert result["final_episode"] == 300
    assert result["final_return_difference"] == 2
    assert result["tail_evaluations"] == 10
    assert result["tail_first_episode"] == 264
    assert result["tail_mean_difference"] == 2
    assert result["auc_difference"] == 2 * (300 - 4)
    assert result["time_averaged_return_difference"] == 2
