#!/usr/bin/env python3
"""Compare CT-DDPG learning curves with reference checkpoints, without smoothing.

The manifest is a JSON list (or {"runs": [...]}) of records containing
``config``, ``seed``, ``original_checkpoint``, and ``new_run_dir``; ``task`` is
an optional label. Paths resolve relative to the manifest. Reference checkpoints
load on CPU with ``weights_only=True``. Use ``--allow-incomplete`` to report
runs in progress.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
from typing import Any


def _values(values: Any, name: str) -> list[float]:
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be a list")
    result = [float(value) for value in values]
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name} contains nonfinite values")
    return result


def parse_series(history: dict, *, reference_frequency: int | None = None) -> dict:
    """Read explicit episode axes or infer reference episodes from their interval."""
    rewards = _values(history.get("avg_reward", []), "avg_reward")
    episodes = history.get("episode", history.get("episodes"))
    if episodes is None:
        if reference_frequency is None:
            raise ValueError("new history requires an explicit episode or episodes axis")
        episodes = [reference_frequency * (i + 1) for i in range(len(rewards))]
    episodes = _values(episodes, "episode")
    if len(episodes) != len(rewards):
        raise ValueError("episode and avg_reward lengths differ")
    if any(value <= 0 or value != int(value) for value in episodes):
        raise ValueError("evaluation episodes must be positive integers")
    if any(right <= left for left, right in zip(episodes, episodes[1:])):
        raise ValueError("evaluation episodes must be strictly increasing")
    result = {"episode": [int(value) for value in episodes], "avg_reward": rewards}
    for key in ("std_reward", "avg_discounted_reward", "std_discounted_reward"):
        if key in history and len(history[key]):
            values = _values(history[key], key)
            if len(values) != len(episodes):
                raise ValueError(f"{key} and episode lengths differ")
            result[key] = values
    return result


def load_manifest(path: Path) -> list[dict]:
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    records = data.get("runs") if isinstance(data, dict) else data
    if not isinstance(records, list) or not records:
        raise ValueError("manifest must contain a nonempty list of runs")
    result, seen = [], set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"manifest record {index} must be a mapping")
        for key in ("config", "seed", "original_checkpoint", "new_run_dir"):
            if key not in record:
                raise ValueError(f"manifest record {index} requires {key}")
        if isinstance(record["seed"], bool) or not isinstance(record["seed"], int) or record["seed"] < 0:
            raise ValueError(f"manifest record {index} requires a nonnegative integer seed")
        item = dict(record)
        item["config"] = str(item["config"])
        item.setdefault("task", f"{Path(item['config']).stem}-seed{item['seed']}")
        identity = (item["config"], item["seed"])
        if identity in seen:
            raise ValueError(f"duplicate config/seed in manifest: {identity}")
        seen.add(identity)
        for key in ("original_checkpoint", "new_run_dir"):
            source = Path(item[key]).expanduser()
            item[key] = str((source if source.is_absolute() else path.parent / source).resolve())
        result.append(item)
    return result


def load_reference(path: Path, frequency: int = 4) -> dict:
    """Read tensors and plain infos with the restricted PyTorch unpickler."""
    # Bound metadata inspection threads; respect any explicit user settings.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    import torch
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("infos"), dict):
        raise ValueError("reference checkpoint must contain an infos mapping")
    return parse_series(checkpoint["infos"], reference_frequency=frequency)


def _auc(episodes: list[int], rewards: list[float]) -> float | None:
    if len(episodes) < 2:
        return None
    return sum((right - left) * (r0 + r1) / 2
               for left, right, r0, r1 in zip(episodes, episodes[1:], rewards, rewards[1:]))


def compare_series(reference: dict, new: dict, *, expected_episodes: int = 300,
                   tail_evaluations: int = 10) -> dict:
    """Compute differences only at shared evaluations, with no interpolation."""
    old = dict(zip(reference["episode"], reference["avg_reward"]))
    fresh = dict(zip(new["episode"], new["avg_reward"]))
    episodes = sorted(episode for episode in old.keys() & fresh.keys() if episode <= expected_episodes)
    if not episodes:
        return {"matched_evaluations": 0, "matched_first_episode": None,
                "matched_last_episode": None}
    old_values, new_values = [old[e] for e in episodes], [fresh[e] for e in episodes]
    count = min(tail_evaluations, len(episodes))
    old_auc, new_auc = _auc(episodes, old_values), _auc(episodes, new_values)
    duration = episodes[-1] - episodes[0]
    result = {
        "matched_evaluations": len(episodes),
        "matched_first_episode": episodes[0], "matched_last_episode": episodes[-1],
        "reference_last_matched_return": old_values[-1], "new_last_matched_return": new_values[-1],
        "last_matched_return_difference": new_values[-1] - old_values[-1],
        "tail_evaluations": count, "tail_first_episode": episodes[-count],
        "reference_tail_mean": statistics.mean(old_values[-count:]),
        "new_tail_mean": statistics.mean(new_values[-count:]),
        "tail_mean_difference": statistics.mean(new_values[-count:]) - statistics.mean(old_values[-count:]),
        "reference_auc": old_auc, "new_auc": new_auc,
        "auc_difference": None if old_auc is None else new_auc - old_auc,
        "time_averaged_return_difference": None if not duration else (new_auc - old_auc) / duration,
        "final_episode": expected_episodes if expected_episodes in episodes else None,
        "reference_final_return": old.get(expected_episodes) if expected_episodes in episodes else None,
        "new_final_return": fresh.get(expected_episodes) if expected_episodes in episodes else None,
        "final_return_difference": fresh[expected_episodes] - old[expected_episodes] if expected_episodes in episodes else None,
    }
    return result


def _mean_curve(series: list[dict], expected_episodes: int) -> dict:
    if not series:
        return {"episode": [], "avg_reward": [], "across_seed_std": []}
    axes = [dict(zip(item["episode"], item["avg_reward"])) for item in series]
    episodes = sorted(episode for episode in set.intersection(*(set(axis) for axis in axes))
                      if episode <= expected_episodes)
    columns = [[axis[episode] for axis in axes] for episode in episodes]
    return {"episode": episodes, "avg_reward": [statistics.mean(values) for values in columns],
            "across_seed_std": [statistics.pstdev(values) for values in columns]}


def collect_runs(records: list[dict], *, allow_incomplete: bool = False,
                 expected_episodes: int = 300, reference_frequency: int = 4,
                 tail_evaluations: int = 10) -> tuple[list[dict], list[dict]]:
    runs = []
    for record in records:
        item = dict(record)
        item.update(status="pending", completed_expected_episodes=False, latest_evaluation_episode=None)
        item["reference"] = load_reference(Path(record["original_checkpoint"]), reference_frequency)
        history_path = Path(record["new_run_dir"]) / "history.json"
        if not history_path.exists():
            if not allow_incomplete:
                raise FileNotFoundError(f"new history missing: {history_path}")
            item["detail"] = "history.json has not been written"
            runs.append(item)
            continue
        item["new"] = parse_series(json.loads(history_path.read_text(encoding="utf-8")))
        episodes = item["new"]["episode"]
        item["latest_evaluation_episode"] = episodes[-1] if episodes else None
        complete = expected_episodes in episodes
        item["completed_expected_episodes"] = complete
        item["status"] = "complete" if complete else "incomplete"
        if not complete and not allow_incomplete:
            raise ValueError(f"run has no evaluation at episode {expected_episodes}: {history_path}")
        item["metrics"] = compare_series(item["reference"], item["new"],
                                         expected_episodes=expected_episodes, tail_evaluations=tail_evaluations)
        runs.append(item)
    groups = []
    for config in dict.fromkeys(item["config"] for item in runs):
        members = [item for item in runs if item["config"] == config]
        paired = [item for item in members if item.get("new", {}).get("episode")]
        # Both population means use identical seeds. Pending seeds are explicit.
        references = [item["reference"] for item in (paired or members)]
        reference_curve = _mean_curve(references, expected_episodes)
        new_curve = _mean_curve([item["new"] for item in paired], expected_episodes)
        group = {"config": config, "expected_seeds": [item["seed"] for item in members],
                 "compared_seeds": [item["seed"] for item in paired],
                 "complete_runs": sum(item["completed_expected_episodes"] for item in members),
                 "expected_runs": len(members),
                 "completed_expected_episodes": all(item["completed_expected_episodes"] for item in members),
                 "reference_curve": reference_curve, "new_curve": new_curve,
                 "metrics": compare_series(reference_curve, new_curve, expected_episodes=expected_episodes,
                                           tail_evaluations=tail_evaluations)}
        groups.append(group)
    return runs, groups


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_report(output: Path, runs: list[dict], groups: list[dict], *, manifest: Path,
                 expected_episodes: int, tail_evaluations: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "manifest": str(manifest.resolve()),
        "expected_episodes": expected_episodes, "tail_evaluations": tail_evaluations,
        "completed_runs": sum(run["completed_expected_episodes"] for run in runs), "expected_runs": len(runs),
        "all_runs_complete": all(run["completed_expected_episodes"] for run in runs),
        "method": {"reward": "undiscounted avg_reward", "difference": "new minus reference",
                   "matching": "exact shared evaluation episodes, no interpolation or smoothing",
                   "auc": "trapezoidal integral over matched first through last episode; no inferred episode-zero return",
                   "dispersion": "population standard deviation across the same seed runs; not particle-return std_reward"},
        "runs": runs, "groups": groups,
    }
    (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    per_run = [{**{key: value for key, value in run.items() if key not in ("reference", "new", "metrics")},
                **run.get("metrics", {})} for run in runs]
    _write_csv(output / "per_run.csv", per_run)
    per_config = [{**{key: value for key, value in group.items() if key not in ("reference_curve", "new_curve", "metrics")},
                   **group["metrics"]} for group in groups]
    _write_csv(output / "per_config.csv", per_config)
    rows = []
    for run in runs:
        for source, key in (("reference", "reference"), ("new", "new")):
            series = run.get(key, {})
            for index, episode in enumerate(series.get("episode", [])):
                row = {"config": run["config"], "seed": run["seed"], "task": run["task"],
                       "source": source, "episode": episode, "avg_reward": series["avg_reward"][index]}
                for metric in ("std_reward", "avg_discounted_reward", "std_discounted_reward"):
                    if metric in series:
                        row[metric] = series[metric][index]
                rows.append(row)
    _write_csv(output / "curves.csv", rows)


def plot_groups(output: Path, groups: list[dict], expected_episodes: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    columns = min(2, len(groups))
    rows = math.ceil(len(groups) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(7 * columns, 4.3 * rows), squeeze=False)
    for axis, group in zip(axes.flat, groups):
        for key, label, color in (("reference_curve", "Reference runs", "#444444"),
                                  ("new_curve", "CT-DDPG_MFC", "#0072B2")):
            curve = group[key]
            if not curve["episode"]:
                continue
            mean, std = curve["avg_reward"], curve["across_seed_std"]
            axis.plot(curve["episode"], mean, label=label, color=color, linewidth=1.4)
            axis.fill_between(curve["episode"], [a-b for a,b in zip(mean, std)],
                              [a+b for a,b in zip(mean, std)], color=color, alpha=0.14)
        name = Path(group["config"]).stem
        run_count = len(group["compared_seeds"])
        progress = (f"{group['complete_runs']}/{group['expected_runs']} runs evaluated at episode {expected_episodes}"
                    if not group["completed_expected_episodes"] else f"all {group['expected_runs']} runs complete")
        axis.set_title(f"{name}\nCompared runs: {run_count}; {progress}", fontsize=10)
        axis.set_xlabel("Training episode")
        axis.set_ylabel("Undiscounted return")
        axis.set_xlim(0, expected_episodes)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    for axis in list(axes.flat)[len(groups):]:
        axis.set_visible(False)
    figure.suptitle("CT-DDPG learning curves: mean ± standard deviation across runs", fontsize=13)
    figure.tight_layout()
    figure.savefig(output / "learning_curves.pdf", bbox_inches="tight")
    figure.savefig(output / "learning_curves.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-incomplete", action="store_true", help="include explicitly marked pending/partial new runs")
    parser.add_argument("--expected-episodes", type=int, default=300)
    parser.add_argument("--reference-eval-frequency", type=int, default=4)
    parser.add_argument("--tail-evaluations", type=int, default=10)
    args = parser.parse_args(argv)
    if min(args.expected_episodes, args.reference_eval_frequency, args.tail_evaluations) < 1:
        parser.error("episode counts and frequencies must be positive")
    records = load_manifest(args.manifest)
    runs, groups = collect_runs(records, allow_incomplete=args.allow_incomplete,
                                expected_episodes=args.expected_episodes,
                                reference_frequency=args.reference_eval_frequency,
                                tail_evaluations=args.tail_evaluations)
    write_report(args.output, runs, groups, manifest=args.manifest,
                 expected_episodes=args.expected_episodes, tail_evaluations=args.tail_evaluations)
    plot_groups(args.output, groups, args.expected_episodes)
    complete = sum(run["completed_expected_episodes"] for run in runs)
    print(f"Compared {len(groups)} configurations: {complete}/{len(runs)} runs evaluated at episode {args.expected_episodes}.")
    print(f"Report: {(args.output / 'comparison.json').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
