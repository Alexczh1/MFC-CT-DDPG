#!/usr/bin/env python3
"""Submit an explicit configuration/seed run manifest to Slurm."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mfc_ct_ddpg.config import load_config


def _run_plan(path):
    path = Path(path).expanduser().resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("runs") if isinstance(data, dict) else data
    if not isinstance(rows, list) or not rows:
        raise ValueError("manifest must contain a nonempty list of runs")
    references = [isinstance(row, dict) and "original_checkpoint" in row for row in rows]
    if any(references) and not all(references):
        raise ValueError("original_checkpoint must be provided for every run or no runs")
    entries, seen = [], set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"manifest record {index} must be a mapping")
        if not isinstance(row.get("config"), str) or not row["config"]:
            raise ValueError(f"manifest record {index} requires a configuration path")
        seed = row.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"manifest record {index} requires a nonnegative integer seed")
        config_path = Path(row["config"]).expanduser()
        config_path = (config_path if config_path.is_absolute() else REPO / config_path).resolve()
        if not config_path.is_file():
            raise FileNotFoundError(config_path)
        identity = (config_path, seed)
        if identity in seen:
            raise ValueError(f"duplicate configuration/seed in manifest: {config_path}, {seed}")
        seen.add(identity)
        config = load_config(config_path)
        training = config["training"]
        if training["algorithm"] != "CT-DDPG_MFC" or training["exploration_space"] != "action":
            raise ValueError(f"Launcher requires action-exploration CT-DDPG_MFC: {config_path}")
        if training["n_episodes"] != 300 or training["eval_freq"] != 4:
            raise ValueError("Launcher requires n_episodes=300 and eval_freq=4; use train.py for other settings")
        entry = {"task": config["env"]["name"], "config_path": config_path, "seed": seed}
        if all(references):
            reference = row["original_checkpoint"]
            if not isinstance(reference, str) or not reference:
                raise ValueError(f"manifest record {index} requires a reference checkpoint path")
            checkpoint = Path(reference).expanduser()
            checkpoint = (checkpoint if checkpoint.is_absolute() else path.parent / checkpoint).resolve()
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            entry["original_checkpoint"] = str(checkpoint)
        entries.append(entry)
    return path, entries


def _gpu_type(value):
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) is None:
        raise ValueError("GPU type must be a nonempty name containing letters, digits, dots, underscores, or hyphens")
    return value


def _gpu_request(gpu_type):
    return "1" if gpu_type is None else f"{_gpu_type(gpu_type)}:1"


def create_experiment(experiment, manifest, partition, max_parallel, python, gpu_type=None):
    experiment = Path(experiment).expanduser()
    if experiment.exists() or experiment.is_symlink():
        raise FileExistsError(f"Experiment already exists: {experiment}")
    experiment = experiment.resolve()
    if isinstance(max_parallel, bool) or not isinstance(max_parallel, int) or max_parallel < 1:
        raise ValueError("max_parallel must be a positive integer")
    gpu_request = _gpu_request(gpu_type)
    # Validate every input before creating the experiment directory.
    plan_path, plan = _run_plan(manifest)
    experiment.mkdir(parents=True)
    source = experiment / "source"
    source.mkdir()
    for folder in ("mfc_ct_ddpg", "configs", "scripts", "docs"):
        shutil.copytree(REPO / folder, source / folder,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for filename in ("train.py", "requirements.txt", "requirements-analysis.txt", "README.md"):
        shutil.copy2(REPO / filename, source / filename)
    entries, snapshots = [], {}
    for index, row in enumerate(plan):
        config_path = row["config_path"]
        if config_path not in snapshots:
            try:
                relative = config_path.relative_to(REPO / "configs")
                snapshot_path = Path("configs") / relative
            except ValueError:
                snapshot_path = Path("manifest-configs") / f"{index:03d}-{config_path.name}"
                destination = source / snapshot_path
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(config_path, destination)
            snapshots[config_path] = snapshot_path
        entry = {"task": row["task"], "config": str(snapshots[config_path]),
                 "seed": row["seed"], "expected_episodes": 300,
                 "new_run_dir": str(experiment / "training" /
                                    f"{index:03d}-{config_path.stem}-seed{row['seed']}")}
        if "original_checkpoint" in row:
            entry.update(original_checkpoint=row["original_checkpoint"], reference_eval_frequency=4)
        entries.append(entry)
    hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(source.rglob("*")) if p.is_file()}
    (experiment / "source_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    (experiment / "manifest.json").write_text(json.dumps(entries, indent=2) + "\n")
    (experiment / "logs").mkdir()
    (experiment / "status").mkdir()
    generated_manifest = experiment / "manifest.json"
    run_command = [python, "-u", "-B", str(source / "scripts/run_experiment.py"),
                   "--manifest", str(generated_manifest), "--source", str(source)]
    training_script = experiment / "training.sbatch"
    training_script.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" +
                               "exec " + shlex.join(run_command) + ' --index "${SLURM_ARRAY_TASK_ID}"\n')
    comparison_script = None
    if "original_checkpoint" in entries[0]:
        comparison_command = [python, "-u", "-B", str(source / "scripts/compare_runs.py"),
                              "--manifest", str(generated_manifest),
                              "--output", str(experiment / "comparison"), "--allow-incomplete"]
        comparison_script = experiment / "comparison.sbatch"
        completion_check = 'import json,sys; data=json.load(open(sys.argv[1])); sys.exit(0 if data["all_runs_complete"] else 2)'
        comparison_script.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" +
                                    "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n" +
                                    "export CUDA_VISIBLE_DEVICES= MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1\n" +
                                    shlex.join(comparison_command) + "\n" +
                                    "exec " + shlex.join([python, "-c", completion_check,
                                        str(experiment / "comparison/comparison.json")]) + "\n")
    specification = {"created_utc": datetime.now(timezone.utc).isoformat(),
                     "experiment": str(experiment), "partition": partition,
                     "gpu_type": gpu_type, "gpu_request": gpu_request,
                     "max_parallel": max_parallel, "run_count": len(entries),
                     "python": python, "source_snapshot": str(source),
                     "input_manifest": str(plan_path), "comparison_enabled": comparison_script is not None}
    (experiment / "experiment.json").write_text(json.dumps(specification, indent=2) + "\n")
    return experiment, len(entries), training_script, comparison_script


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="JSON run list with config, seed, and optional reference checkpoint paths")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partition", help="Slurm partition; defaults to the scheduler choice")
    parser.add_argument("--gpu-type", type=_gpu_type,
                        help="GPU type name; requests one untyped GPU when omitted")
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if args.max_parallel < 1:
        parser.error("--max-parallel must be positive")
    experiment, count, train_script, compare_script = create_experiment(
        args.output, args.manifest, args.partition, args.max_parallel, args.python, args.gpu_type)
    if args.prepare_only:
        print(json.dumps({"experiment": str(experiment), "runs": count, "status": "prepared"}, indent=2))
        return
    base = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1"]
    if args.partition is not None:
        base.extend(["--partition", args.partition])
    training = subprocess.check_output(base + ["--job-name=mfc-ctddpg", f"--gpus={_gpu_request(args.gpu_type)}",
        "--cpus-per-task=4", "--mem=16G", "--time=24:00:00",
        f"--array=0-{count - 1}%{args.max_parallel}",
        "--output", str(experiment / "logs/train-%A_%a.out"), str(train_script)], text=True).strip().split(";")[0]
    jobs = {"training_array": training, "comparison_job": None, "experiment": str(experiment)}
    (experiment / "jobs.json").write_text(json.dumps(jobs, indent=2) + "\n")
    if compare_script is not None:
        comparison = subprocess.check_output(base + ["--job-name=mfc-ctddpg-compare", "--cpus-per-task=1",
            "--mem=8G", "--time=00:30:00", f"--dependency=afterany:{training}",
            "--output", str(experiment / "logs/comparison-%j.out"), str(compare_script)], text=True).strip().split(";")[0]
        jobs["comparison_job"] = comparison
        (experiment / "jobs.json").write_text(json.dumps(jobs, indent=2) + "\n")
    print(json.dumps(jobs, indent=2))


if __name__ == "__main__":
    main()
