#!/usr/bin/env python3
"""Execute one CT-DDPG training manifest entry inside a GPU allocation.

A Slurm requeue starts the same seeded experiment from scratch. Partial outputs
are preserved beside the run because checkpoints omit replay and RNG state.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


EXPECTED_EPISODES = list(range(4, 301, 4))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def completed_output(output):
    """Check completion without importing Torch or loading a checkpoint."""
    if not (output / "checkpoint.pt").is_file():
        return False
    try:
        history = json.loads((output / "history.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(history, dict) and history.get("episode") == EXPECTED_EPISODES


def prepare_output(output, index, previous, environment):
    """Recover only an output owned by the same Slurm job and manifest index."""
    restart_count = int(environment.get("SLURM_RESTART_COUNT", "0"))
    if restart_count < 0:
        raise ValueError("SLURM_RESTART_COUNT must be nonnegative")
    job_id = environment.get("SLURM_JOB_ID")
    owned = bool(job_id) and previous.get("index") == index and previous.get("slurm_job_id") == job_id
    prior_attempt = int(previous.get("attempt", int(previous.get("restart_count", 0)) + 1))
    preserved = list(previous.get("preserved_run_dirs", [])) if owned else []
    attempt_history = list(previous.get("attempt_history", [])) if owned else []
    result = {"restart_count": restart_count, "attempt": restart_count + 1,
              "preserved_run_dirs": preserved, "attempt_history": attempt_history,
              "skipped_completed_run": False}
    if not output.exists() and not output.is_symlink():
        return result
    if not owned:
        raise FileExistsError(
            f"Refusing existing output {output}: previous worker status must match "
            "the current manifest index and SLURM_JOB_ID")
    if output.is_symlink() or not output.is_dir():
        raise FileExistsError(f"Refusing existing output that is not a regular directory: {output}")
    if completed_output(output):
        result.update(attempt=prior_attempt, skipped_completed_run=True)
        return result
    if restart_count == 0:
        raise FileExistsError(
            f"Refusing partial existing output {output}: preservation/restart requires "
            "SLURM_RESTART_COUNT > 0")

    # Rename within the same parent so preservation is atomic. Never replace a
    # prior attempt, even if an earlier worker stopped after its rename but
    # before saving its updated status.
    base = output.with_name(f"{output.name}.attempt-{prior_attempt:02d}-job-{job_id}")
    destination = base
    suffix = 1
    while destination.exists() or destination.is_symlink():
        destination = base.with_name(f"{base.name}.{suffix}")
        suffix += 1
    output.rename(destination)
    preserved.append(str(destination))
    attempt_history.append({"attempt": prior_attempt,
                            "restart_count": int(previous.get("restart_count", 0)),
                            "status": previous.get("status"),
                            "preserved_run_dir": str(destination),
                            "started_utc": previous.get("started_utc")})
    result["attempt"] = max(restart_count + 1, prior_attempt + 1)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args(argv)
    entries = json.loads(args.manifest.read_text())
    if args.index < 0 or args.index >= len(entries):
        parser.error("--index must select an existing manifest entry")
    entry = entries[args.index]
    output = Path(entry["new_run_dir"])
    status_path = args.manifest.parent / "status" / f"{args.index:02d}.json"
    previous = json.loads(status_path.read_text()) if status_path.exists() else {}
    if not isinstance(previous, dict):
        raise ValueError(f"Previous worker status must be an object: {status_path}")
    # Read and validate ownership before writing any replacement status.
    recovery = prepare_output(output, args.index, previous, os.environ)
    started = time.time()
    status = {"index": args.index, "seed": entry["seed"], "config": entry["config"],
              "status": "running", "hostname": socket.gethostname(),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "started_utc": datetime.now(timezone.utc).isoformat(), "started_epoch": started,
              **recovery}
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    command = [sys.executable, "-u", "-B", str(args.source / "train.py"),
               "--config", str(args.source / entry["config"]), "--device", "cuda",
               "--seed", str(entry["seed"]), "--episodes", "300", "--output", str(output)]
    status["command"] = command
    if recovery["skipped_completed_run"]:
        # Retain timing from the completed attempt instead of reporting a
        # zero-duration training run when a job is requeued after completion.
        for key in ("started_utc", "started_epoch", "elapsed_seconds", "returncode"):
            if key in previous:
                status[key] = previous[key]
        status.update(status="completed", completed_episodes=300, evaluations=75,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        save(status_path, status)
        return status
    save(status_path, status)
    try:
        result = subprocess.run(command, cwd=args.source, env=environment, check=False)
        status["returncode"] = result.returncode
        if result.returncode:
            raise RuntimeError(f"Training exited with status {result.returncode}")
        if not completed_output(output):
            raise RuntimeError("Run did not produce all 75 evaluations through episode 300 and a checkpoint")
        status.update(status="completed", completed_episodes=300, evaluations=75)
    except Exception as error:
        status.update(status="failed", error=str(error))
        save(status_path, {**status, "finished_utc": datetime.now(timezone.utc).isoformat(),
                           "elapsed_seconds": time.time() - started})
        raise
    status.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.time() - started)
    save(status_path, status)
    return status


if __name__ == "__main__":
    main()
