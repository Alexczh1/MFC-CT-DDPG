# Running CT-DDPG for Mean-Field Control experiments

[Repository overview](../README.md) · [Configuration and embedding guide](../configs/README.md)

Run commands from the **repository root**. The five YAML presets configure
`CT-DDPG_MFC` for nonlinear Cucker–Smale (CS) and optimal liquidation, with
300 training episodes and action-space exploration. Choose `--seed` to control
reproducibility; the examples below use 0.

## Set up the environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Select CPU or CUDA with `--device cpu` or `--device cuda`, or use
`--device auto` for automatic selection. [run_gpu.sh](../run_gpu.sh) launches
CUDA training.

For plotting and comparisons:

```bash
python -m pip install -r requirements-analysis.txt
```

## Short CPU check

These commands exercise both environments, actor/critic updates, evaluation,
and checkpoint saving with reduced settings:

```bash
python train.py --config configs/cucker_smale/ct_ddpg_mfc_h1e-3.yaml \
  --seed 0 --device cpu --episodes 4 --num-envs 2 --n-agent 5 --dt .01 --horizon .04 \
  --hidden-dim 16 --feature-hidden-dim 8 --batch-size 4 \
  --eval-every 2 --eval-episodes 1 --output runs/smoke-cs

python train.py --config configs/liquidation/ct_ddpg_mfc_h5e-4_noise0.01.yaml \
  --seed 0 --device cpu --episodes 4 --num-envs 2 --n-agent 5 --dt .01 --horizon .04 \
  --hidden-dim 16 --feature-hidden-dim 8 --batch-size 4 \
  --eval-every 2 --eval-episodes 1 --output runs/smoke-liquidation
```

Use the full presets below for training experiments and a fresh `--output`
directory for each run.

## Full experiments

These commands run all five configurations for 300 episodes. Choose additional
random seeds for independent repetitions.

### Nonlinear Cucker–Smale

```bash
python train.py --config configs/cucker_smale/ct_ddpg_mfc_h1e-3.yaml \
  --seed 0 --device cuda --episodes 300 --output runs/cs-h1e-3-seed0

python train.py --config configs/cucker_smale/ct_ddpg_mfc_h5e-4.yaml \
  --seed 0 --device cuda --episodes 300 --output runs/cs-h5e-4-seed0
```

Both use interaction exponent 1, dimension 3, dynamics noise .3, 50 particles
per population, and eight populations. Inputs are centered position/velocity
observations. The actor and value networks learn separate six-dimensional state
features; the advantage critic learns six-dimensional action features. Action
exploration noise is .1.

### Optimal liquidation

```bash
python train.py --config configs/liquidation/ct_ddpg_mfc_h5e-4_noise0.001.yaml \
  --seed 0 --device cuda --episodes 300 --output runs/liquidation-noise0.001-seed0

python train.py --config configs/liquidation/ct_ddpg_mfc_h5e-4_noise0.01.yaml \
  --seed 0 --device cuda --episodes 300 --output runs/liquidation-noise0.01-seed0

python train.py --config configs/liquidation/ct_ddpg_mfc_h5e-4_noise0.1.yaml \
  --seed 0 --device cuda --episodes 300 --output runs/liquidation-noise0.1-seed0
```

These use step .0005, price impact .2, volatility .3, running control cost 1,
terminal cost 1, 50 particles, and eight populations. Actor/value inputs use
fixed state means and variances. The advantage critic learns a four-dimensional
action embedding. The three configurations vary the action exploration noise.

### Settings and evaluation

Common settings are width-400 networks with two hidden layers, batch 256,
learning rates .0003, replay capacity 100 population trajectories, segment
length two observations, and target coefficient .1. Discounting uses .8 raised
to physical elapsed time. Evaluation every four episodes produces 75 points
at episodes 4, 8, ..., 300.

CS evaluates 10 vector rollouts per evaluation; liquidation evaluates 20. Each
rollout contains eight populations. `--num-envs` changes the training population
count; `--eval-envs` sets the evaluation count independently. Runtime depends on
the GPU, CPU, population size, step size, and evaluation settings.

Inspect resolved settings before training:

```bash
python train.py --config configs/cucker_smale/ct_ddpg_mfc_h1e-3.yaml --print-config
python train.py --help
```

Overrides are saved in the effective `config.yaml`. For architecture and
observation changes, copy a preset and follow the
[configuration guide](../configs/README.md).

## Read the outputs

| File | Contents |
| --- | --- |
| `config.yaml` | Effective environment, network, optimization, and training settings |
| `metadata.json` | Algorithm/version, device, random seed, and source configuration |
| `history.json` | Evaluation episodes and return means/standard deviations |
| `checkpoint.pt` | Networks, optimizers, schedulers, counters, evaluation history |
| `stdout.txt` | Training/evaluation progress |

Inspect a history using your output path:

```bash
python - <<'PY'
import json
from pathlib import Path
history = json.loads(Path("runs/cs-h1e-3-seed0/history.json").read_text())
for episode, reward in zip(history["episode"], history["avg_reward"]):
    print(episode, reward)
PY
```

`avg_reward` is the undiscounted return `sum(h * reward) + terminal_reward`.
Discounted returns are saved as `avg_discounted_reward`. Use `history.episode`
for the x-axis. `std_reward` describes variation in particle returns within
evaluation; variation across independent repetitions must be computed from
the separate runs' `avg_reward` curves.

To continue from saved parameters, construct a new runner and call
`load_checkpoint()`. It restores networks, optimizers, and counters; replay
and simulator/RNG state start afresh.

## Compare with reference curves

Compare `history.json` against reference checkpoints containing
`infos.avg_reward`.

Create a JSON manifest with one entry for each configuration and random seed
you want to compare:

```json
[
  {
    "task": "CuckerSmale",
    "config": "configs/cucker_smale/ct_ddpg_mfc_h1e-3.yaml",
    "seed": 0,
    "original_checkpoint": "/path/to/reference/checkpoint.pt",
    "new_run_dir": "cs-h1e-3-seed0"
  }
]
```

Save this example as `runs/comparison-manifest.json`. Relative checkpoint/run
paths resolve **against the manifest directory**. For this comparison command,
`config` is a grouping label.

```bash
python scripts/compare_runs.py \
  --manifest runs/comparison-manifest.json --output runs/comparison
```

Use `--allow-incomplete` to report runs in progress. For references that omit
episode axes, `--reference-eval-frequency` specifies the evaluation interval
(default: 4).

Outputs are `learning_curves.pdf`, `learning_curves.png`, `comparison.json`,
`per_run.csv`, `per_config.csv`, and `curves.csv`. Curves are unsmoothed and
aligned at exact shared evaluation episodes. Groups use the selected run pairs,
with bands for standard deviation across repetitions. Metrics include final
return, the mean over the last ten matched evaluations, and trapezoidal
learning-curve area. Differences are
**new minus reference**; higher returns are better.

## Optional Slurm launch

The [launcher](../scripts/launch_experiments.py) submits a Slurm array with one
GPU, four CPUs, 16 GB RAM, and 24 hours per run.

Select the experiments explicitly in an input manifest. For example, save
`experiment-manifest.json` in the repository root:

```json
[
  {
    "config": "configs/cucker_smale/ct_ddpg_mfc_h1e-3.yaml",
    "seed": 0
  },
  {
    "config": "configs/liquidation/ct_ddpg_mfc_h5e-4_noise0.01.yaml",
    "seed": 0
  }
]
```

```bash
python scripts/launch_experiments.py \
  --manifest experiment-manifest.json --output runs/experiment \
  --partition YOUR_PARTITION --max-parallel 4
```

For the launcher, `config` paths are relative to the repository root, or may
be absolute paths. Custom configuration files are copied into the source
snapshot. This batch helper requires action-space exploration, 300 episodes,
and evaluation every four episodes. Use `train.py` for other training schedules.

`--max-parallel` caps simultaneous training tasks. Omit `--partition` to use
your cluster's default partition. `--gpu-type TYPE` requests a specific GPU
type; the default accepts any single GPU. The current Python executable is
used unless `--python /path/to/python` selects another environment. Source,
configuration, and output paths must be accessible from compute nodes.

Provide `original_checkpoint` for every entry to submit a comparison job after
training, or omit it from every entry for training alone. Reference paths may
be absolute or relative to the input manifest's directory. Install plotting
dependencies in the jobs' environment when using comparison. The generated
manifest records snapshot-relative configuration paths, selected seeds, output
directories, and reference paths.

The experiment folder contains:

- `source/` and `source_hashes.json`: source/configuration snapshot and hashes.
- `manifest.json`: the explicit selected run records and their output paths.
- `experiment.json` and `jobs.json`: settings and submitted job IDs.
- `training/`, `logs/`, `status/`: training outputs, scheduler logs, worker status.
- `comparison/`: plots and metrics when references enable comparison.

`--prepare-only` creates the snapshot, manifest, and batch scripts for review.
Use a fresh output directory for each launch. When enabled, comparison runs
after the training array finishes and reports completion and return metrics.

The launcher prints and records job IDs in `jobs.json`. Use your cluster's
`squeue`, `sacct`, and scheduler logs to monitor them. Refresh comparison reports
for reference-enabled experiments during training with:

```bash
python scripts/compare_runs.py \
  --manifest runs/experiment/manifest.json \
  --output runs/experiment/comparison --allow-incomplete
```

Requeued jobs restart incomplete runs and retain earlier attempts in
`.attempt-*` directories. Completed runs are skipped.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```
