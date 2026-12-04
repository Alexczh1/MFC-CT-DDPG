# MFC-CT-DDPG

Implementation of **Continuous-Time Deep Deterministic Policy Gradient
(CT-DDPG) for Mean-Field Control**, accompanying
[Actor-Critic Learning for Extended Mean Field Control with Deterministic
Policies](https://arxiv.org/abs/2607.11005).

Includes nonlinear Cucker–Smale consensus control and optimal liquidation with
trade crowding, with configurable distribution embeddings and neural
actor–critic networks.

## Installation

Requires Python 3.10 or newer. Run commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Training

Cucker–Smale:

```bash
python train.py --config configs/cucker_smale/ct_ddpg_mfc_h1e-3.yaml \
  --seed 0 --device cuda
```

Optimal liquidation:

```bash
python train.py --config configs/liquidation/ct_ddpg_mfc_h5e-4_noise0.01.yaml \
  --seed 0 --device cuda
```

Use `--device cpu` for CPU execution or `--device auto` for automatic selection.
The configurations train for 300 episodes by default. For available options,
run `python train.py --help`.

Each run saves its configuration, checkpoint, learning history, and logs under
`runs/<config-name>-seed<seed>/`. Use `--output` to choose another directory.

## Documentation

- [Experiment guide](docs/EXPERIMENTS.md): setup, short CPU checks, experiment
  commands, outputs, and learning-curve comparisons.
- [Configuration guide](configs/README.md): environment settings, neural
  networks, and distribution embeddings.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Citation

```bibtex
@article{cheng2026actorcritic,
  title   = {Actor-Critic Learning for Extended Mean Field Control with Deterministic Policies},
  author  = {Cheng, Ziheng and Guo, Xin and Pham, Huyen and Zhang, Yufei},
  journal = {arXiv preprint arXiv:2607.11005},
  year    = {2026}
}
```

## License

[MIT](LICENSE).
