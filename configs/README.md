# CT-DDPG for Mean-Field Control: experiment configurations

These five presets configure **CT-DDPG for Mean-Field Control**
(`training.algorithm: CT-DDPG_MFC`). Run commands from the repository root;
see the [main README](../README.md) for installation and
[train.py](../train.py) for command-line options.

## Presets

| Configuration | Environment | Step `dt` | Action exploration noise |
| --- | --- | --- | --- |
| [cucker_smale/ct_ddpg_mfc_h1e-3.yaml](cucker_smale/ct_ddpg_mfc_h1e-3.yaml) | Nonlinear Cucker–Smale | .001 | .1 |
| [cucker_smale/ct_ddpg_mfc_h5e-4.yaml](cucker_smale/ct_ddpg_mfc_h5e-4.yaml) | Nonlinear Cucker–Smale | .0005 | .1 |
| [liquidation/ct_ddpg_mfc_h5e-4_noise0.001.yaml](liquidation/ct_ddpg_mfc_h5e-4_noise0.001.yaml) | Liquidation | .0005 | .001 |
| [liquidation/ct_ddpg_mfc_h5e-4_noise0.01.yaml](liquidation/ct_ddpg_mfc_h5e-4_noise0.01.yaml) | Liquidation | .0005 | .01 |
| [liquidation/ct_ddpg_mfc_h5e-4_noise0.1.yaml](liquidation/ct_ddpg_mfc_h5e-4_noise0.1.yaml) | Liquidation | .0005 | .1 |

All presets use 50 particles (`env.setting.n_agent`) per population, eight
independent populations (`env.num_envs`), horizon 1, 300 training episodes, and
evaluation every four episodes. The discount base is `.8`: a physical interval
of length `dt` discounts by `.8 ** dt`.

For example:

```bash
python train.py --config configs/cucker_smale/ct_ddpg_mfc_h1e-3.yaml --seed 0 --device cuda
python train.py --config configs/liquidation/ct_ddpg_mfc_h5e-4_noise0.01.yaml --seed 0 --device cuda
```

The default output directory includes the configuration name and seed. Use a
fresh `--output` directory for each run.

## State observations and learned population features

Observation features are selected by `env.setting.distribution_embedding`, or
by the `--embedding` override:

| Environment | Setting | Per-particle observation before optional time features |
| --- | --- | --- |
| Cucker–Smale | `raw` | Position and velocity |
| Cucker–Smale | `mean` | Position and velocity centered by their population means |
| Cucker–Smale | `kernel` | Position, velocity, and the empirical interaction feature |
| Cucker–Smale | `moment_2` | Local state, coordinate means, inverse position variances, and velocity variances |
| Liquidation | `raw` | Price and inventory |
| Liquidation | `mean` | Local state and coordinate means |
| Liquidation | `moment_2` | Local state and coordinate means and variances |

CS's position-variance feature is
`1 / (variance + 1e-6)`, and its observation kernel is the negative of the
alignment term in the drift. These definitions are implemented in
[envs.py](../mfc_ct_ddpg/envs.py).

Configure learned population features in `model`. The `--embedding` option
selects the observation features above. CS presets use centered
observations, a separate learned six-dimensional state pool for each of the
actor and value critic, and a learned six-dimensional action pool for the
advantage critic. Liquidation presets use fixed `moment_2` observations,
ordinary actor/value networks, and a learned four-dimensional action pool in
the advantage critic.

This complete model block shows the CS architecture:

```yaml
model:
  policy:
    hidden_dim: 400
    layer: 2
    time_embedding: true
    state_feature_net:
      state_feature_dim: 6
      hidden_dim: 128
      layer: 2
  value:
    hidden_dim: 400
    layer: 2
    time_embedding: true
    state_feature_net:
      state_feature_dim: 6
      hidden_dim: 128
      layer: 2
  qnet:
    hidden_dim: 400
    layer: 2
    time_embedding: true
    action_feature_net:
      action_feature_dim: 6
      hidden_dim: 128
      layer: 2
```

Each feature network is averaged over the population. Actor and value feature
networks have independent parameters. The advantage critic pools learned
features of actions. Omitting a feature block selects an ordinary local
network. `layer: 2` means two hidden layers. The model's `time_embedding: true` adds sine/cosine features of
normalized time; the environment presets keep time separate from observations.

## Changing an experiment

Copy a preset to create a custom experiment:

```bash
mkdir -p experiment-configs
cp configs/cucker_smale/ct_ddpg_mfc_h1e-3.yaml experiment-configs/my_experiment.yaml
python train.py --config experiment-configs/my_experiment.yaml --seed 0 --print-config
```

Edit the copy's environment, model, training, or optimizer settings.
Command-line overrides such as
`--dt`, `--horizon`, `--n-agent`, `--num-envs`, `--hidden-dim`, and
`--exploration-noise` are also available; `--print-config` shows effective
settings without training.

The number of simulator steps is `horizon / dt`, which must be a positive
integer. Changing `--dt` alone changes that count while preserving the horizon.
Both `traj_len` and `max_traj_len` are 2 in the presets: a sampled segment
contains two observations and contributes one dynamics increment to the
critic residual. Its physical interval is therefore `dt`.

`training.eval_episodes` counts **vector rollouts**, each containing all
evaluation populations. CS uses 10 rollouts per evaluation, liquidation 20;
with eight evaluation populations these correspond to 80 and 160 population
rollouts. `--eval-envs` changes the number of evaluation populations, while
`--eval-episodes` changes the rollout count. Evaluation uses independent random
streams. The saved `avg_reward` is the undiscounted return; discounted
statistics are recorded separately.
