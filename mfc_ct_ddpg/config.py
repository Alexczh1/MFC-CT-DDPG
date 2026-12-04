"""Load and validate experiment configurations without importing PyTorch."""

from copy import deepcopy
import math
from pathlib import Path
from types import SimpleNamespace

import yaml

from . import ALGORITHM_NAME


def to_namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: to_namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [to_namespace(item) for item in value]
    return value


def load_config(path):
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    return validate_config(config)


def _positive(value, name, *, integer=False, zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")
    if integer and (not isinstance(value, int) or value < 1):
        raise ValueError(f"{name} must be a positive integer")


def validate_config(config):
    """Return a validated copy with explicit defaults for the single supported runner."""
    if not isinstance(config, dict):
        raise ValueError("configuration must be a mapping")
    config = deepcopy(config)
    for name in ("env", "model", "optim", "training"):
        if not isinstance(config.get(name), dict):
            raise ValueError(f"configuration requires a {name} mapping")
    env, model, optim, training = (config[key] for key in ("env", "model", "optim", "training"))
    names = {"CuckerSmale": "CuckerSmale", "cucker_smale": "CuckerSmale",
             "Liquidation": "Liquidation", "liquidation": "Liquidation"}
    if env.get("name") not in names:
        raise ValueError("env.name must be CuckerSmale or Liquidation")
    env["name"] = names[env["name"]]
    env.setdefault("num_envs", 8)
    _positive(env["num_envs"], "env.num_envs", integer=True)
    settings = env.get("setting")
    if not isinstance(settings, dict):
        raise ValueError("env.setting must be a mapping")
    for key in ("n_agent", "dt", "horizon"):
        if key not in settings:
            raise ValueError(f"env.setting.{key} is required")
        _positive(settings[key], f"env.setting.{key}", integer=key == "n_agent")
    steps = settings["horizon"] / settings["dt"]
    if steps < 1 or not math.isclose(steps, round(steps), rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("horizon must be a positive integer multiple of dt")
    settings.setdefault("discount_factor", 0.8)
    if not 0 < settings["discount_factor"] <= 1:
        raise ValueError("discount_factor must be in (0, 1]")
    settings.setdefault("time_embedding", "none")
    allowed = {"raw", "mean", "moment_2"}
    if env["name"] == "CuckerSmale":
        allowed.add("kernel")
        settings.setdefault("distribution_embedding", "kernel")
    else:
        settings.setdefault("distribution_embedding", "moment_2")
    if settings["distribution_embedding"] not in allowed:
        raise ValueError(f"distribution_embedding must be one of {sorted(allowed)}")
    for name in ("policy", "value", "qnet"):
        network = model.get(name)
        if not isinstance(network, dict):
            raise ValueError(f"model.{name} must be a mapping")
        network.setdefault("hidden_dim", 400)
        network.setdefault("layer", 2)
        network.setdefault("time_embedding", True)
        _positive(network["hidden_dim"], f"model.{name}.hidden_dim", integer=True)
        _positive(network["layer"], f"model.{name}.layer", integer=True)
        if not isinstance(network["time_embedding"], bool):
            raise ValueError("model time_embedding must be true or false")
        feature_key = "action_feature_net" if name == "qnet" else "state_feature_net"
        if feature_key in network:
            feature = network[feature_key]
            if not isinstance(feature, dict):
                raise ValueError(f"model.{name}.{feature_key} must be a mapping")
            for key, value in feature.items():
                if key != "use_layer_norm":
                    _positive(value, f"model.{name}.{feature_key}.{key}", integer=True)
    defaults = {"algorithm": ALGORITHM_NAME, "q_constraint": False, "batch_size": 256,
                "traj_len": 2, "max_traj_len": 2, "max_traj_len_policy": 2,
                "max_traj_len_decay_gamma": 1.0, "max_traj_len_decay_step": 20000,
                "n_episodes": 300, "buffer_size": 100, "qnet_iters": 1,
                "update_freq": 1, "grad_steps": 1, "exploration_space": "action",
                "exploration_noise": 0.1, "eval_freq": 4, "eval_episodes": 10,
                "warmup_episodes": 5}
    for key, value in defaults.items():
        training.setdefault(key, value)
    if training["algorithm"] != ALGORITHM_NAME:
        raise ValueError(f"training.algorithm must be {ALGORITHM_NAME}")
    if training["exploration_space"] not in ("action", "parameter"):
        raise ValueError("exploration_space must be action or parameter")
    for key in ("batch_size", "traj_len", "max_traj_len", "max_traj_len_policy",
                "max_traj_len_decay_step", "n_episodes", "buffer_size", "qnet_iters",
                "update_freq", "grad_steps", "eval_freq", "eval_episodes", "warmup_episodes"):
        _positive(training[key], f"training.{key}", integer=True)
    if training["buffer_size"] < training["warmup_episodes"]:
        raise ValueError("buffer_size must be at least warmup_episodes to enable learning")
    if training["traj_len"] < 2 or training["max_traj_len"] < training["traj_len"]:
        raise ValueError("require 2 <= traj_len <= max_traj_len")
    if training["traj_len"] > round(steps):
        raise ValueError("traj_len must not exceed the number of simulator steps")
    if not isinstance(training["q_constraint"], bool):
        raise ValueError("q_constraint must be true or false")
    _positive(training["exploration_noise"], "training.exploration_noise", zero=True)
    _positive(training["max_traj_len_decay_gamma"], "training.max_traj_len_decay_gamma")
    if training["max_traj_len_decay_gamma"] > 1:
        raise ValueError("max_traj_len_decay_gamma must be at most 1")
    for key in ("policy_lr", "value_lr", "qnet_lr"):
        optim.setdefault(key, 3e-4)
        _positive(optim[key], f"optim.{key}")
    for key in ("policy_weight_decay", "value_weight_decay", "qnet_weight_decay"):
        optim.setdefault(key, 0.0)
        _positive(optim[key], f"optim.{key}", zero=True)
    for key, default in (("tau", 0.1), ("constraint_weight", 0.002),
                         ("lr_decay_step", 80000), ("lr_decay_gamma", 0.8)):
        optim.setdefault(key, default)
        _positive(optim[key], f"optim.{key}", integer=key == "lr_decay_step",
                  zero=key == "constraint_weight")
    if optim["tau"] > 1 or optim["lr_decay_gamma"] > 1:
        raise ValueError("tau and lr_decay_gamma must be at most 1")
    return config
