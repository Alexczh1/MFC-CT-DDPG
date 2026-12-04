#!/usr/bin/env python3
"""Train CT-DDPG_MFC using one of the supplied mean-field experiment configurations."""

import argparse
import json
import logging
import os
from pathlib import Path
import random

import yaml

from mfc_ct_ddpg import ALGORITHM_NAME, __version__
from mfc_ct_ddpg.config import load_config, to_namespace, validate_config


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--eval-envs", type=int)
    parser.add_argument("--n-agent", "--particles", dest="n_agent", type=int)
    parser.add_argument("--dt", type=float)
    parser.add_argument("--horizon", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--hidden-dim", type=int)
    parser.add_argument("--feature-hidden-dim", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--eval-episodes", type=int)
    parser.add_argument("--exploration-noise", type=float)
    parser.add_argument("--embedding", choices=("raw", "mean", "kernel", "moment_2"))
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--print-config", action="store_true")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.torch_threads < 1 or (args.eval_envs is not None and args.eval_envs < 1):
        parser.error("--torch-threads and --eval-envs must be positive")
    return args


def resolve_config(args):
    config = load_config(args.config)
    for argument, group, key in (
        ("episodes", "training", "n_episodes"), ("batch_size", "training", "batch_size"),
        ("eval_every", "training", "eval_freq"), ("eval_episodes", "training", "eval_episodes"),
        ("exploration_noise", "training", "exploration_noise"), ("num_envs", "env", "num_envs"),
    ):
        value = getattr(args, argument)
        if value is not None:
            config[group][key] = value
    for argument, key in (("n_agent", "n_agent"), ("dt", "dt"), ("horizon", "horizon"),
                          ("embedding", "distribution_embedding")):
        value = getattr(args, argument)
        if value is not None:
            config["env"]["setting"][key] = value
    for network in config["model"].values():
        if args.hidden_dim is not None:
            network["hidden_dim"] = args.hidden_dim
        if args.feature_hidden_dim is not None:
            for key in ("state_feature_net", "action_feature_net"):
                if key in network:
                    network[key]["hidden_dim"] = args.feature_hidden_dim
    return validate_config(config)


def main(argv=None):
    args = parse_args(argv)
    config = resolve_config(args)
    if args.print_config:
        print(yaml.safe_dump(config, sort_keys=False), end="")
        return
    output = (args.output or Path("runs") / f"{args.config.stem}-seed{args.seed}").resolve()
    if output.exists():
        raise FileExistsError(f"output already exists: {output}; choose a new --output directory")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch
    from mfc_ct_ddpg import CTDDPG_MFC
    from mfc_ct_ddpg.envs import make_envs

    torch.set_num_threads(args.torch_threads)
    if args.device == "cpu":
        device = "cpu"
    else:
        cuda_available = torch.cuda.is_available()
        if args.device == "cuda" and not cuda_available:
            raise RuntimeError("CUDA was requested but is unavailable")
        device = "cuda" if cuda_available else "cpu"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    env = make_envs(config["env"]["name"], config["env"]["num_envs"], **config["env"]["setting"])
    try:
        eval_env = make_envs(config["env"]["name"], args.eval_envs or config["env"]["num_envs"],
                             **config["env"]["setting"])
        try:
            output.mkdir(parents=True, exist_ok=False)
            (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            metadata = {"algorithm": ALGORITHM_NAME, "version": __version__, "seed": args.seed,
                        "device": device, "source_config": str(args.config),
                        "eval_envs": args.eval_envs or config["env"]["num_envs"],
                        "torch_threads": args.torch_threads}
            (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                                handlers=[logging.StreamHandler(), logging.FileHandler(output / "stdout.txt")])
            namespace = to_namespace(config)
            namespace.path = str(output)
            namespace.resume = False
            namespace.resume_path = ""
            logging.info("%s: %s, seed=%s, device=%s", ALGORITHM_NAME, config["env"]["name"], args.seed, device)
            runner = CTDDPG_MFC(env, device, namespace, eval_env=eval_env,
                               seed=args.seed, output_dir=output)
            runner.train()
        finally:
            eval_env.close()
    finally:
        env.close()


if __name__ == "__main__":
    main()
