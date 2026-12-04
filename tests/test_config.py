"""Configuration and public-entry-point regression checks."""

from copy import deepcopy
from pathlib import Path
import unittest

from mfc_ct_ddpg.config import load_config, validate_config
from train import parse_args, resolve_config

ROOT = Path(__file__).resolve().parents[1]


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.path = ROOT / "configs/cucker_smale/ct_ddpg_mfc_h1e-3.yaml"
        self.config = load_config(self.path)

    def test_presets_use_single_runner_and_action_exploration(self):
        paths = sorted((ROOT / "configs").rglob("*.yaml"))
        self.assertEqual(len(paths), 5)
        for path in paths:
            with self.subTest(path=path.name):
                cfg = load_config(path)
                self.assertEqual(cfg["training"]["algorithm"], "CT-DDPG_MFC")
                self.assertEqual(cfg["training"]["exploration_space"], "action")
                self.assertIn("action_feature_net", cfg["model"]["qnet"])
                self.assertEqual(cfg["training"]["n_episodes"], 300)

    def test_cs_preset_has_independent_neural_state_features(self):
        self.assertEqual(self.config["env"]["setting"]["distribution_embedding"], "mean")
        for name in ("policy", "value"):
            self.assertEqual(self.config["model"][name]["state_feature_net"]["state_feature_dim"], 6)

    def test_liquidation_uses_state_moments_and_neural_action_features(self):
        cfg = load_config(ROOT / "configs/liquidation/ct_ddpg_mfc_h5e-4_noise0.1.yaml")
        self.assertEqual(cfg["env"]["setting"]["distribution_embedding"], "moment_2")
        self.assertNotIn("state_feature_net", cfg["model"]["policy"])
        self.assertEqual(cfg["model"]["qnet"]["action_feature_net"]["action_feature_dim"], 4)
        self.assertEqual(cfg["env"]["setting"]["ctrl_cost"], 1.0)

    def test_validation_does_not_mutate_input(self):
        before = deepcopy(self.config)
        validate_config(self.config)
        self.assertEqual(self.config, before)

    def test_rejects_bad_algorithm_embedding_and_time_discretization(self):
        for group, key, value in (("training", "algorithm", "DDPG_continuous_online_seq"),
                                  ("training", "exploration_noise", float("nan"))):
            with self.subTest(key=key):
                cfg = deepcopy(self.config)
                cfg[group][key] = value
                with self.assertRaises(ValueError):
                    validate_config(cfg)
        for key, value in (("distribution_embedding", "unknown"), ("dt", 0.03)):
            with self.subTest(key=key):
                cfg = deepcopy(self.config)
                cfg["env"]["setting"][key] = value
                with self.assertRaises(ValueError):
                    validate_config(cfg)

    def test_rejects_replay_capacity_that_cannot_reach_warmup(self):
        self.config["training"]["buffer_size"] = 1
        with self.assertRaisesRegex(ValueError, "warmup"):
            validate_config(self.config)

    def test_smoke_overrides_are_saved_as_effective_configuration(self):
        args = parse_args(["--config", str(self.path), "--episodes", "4", "--num-envs", "2",
                           "--n-agent", "5", "--dt", "0.01", "--horizon", "0.04",
                           "--hidden-dim", "16", "--feature-hidden-dim", "8", "--batch-size", "4"])
        cfg = resolve_config(args)
        self.assertEqual(cfg["training"]["n_episodes"], 4)
        self.assertEqual(cfg["env"]["setting"]["n_agent"], 5)
        self.assertEqual(cfg["model"]["qnet"]["action_feature_net"]["hidden_dim"], 8)


if __name__ == "__main__":
    unittest.main()
