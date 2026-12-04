"""Behavioral checks of population gradients, critic targets, and evaluation."""
from argparse import Namespace
import copy

import numpy as np
import pytest
import torch
from torch import nn

from mfc_ct_ddpg.algorithm import ALGORITHM_NAME, CTDDPG_MFC
from mfc_ct_ddpg.envs import make_envs


def namespace(mapping):
    return Namespace(**{key: namespace(value) if isinstance(value, dict) else value
                        for key, value in mapping.items()})


def settings(**training_overrides):
    training = dict(n_episodes=2, q_constraint=False, batch_size=2, traj_len=2,
                    max_traj_len=2, max_traj_len_policy=2, buffer_size=20,
                    qnet_iters=1, update_freq=1, grad_steps=1, exploration_noise=0.1,
                    exploration_space="action", eval_freq=1, eval_episodes=1,
                    warmup_episodes=1)
    training.update(training_overrides)
    return namespace(dict(
        env=dict(name="CuckerSmale", num_envs=2, setting=dict(
            dim=1, n_agent=3, dt=0.1, horizon=0.3, discount_factor=0.8,
            noise_scale=0.0, distribution_embedding="raw")),
        model=dict(
            policy=dict(hidden_dim=8, layer=1, time_embedding=True,
                        state_feature_net=dict(state_feature_dim=2, hidden_dim=4, layer=1)),
            value=dict(hidden_dim=8, layer=1, time_embedding=True,
                       state_feature_net=dict(state_feature_dim=2, hidden_dim=4, layer=1)),
            qnet=dict(hidden_dim=8, layer=1, time_embedding=True,
                      action_feature_net=dict(action_feature_dim=2, hidden_dim=4, layer=1))),
        optim=dict(policy_lr=0.001, value_lr=0.001, qnet_lr=0.001,
                   policy_weight_decay=0.0, value_weight_decay=0.0, qnet_weight_decay=0.0,
                   lr_decay_step=100, lr_decay_gamma=0.8, tau=0.1, constraint_weight=0.2),
        training=training))


@pytest.fixture
def agent():
    config = settings()
    env = make_envs(config.env.name, config.env.num_envs, **vars(config.env.setting))
    evaluation = make_envs(config.env.name, config.env.num_envs, **vars(config.env.setting))
    torch.manual_seed(17)
    runner = CTDDPG_MFC(env, "cpu", config, eval_env=evaluation, seed=17)
    yield runner
    env.close()
    evaluation.close()


def trajectories(state, length=2):
    return [[(state.copy(), np.zeros((3, 1), np.float32),
              np.zeros(3, np.float32), state.copy(), False,
              np.array([step / 3], np.float32)) for step in range(length)]]


class ScalarActor(nn.Module):
    def __init__(self, value=0.5):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(value))

    def forward(self, states, times):
        return self.value.expand(*states.shape[:-1], 1)


class CollectiveCritic(nn.Module):
    def forward(self, states, actions, times):
        # No direct particle-action term: only the population control law.
        return actions.mean(-2, keepdim=True).expand_as(actions)


class StateCritic(nn.Module):
    def forward(self, states, actions, times):
        return states[..., :1] + actions


class LinearValue(nn.Module):
    def __init__(self, value=0.0):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(value))

    def forward(self, states, times):
        return self.weight * states[..., :1]


def test_actor_receives_collective_control_law_gradient(agent):
    agent.policy = ScalarActor()
    agent.policy_target = copy.deepcopy(agent.policy).requires_grad_(False)
    agent.policy_optimizer = torch.optim.SGD(agent.policy.parameters(), lr=1.0)
    agent.qnet = CollectiveCritic()
    loss = agent.train_policy(trajectories(np.zeros((3, 2), np.float32)))
    assert loss == pytest.approx(-0.5 * agent.dt)
    assert agent.policy.value.item() == pytest.approx(0.5 + agent.dt)


def test_centering_is_per_population_and_preserves_local_signal(agent):
    agent.qnet = StateCritic()
    agent.policy = ScalarActor(0.0)
    states = torch.tensor([[[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]],
                           [[[10.0, 0.0], [20.0, 0.0], [30.0, 0.0]]]])
    actions = torch.zeros(2, 1, 3, 1)
    centered = agent.centered_advantage(states, actions, actions)
    torch.testing.assert_close(centered, torch.tensor([[[-1.0, 0.0, 1.0]], [[-10.0, 0.0, 10.0]]]))
    torch.testing.assert_close(centered.mean(-1), torch.zeros(2, 1))


def test_terminal_penalty_detects_opposite_particle_errors_and_targets_are_frozen(agent):
    for network in (agent.policy, agent.qnet):
        for parameter in network.parameters():
            nn.init.zeros_(parameter)
    agent.value = LinearValue()
    agent.value_target = copy.deepcopy(agent.value).requires_grad_(False)
    agent.value_optimizer = torch.optim.SGD(agent.value.parameters(), lr=0.1)
    end_states = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]]])
    end_rewards = torch.tensor([[1.0, -1.0, 0.0]])
    terminal_batch = (end_states, end_rewards, torch.ones(1, 1))
    losses = agent.train_qnet(trajectories(np.zeros((3, 2), np.float32)), terminal_batch)
    assert losses["martingale_loss"] == pytest.approx(0.0)
    assert losses["terminal_loss"] == pytest.approx(2 / 3)
    assert agent.value.weight.item() > 0
    assert all(parameter.grad is None and not parameter.requires_grad
               for parameter in agent.value_target.parameters())
    assert all(parameter.grad is None for parameter in agent.policy.parameters())


def test_multistep_martingale_integrates_rate_and_discounts_target(agent):
    for network in (agent.policy, agent.qnet):
        for parameter in network.parameters():
            nn.init.zeros_(parameter)
    agent.value = LinearValue(0.0)
    agent.value_target = LinearValue(2.0).requires_grad_(False)
    agent.value_optimizer = torch.optim.SGD(agent.value.parameters(), lr=0.0)
    batch = trajectories(np.ones((3, 2), np.float32), length=3)
    batch = [[(s, a, np.ones_like(r), sn, done, time)
              for s, a, r, sn, done, time in batch[0]]]
    losses = agent.train_qnet(batch)
    expected = agent.dt * (1 + agent.discount_factor ** agent.dt) + 2 * agent.discount_factor ** (2 * agent.dt)
    assert losses["martingale_loss"] == pytest.approx(expected ** 2, rel=1e-6)


def test_evaluation_uses_separate_environment_and_preserves_global_rng(agent):
    state, _ = agent.env.reset(seed=9)
    physical = [env.state.copy() for env in agent.env.envs]
    torch.manual_seed(123)
    np.random.seed(123)
    expected_np = np.random.get_state()
    expected_torch = torch.random.get_rng_state().clone()
    original_step = agent.eval_env.step

    def step_with_global_randomness(actions):
        np.random.normal(size=3)
        torch.rand(3)
        return original_step(actions)

    agent.eval_env.step = step_with_global_randomness
    metrics = agent.evaluate(eval_episodes=2)
    for env, before in zip(agent.env.envs, physical):
        np.testing.assert_array_equal(env.state, before)
    np.testing.assert_array_equal(np.random.get_state()[1], expected_np[1])
    assert np.random.get_state()[2:] == expected_np[2:]
    assert torch.equal(torch.random.get_rng_state(), expected_torch)
    assert metrics["vector_rollouts"] == 2 and metrics["population_rollouts"] == 4
    assert all(np.isfinite(metrics[key]) for key in ("avg_reward", "std_reward", "avg_discounted_reward"))
    # Horizon .3: the normalized model clock must not determine discounting.
    assert metrics["avg_discounted_reward"] != metrics["avg_reward"]


def test_parameter_exploration_restores_policy_and_zero_noise_does_not_draw(agent):
    agent.config.training.exploration_space = "parameter"
    state, info = agent.env.reset(seed=4)
    before = {key: value.clone() for key, value in agent.policy.state_dict().items()}
    agent.select_action(state, info["time"], noise_scale=0.05)
    for key, value in before.items():
        assert torch.equal(value, agent.policy.state_dict()[key])
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state().clone()
    agent.select_action(state, info["time"], noise_scale=0.0)
    assert torch.equal(torch_state, torch.random.get_rng_state())
    np.testing.assert_array_equal(np_state[1], np.random.get_state()[1])


def test_short_training_updates_networks_and_roundtrips_checkpoint(agent, tmp_path):
    agent.output_dir = tmp_path
    before = {key: value.clone() for key, value in agent.policy.state_dict().items()}
    history = agent.train()
    assert history["episode"] == [1, 2]
    assert agent.n_ep == 2 and agent.step_cnt == 6
    assert any(not torch.equal(value, agent.policy.state_dict()[key]) for key, value in before.items())
    assert "actor_loss" in agent.last_losses
    assert (tmp_path / "history.json").is_file()
    checkpoint = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert checkpoint["algorithm"] == ALGORITHM_NAME == "CT-DDPG_MFC"
    assert all(value.device.type == "cpu" for value in checkpoint["policy"].values())
    reference = {key: value.clone() for key, value in agent.policy.state_dict().items()}
    for parameter in agent.policy.parameters():
        parameter.data.zero_()
    agent.load_checkpoint(tmp_path / "checkpoint.pt")
    for key, value in reference.items():
        torch.testing.assert_close(agent.policy.state_dict()[key], value)


def test_rejects_shared_evaluation_environment(agent):
    with pytest.raises(ValueError, match="separate"):
        CTDDPG_MFC(agent.env, "cpu", agent.config, eval_env=agent.env)


def test_seeded_training_reproduces_local_environment_and_network_updates():
    results = []
    for _ in range(2):
        config = settings(n_episodes=2)
        config.env.setting.noise_scale = 0.3
        env = make_envs(config.env.name, config.env.num_envs, **vars(config.env.setting))
        evaluation = make_envs(config.env.name, config.env.num_envs, **vars(config.env.setting))
        try:
            np.random.seed(71)
            torch.manual_seed(71)
            runner = CTDDPG_MFC(env, "cpu", config, eval_env=evaluation, seed=71)
            history = runner.train()
            results.append((copy.deepcopy(history), copy.deepcopy(runner.policy.state_dict())))
        finally:
            env.close()
            evaluation.close()
    assert results[0][0] == results[1][0]
    for name in results[0][1]:
        torch.testing.assert_close(results[0][1][name], results[1][1][name], rtol=0, atol=0)


def test_evaluation_seed_spans_do_not_overlap_across_rollouts_calls_or_checkpoints(agent, tmp_path):
    seeds = []
    original_reset = agent.eval_env.reset

    def tracking_reset(*args, **kwargs):
        seeds.append(kwargs["seed"])
        return original_reset(*args, **kwargs)

    agent.eval_env.reset = tracking_reset
    for count in (3, 1, 2):
        agent.evaluate(eval_episodes=count)
    population_count = agent.eval_env.num_envs
    expected_base = agent.seed + 100_000
    assert seeds == [expected_base + index * population_count for index in range(6)]
    expanded_seeds = [seed + offset for seed in seeds for offset in range(population_count)]
    assert len(expanded_seeds) == len(set(expanded_seeds))
    checkpoint = agent.save_checkpoint(tmp_path / "evaluation.pt")
    agent.evaluation_population_cursor = 0
    agent.load_checkpoint(checkpoint)
    agent.evaluate(eval_episodes=1)
    assert seeds[-1] == expected_base + 6 * population_count
    assert agent.evaluation_population_cursor == 7 * population_count
