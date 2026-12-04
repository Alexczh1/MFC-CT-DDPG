"""Checks of the mathematical simulator and population-axis contracts."""
import numpy as np
import pytest

from mfc_ct_ddpg.envs import CuckerSmale, Liquidation, make_envs


def test_consensus_dynamics_reward_and_published_position_step():
    env = CuckerSmale(dim=1, n_agent=2, K=2, beta=1, dt=0.1,
                      horizon=0.2, noise_scale=0, distribution_embedding="raw")
    env.reset(seed=5)
    env.state = np.array([[0, 1], [1, -1]], dtype=np.float32)
    observation, scalar_reward, terminated, truncated, info = env.step(np.array([[0.5], [-0.5]]))
    # Interaction is (-1, +1); position uses the updated velocity.
    np.testing.assert_allclose(observation, [[0.095, 0.95], [0.905, -0.95]])
    np.testing.assert_allclose(info["reward"], [-1.025, -1.025])
    np.testing.assert_allclose(env.terminal_reward(), [-0.9025, -0.9025])
    np.testing.assert_allclose(info["time"], [0.5])
    assert scalar_reward == pytest.approx(-1.025)
    assert not terminated and not truncated
    assert env.action_space.shape == (2, 1)


@pytest.mark.parametrize("embedding, expected", [
    ("mean", [[-1, -1], [1, 1]]),
    ("kernel", [[0, 1, -1], [2, 3, 1]]),
    ("moment_2", [[0, 1, 1, 1 / (1 + 1e-6), 2, 1],
                  [2, 3, 1, 1 / (1 + 1e-6), 2, 1]]),
    ("raw", [[0, 1], [2, 3]]),
])
def test_consensus_embedding_definitions(embedding, expected):
    env = CuckerSmale(dim=1, n_agent=2, beta=0, distribution_embedding=embedding)
    env.reset(seed=0)
    env.state = np.array([[0, 1], [2, 3]], dtype=np.float32)
    np.testing.assert_allclose(env.get_obs(), expected)
    assert env.observation_space.contains(env.get_obs())


def test_liquidation_control_law_drift_rewards_and_clipping():
    env = Liquidation(n_agent=2, lbd=0.2, sigma=0, ctrl_cost=0.1,
                      terminal_cost=1, dt=0.1, horizon=0.1, distribution_embedding="raw")
    env.reset(seed=1)
    env.state = np.array([[2, 1], [4, 3]], dtype=np.float32)
    observation, _, terminated, truncated, info = env.step(np.array([[-12], [2]]))
    # Clipped rates (-10,2) have mean -4 and price impact -.08.
    np.testing.assert_allclose(observation, [[1.92, 0], [3.92, 3.2]], atol=1e-6)
    np.testing.assert_allclose(info["reward"], [9, -17.4], atol=1e-6)
    np.testing.assert_allclose(env.terminal_reward(), [0, 2.304], atol=1e-6)
    assert not terminated and truncated
    np.testing.assert_array_equal(info["time"], [1])


@pytest.mark.parametrize("embedding, expected", [
    ("mean", [[2, 1, 3, 2], [4, 3, 3, 2]]),
    ("moment_2", [[2, 1, 3, 2, 1, 1], [4, 3, 3, 2, 1, 1]]),
    ("raw", [[2, 1], [4, 3]]),
])
def test_liquidation_embedding_definitions(embedding, expected):
    env = Liquidation(n_agent=2, distribution_embedding=embedding)
    env.reset(seed=0)
    env.state = np.array([[2, 1], [4, 3]], dtype=np.float32)
    np.testing.assert_allclose(env.get_obs(), expected)


@pytest.mark.parametrize("env_class, settings", [
    (CuckerSmale, {"dim": 2, "noise_scale": 0, "distribution_embedding": "kernel"}),
    (Liquidation, {"sigma": 0, "distribution_embedding": "moment_2"}),
])
def test_permutation_equivariance(env_class, settings):
    env = env_class(n_agent=4, dt=0.1, horizon=0.2, **settings)
    other = env_class(n_agent=4, dt=0.1, horizon=0.2, **settings)
    observation, _ = env.reset(seed=9)
    other.reset(seed=9)
    permutation = np.array([2, 0, 3, 1])
    other.state = env.state[permutation].copy()
    np.testing.assert_allclose(other.get_obs(), observation[permutation], atol=1e-6)
    action = np.linspace(-1, 1, env.action_space.shape[0] * env.action_space.shape[1]).reshape(env.action_space.shape)
    result = env.step(action)
    permuted = other.step(action[permutation])
    np.testing.assert_allclose(permuted[0], result[0][permutation], atol=1e-6)
    np.testing.assert_allclose(permuted[4]["reward"], result[4]["reward"][permutation], atol=1e-6)
    np.testing.assert_allclose(other.terminal_reward(), env.terminal_reward()[permutation], atol=1e-6)


@pytest.mark.parametrize("name, settings, obs_dim, action_dim", [
    ("cucker_smale", {"dim": 3, "distribution_embedding": "mean"}, 6, 3),
    ("Liquidation", {"distribution_embedding": "moment_2"}, 6, 1),
])
def test_vector_population_shapes_and_seeding(name, settings, obs_dim, action_dim):
    env = make_envs(name, 2, n_agent=5, dt=0.1, horizon=0.2, discount_factor=0.8, **settings)
    try:
        observation, info = env.reset(seed=7)
        assert observation.shape == (2, 5, obs_dim)
        assert env.action_space.shape == (2, 5, action_dim)
        assert info["time"].shape == (2, 1)
        np.testing.assert_array_equal(env.reset(seed=7)[0], observation)
        assert not np.array_equal(observation[0], observation[1])
        result = env.step(np.zeros((2, 5, action_dim), dtype=np.float32))
        assert result[0].shape == observation.shape
        assert result[4]["reward"].shape == (2, 5)
        assert result[4]["time"].shape == (2, 1)
        assert env.terminal_reward().shape == (2, 5)
        assert env.dt == 0.1 and env.discount_factor == 0.8 and env.n_agent == 5
        assert env.step(np.zeros((2, 5, action_dim), dtype=np.float32))[3].all()
    finally:
        env.close()


@pytest.mark.parametrize("embedding, extra", [(None, 0), ("raw", 1), ("sinusoidal", 2)])
def test_time_embedding_and_seeded_noise(embedding, extra):
    env = CuckerSmale(dim=1, n_agent=3, distribution_embedding="raw",
                      time_embedding=embedding, noise_scale=0.3, dt=0.1, horizon=0.2)
    first, _ = env.reset(seed=123)
    assert first.shape == (3, 2 + extra)
    actions = np.zeros((3, 1))
    next_observation = env.step(actions)[0]
    env.reset(seed=123)
    np.testing.assert_array_equal(env.step(actions)[0], next_observation)
    assert env.observation_space.contains(next_observation)


@pytest.mark.parametrize("settings", [
    {"dt": 0}, {"dt": float("nan")}, {"horizon": -1}, {"dt": 0.3, "horizon": 1},
    {"n_agent": 0}, {"n_agent": 2.5}, {"n_agent": True}, {"distribution_embedding": "typo"},
    {"discount_factor": 0}, {"discount_factor": 1.1}, {"time_embedding": "typo"},
])
def test_invalid_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        CuckerSmale(**settings)


def test_invalid_action_shapes_and_nonfinite_values_are_rejected():
    env = Liquidation(n_agent=2)
    env.reset(seed=0)
    for action in [np.zeros(2), np.zeros((1, 2)), np.array([[np.nan], [0]]), np.array([[np.inf], [0]])]:
        with pytest.raises(ValueError):
            env.step(action)
    with pytest.raises(ValueError):
        make_envs("unknown", 2)
    with pytest.raises(ValueError):
        make_envs("liquidation", 0)
