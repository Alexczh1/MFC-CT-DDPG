"""Replay stores whole population observations and bounded episode histories."""

import numpy as np
import pytest
import torch

from mfc_ct_ddpg.buffer import TrajectoryBuffer


def step(buffer, episode, index, terminal=False):
    env_id = np.arange(buffer.num_envs)[:, None, None]
    particle = np.arange(3)[None, :, None]
    state = (episode * 100 + env_id * 10 + particle + index / 10).astype(np.float32)
    action = np.ones_like(state)
    reward = state[..., 0].copy()
    following = state + 0.1
    time = np.full((buffer.num_envs, 1), index / 10, dtype=np.float32)
    buffer.add_step(state, [None] * buffer.num_envs if terminal else action,
                    reward, [None] * buffer.num_envs if terminal else following,
                    np.full(buffer.num_envs, terminal), time)
    return state, action, reward, following, time


def episode(buffer, identifier, length=4):
    buffer.start_episode()
    for i in range(length):
        step(buffer, identifier, i)
    step(buffer, identifier, length, terminal=True)
    buffer.end_episode()


def test_completed_and_terminal_capacities_are_independently_bounded():
    buffer = TrajectoryBuffer(max_episodes=3, num_envs=2, max_episodes_end=2)
    for i in range(6):
        episode(buffer, i)
        assert buffer.size <= 3
        assert len(buffer.storage_end) <= 2
    assert buffer.size == 3
    assert len(buffer.storage_end) == 2
    expected_terminal_ids = {500.4, 510.4}
    actual_terminal_ids = {round(float(t[0][0, 0]), 1) for t in buffer.storage_end}
    assert actual_terminal_ids == expected_terminal_ids
    assert not buffer._traj


def test_sampling_keeps_population_and_excludes_terminal_observation():
    np.random.seed(7)
    buffer = TrajectoryBuffer(num_envs=2)
    episode(buffer, 2)
    sampled = buffer.sample_episodes(20, min_seq_len=2, max_seq_len=3)
    assert len(sampled) == 20
    assert 2 <= len(sampled[0]) <= 3
    assert len({len(traj) for traj in sampled}) == 1
    for traj in sampled:
        for s, a, r, sn, done, time in traj:
            assert s.shape == (3, 1)
            assert a.shape == sn.shape == s.shape
            assert r.shape == (3,)
            assert not done
            np.testing.assert_allclose(np.diff(s[:, 0]), [1, 1])
            assert time.shape == (1,)
    terminals = buffer.sample_end_of_episode(10)
    assert all(isinstance(tensor, torch.Tensor) for tensor in terminals)
    assert all(tensor.dtype == torch.float32 for tensor in terminals)
    assert [tuple(t.shape) for t in terminals] == [(2, 3, 1), (2, 3), (2, 1)]


def test_replay_copies_inputs_and_does_not_expose_stored_arrays():
    buffer = TrajectoryBuffer()
    buffer.start_episode()
    originals = step(buffer, 0, 0)
    for array in originals:
        array[...] = -999
    step(buffer, 0, 1)
    assert float(buffer._traj[0][0][0][0, 0]) == 0
    sample = buffer.sample_episodes(1, 1, 1)
    sample[0][0][0][...] = -777
    assert float(buffer._traj[0][0][0][0, 0]) == 0


def test_active_short_trajectories_and_actor_length_one():
    buffer = TrajectoryBuffer()
    assert buffer.sample_end_of_episode(2) is None
    assert not buffer.can_sample(1)
    with pytest.raises(RuntimeError, match="collect more steps"):
        buffer.sample_episodes(2, 2)
    buffer.start_episode()
    step(buffer, 0, 0)
    assert not buffer.can_sample(1)
    step(buffer, 0, 1)
    assert buffer.can_sample(1)
    assert not buffer.can_sample(2)
    assert len(buffer.sample_episodes(5, 1, 1)) == 5
    with pytest.raises(RuntimeError, match="collect more steps"):
        buffer.sample_episodes(2, 2)


def test_short_active_episode_does_not_reduce_batch_or_crash_sampling():
    buffer = TrajectoryBuffer()
    episode(buffer, 0)
    buffer.start_episode()
    step(buffer, 1, 0)
    assert len(buffer.sample_episodes(12, 2, 2)) == 12


def test_global_numpy_seed_reproduces_segment_sampling():
    buffer = TrajectoryBuffer(num_envs=2)
    episode(buffer, 1, length=8)
    np.random.seed(11)
    first = buffer.sample_episodes(7, 2, 4)
    np.random.seed(11)
    second = buffer.sample_episodes(7, 2, 4)
    for a, b in zip(first, second):
        for ta, tb in zip(a, b):
            for va, vb in zip(ta, tb):
                np.testing.assert_array_equal(va, vb)


def test_invalid_lifecycle_and_flattened_population_rejected():
    buffer = TrajectoryBuffer()
    with pytest.raises(RuntimeError, match="start_episode"):
        step(buffer, 0, 0)
    with pytest.raises(ValueError, match="max_episodes_end"):
        TrajectoryBuffer(max_episodes_end=0)
    buffer.start_episode()
    with pytest.raises(ValueError, match="n_agent"):
        buffer.add_step(np.zeros((1, 3)), np.zeros((1, 3)), np.zeros((1, 3)),
                        np.zeros((1, 3)), [False], np.zeros((1, 1)))
    with pytest.raises(ValueError, match="max_seq_len"):
        buffer.sample_episodes(1, 3, 2)
