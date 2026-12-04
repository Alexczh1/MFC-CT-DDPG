"""Bounded trajectory replay that keeps each particle population together."""

from __future__ import annotations

import numpy as np
import torch


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _copy(value):
    return None if value is None else np.array(value, copy=True)


class TrajectoryBuffer:
    """Replay vector-environment trajectories without flattening particles.

    Each step is ``(state, action, reward, next_state, done, time)``. Completed
    trajectories contain a final observation/reward entry with ``action=None``
    and ``next_state=None``; it is used only for terminal value fitting.
    Segment endpoints are strictly below trajectory length and slices exclude
    that endpoint, so terminal entries never enter
    the martingale or actor batches. Active trajectories can also be sampled.
    """

    def __init__(self, max_episodes=10_000, num_envs=1, max_episodes_end=10_000):
        for name, value in (("max_episodes", max_episodes), ("num_envs", num_envs),
                            ("max_episodes_end", max_episodes_end)):
            _positive_int(value, name)
        self.max_episodes = max_episodes
        self.max_episodes_end = max_episodes_end
        self.num_envs = num_envs
        self.storage = []
        self.storage_end = []
        self.ptr = 0
        self.ptr_end = 0
        self._traj = []

    def start_episode(self):
        if any(self._traj):
            raise RuntimeError("End the active episode before starting another")
        self._traj = [[] for _ in range(self.num_envs)]

    def add_step(self, state, action, reward, next_state, done, time):
        if len(self._traj) != self.num_envs:
            raise RuntimeError("Call start_episode() before adding steps")
        values = (state, action, reward, next_state, done, time)
        if any(len(value) != self.num_envs for value in values):
            raise ValueError("Every step field must have a leading num_envs dimension")
        transitions = []
        for i in range(self.num_envs):
            transition = tuple(_copy(value[i]) for value in values)
            s, a, r, sn, _, _ = transition
            if s.ndim != 2 or s.shape[0] == 0:
                raise ValueError("Each state must have shape (n_agent, state_dim)")
            if a is not None and (a.ndim != 2 or a.shape[0] != s.shape[0]):
                raise ValueError("Each action must preserve the state's particle axis")
            if sn is not None and sn.shape != s.shape:
                raise ValueError("State and next_state shapes must match")
            if r.ndim < 1 or r.shape[0] != s.shape[0]:
                raise ValueError("Each reward must preserve the state's particle axis")
            transitions.append(transition)
        for traj, transition in zip(self._traj, transitions):
            traj.append(transition)

    def end_episode(self):
        if len(self._traj) != self.num_envs or any(not traj for traj in self._traj):
            raise RuntimeError("Cannot end an episode before collecting observations")
        if any(traj[-1][1] is not None or traj[-1][3] is not None for traj in self._traj):
            raise ValueError("Append a terminal observation with action/next_state=None first")
        for traj in self._traj:
            if len(self.storage) < self.max_episodes:
                self.storage.append(traj)
            else:
                self.storage[self.ptr] = traj
            self.ptr = (self.ptr + 1) % self.max_episodes
            if len(self.storage_end) < self.max_episodes_end:
                self.storage_end.append(traj[-1])
            else:
                self.storage_end[self.ptr_end] = traj[-1]
            self.ptr_end = (self.ptr_end + 1) % self.max_episodes_end
        self._traj = []

    def can_sample(self, min_seq_len=1):
        _positive_int(min_seq_len, "min_seq_len")
        return any(len(traj) > min_seq_len for traj in (*self.storage, *self._traj))

    def sample_episodes(self, batch_size, min_seq_len, max_seq_len=1000):
        for name, value in (("batch_size", batch_size), ("min_seq_len", min_seq_len),
                            ("max_seq_len", max_seq_len)):
            _positive_int(value, name)
        if max_seq_len < min_seq_len:
            raise ValueError("max_seq_len must be at least min_seq_len")
        candidates = [traj for traj in (*self.storage, *self._traj)
                      if len(traj) > min_seq_len]
        if not candidates:
            raise RuntimeError(
                f"No trajectories contain more than {min_seq_len} observations; "
                "collect more steps first")
        indices = np.random.randint(0, len(candidates), size=batch_size)
        picked = [candidates[i] for i in indices]
        ends = np.random.randint(min_seq_len, np.array([len(traj) for traj in picked]))
        seq_len = min(int(np.random.randint(min_seq_len, int(ends.min()) + 1)),
                      max_seq_len)
        return [[tuple(_copy(value) for value in transition)
                 for transition in traj[end - seq_len:end]]
                for traj, end in zip(picked, ends)]

    def sample_end_of_episode(self, batch_size):
        _positive_int(batch_size, "batch_size")
        if not self.storage_end:
            return None
        indices = np.random.randint(0, len(self.storage_end),
                                    size=min(batch_size, len(self.storage_end)))
        states, _, rewards, _, _, times = zip(*(self.storage_end[i] for i in indices))
        return tuple(torch.from_numpy(np.array(values, dtype=np.float32))
                     for values in (states, rewards, times))

    @property
    def size(self):
        return len(self.storage)
