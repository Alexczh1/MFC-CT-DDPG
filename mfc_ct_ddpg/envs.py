"""Particle simulators for stochastic consensus control and optimal liquidation.

A Gymnasium environment represents one population, so its particle axis is part
of both its observation and action spaces. ``make_envs`` adds the independent
population axis used for training.
"""
from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
from gymnasium import spaces
from gymnasium.vector import SyncVectorEnv
import numpy as np


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _finite(name: str, value: float, *, nonnegative: bool = False) -> float:
    value = float(value)
    if not math.isfinite(value) or (nonnegative and value < 0):
        qualifier = "nonnegative and finite" if nonnegative else "finite"
        raise ValueError(f"{name} must be {qualifier}")
    return value


class _PopulationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, *, n_agent: int, dt: float, horizon: float,
                 discount_factor: float, time_embedding: str | None,
                 obs_dim: int, action_dim: int) -> None:
        self.n_agent = _positive_integer("n_agent", n_agent)
        self.dt = _finite("dt", dt)
        self.horizon = _finite("horizon", horizon)
        if self.dt <= 0 or self.horizon <= 0:
            raise ValueError("dt and horizon must be positive")
        ratio = self.horizon / self.dt
        if not math.isfinite(ratio) or not math.isclose(ratio, round(ratio), rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError("horizon / dt must be an integer")
        self.max_step = int(round(ratio))
        if self.max_step < 1:
            raise ValueError("horizon must contain at least one time step")
        self.discount_factor = _finite("discount_factor", discount_factor)
        if not 0 < self.discount_factor <= 1:
            raise ValueError("discount_factor must be in (0, 1]")
        self.time_embedding = None if time_embedding is None else str(time_embedding).lower()
        if self.time_embedding == "none":
            self.time_embedding = None
        if self.time_embedding not in (None, "raw", "sinusoidal"):
            raise ValueError("time_embedding must be None, 'raw', or 'sinusoidal'")
        self.max_torque = 10.0
        time_dim = {None: 0, "raw": 1, "sinusoidal": 2}[self.time_embedding]
        low = np.full((self.n_agent, obs_dim + time_dim), -np.inf, dtype=np.float32)
        high = np.full_like(low, np.inf)
        if self.time_embedding == "raw":
            low[:, -1], high[:, -1] = 0.0, 1.0
        elif self.time_embedding == "sinusoidal":
            low[:, -2:], high[:, -2:] = -1.0, 1.0
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = spaces.Box(-self.max_torque, self.max_torque,
                                       shape=(self.n_agent, action_dim), dtype=np.float32)
        self.state: np.ndarray | None = None
        self.n_step = 0

    def _actions(self, action: np.ndarray) -> np.ndarray:
        if self.state is None:
            raise RuntimeError("reset() must be called before step()")
        if self.n_step >= self.max_step:
            raise RuntimeError("reset() must be called after the episode ends")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape:
            raise ValueError(f"action must have shape {self.action_space.shape}; got {action.shape}")
        if not np.all(np.isfinite(action)):
            raise ValueError("actions must be finite")
        return np.clip(action, self.action_space.low, self.action_space.high)

    def get_state(self) -> np.ndarray:
        if self.state is None:
            raise RuntimeError("reset() must be called before accessing the state")
        return self.state

    def _with_time(self, observation: np.ndarray) -> np.ndarray:
        time = self.n_step / self.max_step
        if self.time_embedding == "raw":
            feature = np.full((self.n_agent, 1), time)
            observation = np.concatenate((observation, feature), axis=-1)
        elif self.time_embedding == "sinusoidal":
            feature = np.broadcast_to([np.cos(2 * np.pi * time), np.sin(2 * np.pi * time)],
                                      (self.n_agent, 2))
            observation = np.concatenate((observation, feature), axis=-1)
        return np.asarray(observation, dtype=np.float32)

    def _info(self, reward: np.ndarray | None = None) -> dict[str, Any]:
        info = {"time": np.array([self.n_step / self.max_step], dtype=np.float32)}
        if reward is not None:
            info["reward"] = np.asarray(reward, dtype=np.float32)
        return info


class CuckerSmale(_PopulationEnv):
    """Stochastic consensus control with selectable population embeddings.

    ``mean`` returns centered position and velocity. ``kernel`` appends the
    negative alignment drift to the physical state. ``moment_2`` appends
    coordinatewise means, inverse position variances, and velocity variances.
    ``raw`` provides the physical state for learned distribution embeddings.
    """

    def __init__(self, dim: int = 3, beta: float = 1.0, K: float = 1.0,
                 n_agent: int = 100, distribution_embedding: str = "kernel",
                 dt: float = 0.05, horizon: float = 10.0,
                 noise_scale: float = 0.0, discount_factor: float = 1.0,
                 time_embedding: str | None = None) -> None:
        self.dim = _positive_integer("dim", dim)
        self.beta = _finite("beta", beta, nonnegative=True)
        self.K = _finite("K", K, nonnegative=True)
        self.noise_scale = _finite("noise_scale", noise_scale, nonnegative=True)
        self.ctrl_cost = 0.1
        self.distribution_embedding = distribution_embedding
        dimensions = {"mean": 2 * self.dim, "kernel": 3 * self.dim,
                      "moment_2": 6 * self.dim, "raw": 2 * self.dim}
        if distribution_embedding not in dimensions:
            raise ValueError(f"distribution_embedding must be one of {tuple(dimensions)}")
        super().__init__(n_agent=n_agent, dt=dt, horizon=horizon,
                         discount_factor=discount_factor, time_embedding=time_embedding,
                         obs_dim=dimensions[distribution_embedding], action_dim=self.dim)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        position = self.np_random.uniform(0.0, 1.0, size=(self.n_agent, self.dim))
        velocity = self.np_random.uniform(-1.0, 1.0, size=(self.n_agent, self.dim))
        self.state = np.concatenate((position, velocity), axis=-1).astype(np.float32)
        self.n_step = 0
        return self.get_obs(), self._info()

    def _alignment(self, position: np.ndarray, velocity: np.ndarray) -> np.ndarray:
        diff_x = position[:, None, :] - position[None, :, :]
        diff_v = velocity[None, :, :] - velocity[:, None, :]
        distance_squared = np.sum(diff_x**2, axis=-1, keepdims=True)
        return np.mean(self.K * diff_v / (1 + distance_squared)**self.beta, axis=1)

    def step(self, action: np.ndarray):
        action = self._actions(action)
        state = self.get_state()
        position, velocity = state[:, :self.dim], state[:, self.dim:]
        reward = -np.sum((velocity - velocity.mean(axis=0))**2, axis=-1)
        reward -= self.ctrl_cost * np.sum(action**2, axis=-1)
        velocity = (velocity + (action + self._alignment(position, velocity)) * self.dt
                    + self.noise_scale * np.sqrt(self.dt)
                    * self.np_random.normal(size=velocity.shape))
        # Advance position with the updated velocity.
        position = position + velocity * self.dt
        self.state = np.concatenate((position, velocity), axis=-1).astype(np.float32)
        self.n_step += 1
        return self.get_obs(), float(reward[0]), False, self.n_step >= self.max_step, self._info(reward)

    def terminal_reward(self) -> np.ndarray:
        velocity = self.get_state()[:, self.dim:]
        return -np.sum((velocity - velocity.mean(axis=0))**2, axis=-1)

    def get_obs(self) -> np.ndarray:
        state = self.get_state()
        position, velocity = state[:, :self.dim], state[:, self.dim:]
        if self.distribution_embedding == "mean":
            observation = np.concatenate((position - position.mean(axis=0),
                                          velocity - velocity.mean(axis=0)), axis=-1)
        elif self.distribution_embedding == "kernel":
            observation = np.concatenate((state, -self._alignment(position, velocity)), axis=-1)
        elif self.distribution_embedding == "moment_2":
            moments = np.concatenate((position.mean(axis=0), 1 / (position.var(axis=0) + 1e-6),
                                      velocity.mean(axis=0), velocity.var(axis=0)))
            observation = np.concatenate((state, np.broadcast_to(moments, (self.n_agent, moments.size))), axis=-1)
        else:
            observation = state
        return self._with_time(observation)


class Liquidation(_PopulationEnv):
    """Optimal liquidation with permanent impact from the population trade rate."""

    def __init__(self, lbd: float = 1.0, sigma: float = 1.0,
                 ctrl_cost: float = 1.0, terminal_cost: float = 2.0,
                 n_agent: int = 100, distribution_embedding: str = "moment_2",
                 dt: float = 0.05, horizon: float = 10.0,
                 discount_factor: float = 1.0, time_embedding: str | None = None) -> None:
        self.lbd = _finite("lbd", lbd, nonnegative=True)
        self.sigma = _finite("sigma", sigma, nonnegative=True)
        self.ctrl_cost = _finite("ctrl_cost", ctrl_cost, nonnegative=True)
        self.terminal_cost = _finite("terminal_cost", terminal_cost, nonnegative=True)
        self.distribution_embedding = distribution_embedding
        dimensions = {"mean": 4, "moment_2": 6, "raw": 2}
        if distribution_embedding not in dimensions:
            raise ValueError(f"distribution_embedding must be one of {tuple(dimensions)}")
        super().__init__(n_agent=n_agent, dt=dt, horizon=horizon,
                         discount_factor=discount_factor, time_embedding=time_embedding,
                         obs_dim=dimensions[distribution_embedding], action_dim=1)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.state = self.np_random.uniform(0.8, 1.2, size=(self.n_agent, 2)).astype(np.float32)
        self.n_step = 0
        return self.get_obs(), self._info()

    def step(self, action: np.ndarray):
        action = self._actions(action)[:, 0]
        state = self.get_state()
        price, inventory = state[:, 0], state[:, 1]
        reward = -inventory**2 - price * action - self.ctrl_cost * action**2
        price = (price + self.lbd * action.mean() * self.dt
                 + self.sigma * np.sqrt(self.dt) * self.np_random.normal(size=price.shape))
        inventory = inventory + action * self.dt
        self.state = np.stack((price, inventory), axis=-1).astype(np.float32)
        self.n_step += 1
        return self.get_obs(), float(reward[0]), False, self.n_step >= self.max_step, self._info(reward)

    def terminal_reward(self) -> np.ndarray:
        state = self.get_state()
        price, inventory = state[:, 0], state[:, 1]
        return inventory * (price - self.terminal_cost * inventory)

    def get_obs(self) -> np.ndarray:
        state = self.get_state()
        if self.distribution_embedding == "mean":
            moments = state.mean(axis=0)
        elif self.distribution_embedding == "moment_2":
            moments = np.concatenate((state.mean(axis=0), state.var(axis=0)))
        else:
            return self._with_time(state)
        return self._with_time(np.concatenate((state, np.broadcast_to(moments, (self.n_agent, moments.size))), axis=-1))


class PopulationVectorEnv(SyncVectorEnv):
    """Independent populations with access to simulator metadata and terminal payoffs."""

    @property
    def dt(self) -> float:
        return self.envs[0].dt

    @property
    def discount_factor(self) -> float:
        return self.envs[0].discount_factor

    @property
    def n_agent(self) -> int:
        return self.envs[0].n_agent

    def terminal_reward(self) -> np.ndarray:
        return np.stack([env.terminal_reward() for env in self.envs])


def make_envs(name: str, num_envs: int, **settings: Any) -> PopulationVectorEnv:
    """Construct identically configured, independent particle populations."""
    num_envs = _positive_integer("num_envs", num_envs)
    classes = {"cuckersmale": CuckerSmale, "liquidation": Liquidation}
    key = str(name).replace("_", "").lower()
    if key not in classes:
        raise ValueError("name must be 'cucker_smale' or 'liquidation'")
    env_class = classes[key]
    return PopulationVectorEnv([lambda: env_class(**settings) for _ in range(num_envs)])
