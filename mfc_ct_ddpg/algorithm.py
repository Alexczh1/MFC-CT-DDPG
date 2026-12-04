"""Continuous-time deterministic policy gradients for mean-field control.

The actor selects deterministic feedback actions. The critics learn local
values and advantage rates per unit time.
"""
from __future__ import annotations

import copy
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn, optim

from .buffer import TrajectoryBuffer
from .networks import (
    PolicyNet,
    PolicyNet_ExtendedMF,
    VNet,
    VNet_ExtendedMF,
    qNet,
    qNet_ExtendedMF,
)

ALGORITHM_NAME = "CT-DDPG_MFC"


def _arguments(settings: Any) -> dict[str, Any]:
    return settings if isinstance(settings, dict) else vars(settings)


def _cpu_tree(value: Any) -> Any:
    """Make checkpoints loadable on hosts without the training accelerator."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


class CTDDPG_MFC:
    """CT-DDPG actor, local value critic, and advantage-rate critic.

    An environment observation contains a whole population. Vector environments
    provide independent population trajectories, never independent particles.
    ``eval_env`` is a separate vector environment; when omitted it is copied.
    """

    def __init__(self, env, device, config, eval_env=None, seed=0, output_dir=None):
        self.env = env
        self.eval_env = copy.deepcopy(env) if eval_env is None else eval_env
        if self.eval_env is self.env:
            raise ValueError("Evaluation requires a separate environment instance.")
        self.device = torch.device(device)
        self.config = config
        self.seed = int(seed)
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.n_agent = int(config.env.setting.n_agent)
        population_env = env.envs[0]
        state_dim = population_env.observation_space.shape[-1]
        action_dim = population_env.action_space.shape[-1]
        self.max_action = float(np.asarray(population_env.action_space.high).flat[0])
        self.dt = float(config.env.setting.dt)
        self.discount_factor = float(config.env.setting.discount_factor)
        self.beta = -math.log(self.discount_factor)
        self.max_step = int(round(config.env.setting.horizon / self.dt))

        policy_args = _arguments(config.model.policy)
        policy_class = PolicyNet_ExtendedMF if "state_feature_net" in policy_args else PolicyNet
        # Construct networks and their targets in a stable order for seeded
        # initialization.
        self.policy = policy_class(state_dim, action_dim, max_action=self.max_action,
                                   **policy_args).to(self.device)
        self.policy_target = policy_class(state_dim, action_dim, max_action=self.max_action,
                                          **policy_args).to(self.device)
        self.policy_target.load_state_dict(self.policy.state_dict())
        value_args = _arguments(config.model.value)
        value_class = VNet_ExtendedMF if "state_feature_net" in value_args else VNet
        self.value = value_class(state_dim, **value_args).to(self.device)
        self.value_target = value_class(state_dim, **value_args).to(self.device)
        self.value_target.load_state_dict(self.value.state_dict())
        qnet_args = _arguments(config.model.qnet)
        qnet_class = qNet_ExtendedMF if "action_feature_net" in qnet_args else qNet
        self.qnet = qnet_class(state_dim, action_dim, **qnet_args).to(self.device)
        self.qnet_target = qnet_class(state_dim, action_dim, **qnet_args).to(self.device)
        self.qnet_target.load_state_dict(self.qnet.state_dict())
        for target in (self.policy_target, self.value_target, self.qnet_target):
            target.requires_grad_(False)

        for name in ("policy", "value", "qnet"):
            optimizer = optim.AdamW(
                getattr(self, name).parameters(),
                lr=getattr(config.optim, name + "_lr"),
                weight_decay=getattr(config.optim, name + "_weight_decay", 0.0),
            )
            setattr(self, name + "_optimizer", optimizer)
            setattr(self, name + "_scheduler", optim.lr_scheduler.StepLR(
                optimizer, step_size=config.optim.lr_decay_step,
                gamma=config.optim.lr_decay_gamma,
            ))
        self.tau = float(config.optim.tau)
        self.n_ep = 0
        self.step_cnt = 0
        self.evaluation_calls = 0
        self.evaluation_population_cursor = 0
        self._training_seeded = False
        self.infos = {
            "episode": [], "avg_reward": [], "std_reward": [],
            "avg_discounted_reward": [], "std_discounted_reward": [],
        }
        self.last_losses = {}
        self.buffer = TrajectoryBuffer(config.training.buffer_size, env.num_envs)

    def _tensor(self, array):
        return torch.as_tensor(np.asarray(array, dtype=np.float32), device=self.device)

    def _times(self, times, states):
        # (..., population, state_dim), (..., 1) -> (..., population, 1).
        return times.unsqueeze(-2).expand(*states.shape[:-1], 1)

    @torch.no_grad()
    def select_action(self, state, time, noise_scale=0.0):
        states = self._tensor(state)
        times = self._times(self._tensor(time), states)
        exploration = getattr(self.config.training, "exploration_space", "action")
        if exploration not in ("action", "parameter"):
            raise ValueError("exploration_space must be 'action' or 'parameter'.")
        if exploration == "parameter" and noise_scale != 0:
            originals = [parameter.detach().clone() for parameter in self.policy.parameters()]
            try:
                for parameter in self.policy.parameters():
                    parameter.add_(noise_scale * torch.randn_like(parameter))
                action = self.policy(states, times).cpu().numpy()
            finally:
                for parameter, original in zip(self.policy.parameters(), originals):
                    parameter.copy_(original)
        else:
            action = self.policy(states, times).cpu().numpy()
            if exploration == "action" and noise_scale != 0:
                action = action + noise_scale * np.random.normal(size=action.shape)
        return np.clip(action, -self.max_action, self.max_action)

    def _critic_batch(self, trajectories):
        if not trajectories or len(trajectories[0]) < 2:
            raise ValueError("Critic updates require at least two observations per trajectory.")
        states = self._tensor([[transition[0] for transition in traj] for traj in trajectories])
        actions = self._tensor([[transition[1] for transition in traj] for traj in trajectories])
        rewards = self._tensor([[transition[2] for transition in traj] for traj in trajectories])
        times = self._times(self._tensor([[transition[5] for transition in traj]
                                          for traj in trajectories]), states)
        return states, actions, rewards, times

    def centered_advantage(self, states, actions, times):
        """Evaluate advantages; center each population when q_constraint is false."""
        advantage = self.qnet(states, actions, times).squeeze(-1)
        if not self.config.training.q_constraint:
            with torch.no_grad():
                reference_actions = self.policy(states, times)
            baseline = self.qnet(states, reference_actions, times).squeeze(-1)
            advantage = advantage - baseline.mean(dim=-1, keepdim=True)
        return advantage

    @torch.no_grad()
    def _update_target(self, network, target):
        for parameter, target_parameter in zip(network.parameters(), target.parameters()):
            target_parameter.lerp_(parameter, self.tau)

    def train_qnet(self, traj_batch, end_traj_batch=None):
        states, actions, rewards, times = self._critic_batch(traj_batch)
        advantage = self.centered_advantage(states, actions, times)
        length = rewards.shape[1] - 1
        discounts = self.discount_factor ** (
            self.dt * torch.arange(length, device=self.device, dtype=torch.float32)
        )
        integral = ((rewards[:, :-1] - advantage[:, :-1]) *
                    self.dt * discounts[None, :, None]).sum(dim=1)
        with torch.no_grad():
            target_value = self.value_target(states[:, -1], times[:, -1]).squeeze(-1)
            target_value = target_value * self.discount_factor ** (self.dt * length)
        current_value = self.value(states[:, 0], times[:, 0]).squeeze(-1)
        martingale_loss = nn.functional.mse_loss(current_value, integral + target_value)
        constraint_loss = torch.zeros((), device=self.device)
        if self.config.training.q_constraint:
            with torch.no_grad():
                reference_actions = self.policy(states, times)
            constraint_loss = self.qnet(states, reference_actions, times).squeeze(-1).mean(-1).square().mean()
        terminal_loss = torch.zeros((), device=self.device)
        if end_traj_batch is not None:
            end_states, end_rewards, end_times = (item.to(self.device) for item in end_traj_batch)
            end_times = self._times(end_times, end_states)
            terminal_value = self.value(end_states, end_times).squeeze(-1)
            # Keep the particle axis: a population-mean error can conceal errors
            # of opposite sign on individual particles.
            terminal_loss = nn.functional.mse_loss(terminal_value, end_rewards.reshape_as(terminal_value))
        loss = martingale_loss + self.config.optim.constraint_weight * (constraint_loss + terminal_loss)
        self.qnet_optimizer.zero_grad(set_to_none=True)
        self.value_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.qnet_optimizer.step()
        self.value_optimizer.step()
        self._update_target(self.value, self.value_target)
        self._update_target(self.qnet, self.qnet_target)
        self.last_losses = {
            "martingale_loss": float(martingale_loss.detach()),
            "q_constraint_loss": float(constraint_loss.detach()),
            "terminal_loss": float(terminal_loss.detach()),
            "critic_loss": float(loss.detach()),
        }
        return dict(self.last_losses)

    def train_policy(self, traj_batch):
        states = self._tensor([[transition[0] for transition in traj] for traj in traj_batch])
        times = self._times(self._tensor([[transition[5] for transition in traj]
                                          for traj in traj_batch]), states)
        # The raw critic avoids differentiating away the population centering.
        # Its action-feature pool remains in the graph, including the collective
        # derivative of the induced control distribution.
        previous = [parameter.requires_grad for parameter in self.qnet.parameters()]
        self.qnet.requires_grad_(False)
        try:
            loss = -self.dt * self.qnet(states, self.policy(states, times), times).mean()
            self.policy_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.policy_optimizer.step()
        finally:
            for parameter, requires_grad in zip(self.qnet.parameters(), previous):
                parameter.requires_grad_(requires_grad)
        self._update_target(self.policy, self.policy_target)
        self.last_losses["actor_loss"] = float(loss.detach())
        return float(loss.detach())

    def evaluate(self, eval_episodes=None):
        """Return particle-return statistics over independent vector rollouts.

        ``avg_reward`` reports undiscounted per-particle returns.
        Discounted returns are reported separately, including terminal discount.
        Evaluation preserves the training environment and global RNG streams.
        """
        episodes = int(eval_episodes if eval_episodes is not None else self.config.training.eval_episodes)
        if episodes < 1:
            raise ValueError("eval_episodes must be positive.")
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
        was_training = self.policy.training
        undiscounted, discounted = [], []
        self.policy.eval()
        try:
            for rollout in range(episodes):
                # SyncVectorEnv offsets an integer seed by the environment
                # index. Reserve the whole population-seed span each rollout,
                # including across calls with different evaluation batch sizes.
                evaluation_seed = self.seed + 100_000 + self.evaluation_population_cursor
                self.evaluation_population_cursor += self.eval_env.num_envs
                state, info = self.eval_env.reset(seed=evaluation_seed)
                times = info["time"]
                running = np.zeros((self.eval_env.num_envs, self.n_agent), dtype=np.float64)
                running_discounted = running.copy()
                done = np.zeros(self.eval_env.num_envs, dtype=bool)
                elapsed_steps = 0
                while not np.all(done):
                    action = self.select_action(state, times)
                    next_state, _, terminated, truncated, info = self.eval_env.step(action)
                    rewards = np.asarray(info["reward"], dtype=np.float64)
                    discount = self.discount_factor ** (elapsed_steps * self.dt)
                    running += rewards * self.dt
                    running_discounted += rewards * self.dt * discount
                    state, times = next_state, info["time"]
                    done = np.logical_or(terminated, truncated)
                    elapsed_steps += 1
                terminal = np.asarray(self.eval_env.terminal_reward(), dtype=np.float64)
                running += terminal
                running_discounted += terminal * self.discount_factor ** (elapsed_steps * self.dt)
                undiscounted.extend(running.reshape(-1).tolist())
                discounted.extend(running_discounted.reshape(-1).tolist())
        finally:
            self.policy.train(was_training)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)
        self.evaluation_calls += 1
        return {
            "avg_reward": float(np.mean(undiscounted)),
            "std_reward": float(np.std(undiscounted)),
            "avg_discounted_reward": float(np.mean(discounted)),
            "std_discounted_reward": float(np.std(discounted)),
            "vector_rollouts": episodes,
            "population_rollouts": episodes * self.eval_env.num_envs,
        }

    def train(self, episodes=None):
        """Train through the requested total episode count and save run artifacts."""
        training = self.config.training
        total_episodes = int(training.n_episodes if episodes is None else episodes)
        max_length = int(getattr(training, "max_traj_len", 10_000))
        policy_length = int(getattr(training, "max_traj_len_policy", 10_000))
        decay_step = int(getattr(training, "max_traj_len_decay_step", 40_000))
        decay = float(getattr(training, "max_traj_len_decay_gamma", 1.0))
        warmup = int(getattr(training, "warmup_episodes", getattr(training, "warmup_trajectories", 5)))
        if not self._training_seeded:
            # Seed vector environments once; episode resets then advance
            # their individual random streams.
            self.env.reset(seed=self.seed)
            self._training_seeded = True
        for episode in range(self.n_ep, total_episodes):
            states, info = self.env.reset()
            times = info["time"]
            self.buffer.start_episode()
            done = np.zeros(self.env.num_envs, dtype=bool)
            while not np.all(done):
                actions = self.select_action(states, times, training.exploration_noise)
                next_states, _, terminated, truncated, next_info = self.env.step(actions)
                done = np.logical_or(terminated, truncated)
                self.buffer.add_step(states, actions, next_info["reward"], next_states, done, times)
                states, times = next_states, next_info["time"]
                self.step_cnt += 1
                if self.step_cnt % decay_step == 0:
                    max_length = max(training.traj_len, int(max_length * decay))
                ready = self.buffer.size >= warmup and self.buffer.can_sample(training.traj_len)
                if self.step_cnt % training.update_freq == 0 and ready:
                    for _ in range(getattr(training, "grad_steps", 1)):
                        for _ in range(training.qnet_iters):
                            batch = self.buffer.sample_episodes(training.batch_size, training.traj_len, max_length)
                            terminal_batch = self.buffer.sample_end_of_episode(training.batch_size)
                            self.train_qnet(batch, terminal_batch)
                        actor_batch = self.buffer.sample_episodes(training.batch_size, 1, policy_length)
                        self.train_policy(actor_batch)
                        for name in ("qnet", "value", "policy"):
                            getattr(self, name + "_scheduler").step()
            self.buffer.add_step(states, [None] * self.env.num_envs, self.env.terminal_reward(),
                                 [None] * self.env.num_envs, [True] * self.env.num_envs, times)
            self.buffer.end_episode()
            self.n_ep = episode + 1
            if self.n_ep % training.eval_freq == 0:
                metrics = self.evaluate()
                self.infos["episode"].append(self.n_ep)
                for key in ("avg_reward", "std_reward", "avg_discounted_reward", "std_discounted_reward"):
                    self.infos.setdefault(key, []).append(metrics[key])
                logging.info("Episode %d: return %.6f, discounted return %.6f",
                             self.n_ep, metrics["avg_reward"], metrics["avg_discounted_reward"])
                if self.output_dir is not None:
                    self.save_checkpoint()
                    self._save_history()
        if self.output_dir is not None:
            self.save_checkpoint()
            self._save_history()
        return self.infos

    def _save_history(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / "history.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.infos, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

    def save_checkpoint(self, path=None):
        if path is None:
            if self.output_dir is None:
                raise ValueError("Provide a checkpoint path or output_dir.")
            path = self.output_dir / "checkpoint.pt"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "algorithm": ALGORITHM_NAME, "n_ep": self.n_ep, "step_cnt": self.step_cnt,
            "infos": self.infos, "evaluation_calls": self.evaluation_calls,
            "evaluation_population_cursor": self.evaluation_population_cursor,
        }
        for name in ("policy", "policy_target", "value", "value_target", "qnet", "qnet_target",
                     "policy_optimizer", "value_optimizer", "qnet_optimizer",
                     "policy_scheduler", "value_scheduler", "qnet_scheduler"):
            checkpoint[name] = getattr(self, name).state_dict()
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(_cpu_tree(checkpoint), temporary)
        temporary.replace(path)
        return path

    def load_checkpoint(self, path, load_optimizers=True):
        """Load weights, counters, and optional optimizer state.

        Replay, simulator state, and training RNG state are not restored.
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if checkpoint.get("algorithm", ALGORITHM_NAME) != ALGORITHM_NAME:
            raise ValueError("Checkpoint was created by a different algorithm.")
        for name in ("policy", "value", "value_target", "qnet"):
            getattr(self, name).load_state_dict(checkpoint[name])
        for name in ("policy_target", "qnet_target"):
            fallback = name.removesuffix("_target")
            getattr(self, name).load_state_dict(checkpoint.get(name, checkpoint[fallback]))
        if load_optimizers:
            for name in ("policy_optimizer", "value_optimizer", "qnet_optimizer",
                         "policy_scheduler", "value_scheduler", "qnet_scheduler"):
                if name in checkpoint:
                    getattr(self, name).load_state_dict(checkpoint[name])
        self.n_ep = int(checkpoint.get("n_ep", 0))
        self.step_cnt = int(checkpoint.get("step_cnt", 0))
        self.evaluation_calls = int(checkpoint.get("evaluation_calls", 0))
        legacy_population_count = (self.evaluation_calls * self.config.training.eval_episodes *
                                   self.eval_env.num_envs)
        self.evaluation_population_cursor = int(checkpoint.get(
            "evaluation_population_cursor", legacy_population_count))
        self.infos = checkpoint.get("infos", self.infos)
        return self
