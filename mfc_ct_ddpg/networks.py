"""Particle-wise actors and critics with optional learned distribution features.

The actor and value critic learn separate state features. The advantage
critic averages learned action features over each population.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import nn


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _feature_config(value):
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    try:
        return vars(value)
    except TypeError as exc:
        raise TypeError("Feature settings must be a mapping or namespace") from exc


def _population(x):
    if x.ndim < 2 or x.shape[-2] == 0:
        raise ValueError("Expected a nonempty population with shape (..., n_agent, dim)")


def _append_time(x, time, mode, horizon=1.0):
    if not mode:
        return x
    if time is None:
        raise ValueError("A time tensor is required when time_embedding is enabled")
    if time.shape[-1:] != (1,):
        raise ValueError("Time must have a trailing singleton dimension")
    time = time.to(device=x.device, dtype=x.dtype)
    if mode == "normalized":
        features = time / horizon
    else:
        features = torch.cat([torch.cos(2 * torch.pi * time),
                              torch.sin(2 * torch.pi * time)], dim=-1)
    try:
        features = torch.broadcast_to(features, (*x.shape[:-1], features.shape[-1]))
    except RuntimeError as exc:
        raise ValueError("Time dimensions must broadcast to the particle batch") from exc
    return torch.cat([x, features], dim=-1)


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=256, layer=3,
                 use_layer_norm=False):
        super().__init__()
        for name, value in (("input_dim", input_dim), ("output_dim", output_dim),
                            ("hidden_dim", hidden_dim)):
            _positive_int(value, name)
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
            raise ValueError("layer must be a nonnegative integer")
        layers = []
        prev_dim = input_dim
        for _ in range(layer):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class PolicyNet(MLP):
    def __init__(self, state_dim, action_dim, max_action=None, hidden_dim=256,
                 layer=3, time_embedding=False, use_layer_norm=False):
        _positive_int(state_dim, "state_dim")
        _positive_int(action_dim, "action_dim")
        if max_action is not None and (not math.isfinite(max_action) or max_action <= 0):
            raise ValueError("max_action must be finite and positive")
        self.time_embedding = time_embedding
        if time_embedding:
            state_dim += 2
        super().__init__(state_dim, action_dim, hidden_dim, layer, use_layer_norm)
        self.max_action = max_action

    def forward(self, x, time=None):
        # Enabled actor time encoding uses periodic sine/cosine features.
        x = _append_time(x, time, bool(self.time_embedding))
        x = self.net(x)
        if self.max_action is not None:
            x = torch.tanh(x) * self.max_action
        return x


class PolicyNet_ExtendedMF(nn.Module):
    def __init__(self, state_dim, action_dim, state_feature_net=None,
                 max_action=None, hidden_dim=256, layer=3,
                 time_embedding=False, use_layer_norm=False):
        super().__init__()
        settings = _feature_config(state_feature_net)
        feature_dim = settings.get("state_feature_dim", state_dim)
        self.state_feature_net = MLP(
            state_dim, feature_dim, settings.get("hidden_dim", hidden_dim),
            settings.get("layer", 2), settings.get("use_layer_norm", use_layer_norm))
        self.policy_net = PolicyNet(state_dim + feature_dim, action_dim,
                                    max_action, hidden_dim, layer,
                                    time_embedding, use_layer_norm)
        self.time_embedding = time_embedding

    def forward(self, x, time=None):
        _population(x)
        pooled = self.state_feature_net(x).mean(-2, keepdim=True)
        pooled = pooled.expand(*x.shape[:-1], pooled.shape[-1])
        return self.policy_net(torch.cat([x, pooled], dim=-1), time)


class VNet(MLP):
    def __init__(self, state_dim, hidden_dim=256, layer=3,
                 time_embedding=False, use_layer_norm=False, time_horizon=1.0):
        _positive_int(state_dim, "state_dim")
        self.time_embedding = time_embedding
        self.time_horizon = float(time_horizon)
        if time_embedding == "normalized":
            if not math.isfinite(self.time_horizon) or self.time_horizon <= 0:
                raise ValueError("Normalized time requires a finite positive time_horizon")
            state_dim += 1
        elif time_embedding:
            state_dim += 2
        super().__init__(state_dim, 1, hidden_dim, layer, use_layer_norm)

    def forward(self, x, time=None):
        return self.net(_append_time(x, time, self.time_embedding, self.time_horizon))


class VNet_ExtendedMF(nn.Module):
    def __init__(self, state_dim, state_feature_net=None, hidden_dim=256,
                 layer=3, time_embedding=False, use_layer_norm=False):
        super().__init__()
        settings = _feature_config(state_feature_net)
        feature_dim = settings.get("state_feature_dim", state_dim)
        self.state_feature_net = MLP(
            state_dim, feature_dim, settings.get("hidden_dim", hidden_dim),
            settings.get("layer", 2), settings.get("use_layer_norm", use_layer_norm))
        self.vnet = VNet(state_dim + feature_dim, hidden_dim, layer,
                         time_embedding, use_layer_norm)
        self.time_embedding = time_embedding

    def forward(self, x, time=None):
        _population(x)
        pooled = self.state_feature_net(x).mean(-2, keepdim=True)
        pooled = pooled.expand(*x.shape[:-1], pooled.shape[-1])
        return self.vnet(torch.cat([x, pooled], dim=-1), time)


class qNet(MLP):
    def __init__(self, state_dim, action_dim, hidden_dim=256, layer=3,
                 time_embedding=False, use_layer_norm=False, time_horizon=1.0):
        _positive_int(state_dim, "state_dim")
        _positive_int(action_dim, "action_dim")
        self.hidden_dim = hidden_dim
        self.time_embedding = time_embedding
        self.time_horizon = float(time_horizon)
        if time_embedding == "normalized":
            if not math.isfinite(self.time_horizon) or self.time_horizon <= 0:
                raise ValueError("Normalized time requires a finite positive time_horizon")
            state_dim += 1
        elif time_embedding:
            state_dim += 2
        super().__init__(state_dim + action_dim, 1, hidden_dim, layer, use_layer_norm)

    def forward(self, x, u, time=None):
        if x.shape[:-1] != u.shape[:-1]:
            raise ValueError("State and action batch/population dimensions must match")
        return self.net(_append_time(torch.cat([x, u], dim=-1), time,
                                     self.time_embedding, self.time_horizon))


class qNet_ExtendedMF(nn.Module):
    def __init__(self, state_dim, action_dim, action_feature_net=None,
                 hidden_dim=256, layer=3, time_embedding=False, use_layer_norm=False):
        super().__init__()
        settings = _feature_config(action_feature_net)
        feature_dim = settings.get("action_feature_dim", action_dim)
        self.action_feature_net = MLP(
            action_dim, feature_dim, settings.get("hidden_dim", hidden_dim),
            settings.get("layer", 2), settings.get("use_layer_norm", use_layer_norm))
        self.qnet = qNet(state_dim, action_dim + feature_dim, hidden_dim,
                         layer, time_embedding, use_layer_norm)
        self.time_embedding = time_embedding

    def forward(self, x, u, time=None):
        _population(u)
        # Keep this path differentiable: changing one action changes the
        # population embedding in every particle's q value.
        pooled = self.action_feature_net(u).mean(-2, keepdim=True)
        pooled = pooled.expand(*u.shape[:-1], pooled.shape[-1])
        return self.qnet(x, torch.cat([u, pooled], dim=-1), time)
