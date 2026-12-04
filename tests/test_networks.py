"""Distribution encoders must respect particle symmetry and batch boundaries."""

from argparse import Namespace

import pytest
import torch

from mfc_ct_ddpg.networks import (
    PolicyNet, PolicyNet_ExtendedMF, VNet, VNet_ExtendedMF,
    qNet, qNet_ExtendedMF,
)


@pytest.mark.parametrize("kind", ["policy", "value", "q"])
def test_particle_permutation_equivariance_and_batch_locality(kind):
    torch.manual_seed(21)
    feature = Namespace(state_feature_dim=3, hidden_dim=7, layer=2)
    if kind == "policy":
        model = PolicyNet_ExtendedMF(2, 1, feature, max_action=2,
                                     hidden_dim=9, layer=2, time_embedding=True)
    elif kind == "value":
        model = VNet_ExtendedMF(2, feature, hidden_dim=9, layer=2,
                                time_embedding=True)
    else:
        model = qNet_ExtendedMF(2, 1, {"action_feature_dim": 3,
                                       "hidden_dim": 7, "layer": 2},
                                hidden_dim=9, layer=2, time_embedding=True)
    states = torch.randn(2, 3, 4, 2)
    actions = torch.randn(2, 3, 4, 1)
    times = torch.rand(2, 3, 1, 1).expand(-1, -1, 4, -1)
    permutation = torch.tensor([2, 0, 3, 1])

    def evaluate(s, a, t):
        return model(s, a, t) if kind == "q" else model(s, t)

    output = evaluate(states, actions, times)
    permuted = evaluate(states[..., permutation, :],
                        actions[..., permutation, :], times[..., permutation, :])
    torch.testing.assert_close(permuted, output[..., permutation, :])
    altered_states, altered_actions = states.clone(), actions.clone()
    altered_states[0, 0] += 100
    altered_actions[0, 0] += 100
    altered = evaluate(altered_states, altered_actions, times)
    torch.testing.assert_close(altered[1], output[1])
    torch.testing.assert_close(altered[0, 1:], output[0, 1:])
    assert output.shape == (2, 3, 4, 1)


def test_q_gradient_includes_every_particles_control_distribution_effect():
    q = qNet_ExtendedMF(1, 1, {"action_feature_dim": 1, "layer": 0}, layer=0)
    with torch.no_grad():
        q.action_feature_net.net[0].weight.fill_(2)
        q.action_feature_net.net[0].bias.zero_()
        # q_i = 3 u_i + 5 mean_j(2 u_j).
        q.qnet.net[0].weight.copy_(torch.tensor([[0., 3., 5.]]))
        q.qnet.net[0].bias.zero_()
    actions = torch.tensor([[[1.], [2.], [4.]]], requires_grad=True)
    state = torch.zeros_like(actions)
    gradient, = torch.autograd.grad(q(state, actions)[0, 0, 0], actions)
    torch.testing.assert_close(gradient.flatten(), torch.tensor([3 + 10/3, 10/3, 10/3]))
    collective_gradient, = torch.autograd.grad(q(state, actions).mean(), actions)
    torch.testing.assert_close(collective_gradient, torch.full_like(actions, 13/3))


def test_policy_bounds_and_separate_state_feature_parameters():
    settings = {"state_feature_dim": 3, "hidden_dim": 5, "layer": 1}
    actor = PolicyNet_ExtendedMF(2, 2, settings, max_action=1.5, hidden_dim=5, layer=1)
    value = VNet_ExtendedMF(2, settings, hidden_dim=5, layer=1)
    actions = actor(torch.randn(3, 8, 2) * 1000)
    assert torch.all(actions.abs() <= 1.5)
    assert next(actor.state_feature_net.parameters()).data_ptr() != next(
        value.state_feature_net.parameters()).data_ptr()


@pytest.mark.parametrize("kind", ["policy", "value", "q"])
def test_periodic_time_embedding_matches_initial_and_terminal_time(kind):
    torch.manual_seed(4)
    kwargs = {"hidden_dim": 5, "layer": 1, "time_embedding": True}
    model = (PolicyNet(2, 1, max_action=1, **kwargs) if kind == "policy" else
             VNet(2, **kwargs) if kind == "value" else qNet(2, 1, **kwargs))
    states, actions = torch.randn(2, 4, 2), torch.randn(2, 4, 1)
    zero, one = torch.zeros(2, 4, 1), torch.ones(2, 4, 1)
    if kind == "q":
        initial, terminal = model(states, actions, zero), model(states, actions, one)
    else:
        initial, terminal = model(states, zero), model(states, one)
    torch.testing.assert_close(initial, terminal, atol=1e-6, rtol=1e-5)


def test_missing_time_and_empty_population_are_clear_errors():
    with pytest.raises(ValueError, match="time tensor"):
        PolicyNet(2, 1, time_embedding=True)(torch.ones(3, 2))
    with pytest.raises(ValueError, match="nonempty population"):
        VNet_ExtendedMF(2)(torch.empty(0, 2))
    with pytest.raises(ValueError, match="max_action"):
        PolicyNet(2, 1, max_action=0)


def test_normalized_critic_time_can_distinguish_horizon_endpoints():
    value = VNet(1, layer=0, time_embedding="normalized", time_horizon=2)
    with torch.no_grad():
        value.net[0].weight.copy_(torch.tensor([[0., 1.]]))
        value.net[0].bias.zero_()
    state = torch.zeros(1, 2, 1)
    assert torch.equal(value(state, torch.zeros_like(state)), torch.zeros_like(state))
    assert torch.equal(value(state, torch.full_like(state, 2)), torch.ones_like(state))
