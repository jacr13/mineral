"""Writer R98: the single-state discriminator D(s_{t+1}) (adv_disc_input "outcome") against the transition default.

The real FOCUS._adversarial_rewards / _adv_features / _adv_replay_sample run on a minimal stand-in (identity encoder,
D training stubbed) with a real spectral-normalised TransitionDiscriminator:
  1. outcome: D's input width is Z (transition: 2 Z); the rewards are identical when the previous window changes with the
     outcome held fixed; the actor gradient reaches the outcome states and nothing reaches the previous states;
  2. outcome: D is trained on the expert's next_obs only (the features handed to D training equal those of next_obs);
  3. the pose mask (loss_feature_dims) applies to the outcome input;
  4. transition (default): the rewards change with the previous window (the original mode is unchanged).
usage: CUDA_VISIBLE_DEVICES= .venv/bin/python -c "import tests.test_r98_outcome_disc as t; [getattr(t, n)() for n in dir(t) if n.startswith('test_')]"
"""
import types
from contextlib import nullcontext

import torch
import torch.nn as nn

from mineral.agents.diffil.focus import FOCUS
from mineral.agents.il.models import TransitionDiscriminator

B, T, D = 4, 6, 10


class _Timer:
    def start(self, *a):
        pass

    def end(self, *a):
        pass


def agent(mode, dims=None, seed=0):
    torch.manual_seed(seed)
    z = len(dims) if dims is not None else D
    disc = TransitionDiscriminator({"obs": (z,)}, action_dim=0, use_actions=mode == "outcome",
                                   mlp_kwargs={"units": [128, 128], "norm_type": None, "act_type": "SiLU"})
    for m in disc.modules():
        if isinstance(m, nn.Linear):
            nn.utils.parametrizations.spectral_norm(m)
    disc.requires_grad_(False)
    a = types.SimpleNamespace(
        adv_disc_input=mode, adv_disc=disc, loss_feature_dims=dims, loss_norm_stats=None, loss_use_detached_prev_obs=False,
        adv_guard_input_clip=0.0, adv_guard_nonfinite=False, adv_replay_size=0, adv_reward="gail", adv_reward_clip=10.0,
        timer=_Timer(), actor_encoder=lambda o: o["obs"],
        _adv_exp_obs={"obs": torch.randn(50, D)}, _adv_exp_next={"obs": torch.randn(50, D)}, seen={})
    a._encode_window = lambda o: o["obs"]
    a._adv_normalize = lambda o, rms: o
    a._shape_rewards = lambda r: r
    a._adv_features = types.MethodType(FOCUS._adv_features, a)

    def train_stub(x_exp, x_agent, x_replay=None):
        a.seen.update(x_exp=x_exp, x_agent=x_agent)
        return {}
    a._adv_train_discriminator = train_stub
    a._adv_replay_sample = types.MethodType(FOCUS._adv_replay_sample, a)
    return a


def rewards(a, prev, nxt):
    r, info = FOCUS._adversarial_rewards(a, {"obs": prev}, {"obs": nxt}, None)
    return r, info


def test_outcome_invariant_to_previous_state_and_gradient():
    a = agent("outcome")
    a.adv_disc.eval()  # spectral norm's power iteration updates on every training-mode forward; fixed here to compare calls
    nxt = torch.randn(B, T, D, requires_grad=True)
    p1, p2 = torch.randn(B, T, D, requires_grad=True), torch.randn(B, T, D, requires_grad=True)
    r1, _ = rewards(a, p1, nxt)
    r2, _ = rewards(a, p2, nxt)
    assert torch.equal(r1, r2)
    g_next, g_prev = torch.autograd.grad(r1.sum(), [nxt, p1], allow_unused=True)
    assert g_next is not None and g_next.abs().sum() > 0
    assert g_prev is None or g_prev.abs().sum() == 0
    assert a.seen["x_agent"].shape[-1] == D
    assert torch.equal(a.seen["x_agent"], nxt.detach().reshape(-1, D))  # D's input is the outcome itself: the previous state never enters


def test_outcome_trains_on_expert_next_obs():
    a = agent("outcome")
    rewards(a, torch.randn(B, T, D), torch.randn(B, T, D))
    assert torch.equal(a.seen["x_exp"], a._adv_exp_next["obs"])


def test_outcome_pose_mask():
    dims = [0, 2, 4, 6]
    a = agent("outcome", dims)
    nxt = torch.randn(B, T, D)
    rewards(a, torch.randn(B, T, D), nxt)
    assert a.seen["x_agent"].shape[-1] == len(dims)
    assert torch.equal(a.seen["x_agent"].reshape(B, T, -1), nxt[..., dims])
    assert torch.equal(a.seen["x_exp"], a._adv_exp_next["obs"][:, dims])


def test_transition_default_depends_on_previous_state():
    a = agent("transition")
    a.adv_disc.eval()
    nxt = torch.randn(B, T, D)
    r1, _ = rewards(a, torch.randn(B, T, D), nxt)
    r2, _ = rewards(a, torch.randn(B, T, D), nxt)
    assert not torch.equal(r1, r2)
    assert a.seen["x_agent"].shape[-1] == 2 * D
