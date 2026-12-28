"""Writer R86: the exact mean of the mapped single-draw reward (select mean_reward) against explicit enumeration.

Checks, on a small batch with demonstrations of unequal lengths (one shorter than the bank, i.e. padded):
  1. sampler_probs equals the empirical frequencies of _sample_expert_ids_and_starts (the sampler the K = 1 arm uses);
  2. the reward sum_j p_j g(C_j) and its gradient with respect to the learner states equal an explicit loop over every
     drawable (demonstration, frame) pair, each scored by the K = 1 arm's own code path (criterion on a 1 x 1 window ->
     BestOfK per-step cost -> FOCUS._build_pseudo_rewards);
  3. the Monte Carlo mean of the K = 1 arm's mapped reward converges to it;
  4. padded frames get probability 0 and g is applied per candidate (the mean of g differs from g of the mean).
usage: CUDA_VISIBLE_DEVICES= uv run --locked python -m pytest -q tests/test_r86_mean_reward.py (or call the three test_ functions)
"""
import types

import torch

from mineral.agents.diffil.focus import FOCUS
from mineral.agents.diffil.reward import build_focus_loss
from mineral.common.reward_shaper import RewardShaper

CFG = dict(imitation_loss_type="ot", loss_ot_cost_type="cosine", loss_cost_units="expected", loss_best_of_k_k=1,
           loss_best_of_k_relative=True, loss_best_of_k_tau=0.1, loss_ot_eps=0.1, loss_ot_iters=60,
           loss_ot_detach_plan=True, loss_use_huber_speedup=False, input_type="state")


def reward_map():
    stub = types.SimpleNamespace(critic_reward_mapping="log_exp", critic_reward_minus_cost=False,
                                 critic_reward_shapping=True, critic_reward_normalize=False,
                                 reward_shaper=RewardShaper("scale", 1.0), critic_reward_scale=1.0, focus_config={})
    stub._shape_rewards = lambda r: FOCUS._shape_rewards(stub, r)
    return lambda c: FOCUS._build_pseudo_rewards(stub, c)


def setup(seed=0):
    g = torch.Generator().manual_seed(seed)
    M, Nmax, d, B = 3, 12, 5, 4
    bank = torch.randn(M, Nmax, d, generator=g)
    lens = torch.tensor([12, 7, 10])
    x = torch.randn(B, 1, d, generator=g, requires_grad=True)
    return bank, lens, x


def test_sampler_probs_match_sampler():
    bank, lens, _ = setup()
    k1 = build_focus_loss(CFG, 1, bank.shape[-1], "cpu")
    p = k1.sampler_probs(lens, bank.shape[1], 1)
    assert torch.allclose(p.sum(), torch.tensor(1.0))
    assert (p[1, 7:] == 0).all() and (p[2, 10:] == 0).all()
    torch.manual_seed(1)
    ids, starts = k1._sample_expert_ids_and_starts(200000, 1, lens, 1, "cpu")
    emp = torch.zeros_like(p)
    emp.index_put_((ids[:, 0], starts[:, 0]), torch.ones(ids.shape[0]), accumulate=True)
    emp /= emp.sum()
    assert (emp - p).abs().max() < 4e-3, (emp - p).abs().max()


def test_exact_mean_equals_enumeration_value_and_gradient():
    bank, lens, x = setup()
    g = reward_map()
    mr = build_focus_loss(dict(CFG, loss_best_of_k_select="mean_reward"), 1, bank.shape[-1], "cpu")
    k1 = build_focus_loss(CFG, 1, bank.shape[-1], "cpu")
    C, p, frame = mr.sampler_costs(x, bank, lens, chunk=3)
    r_fast = (g(C) * p[None]).sum(1)  # [B]
    gx_fast, = torch.autograd.grad(r_fast.sum(), x)
    # explicit enumeration with the K = 1 arm's own path, probabilities written out independently
    E = int((lens >= 1).sum())
    r_enum = torch.zeros(x.shape[0])
    B = x.shape[0]
    for e in range(bank.shape[0]):
        for f in range(int(lens[e])):
            pe = 1.0 / (E * int(lens[e]))
            exp_f = bank[e, f].view(1, 1, 1, -1).expand(B, 1, 1, -1)
            Lk, info = k1.criterion(k1.feat(x), exp_f)
            r_enum = r_enum + pe * g(info["per_step_costs"][:, 0, 0])
    gx_enum, = torch.autograd.grad(r_enum.sum(), x)
    assert torch.allclose(r_fast, r_enum, atol=1e-5), (r_fast, r_enum)
    assert torch.allclose(gx_fast, gx_enum, atol=1e-5), (gx_fast - gx_enum).abs().max()
    assert C.shape[1] == int(lens.sum()) and int(frame.max()) == 11
    # g per candidate, not g of the mean cost
    assert (g((C * p[None]).sum(1)) - r_fast).abs().max() > 1e-3


def test_monte_carlo_k1_converges_to_exact():
    bank, lens, x = setup()
    g = reward_map()
    mr = build_focus_loss(dict(CFG, loss_best_of_k_select="mean_reward"), 1, bank.shape[-1], "cpu")
    k1 = build_focus_loss(CFG, 1, bank.shape[-1], "cpu")
    with torch.no_grad():
        C, p, _ = mr.sampler_costs(x, bank, lens)
        exact = (g(C) * p[None]).sum(1)
        torch.manual_seed(2)
        n = 40000
        xx = x.detach().repeat(n, 1, 1)
        _, info = k1(xx, bank, expert_lens=lens, sim_is_window=True)
        r = g(info["per_step_costs"][:, 0]).view(n, -1)
        se = r.std(0) / n ** 0.5
        assert ((r.mean(0) - exact).abs() < 4 * se + 1e-6).all(), (r.mean(0), exact, se)
