"""Writer R91: hard nearest of K = 8 sampled candidates (g(min_k C_k)) and the uniform mean of the 8 mapped rewards
(sum_k g(C_k) / 8), against explicit calculations on fixed draws.

Checks, with demonstrations of unequal lengths (padded frames carry a sentinel value):
  1. the draws (same RNG state) are the sampler's, restricted to valid frames: no padded frame is ever drawn;
  2. hard: per-step reward and its gradient with respect to the learner states equal g(min_k C_k) computed explicitly
     from the drawn bank states (cosine cost, expected units);
  3. mean_sampled: per-step reward and gradient equal sum_k g(C_k) / K, and differ from g(mean_k C_k);
  4. gradients are non-zero (they reach the learner states, i.e. the actor).
usage: CUDA_VISIBLE_DEVICES= uv run --locked python -c "import tests.test_r91_aggregations as t; [getattr(t, n)() for n in dir(t) if n.startswith('test_')]"
"""
import torch

from mineral.agents.diffil.reward import build_focus_loss
from tests.test_r86_mean_reward import reward_map

CFG = dict(imitation_loss_type="ot", loss_ot_cost_type="cosine", loss_cost_units="expected", loss_best_of_k_k=8,
           loss_best_of_k_relative=True, loss_best_of_k_tau=0.1, loss_ot_eps=0.1, loss_ot_iters=60,
           loss_ot_detach_plan=True, loss_use_huber_speedup=False, input_type="state")


def setup(seed=0):
    g = torch.Generator().manual_seed(seed)
    M, Nmax, d, B = 4, 15, 6, 5
    lens = torch.tensor([15, 9, 12, 14])
    bank = torch.randn(M, Nmax, d, generator=g)
    for m in range(M):
        bank[m, int(lens[m]):] = 1e3  # padding sentinel: would dominate any cost it entered
    x = torch.randn(B, 1, d, generator=g, requires_grad=True)
    return bank, lens, x


def explicit_costs(loss_fn, x, bank, lens, seed):
    torch.manual_seed(seed)
    ids, starts = loss_fn._sample_expert_ids_and_starts(x.shape[0], loss_fn.K, lens, 1, "cpu")
    y = bank[ids, starts]  # [B, K, d]
    xn = x[:, 0] / (x[:, 0].norm(dim=-1, keepdim=True) + 1e-8)
    yn = y / (y.norm(dim=-1, keepdim=True) + 1e-8)
    return 1 - (xn[:, None] * yn).sum(-1), ids, starts  # [B, K]


def test_no_padding_drawn():
    bank, lens, x = setup()
    lf = build_focus_loss(dict(CFG, loss_best_of_k_select="hard"), 1, bank.shape[-1], "cpu")
    torch.manual_seed(3)
    ids, starts = lf._sample_expert_ids_and_starts(100000, 8, lens, 1, "cpu")
    assert (starts < lens[ids]).all()
    assert set(torch.unique(ids).tolist()) == {0, 1, 2, 3}


def test_hard_equals_explicit():
    bank, lens, x = setup()
    g = reward_map()
    lf = build_focus_loss(dict(CFG, loss_best_of_k_select="hard"), 1, bank.shape[-1], "cpu")
    torch.manual_seed(7)
    _, info = lf(x, bank, expert_lens=lens, sim_is_window=True)
    r = g(info["per_step_costs"][:, 0])
    gx, = torch.autograd.grad(r.sum(), x)
    C, _, _ = explicit_costs(lf, x, bank, lens, 7)
    r_ex = g(C.min(dim=1).values)
    gx_ex, = torch.autograd.grad(r_ex.sum(), x)
    assert torch.allclose(r, r_ex, atol=1e-5), (r, r_ex)
    assert torch.allclose(gx, gx_ex, atol=1e-5), (gx - gx_ex).abs().max()
    assert gx.abs().sum() > 0  # padding exclusion: test_no_padding_drawn (draws from the same sampler)


def test_mean_sampled_equals_explicit():
    bank, lens, x = setup()
    g = reward_map()
    lf = build_focus_loss(dict(CFG, loss_best_of_k_select="mean_sampled"), 1, bank.shape[-1], "cpu")
    torch.manual_seed(11)
    _, info = lf(x, bank, expert_lens=lens, sim_is_window=True)
    Ck = info["per_candidate_costs"][:, :, 0]
    r = g(Ck).mean(dim=1)
    gx, = torch.autograd.grad(r.sum(), x)
    C, _, _ = explicit_costs(lf, x, bank, lens, 11)
    r_ex = g(C).mean(dim=1)
    gx_ex, = torch.autograd.grad(r_ex.sum(), x)
    assert torch.allclose(r, r_ex, atol=1e-5), (r, r_ex)
    assert torch.allclose(gx, gx_ex, atol=1e-5), (gx - gx_ex).abs().max()
    assert gx.abs().sum() > 0
    assert (g(C.mean(dim=1)) - r_ex).abs().max() > 1e-3  # the mean of g, not g of the mean
