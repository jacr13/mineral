"""Writer R96: valid-frame eligibility under the soft rule (loss_valid_frames).

Checks on a bank whose demonstrations have unequal valid lengths (frames from the valid length on carry a sentinel):
  1. soft K = 1 and soft K = 8 with expert_lens: every drawn frame is valid (t < length), all demonstrations are drawn;
  2. soft K = 1 with expert_lens: the per-step cost equals the cosine cost to the one drawn bank state (same RNG state),
     and the gradient reaches the learner states;
  3. without expert_lens the sampler is the original one (frames up to the bank's last index can be drawn).
usage: CUDA_VISIBLE_DEVICES= uv run --locked python -c "import tests.test_r96_valid_frames as t; [getattr(t, n)() for n in dir(t) if n.startswith('test_')]"
"""
import torch

from mineral.agents.diffil.reward import build_focus_loss
from tests.test_r91_aggregations import CFG, setup


def drawn(lf, B, lens, Nmax, seed):
    torch.manual_seed(seed)
    L = lens if lens is not None else torch.full((4,), Nmax, dtype=torch.long)
    return lf._sample_expert_ids_and_starts(B, lf.K, L, 1, "cpu")


def test_soft_valid_frames_only():
    bank, lens, x = setup()
    for k in (1, 8):
        lf = build_focus_loss(dict(CFG, loss_best_of_k_k=k, loss_best_of_k_select="soft"), 1, bank.shape[-1], "cpu")
        ids, starts = drawn(lf, 200000, lens, bank.shape[1], 5)
        assert (starts < lens[ids]).all(), k
        assert set(torch.unique(ids).tolist()) == {0, 1, 2, 3}
        assert int(starts.max()) == int(lens.max()) - 1


def test_soft_k1_cost_equals_drawn_state():
    bank, lens, x = setup()
    lf = build_focus_loss(dict(CFG, loss_best_of_k_k=1, loss_best_of_k_select="soft"), 1, bank.shape[-1], "cpu")
    torch.manual_seed(9)
    _, info = lf(x, bank, expert_lens=lens, sim_is_window=True)
    c = info["per_step_costs"][:, 0]
    torch.manual_seed(9)
    ids, starts = lf._sample_expert_ids_and_starts(x.shape[0], 1, lens, 1, "cpu")
    y = bank[ids[:, 0], starts[:, 0]]
    xn = x[:, 0] / (x[:, 0].norm(dim=-1, keepdim=True) + 1e-8)
    yn = y / (y.norm(dim=-1, keepdim=True) + 1e-8)
    c_ex = 1 - (xn * yn).sum(-1)
    assert (starts < lens[ids]).all()
    assert torch.allclose(c, c_ex, atol=1e-5), (c, c_ex)
    gx, = torch.autograd.grad(c.sum(), x)
    assert gx.abs().sum() > 0


def test_default_sampler_unchanged():
    bank, lens, x = setup()
    lf = build_focus_loss(dict(CFG, loss_best_of_k_k=8, loss_best_of_k_select="soft"), 1, bank.shape[-1], "cpu")
    ids, starts = drawn(lf, 200000, None, bank.shape[1], 5)
    assert int(starts.max()) == bank.shape[1] - 1  # the original rule can reach the bank's last frame
