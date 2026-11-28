"""Smoke test (no training): does demonstration noise corrupt the FOCUS gradient through the matching?

For each loss (OT / soft-DTW / no alignment = index), built with build_focus_loss from the Hopper main-arm task
file (only imitation_loss_type changed), and each noise level sigma (the noisy demo files the runs used):
  X      = a clean 32-step expert window (from the 8 clean demonstrations), normalised by the clean demos' mean/std
  sim    = X + delta, delta ~ N(0, PERT^2): a policy close to the expert
  g      = d loss(sim, noisy bank) / d sim
  restore = cos(-g, X - sim): does the gradient point back to the true expert window? (1 = exactly)
  agree   = cos(g_sigma, g_clean), with the same candidate crops drawn (same RNG state)
Run from the code checkout: PERT=<offset> python scripts/focus/noise_grad_smoke.py (CPU only); writes
results/data/noise_grad_smoke_pert<PERT>.json.
"""
import os, sys, json
import torch, yaml

sys.path.insert(0, os.getcwd())
from mineral.agents.diffil.reward import build_focus_loss  # noqa: E402

torch.set_num_threads(4)
TASK = 'tasks/focus/p3main/hopper_f_fix_ot__anneal__n8.yaml'
CLEAN = '/home/joao/Desktop/ilfo_simlab/shared/demos/DFlex_hopper_demos128_return4812_len1000.pt'
NOISY = '/home/joao/Desktop/ilfo_simlab/shared/attach/noisy_demos/hopper_{s}/DFlex_hopper_demos128_return4812_len1000_noise{s}.pt'
SIGMAS = [0, 1, 2, 4, 8, 16]
B, PERT, REPS, H = 256, float(os.environ.get('PERT', 0.3)), 4, 32

cfg = yaml.safe_load(open(TASK))['agent']['focus']
clean = torch.load(CLEAN, weights_only=False)
obs = clean['obs']['obs'][:8].float() if isinstance(clean['obs'], dict) else clean['obs'][:8].float()
mu, sd = obs.reshape(-1, obs.shape[-1]).mean(0), obs.reshape(-1, obs.shape[-1]).std(0).clamp_min(1e-6)
norm = lambda o: (o - mu) / sd
banks = {0: norm(obs)}
for s in SIGMAS[1:]:
    d = torch.load(NOISY.format(s=s), weights_only=False)
    banks[s] = norm(d['obs']['obs'].float())
lens = torch.full((8,), obs.shape[1], dtype=torch.long)

out = {}
for loss_type in ('ot', 'softdtw', 'index'):
    c = dict(cfg, imitation_loss_type=loss_type)
    crit = build_focus_loss(c, horizon_len=H, feature_dim=obs.shape[-1], device='cpu')
    res = {s: {'restore': [], 'agree': []} for s in SIGMAS}
    for rep in range(REPS):
        g0 = torch.Generator().manual_seed(rep)
        ids = torch.randint(0, 8, (B,), generator=g0)
        st = torch.randint(0, obs.shape[1] - H, (B,), generator=g0)
        X = torch.stack([banks[0][i, s0:s0 + H] for i, s0 in zip(ids.tolist(), st.tolist())])
        sim0 = X + PERT * torch.randn(X.shape, generator=g0)
        grads = {}
        for s in SIGMAS:
            sim = sim0.clone().requires_grad_(True)
            torch.manual_seed(1000 + rep)  # same candidate crops for every sigma
            loss, _ = crit(sim, banks[s], expert_lens=lens, sim_is_window=True)
            (g,) = torch.autograd.grad(loss, sim)
            grads[s] = g.reshape(B, -1)
        for s in SIGMAS:
            g = grads[s]
            res[s]['restore'].append(torch.nn.functional.cosine_similarity(-g, (X - sim0).reshape(B, -1), dim=1).mean().item())
            res[s]['agree'].append(torch.nn.functional.cosine_similarity(g, grads[0], dim=1).mean().item())
    out[loss_type] = {s: {k: sum(v) / len(v) for k, v in r.items()} for s, r in res.items()}

print(f'PERT={PERT} (policy offset, in std units), B={B} windows x {REPS} reps, Hopper main-arm loss config')
print('restore = cos(-grad, direction back to the true expert window); agree = cos(grad, grad with clean demos)')
print(f"{'sigma':>5} | " + ' | '.join(f'{m:>7} restore  agree' for m in out))
for s in SIGMAS:
    print(f'{s:>5} | ' + ' | '.join(f"{out[m][s]['restore']:>15.3f} {out[m][s]['agree']:>6.3f}" for m in out))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'results', 'data', f'noise_grad_smoke_pert{PERT}.json'), 'w'), indent=1)
