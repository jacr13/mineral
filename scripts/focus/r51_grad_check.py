"""Where does each reward's gradient point for a body that stands? (Joao, 18 Dec: why a2 does not walk while single
states matched to random expert states do.) Analysis of existing checkpoints, no training.

usage (from the code-adv checkout, CPU only):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/r51_grad_check.py [--seeds 100 200 300]

Our learner follows the gradient of the reward through the simulator, so what matters at a standing body is the
direction of d reward / d state, not the reward's level. For the standing probe of the R49 (B) audit (the constant-
reward control's final policy, same seed) and, as a reference, held-out expert episodes, each reward's gradient with
respect to the state in the normalised space (the transport run's final obs_rms) is taken per step and reported as:
  fwd_up      share of steps where the gradient increases the forward velocity (observation 5);
  cos_fwd     mean cosine between the gradient and the forward-velocity axis (+1 = pushes only to go faster);
  cos_expert  mean cosine between the gradient and (mean expert state - the state): +1 = towards a typical expert
              state, -1 = away from it;
  cos_still   mean cosine between the gradient and (the expert's mean state over its first 20 steps, at rest - the
              state): towards the expert at rest.
Rewards (built on the transport run of the same seed, only the cost changed, as r51_a2_check.py):
  a2 (nearest of all pooled demonstration states), w1k1 / w1k8 (W = 1 with K = 1 / 8 random expert states; the
  gradient of the reward averaged over M = 32 draws), w32 (the paper's transport reward on 32-step windows).

Writes results/data/r51_grad_check.tsv and results/tables/r51_grad_check.md.
"""
import argparse
import csv
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r42_diag as R42  # noqa: E402
import r49_audit as A  # noqa: E402
import table  # noqa: E402

M = 32
T = 32
TASKS = tuple(os.environ.get('GRAD_TASKS', 'hopper ant humanoid snu_humanoid').split())
REWARDS = ('a2', 'w1k1', 'w1k8', 'w32')


def shell_of(R):
    from mineral.agents.diffil.focus import FOCUS

    fc = R.fc
    sh = SimpleNamespace(critic_reward_mapping=fc.get('critic_reward_mapping', 'log_exp'),
                         critic_reward_shapping=fc.get('critic_reward_shapping', True),
                         critic_reward_minus_cost=fc.get('critic_reward_minus_cost', None),
                         critic_reward_normalize=fc.get('critic_reward_normalize', False),
                         critic_reward_scale=R.scale, focus_config=fc, reward_shaper=R.shaper)
    sh._shape_rewards = lambda r: FOCUS._shape_rewards(sh, r)
    return sh, (lambda c: FOCUS._build_pseudo_rewards(sh, c))


def reward_sum(name, R, z, losses, rmap):
    """Sum of the per-step rewards of normalised states z [L, d] (differentiable)."""
    if name == 'a2':
        _, info = losses['a2'](z[None], R.bank)
        return rmap(info['per_step_costs']).sum()
    if name in ('w1k1', 'w1k8'):
        tot = 0.0
        for _ in range(M):
            _, info = losses[name](z[:, None, :], R.bank, sim_is_window=True)
            tot = tot + rmap(info['per_step_costs']).sum()
        return tot / M
    nw = z.shape[0] // T
    _, info = losses['w32'](z[:nw * T].reshape(nw, T, -1), R.bank, sim_is_window=True)
    return rmap(info['per_step_costs']).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[100, 200, 300])
    ap.add_argument('--threads', type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from mineral.agents.diffil import chamfer_loss as C
    from mineral.agents.diffil.reward import build_focus_loss

    ids = R42.run_ids()
    rows = []
    for task in TASKS:
        for seed in a.seeds:
            P, _ = A.probes(task, seed, ids, 16)
            R = A.CostReward(ids[(task, 'f_fix_ot__anneal', seed)])
            env = R42.env_for(R.cfg, 1, 0, noterm=False)
            R.setup(env)
            _, rmap = shell_of(R)
            fc = R.fc
            losses = {'a2': C.NearestCosinePooled(),
                      'w1k1': build_focus_loss(dict(fc, imitation_loss_type='ot', loss_best_of_k_k=1), 1, R.d, 'cpu'),
                      'w1k8': build_focus_loss(dict(fc, imitation_loss_type='ot', loss_best_of_k_k=8), 1, R.d, 'cpu'),
                      'w32': build_focus_loss(dict(fc, imitation_loss_type='ot'), T, R.d, 'cpu')}
            exp_z = torch.cat([R.norm(s.float())[1:] for s in P['expert']])
            z_mean = exp_z.mean(0)
            z_rest = R.bank[:, :20].reshape(-1, R.d)
            z_rest = z_rest[torch.isfinite(z_rest).all(-1)].mean(0)
            for probe in ('standing', 'expert'):
                for name in REWARDS:
                    G, Z = [], []
                    for s in P[probe][:8]:
                        z = R.norm(s.float())[1:].detach().clone().requires_grad_(True)
                        g, = torch.autograd.grad(reward_sum(name, R, z, losses, rmap), z)
                        G.append(g.detach())
                        Z.append(z.detach())
                    G, Z = torch.cat(G), torch.cat(Z)
                    ok = G.norm(dim=-1) > 1e-12
                    G, Z = G[ok], Z[ok]
                    cos = lambda u, v: torch.nn.functional.cosine_similarity(u, v, dim=-1)  # noqa: E731
                    q = dict(fwd_up=float((G[:, 5] > 0).float().mean()),
                             cos_fwd=float((G[:, 5] / G.norm(dim=-1)).mean()),
                             cos_expert=float(cos(G, z_mean[None] - Z).mean()),
                             cos_still=float(cos(G, z_rest[None] - Z).mean()),
                             n=float(len(G)))
                    rows += [dict(task=task, seed=seed, probe=probe, reward=name, quantity=k, value=v) for k, v in q.items()]
                    print(f'{task} s{seed} {probe} {name}: ' + ', '.join(f'{k} {v:.3f}' for k, v in q.items()), flush=True)
    with open(os.path.join(table.DATA, 'r51_grad_check.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=['task', 'seed', 'probe', 'reward', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    agg = {}
    for r in rows:
        agg.setdefault((r['task'], r['probe'], r['reward'], r['quantity']), []).append(float(r['value']))
    g = lambda *k: float(np.mean(agg[k])) if k in agg else float('nan')  # noqa: E731
    lab = {'a2': 'a2: nearest of all pooled states', 'w1k1': 'W = 1, K = 1', 'w1k8': 'W = 1, K = 8', 'w32': 'W = 32, K = 8 (paper)'}
    md = ['## Where each reward\'s gradient points for a standing body (seeds ' + ', '.join(map(str, a.seeds)) + ')', '',
          'Gradient of the per-step reward w.r.t. the normalised state. fwd_up: share of steps where it raises the forward '
          'velocity; cos_fwd: cosine with the forward-velocity axis; cos_expert / cos_still: cosine with the direction to '
          'the mean expert state / to the expert\'s mean state at rest (its first 20 steps).', '',
          '| task | states | reward | fwd_up | cos_fwd | cos_expert | cos_still |', '|:-|:-|:-|-:|-:|-:|-:|']
    for t in TASKS:
        for probe in ('standing', 'expert'):
            for rw in REWARDS:
                md.append(f"| {t} | {probe} | {lab[rw]} | {g(t, probe, rw, 'fwd_up'):.2f} | {g(t, probe, rw, 'cos_fwd'):+.3f} | "
                          f"{g(t, probe, rw, 'cos_expert'):+.2f} | {g(t, probe, rw, 'cos_still'):+.2f} |")
    open(os.path.join(table.TABLES, 'r51_grad_check.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
