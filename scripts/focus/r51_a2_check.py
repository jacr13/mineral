"""Why does the pooled nearest-state reward (R49 a2) not make the learner walk, while single states matched to K random
expert states (R49 (C) W = 1, R51 (K)) do? Two checks on existing checkpoints, no training (Joao, 18 Dec).

usage (from the code-adv checkout, CPU only):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/r51_a2_check.py [--seeds 100 200 300]

(1) What each reward pays the probes of the R49 (B) audit (standing policy, fallen and still bodies, sigma-2
    demonstrations), / what it pays held-out clean expert episodes. Rewards, all built on the transport run of the
    same seed (its config, reward map, obs_rms, eight demonstrations), only the cost changed:
      a2     cosine distance to the nearest of all pooled demonstration states (R49 a2);
      w1k1   W = 1, K = 1: each state against one expert state drawn at random; the expected reward, estimated with
             M = 32 independent draws per state (the reward map is applied per draw, then averaged);
      w1k8   W = 1, K = 8: the soft minimum over 8 random expert states (FOCUS's best-of-K), also averaged over M draws;
      w32    the transport reward on 32-step windows (the paper's).
(2) For the standing policy's states under a2: the time index, within its demonstration, of each state's nearest
    pooled expert state; reported as the share of matches in the demonstrations' first 50 / 100 steps (where the
    expert starts from rest) and the median index; and the same for held-out expert episodes as the reference.

Writes results/data/r51_a2_check.tsv and results/tables/r51_a2_check.md.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r42_diag as R42  # noqa: E402
import r49_audit as A  # noqa: E402
import table  # noqa: E402

M = 32
TASKS = tuple(os.environ.get('A2_TASKS', 'hopper ant humanoid snu_humanoid').split())


class W1Reward(A.CostReward):
    """W = 1 transport with K random expert states per agent state; per_step = the expected mapped reward (M draws)."""

    def __init__(self, rid, K):
        super().__init__(rid)
        self.K = K

    def setup(self, env):
        super().setup(env)
        from mineral.agents.diffil.reward import build_focus_loss
        self.loss1 = build_focus_loss(dict(self.fc, imitation_loss_type='ot', loss_best_of_k_k=self.K), 1, self.d, 'cpu')

    @torch.no_grad()
    def per_step(self, seq, part=None):
        from types import SimpleNamespace

        from mineral.agents.diffil.focus import FOCUS

        x = self.norm(seq.float())[1:]  # steps 1 .. L
        fc = self.fc
        shell = SimpleNamespace(critic_reward_mapping=fc.get('critic_reward_mapping', 'log_exp'),
                                critic_reward_shapping=fc.get('critic_reward_shapping', True),
                                critic_reward_minus_cost=fc.get('critic_reward_minus_cost', None),
                                critic_reward_normalize=fc.get('critic_reward_normalize', False),
                                critic_reward_scale=self.scale, focus_config=fc, reward_shaper=self.shaper)
        shell._shape_rewards = lambda r: FOCUS._shape_rewards(shell, r)
        out = torch.zeros(x.shape[0])
        for _ in range(M):
            c = self._windows_costs(self.loss1, x[:, None, :], self.bank)  # [L, 1]
            out += FOCUS._build_pseudo_rewards(shell, c)[:, 0].float()
        return out / M


def nn_time_index(R, seqs):
    """For each state, the time index (within its demonstration) of its nearest pooled demonstration state (cosine)."""
    Y = R.bank  # [8, L, d] normalised
    N, L, d = Y.shape
    Yf = Y.reshape(-1, d)
    ok = torch.isfinite(Yf).all(-1)
    Yn = Yf / (Yf.norm(dim=-1, keepdim=True) + 1e-8)
    tidx = torch.arange(N * L) % L
    out = []
    for s in seqs:
        X = R.norm(s.float())[1:]
        Xn = X / (X.norm(dim=-1, keepdim=True) + 1e-8)
        sim = Xn @ Yn.T
        sim[:, ~ok] = -2
        out.append(tidx[sim.argmax(1)])
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[100, 200, 300])
    ap.add_argument('--threads', type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ids = R42.run_ids()
    rows = []
    for task in TASKS:
        for seed in a.seeds:
            P, info = A.probes(task, seed, ids, 16)
            rid = ids[(task, 'f_fix_ot__anneal', seed)]
            rewards = {'a2': A.CostReward(rid, cost='nearest_cosine'), 'w1k1': W1Reward(rid, 1),
                       'w1k8': W1Reward(rid, 8), 'w32': A.CostReward(rid)}
            env = R42.env_for(rewards['w32'].cfg, 1, 0, noterm=False)
            for name, R in rewards.items():
                t0 = time.time()
                R.setup(env)
                m = {p: R42.mean(torch.cat([R.per_step(s) for s in P[p]]).tolist()) for p in ('expert',) + A.PROBES}
                for p in A.PROBES:
                    rows.append(dict(task=task, seed=seed, reward=name, quantity=p, value=m[p] / m['expert']))
                rows.append(dict(task=task, seed=seed, reward=name, quantity='expert_raw', value=m['expert']))
                print(f'{task} s{seed} {name}: ' + ', '.join(f'{p} {m[p] / m["expert"]:.2f}' for p in A.PROBES)
                      + f' ({time.time() - t0:.0f} s)', flush=True)
                if name == 'a2':
                    for probe in ('standing', 'expert'):
                        ti = nn_time_index(R, P[probe])
                        for q, v in (('nn_first50', float((ti < 50).mean())), ('nn_first100', float((ti < 100).mean())),
                                     ('nn_median_index', float(np.median(ti)))):
                            rows.append(dict(task=task, seed=seed, reward='a2', quantity=f'{probe}_{q}', value=v))
                        print(f'   a2 nearest pooled state of {probe}: in first 50 steps {(ti < 50).mean():.2f}, '
                              f'first 100 {(ti < 100).mean():.2f}, median index {np.median(ti):.0f}', flush=True)
    out = os.path.join(table.DATA, 'r51_a2_check.tsv')
    with open(out, 'w') as f:
        w = csv.DictWriter(f, fieldnames=['task', 'seed', 'reward', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    agg = {}
    for r in rows:
        agg.setdefault((r['task'], r['reward'], r['quantity']), []).append(float(r['value']))
    g = lambda *k: float(np.mean(agg[k])) if k in agg else float('nan')  # noqa: E731
    md = ['## Why a2 does not walk while W = 1 with random expert states does (seeds ' + ', '.join(map(str, a.seeds)) + ')', '',
          '(1) Mean reward per step on each probe / on held-out expert episodes.', '',
          '| task | reward | standing | fallen, still | noisy (sigma 2) |', '|:-|:-|-:|-:|-:|']
    lab = {'a2': 'a2: nearest of all pooled states', 'w1k1': 'W = 1, K = 1 (expected)', 'w1k8': 'W = 1, K = 8 (expected)',
           'w32': 'W = 32, K = 8 (paper)'}
    for t in TASKS:
        for rw in ('a2', 'w1k1', 'w1k8', 'w32'):
            md.append(f"| {t} | {lab[rw]} | {g(t, rw, 'standing'):.2f} | {g(t, rw, 'fallen'):.2f} | {g(t, rw, 'noisy'):.2f} |")
    md += ['', '(2) Under a2, where the nearest pooled expert state of each state comes from (its time index in its '
           'demonstration; the expert starts from rest).', '',
           '| task | states | nearest match in first 50 steps | in first 100 | median index |', '|:-|:-|-:|-:|-:|']
    for t in TASKS:
        for probe in ('standing', 'expert'):
            md.append(f"| {t} | {probe} | {g(t, 'a2', f'{probe}_nn_first50'):.2f} | {g(t, 'a2', f'{probe}_nn_first100'):.2f} | "
                      f"{g(t, 'a2', f'{probe}_nn_median_index'):.0f} |")
    open(os.path.join(table.TABLES, 'r51_a2_check.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
