"""Writer R51 (C) and (K): how the final policies of the window / K arms move — episode length, forward speed and
stride relative to the expert's — next to the transport reward on the whole window (f_fix_ot__anneal). Analysis of
final checkpoints, no training; the measures of r50_fidelity.py (speed: median over 16 deterministic protocol
episodes of the mean forward velocity, observation 5; stride: gait period by the shortest strong autocorrelation
peak; both / the same on the expert's eight clean demonstrations; episodes whose state blows up are counted and left
out; no stride for a policy below 0.1 of the expert's speed).

usage (from the code-adv checkout, CPU only):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/r51_motion.py [--episodes 16] [--threads 6]

Writes results/data/r51_motion.tsv, results/tables/r51_motion.md and r51_motion_values.tex
(\\fv{r51mot:<task>:<arm>:<score|length|speed|stride>}; arm = w32, w1, w4, w16, w1k1, w1k4; w1 is K = 8).
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r42_diag as R42  # noqa: E402
import table  # noqa: E402
from r50_fidelity import period_steps  # noqa: E402

TASKS = {'hopper': 'DFlex_hopper_demos128_return4812_len1000.pt', 'ant': 'DFlex_ant_demos128_return9318_len1000.pt',
         'humanoid': 'DFlex_humanoid_demos128_return8116_len984.pt', 'snu_humanoid': 'DFlex_snu_demos128_return6246_len929.pt'}
ARMS = {'w32': ('f_fix_ot__anneal', 'p6rerun'), 'w1': ('f_fix_win1__anneal', 'p11window'),
        'w4': ('f_fix_win4__anneal', 'p11window'), 'w16': ('f_fix_win16__anneal', 'p11window'),
        'w1k1': ('f_fix_win1_k1__anneal', 'p13wink'), 'w1k4': ('f_fix_win1_k4__anneal', 'p13wink')}
LABEL = {'w32': 'W = 32, K = 8 (FOCUS)', 'w1': 'W = 1, K = 8', 'w4': 'W = 4, K = 8', 'w16': 'W = 16, K = 8',
         'w1k1': 'W = 1, K = 1', 'w1k4': 'W = 1, K = 4'}
NAMES = {'hopper': 'Hopper', 'ant': 'Ant', 'humanoid': 'Humanoid', 'snu_humanoid': 'SNU Humanoid'}
SEEDS = (100, 200, 300, 400, 500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--threads', type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from mineral.render.render_rollout import load_policy

    ids = R42.run_ids()
    rows = []
    for task, demo in TASKS.items():
        demos = [x.numpy() for x in R42.load_demos(R42.demo_file(demo), 0, 8)]
        v_exp = float(np.mean([x[:, 5].mean() for x in demos]))
        p_exp = float(np.nanmedian([period_steps(x) for x in demos]))
        rows += [dict(task=task, arm='expert', seed='', quantity='speed_raw', value=v_exp),
                 dict(task=task, arm='expert', seed='', quantity='stride_steps', value=p_exp)]
        for short, (arm, _) in ARMS.items():
            for seed in SEEDS:
                R = R42.Reward(ids[(task, arm, seed)])
                env = R42.env_for(R.cfg, a.episodes, int(R.cfg.seed) + 12345, noterm=False)
                act, _ = load_policy(R.logdir, env, 'cpu')
                X, _, lens = R42.rollout(env, act, 1000, noterm=False)
                eps = [X[e, :int(lens[e]) + 1].numpy() for e in range(X.shape[0])]
                bad = [bool((~np.isfinite(x)).any() or np.abs(x).max() > 1e3) for x in eps]
                good = [x for x, b in zip(eps, bad) if not b]
                speed = float(np.median([x[:, 5].mean() for x in good])) / v_exp if good else float('nan')
                stride = (float(np.nanmedian([period_steps(x) for x in good])) / p_exp
                          if speed >= 0.1 and any(len(x) >= 300 for x in good) else float('nan'))
                q = dict(length=float(lens.float().mean()), exploded_episodes=float(sum(bad)), speed=speed, stride=stride)
                rows += [dict(task=task, arm=short, seed=seed, quantity=k, value=v) for k, v in q.items()]
                print(f'{task} {short} s{seed}: ' + ', '.join(f'{k} {v:.3f}' for k, v in q.items()), flush=True)
    with open(os.path.join(table.DATA, 'r51_motion.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=['task', 'arm', 'seed', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    summarize(rows)


def summarize(rows):
    agg = {}
    for r in rows:
        agg.setdefault((r['task'], r['arm'], r['quantity']), []).append(float(r['value']))
    for short, (arm, batch) in ARMS.items():
        for r in csv.DictReader(open(os.path.join(table.DATA, f'snapshot_{batch}.tsv')), delimiter='\t'):
            if r['arm'] == arm and r['task'] in TASKS and int(r['seed']) in SEEDS:
                agg.setdefault((r['task'], short, 'score'), []).append(float(r['return_norm']))
    g = lambda *k: float(np.nanmean(agg[k])) if k in agg else float('nan')  # noqa: E731
    vals = {}
    md = ['## R51 (C) and (K): the reward\'s window W and the number of expert segments K (seeds 100-500)', '',
          'Score = protocol return / expert. Length, speed and stride from each final policy\'s own rollouts (16 '
          'episodes); speed and stride / the expert\'s (its eight clean demonstrations).', '',
          '| task | arm | score | length | speed / expert | stride / expert |', '|:-|:-|-:|-:|-:|-:|']
    for t in TASKS:
        for short in ARMS:
            for q in ('score', 'length', 'speed', 'stride', 'exploded_episodes'):
                if (t, short, q) in agg:
                    vals[f'r51mot:{t}:{short}:{q}'] = f'{g(t, short, q):.2f}'
            md.append(f"| {NAMES[t]} | {LABEL[short]} | {g(t, short, 'score'):.3f} | {g(t, short, 'length'):.0f} | "
                      f"{g(t, short, 'speed'):.2f} | {g(t, short, 'stride'):.2f} |")
    ex = sum(v for (t, s, q), vs in agg.items() if q == 'exploded_episodes' for v in vs)
    md += ['', f'Episodes left out of speed and stride because their state blew up (CPU simulator): {ex:.0f}.']
    open(os.path.join(table.TABLES, 'r51_motion.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r51_motion_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r51_motion.py (writer R51 (C), (K)); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))
    print(f'{len(vals)} macros')


if __name__ == '__main__':
    main()
