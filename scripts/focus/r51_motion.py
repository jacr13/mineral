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
# --set r52 (writer R52): the positions-only reward on sub-windows and the robustness arms, with their pairs
_P9 = {'hopper': 'p9inc', 'humanoid': 'p9inc', 'ant': 'p14pos', 'snu_humanoid': 'p14pos'}
SETS = {
    'r51': dict(arms=ARMS, label=LABEL, name='r51_motion', prefix='r51mot',
                title="R51 (C) and (K): the reward's window W and the number of expert segments K"),
    'r52': dict(arms={'w1': ('f_fix_win1__anneal', 'p11window'), 'posw1': ('f_fix_pos_win1__anneal', 'p14pos'),
                      'posw2': ('f_fix_pos_win2__anneal', 'p14pos'), 'posw4': ('f_fix_pos_win4__anneal', 'p14pos'),
                      'posw32': ('f_fix_ot_pos__anneal', _P9), 'posadv': ('f_fix_adv_sn_pos__anneal', _P9),
                      'w1n2': ('f_fix_win1__anneal__n2', 'p14rob'), 'w1d1': ('f_fix_win1_demos1__anneal', 'p14rob')},
                label={'w1': 'W = 1, K = 8 (all dims)', 'posw1': 'positions only, W = 1', 'posw2': 'positions only, W = 2',
                       'posw4': 'positions only, W = 4', 'posw32': 'positions only, W = 32',
                       'posadv': 'positions only, adversarial', 'w1n2': 'W = 1, sigma-2 demos', 'w1d1': 'W = 1, one demo'},
                name='r52_motion', prefix='r52mot', title='R52: positions only on sub-windows, and the robustness of W = 1'),
    # writer R51 (1) = R50 (1) on Ant and SNU (r50_fidelity.py has Hopper / Humanoid)
    'r51off': dict(arms={'ot': ('f_fix_ot__anneal', 'p6rerun'), 'off': ('f_fix_r50_off__anneal', 'p12offset'),
                         'ot_st45': ('f_fix_ot__anneal__st45', 'p12offset'), 'off_st45': ('f_fix_r50_off__anneal__st45', 'p12offset')},
                   label={'ot': 'clean, transport (paper)', 'off': 'clean, transport + offset',
                          'ot_st45': '45 % standing, transport (paper)', 'off_st45': '45 % standing, transport + offset'},
                   name='r51_offset', prefix='r51off', tasks=('ant', 'snu_humanoid'),
                   title='R51 (1): the stationary-relative transport cost on Ant and SNU Humanoid'),
}
SEEDS = (100, 200, 300, 400, 500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--set', default='r51', choices=sorted(SETS))
    ap.add_argument('--arms', nargs='*', default=None, help='only these short names (the table then reads the TSV of the rest)')
    a = ap.parse_args()
    S = SETS[a.set]
    torch.set_num_threads(a.threads)
    from mineral.render.render_rollout import load_policy

    ids = R42.run_ids()
    rows = []
    for task, demo in TASKS.items():
        if task not in S.get('tasks', TASKS):
            continue
        demos = [x.numpy() for x in R42.load_demos(R42.demo_file(demo), 0, 8)]
        v_exp = float(np.mean([x[:, 5].mean() for x in demos]))
        p_exp = float(np.nanmedian([period_steps(x) for x in demos]))
        rows += [dict(task=task, arm='expert', seed='', quantity='speed_raw', value=v_exp),
                 dict(task=task, arm='expert', seed='', quantity='stride_steps', value=p_exp)]
        for short, (arm, _) in S['arms'].items():
            if a.arms is not None and short not in a.arms:
                continue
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
    path = os.path.join(table.DATA, f"{S['name']}.tsv")
    if a.arms is not None and os.path.exists(path):  # keep the other arms' rows
        rows = [r for r in csv.DictReader(open(path), delimiter='\t') if r['arm'] not in a.arms and r['arm'] != 'expert'] + rows
    with open(path, 'w') as f:
        w = csv.DictWriter(f, fieldnames=['task', 'arm', 'seed', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    summarize(rows, S)


def summarize(rows, S=None):
    S = S or SETS['r51']
    ARMS, LABEL = S['arms'], S['label']
    agg = {}
    for r in rows:
        agg.setdefault((r['task'], r['arm'], r['quantity']), []).append(float(r['value']))
    for short, (arm, batch) in ARMS.items():
        for b in sorted(set(batch.values())) if isinstance(batch, dict) else [batch]:
          for r in csv.DictReader(open(os.path.join(table.DATA, f'snapshot_{b}.tsv')), delimiter='\t'):
            if (r['arm'] == arm and r['task'] in TASKS and int(r['seed']) in SEEDS
                    and (not isinstance(batch, dict) or batch[r['task']] == b)):
                agg.setdefault((r['task'], short, 'score'), []).append(float(r['return_norm']))
    g = lambda *k: float(np.nanmean(agg[k])) if k in agg else float('nan')  # noqa: E731
    vals = {}
    md = [f"## {S['title']} (seeds 100-500)", '',
          'Score = protocol return / expert. Length, speed and stride from each final policy\'s own rollouts (16 '
          'episodes); speed and stride / the expert\'s (its eight clean demonstrations).', '',
          '| task | arm | score | length | speed / expert | stride / expert |', '|:-|:-|-:|-:|-:|-:|']
    for t in [t for t in TASKS if t in S.get('tasks', TASKS)]:
        for short in ARMS:
            for q in ('score', 'length', 'speed', 'stride', 'exploded_episodes'):
                if (t, short, q) in agg:
                    vals[f"{S['prefix']}:{t}:{short}:{q}"] = f'{g(t, short, q):.2f}'
            md.append(f"| {NAMES[t]} | {LABEL[short]} | {g(t, short, 'score'):.3f} | {g(t, short, 'length'):.0f} | "
                      f"{g(t, short, 'speed'):.2f} | {g(t, short, 'stride'):.2f} |")
    ex = sum(v for (t, s, q), vs in agg.items() if q == 'exploded_episodes' for v in vs)
    md += ['', f'Episodes left out of speed and stride because their state blew up (CPU simulator): {ex:.0f}.']
    open(os.path.join(table.TABLES, f"{S['name']}.md"), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, f"{S['name']}_values.tex"), 'w') as f:
        f.write(f"% generated by scripts/focus/r51_motion.py --set {S['name'][:3]} (writer); one definition per number\n")
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))
    print(f'{len(vals)} macros')


if __name__ == '__main__':
    main()
