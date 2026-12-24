"""Writer R69 (4): no termination for the default (W = 1, K = 8) and for FOCUS-D, against the same arms with termination and FOCUS-T
without termination. Scores from the batch snapshots; fraction of time fallen from each final policy's own rollouts in its training
env with early termination off (r42_diag's protocol: 16 deterministic episodes of 1,000 steps, seed run seed + 12345; a step is fallen
when the env's termination test holds). FOCUS-T's fallen fraction is R42's (results/data/r42_diag.tsv, part a, transport).

usage (code-adv, CPU): CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/r69_noterm.py [--episodes 16]
Writes results/data/r69_noterm.tsv, results/tables/r69_noterm.md and r69_noterm_values.tex
(\\fv{r69n:<task>:<w1nt|w1|snnt|snnt8|sn|otnt|ot>:score}, \\fv{r69n:<task>:<w1nt|snnt|otnt>:fallen}).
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

TASKS = ('humanoid', 'snu_humanoid')
NAMES = {'humanoid': 'Humanoid', 'snu_humanoid': 'SNU Humanoid'}
SEEDS = (100, 200, 300, 400, 500)
CELLS = {'w1nt': ('p23noterm', 'f_fix_win1__anneal__noterm', 'default, no termination (new)'),
         'w1': ('p11window', 'f_fix_win1__anneal', 'default, termination'),
         'snnt': ('p23noterm', 'f_fix_adv_sn__anneal__noterm', 'FOCUS-D, no termination (new, a151ed2)'),
         'snnt8': ('p8adv4', 'f_fix_adv_sn__anneal__noterm', 'FOCUS-D, no termination (p8adv4, 219d7f4)'),
         'sn': ('p8adv3', 'f_fix_adv_sn__anneal', 'FOCUS-D, termination'),
         'otnt': ('p3main', 'f_fix_ot__anneal__noterm', 'FOCUS-T, no termination'),
         'ot': ('p3main', 'f_fix_ot__anneal', 'FOCUS-T, termination')}


def snap(batch, arm, task):
    rows = csv.DictReader(open(os.path.join(table.DATA, f'snapshot_{batch}.tsv')), delimiter='\t')
    return {int(r['seed']): float(r['return_norm']) for r in rows if r['arm'] == arm and r['task'] == task and int(r['seed']) in SEEDS}


def batch_ids(batch):
    out = {}
    for r in csv.DictReader(open(os.path.join(table.DATA, 'manifest.tsv')), delimiter='\t'):
        if r['batch'] == batch:
            out[(r['task'], r['arm'], int(r['seed']))] = r['run_id']
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--threads', type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from mineral.render.render_rollout import load_policy
    ids, rows = batch_ids('p23noterm'), []
    for task in TASKS:
        for cell in ('w1nt', 'snnt'):
            arm = CELLS[cell][1]
            for seed in SEEDS:
                R = R42.Reward(ids[(task, arm, seed)])
                env = R42.env_for(R.cfg, a.episodes, int(R.cfg.seed) + 12345, noterm=True)
                act, _ = load_policy(R.logdir, env, 'cpu')
                _, fallen, _ = R42.rollout(env, act, 1000, noterm=True)
                ff = float(fallen.float().mean())
                rows.append(dict(task=task, cell=cell, seed=seed, fallen_frac=ff))
                print(f'{task} {cell} s{seed}: fallen {ff:.3f}', flush=True)
    with open(os.path.join(table.DATA, 'r69_noterm.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=['task', 'cell', 'seed', 'fallen_frac'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    r42 = [r for r in csv.DictReader(open(os.path.join(table.DATA, 'r42_diag.tsv')), delimiter='\t')
           if r['part'] == 'a' and r['reward'] == 'transport' and r['quantity'] == 'fallen_frac']
    vals = {}
    md = ['## R69 (4): no termination for the default and FOCUS-D, with FOCUS-T alongside (seeds 100-500)', '',
          'Score = protocol return / expert (evaluation with termination, as every reported score). Fallen = fraction of steps with the '
          'env\'s termination test true, in the run\'s own no-termination env (16 deterministic episodes of 1,000 steps per seed).', '',
          '| task | arm | score | per seed | fallen fraction |', '|:-|:-|-:|:-|-:|']
    for task in TASKS:
        for cell, (b, arm, label) in CELLS.items():
            s = snap(b, arm, task)
            m = float(np.mean(list(s.values()))) if s else float('nan')
            vals[f'r69n:{task}:{cell}:score'] = f'{m:.3f}'
            if cell in ('w1nt', 'snnt'):
                ff = [r['fallen_frac'] for r in rows if r['task'] == task and r['cell'] == cell]
            elif cell == 'otnt':
                ff = [float(r['value']) for r in r42 if r['task'] == task]
            else:
                ff = []
            fcell = f'{np.mean(ff):.2f} (n={len(ff)})' if ff else '–'
            if ff:
                vals[f'r69n:{task}:{cell}:fallen'] = f'{np.mean(ff):.2f}'
            md.append(f'| {NAMES[task]} | {label} | {m:.3f} | ' + ' '.join(f'{s[k]:.3f}' for k in sorted(s)) + f' | {fcell} |')
    open(os.path.join(table.TABLES, 'r69_noterm.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r69_noterm_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r69_noterm.py (writer R69 (4)); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
