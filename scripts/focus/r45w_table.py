"""Writer R45 (2): the walking imitators in DiffNeuSim (a cyclic, task-reward expert imitated without a clock), from the
runs' final evaluations and the replays of their final policies (dns_walk_replay.py).

usage: python scripts/focus/r45w_table.py [--index results/data/r45w_runs.tsv]

Index: name, arm, seed, train_run, replay_run (supervisor run ids). Per run: the final protocol evaluation (deterministic
and sampled) normalised by the expert's mean return under the same task reward (its 128 rollouts with mean / sampled
actions, dns_walk.py); from the deterministic replay (64 episodes from the task's starts): survival over the 1,000 steps,
distance from the start, forward speed over the second half, gait period (the same measure as the expert's).

Behaviour (the rule of R39, fixed before reading the table): falls = under half of the deterministic episodes last the
whole episode; stands = distance under 0.3 m; walks like the expert = distance at least 0.75 of the expert's and gait
period within 25 % of the expert's; otherwise moves (another gait / drift).

Writes results/tables/r45w.md and results/tables/r45w_values.tex (\\fv{r45w:<arm>:<field>}, fields det, sto, dist,
dist_rel, speed, period, period_rel, full, behaviour, n, and \\fv{r45w:expert:<det|sto|dist|speed|period>}).
"""
import argparse
import csv
import json
import os

import numpy as np

FOCUS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
RESULTS = os.path.expanduser('~/docker/cluster-supervisor/results')
EXPERT_RUN = 'fe96fc616c0f5796a0145760297866b3'  # dns_walk.py mode=train (walk_x016p1_s4, 11 Dec), its 128 + 128 rollouts
ARM_NAMES = {'fpaper': 'FOCUS transport reward (paper loss)', 'advsn': 'spectral-norm discriminator',
             'advgp': 'gradient-penalty discriminator, no LayerNorm', 'alive': 'constant reward (control)'}
ARM_ORDER = ['fpaper', 'advsn', 'advgp', 'alive']


def expert():
    d = os.path.join(RESULTS, EXPERT_RUN, 'results', 'expert', 'rollouts')
    s = json.load(open(os.path.join(d, 'walk_rollouts_fixed.json')))
    z = np.load(os.path.join(d, 'walk_rollouts.npz'))
    Q, al = z['det_q'], z['det_alive']
    dist = float(np.mean([np.linalg.norm(Q[k - 1, i, :2] - Q[0, i, :2]) for i, k in enumerate(al)]))
    return dict(det=s['det']['return_mean'], sto=s['sto']['return_mean'], dist=dist, speed=s['det']['speed_2nd_half'],
                period=s['det']['period'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', default=os.path.join(FOCUS, 'results/data/r45w_runs.tsv'))
    a = ap.parse_args()
    E = expert()
    cells = {}
    for row in csv.DictReader(open(a.index), delimiter='\t'):
        R = os.path.join(RESULTS, row['train_run'], 'results')
        det = float(np.mean(json.load(open(os.path.join(R, 'scores.json')))['eval_scores/episode_rewards']))
        sto = float(np.mean(json.load(open(os.path.join(R, 'scores_stochastic.json')))['eval_scores/episode_rewards']))
        rep = json.load(open(os.path.join(RESULTS, row['replay_run'], 'results', 'replay.json')))['ckpt/final.pth']
        r = rep['deterministic']
        cells.setdefault(row['arm'], []).append(dict(
            seed=int(row['seed']), det=det / E['det'], sto=sto / E['sto'], dist=r['distance_mean_m'],
            speed=r['speed_2nd_half'], period=r['period'], full=r['full_frac']))
    vals = {f'r45w:expert:{k}': f'{v:.1f}' if k in ('det', 'sto') else f'{v:.2f}' for k, v in E.items()}
    md = ['## R45 (2): a cyclic, task-reward expert in DiffNeuSim, imitated without a clock', '',
          f"Expert (the release's reference-free walking policy, walk_x016p1_s4): return {E['det']:.0f} (mean action) / "
          f"{E['sto']:.0f} (sampled), {E['dist']:.2f} m in 10 s, {E['speed']:.2f} m/s, gait period {E['period']:.2f} s. "
          'Three seeds (10, 20, 30); mean (per seed). Return normalised by the expert (the walking task reward: speed '
          'tracking, muscle effort, head stability; the imitators never see it).', '',
          '| Arm | det / expert | sampled / expert | distance (m) | distance / expert | speed (m/s) | period (s) | full episodes '
          '| behaviour |', '|:-|-:|-:|-:|-:|-:|-:|-:|:-|']
    for arm in ARM_ORDER:
        runs = sorted(cells.get(arm, []), key=lambda r: r['seed'])
        if not runs:
            continue
        m = {k: float(np.nanmean([r[k] for r in runs])) for k in runs[0] if k != 'seed'}
        per = lambda k, f: ' / '.join(f.format(r[k]) for r in runs)  # noqa: E731
        beh = []
        for r in runs:
            if r['full'] < 0.5:
                beh.append('falls')
            elif r['dist'] < 0.3:
                beh.append('stands')
            elif (r['dist'] >= 0.75 * E['dist'] and np.isfinite(r['period'])
                  and abs(r['period'] - E['period']) <= 0.25 * E['period']):
                beh.append('walks like the expert')
            else:
                beh.append('moves, other gait' if np.isfinite(r['period']) else 'drifts, no gait')
        b = max(set(beh), key=beh.count)
        md.append(f"| {ARM_NAMES[arm]} | {m['det']:.3f} ({per('det', '{:.2f}')}) | {m['sto']:.3f} | "
                  f"{m['dist']:.2f} ({per('dist', '{:.1f}')}) | {m['dist'] / E['dist']:.2f} | {m['speed']:.2f} | "
                  f"{per('period', '{:.2f}')} | {m['full']:.2f} | {b} ({beh.count(b)}/{len(beh)}) |")
        for k in ('det', 'sto', 'full'):
            vals[f'r45w:{arm}:{k}'] = f'{m[k]:.3f}'
        vals[f'r45w:{arm}:dist'] = f"{m['dist']:.2f}"
        vals[f'r45w:{arm}:dist_rel'] = f"{m['dist'] / E['dist']:.2f}"
        vals[f'r45w:{arm}:speed'] = f"{m['speed']:.2f}"
        vals[f'r45w:{arm}:period'] = f"{m['period']:.2f}" if np.isfinite(m['period']) else '--'
        vals[f'r45w:{arm}:period_rel'] = f"{m['period'] / E['period']:.2f}" if np.isfinite(m['period']) else '--'
        vals[f'r45w:{arm}:behaviour'] = b
        vals[f'r45w:{arm}:walks'] = str(beh.count('walks like the expert'))
        vals[f'r45w:{arm}:n'] = str(len(runs))
    md.append('')
    with open(os.path.join(FOCUS, 'results/tables/r45w.md'), 'w') as f:
        f.write('\n'.join(md))
    with open(os.path.join(FOCUS, 'results/tables/r45w_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r45w_table.py (focus-dns); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))
    print(f'{len(vals)} macros')


if __name__ == '__main__':
    main()
