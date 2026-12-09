"""Writer R39 / R40 (2): per-clip tables of the DiffNeuSim runs (phase-free arms on periodic clips, the spectral-norm
discriminator, tracking references), from the runs' final evaluations and the replays of their final policies.

usage: python scripts/focus/r39_table.py [--index results/data/r39_runs.tsv] [--clips ~/data/diffneusim_clips]

Index: name, clip, arm, seed, train_run, replay_run (supervisor run ids). Per run: the final protocol evaluation
(deterministic and sampled, 128 episodes, from the clip's first frame) normalised by the DiffNeuSim expert of that clip
under the same reward (deterministic by the expert's deterministic rollout, sampled by the mean of its 16 sampled
rollouts); from the replay (dns_replay.py, 64 episodes each): episode length, the fraction of episodes covering the
whole clip, the root distance walked, the pose term per step; from the deterministic replay's own states, the period
of the joint trajectories (autocorrelation peak in 0.4-2.0 s) and the joint error to the clip at the best time lag.
The clip is read locally only for the period and the joint error (AMASS-derived, never written out).

Behaviour (rule fixed before reading the table): falls = under half of the deterministic episodes cover the clip;
stands = distance under 0.3 m; walks like the clip = distance at least 0.75 of the expert's and gait period within
25 % of the clip's; otherwise moves (other gait / drift).

Writes results/tables/r39.md and results/tables/r39_values.tex (\\fv{r39:<clip>:<arm>:<field>}, fields det, sto,
det_min, dist, cover, len, pose, period, jerr, behaviour, n) and \\fv{r39:<clip>:expert:<det|sto|dist>}.
"""
import argparse
import csv
import json
import os

import numpy as np

FOCUS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
RESULTS = os.path.expanduser('~/docker/cluster-supervisor/results')
# DiffNeuSim experts under the suite's reward (the release's DeepMimic tracking reward), from the clip's first frame:
# kit8 whole: R33 (pc command 78c605f8, 3 Dec); the two R39 cuts: Baobab command a7dfcadc (9 Dec), 1 det + 16 sampled
EXPERT = {
    'kit8': dict(det=370.3, sto=335.0, dist=2.43, clip='KIT_8_WalkingStraightForwards09_poses.npz'),
    'kit8walk': dict(det=201.2, sto=float(np.mean([216.1, 216.3, 202.3, 206.5, 217.6, 213.1, 211.4, 210.5, 211.9, 208.7,
                                                    204.2, 204.8, 209.8, 211.0, 214.6, 199.6])), dist=2.33,
                     clip='KIT_8_walk203_526.npz'),
    'kit9run': dict(det=110.8, sto=float(np.mean([108.3, 109.3, 107.9, 107.4, 107.5, 109.2, 107.8, 108.4, 108.8, 108.0,
                                                  107.6, 109.8, 108.9, 109.1, 107.1, 108.9])), dist=2.26,
                    clip='KIT_9_run130_335.npz'),
}
CLIP_NAMES = {'kit8': 'kit8 (whole clip, 45 % standing)', 'kit8walk': 'kit8, walking part (frames 203-526)',
              'kit9run': 'kit9, running part (frames 130-335)'}
ARM_NAMES = {'fpaper': 'FOCUS, phase-free (cosine, log_exp)', 'fl2qv': 'FOCUS, phase-free (L2 on q, root vel., exp)',
             'advsn': 'spectral-norm discriminator, phase-free', 'index': 'time-indexed tracking (reference)',
             'ft48': 'FOCUS, time-anchored (clock; reference)'}
ARM_ORDER = ['fpaper', 'fl2qv', 'advsn', 'index', 'ft48']
J = list(range(7, 24)) + list(range(28, 32)) + list(range(36, 40))  # scalar joints of q (quaternion blocks left out)
DT = 0.01


def ac_period(x, lo=0.4, hi=2.0):
    x = x - x.mean(0)
    best = (float('nan'), 0.0)
    for L in range(int(lo / DT) + 1, min(int(hi / DT), len(x) // 2)):
        a = (x[:-L] * x[L:]).sum() / np.sqrt((x[:-L] ** 2).sum() * (x[L:] ** 2).sum() + 1e-12)
        if a > best[1]:
            best = (L * DT, float(a))
    # a peak at the search range's lower edge is no period (monotone decay)
    return best if best[0] > lo + 2 * DT else (float('nan'), best[1])


def best_lag_err(q, cq, maxlag=100):
    errs = {}
    for lag in range(-maxlag, maxlag + 1):
        i0, i1 = max(0, -lag), min(len(q), len(cq) - lag)
        if i1 - i0 >= 60:
            errs[lag] = float(np.sqrt(((q[i0:i1, J] - cq[i0 + lag:i1 + lag, J]) ** 2).mean()))
    lag = min(errs, key=errs.get)
    return errs[lag], lag * DT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', default=os.path.join(FOCUS, 'results/data/r39_runs.tsv'))
    ap.add_argument('--clips', default=os.path.expanduser('~/data/diffneusim_clips'))
    a = ap.parse_args()
    clipq, clip_period = {}, {}
    for c, e in EXPERT.items():
        z = np.load(os.path.join(a.clips, e['clip']))
        clipq[c] = z['q'][1:]  # the state after control step t is scored against frame t + 1
        clip_period[c] = ac_period(clipq[c][:, J])[0]
    cells = {}
    for row in csv.DictReader(open(a.index), delimiter='\t'):
        c, arm = row['clip'], row['arm']
        R = os.path.join(RESULTS, row['train_run'], 'results')
        det = float(np.mean(json.load(open(os.path.join(R, 'scores.json')))['eval_scores/episode_rewards']))
        sto = float(np.mean(json.load(open(os.path.join(R, 'scores_stochastic.json')))['eval_scores/episode_rewards']))
        P = os.path.join(RESULTS, row['replay_run'], 'results')
        rep = json.load(open(os.path.join(P, 'replay.json')))['ckpt/final.pth']['deterministic']
        roll = np.load(os.path.join(P, 'final_rollout.npz'))
        period, _ = ac_period(roll['q'][:, J])
        jerr, _ = best_lag_err(roll['q'], clipq[c])
        cells.setdefault((c, arm), []).append(dict(
            seed=int(row['seed']), det=det / EXPERT[c]['det'], sto=sto / EXPERT[c]['sto'], dist=rep['distance_mean_m'],
            cover=rep['full_clip_frac'], len=rep['length_mean'], pose=rep['per_step_mean']['pose'], period=period,
            jerr=jerr))
    vals, md = {}, []
    for c in EXPERT:
        e = EXPERT[c]
        vals[f'r39:{c}:expert:det'] = f"{e['det']:.1f}"
        vals[f'r39:{c}:expert:sto'] = f"{e['sto']:.1f}"
        vals[f'r39:{c}:expert:dist'] = f"{e['dist']:.2f}"
        vals[f'r39:{c}:clip:period'] = f'{clip_period[c]:.2f}'
        md += [f'### {CLIP_NAMES[c]}', '',
               f"Expert: det {e['det']:.1f}, sampled {e['sto']:.1f}, {e['dist']:.2f} m; clip gait period "
               f"{clip_period[c]:.2f} s. Three seeds (10, 20, 30); mean (per seed).", '',
               '| Arm | det / expert | sampled / expert | distance (m) | full clip | length | pose / step | period (s) '
               '| joint err. (best lag) | behaviour |', '|:-|-:|-:|-:|-:|-:|-:|-:|-:|:-|']
        for arm in ARM_ORDER:
            runs = sorted(cells.get((c, arm), []), key=lambda r: r['seed'])
            if not runs:
                continue
            m = {k: float(np.nanmean([r[k] for r in runs])) for k in runs[0] if k != 'seed'}
            per = lambda k, f: ' / '.join(f.format(r[k]) for r in runs)  # noqa: E731
            beh = []
            for r in runs:
                if r['cover'] < 0.5:
                    beh.append('falls')
                elif r['dist'] < 0.3:
                    beh.append('stands')
                elif (r['dist'] >= 0.75 * e['dist'] and np.isfinite(r['period'])
                      and abs(r['period'] - clip_period[c]) <= 0.25 * clip_period[c]):
                    beh.append('walks like the clip')
                else:
                    beh.append('moves, other gait' if np.isfinite(r['period']) else 'drifts, no gait')
            b = max(set(beh), key=beh.count)
            md.append(f"| {ARM_NAMES[arm]} | {m['det']:.3f} ({per('det', '{:.2f}')}) | {m['sto']:.3f} | "
                      f"{m['dist']:.2f} ({per('dist', '{:.1f}')}) | {m['cover']:.2f} | {m['len']:.0f} | {m['pose']:.3f} | "
                      f"{per('period', '{:.2f}')} | {m['jerr']:.3f} | {b} ({beh.count(b)}/{len(beh)}) |")
            for k in ('det', 'sto', 'dist', 'cover', 'len', 'pose', 'jerr'):
                vals[f'r39:{c}:{arm}:{k}'] = f"{m[k]:.0f}" if k == 'len' else f"{m[k]:.3f}" if k != 'dist' else f"{m[k]:.2f}"
            vals[f'r39:{c}:{arm}:det_min'] = f"{min(r['det'] for r in runs):.3f}"
            vals[f'r39:{c}:{arm}:period'] = f"{m['period']:.2f}" if np.isfinite(m['period']) else '--'
            vals[f'r39:{c}:{arm}:behaviour'] = b
            vals[f'r39:{c}:{arm}:n'] = str(len(runs))
        md.append('')
    with open(os.path.join(FOCUS, 'results/tables/r39.md'), 'w') as f:
        f.write('## R39: DiffNeuSim, phase-free arms on periodic clips\n\n' + '\n'.join(md))
    with open(os.path.join(FOCUS, 'results/tables/r39_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r39_table.py (focus-dns); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))
    print(f'{len(vals)} macros')


if __name__ == '__main__':
    main()
