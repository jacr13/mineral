"""Writer R62: best-of-K with single states (W = 1) under demonstration noise, from the batch snapshots (no rollouts).

usage: python scripts/focus/r62_noise.py

Score = protocol return / expert (return_norm, 128 clean deterministic episodes). Seeds 100-500.
(1) Interaction, per task: the four conditions K in {1, 8} x sigma in {0, 2} at W = 1:
    K = 1, sigma 0: p13wink f_fix_win1_k1__anneal;   K = 8, sigma 0: p11window f_fix_win1__anneal;
    K = 1, sigma 2: p20noise f_fix_win1_k1__anneal__n2;  K = 8, sigma 2: p14rob f_fix_win1__anneal__n2.
    d0 = K8 - K1 at sigma 0, d2 = K8 - K1 at sigma 2, interaction = d2 - d0 (positive: eight candidates gain more under noise).
    95 % paired bootstrap intervals resampling training seed IDs jointly across the four conditions (10 000 resamples, seed 0);
    the intervals condition on the one corrupted demonstration set per sigma.
(2) The W = 1, K = 8 noise curve at sigma 0, 1, 2, 4 (p11window, p20noise __n1, p14rob __n2, p20noise __n4) next to FOCUS-T
    (f_fix_ot__anneal: p3main sigma 0 / 1 / 2 / 4) and FOCUS-D (f_fix_adv_sn__anneal: p8adv3 sigma 0, p8adv3x sigma 1,
    p8adv3 sigma 2, p10sndn sigma 4), seeds 100-500 where measured.
Writes results/tables/r62_noise.md and r62_noise_values.tex (\\fv{r62:<task>:<d0|d2|inter>:<d|lo|hi>}, \\fv{r62:<task>:<cell>:score}).
"""
import csv
import os

import numpy as np

FOCUS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
DATA, TABLES = os.path.join(FOCUS, 'results/data'), os.path.join(FOCUS, 'results/tables')
TASKS = ('hopper', 'ant', 'humanoid', 'snu_humanoid')
NAMES = {'hopper': 'Hopper', 'ant': 'Ant', 'humanoid': 'Humanoid', 'snu_humanoid': 'SNU Humanoid'}
SEEDS = (100, 200, 300, 400, 500)
COND = {'k1s0': ('p13wink', 'f_fix_win1_k1__anneal'), 'k8s0': ('p11window', 'f_fix_win1__anneal'),
        'k1s2': ('p20noise', 'f_fix_win1_k1__anneal__n2'), 'k8s2': ('p14rob', 'f_fix_win1__anneal__n2')}
CURVE = {'W = 1, K = 8': {0: ('p11window', 'f_fix_win1__anneal'), 1: ('p20noise', 'f_fix_win1__anneal__n1'),
                          2: ('p14rob', 'f_fix_win1__anneal__n2'), 4: ('p20noise', 'f_fix_win1__anneal__n4')},
         'FOCUS-T (W = 32)': {0: ('p3main', 'f_fix_ot__anneal'), 1: ('p3main', 'f_fix_ot__anneal__n1'),
                              2: ('p3main', 'f_fix_ot__anneal__n2'), 4: ('p3main', 'f_fix_ot__anneal__n4')},
         'FOCUS-D': {0: ('p8adv3', 'f_fix_adv_sn__anneal'), 1: ('p8adv3x', 'f_fix_adv_sn__anneal__n1'),
                     2: ('p8adv3', 'f_fix_adv_sn__anneal__n2'), 4: ('p10sndn', 'f_fix_adv_sn__anneal__n4')}}
_cache = {}


def snap(batch, arm, task):
    if batch not in _cache:
        p = os.path.join(DATA, f'snapshot_{batch}.tsv')
        _cache[batch] = list(csv.DictReader(open(p), delimiter='\t')) if os.path.exists(p) else []
    return {int(r['seed']): float(r['return_norm']) for r in _cache[batch]
            if r['arm'] == arm and r['task'] == task and int(r['seed']) in SEEDS}


def main():
    rng = np.random.default_rng(0)
    vals = {}
    md = ['## R62: best-of-K with single states under demonstration noise (seeds 100-500)', '',
          'Score = protocol return / expert on clean evaluation episodes. d0 / d2 = K = 8 - K = 1 at sigma 0 / 2; interaction = '
          'd2 - d0 (positive: a larger advantage of eight candidates under noise). Mean [95 % paired bootstrap interval, training '
          'seeds resampled jointly across the four conditions] · seeds where the difference is positive. Intervals condition on '
          'one corrupted demonstration set per sigma.', '',
          '| task | K = 1, sigma 0 | K = 8, sigma 0 | K = 1, sigma 2 | K = 8, sigma 2 | d0 = K8 - K1 (sigma 0) | d2 = K8 - K1 (sigma 2) | interaction d2 - d0 |',
          '|:-|-:|-:|-:|-:|:-|:-|:-|']
    for t in TASKS:
        S = {c: snap(b, a, t) for c, (b, a) in COND.items()}
        sd = [s for s in SEEDS if all(s in S[c] for c in COND)]
        if len(sd) < len(SEEDS):
            md.append(f'| {NAMES[t]} | ' + ' | '.join(f'n={len(S[c])}' for c in COND) + ' | (incomplete) | | |')
            continue
        X = {c: np.array([S[c][s] for s in sd]) for c in COND}
        diffs = {'d0': X['k8s0'] - X['k1s0'], 'd2': X['k8s2'] - X['k1s2']}
        diffs['inter'] = diffs['d2'] - diffs['d0']
        idx = rng.integers(0, len(sd), (10000, len(sd)))  # one resample of seed IDs for all four conditions
        cells = []
        for k in ('d0', 'd2', 'inter'):
            d = diffs[k]
            bs = d[idx].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            cells.append(f'{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] · {int((d > 0).sum())}/{len(d)}')
            vals.update({f'r62:{t}:{k}:d': f'{d.mean():+.3f}', f'r62:{t}:{k}:lo': f'{lo:+.3f}', f'r62:{t}:{k}:hi': f'{hi:+.3f}'})
        for c in COND:
            vals[f'r62:{t}:{c}:score'] = f'{X[c].mean():.3f}'
        md.append(f'| {NAMES[t]} | ' + ' | '.join(f'{X[c].mean():.3f}' for c in COND) + ' | ' + ' | '.join(cells) + ' |')
    md += ['', '### Noise curve (score; seeds 100-500 where measured, n shown when fewer than 5)', '',
           '| task | method | sigma 0 | sigma 1 | sigma 2 | sigma 4 |', '|:-|:-|-:|-:|-:|-:|']
    for t in TASKS:
        for meth, cells in CURVE.items():
            row = []
            for sig in (0, 1, 2, 4):
                v = snap(*cells[sig], t)
                if not v:
                    row.append('–')
                    continue
                m = float(np.mean(list(v.values())))
                row.append(f'{m:.3f}' + (f' (n={len(v)})' if len(v) < len(SEEDS) else ''))
                key = {'W = 1, K = 8': 'w1', 'FOCUS-T (W = 32)': 'ot', 'FOCUS-D': 'adv'}[meth]
                vals[f'r62:{t}:{key}:s{sig}'] = f'{m:.3f}'
            md.append(f'| {NAMES[t]} | {meth} | ' + ' | '.join(row) + ' |')
    md += ['', '### Per seed (100 ... 500)', '']
    for t in TASKS:
        for c, (b, a) in COND.items():
            v = snap(b, a, t)
            md.append(f"- {NAMES[t]} {c} ({b} {a}): " + ', '.join(f'{v[s]:.3f}' if s in v else '–' for s in SEEDS))
        for sig in (1, 4):
            b, a = CURVE['W = 1, K = 8'][sig]
            v = snap(b, a, t)
            md.append(f"- {NAMES[t]} K = 8, sigma {sig} ({b} {a}): " + ', '.join(f'{v[s]:.3f}' if s in v else '–' for s in SEEDS))
    open(os.path.join(TABLES, 'r62_noise.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(TABLES, 'r62_noise_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r62_noise.py (writer R62); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
