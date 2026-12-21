"""Writer R64: single-state FOCUS (W = 1, K = 8) against FOCUS-T and FOCUS-D on the same sigma-4 corruption draws.

usage: python scripts/focus/r64_matched.py

Score = protocol return / expert (return_norm; final policy, 128 clean deterministic episodes). Matched triplets per task and
training seed 100-500, each with R63's noise seed (results/data/r63_manifest.tsv): W = 1 = p21draws f_fix_win1__anneal__dn4,
FOCUS-T = p22matched f_fix_ot__anneal__dn4, FOCUS-D = p22matched f_fix_adv_sn__anneal__dn4.
Differences W1 - T and W1 - D per pair: mean [95 % paired bootstrap interval, pairs resampled within each task with the three
methods together, 10 000 resamples, seed 0] and wins; four-task equal-weight mean from the per-task resamples. Intervals reflect
joint training and noise variability. R62's single-draw sigma-4 values (p20noise / p3main / p10sndn) are shown separately.
Writes results/tables/r64_matched.md and r64_matched_values.tex (\\fv{r64:<task|mean>:<w1|ot|adv>:score},
\\fv{r64:<task|mean>:<w1mot|w1madv>:<d|lo|hi|wins>}).
"""
import csv
import os

import numpy as np

FOCUS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
DATA, TABLES = os.path.join(FOCUS, 'results/data'), os.path.join(FOCUS, 'results/tables')
TASKS = ('hopper', 'ant', 'humanoid', 'snu_humanoid')
NAMES = {'hopper': 'Hopper', 'ant': 'Ant', 'humanoid': 'Humanoid', 'snu_humanoid': 'SNU Humanoid'}
SEEDS = (100, 200, 300, 400, 500)
METH = {'w1': ('p21draws', 'f_fix_win1__anneal__dn4'), 'ot': ('p22matched', 'f_fix_ot__anneal__dn4'),
        'adv': ('p22matched', 'f_fix_adv_sn__anneal__dn4')}
R62 = {'w1': ('p20noise', 'f_fix_win1__anneal__n4'), 'ot': ('p3main', 'f_fix_ot__anneal__n4'), 'adv': ('p10sndn', 'f_fix_adv_sn__anneal__n4')}
LABEL = {'w1': 'W = 1, K = 8', 'ot': 'FOCUS-T', 'adv': 'FOCUS-D'}
DIFFS = {'w1mot': ('w1', 'ot'), 'w1madv': ('w1', 'adv')}
_cache = {}


def snap(batch, arm, task):
    if batch not in _cache:
        p = os.path.join(DATA, f'snapshot_{batch}.tsv')
        _cache[batch] = list(csv.DictReader(open(p), delimiter='\t')) if os.path.exists(p) else []
    return {int(r['seed']): float(r['return_norm']) for r in _cache[batch]
            if r['arm'] == arm and r['task'] == task and int(r['seed']) in SEEDS}


def main():
    rng = np.random.default_rng(0)
    noise = {(r['task'], int(r['seed'])): r['noise_seed'] for r in csv.DictReader(open(os.path.join(DATA, 'r63_manifest.tsv')), delimiter='\t')
             if r['sigma'] == '4'}
    vals, X, missing = {}, {}, []
    for t in TASKS:
        S = {m: snap(*METH[m], t) for m in METH}
        missing += [f'{NAMES[t]} {LABEL[m]} seed {s}' for m in METH for s in SEEDS if s not in S[m]]
        if all(len(S[m]) == len(SEEDS) for m in METH):
            X[t] = {m: np.array([S[m][s] for s in SEEDS]) for m in METH}
    idx = {t: rng.integers(0, len(SEEDS), (10000, len(SEEDS))) for t in TASKS}
    md = ['## R64: single states against FOCUS-T and FOCUS-D on the same sigma-4 corruption draws (seeds 100-500)', '',
          'Score = protocol return / expert on clean evaluation episodes. Each training seed uses its R63 noise seed for all three '
          'methods. Mean [95 % paired bootstrap interval: pairs resampled within each task, the three methods kept together] · pairs '
          'where W = 1 is higher. Intervals reflect joint training and noise variability.', '',
          '| task | W = 1, K = 8 | FOCUS-T | FOCUS-D | W = 1 - FOCUS-T | W = 1 - FOCUS-D |', '|:-|-:|-:|-:|:-|:-|']
    for t in TASKS:
        if t not in X:
            md.append(f'| {NAMES[t]} | ' + ' | '.join(f'n={len(snap(*METH[m], t))}' for m in METH) + ' | (incomplete) | |')
            continue
        cells = []
        for k, (a, b) in DIFFS.items():
            d = X[t][a] - X[t][b]
            lo, hi = np.percentile(d[idx[t]].mean(1), [2.5, 97.5])
            w = int((d > 0).sum())
            vals.update({f'r64:{t}:{k}:d': f'{d.mean():+.3f}', f'r64:{t}:{k}:lo': f'{lo:+.3f}', f'r64:{t}:{k}:hi': f'{hi:+.3f}',
                         f'r64:{t}:{k}:wins': str(w)})
            cells.append(f'{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] · {w}/{len(d)}')
        vals.update({f'r64:{t}:{m}:score': f'{X[t][m].mean():.3f}' for m in METH})
        md.append(f'| {NAMES[t]} | ' + ' | '.join(f'{X[t][m].mean():.3f}' for m in METH) + ' | ' + ' | '.join(cells) + ' |')
    if len(X) == len(TASKS):
        row = []
        for m in METH:
            v = np.mean([X[t][m].mean() for t in TASKS])
            vals[f'r64:mean:{m}:score'] = f'{v:.3f}'
            row.append(f'{v:.3f}')
        cells = []
        for k, (a, b) in DIFFS.items():
            d = np.mean([(X[t][a] - X[t][b]).mean() for t in TASKS])
            bs = np.mean([(X[t][a] - X[t][b])[idx[t]].mean(1) for t in TASKS], axis=0)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            w = sum(int(((X[t][a] - X[t][b]) > 0).sum()) for t in TASKS)
            vals.update({f'r64:mean:{k}:d': f'{d:+.3f}', f'r64:mean:{k}:lo': f'{lo:+.3f}', f'r64:mean:{k}:hi': f'{hi:+.3f}',
                         f'r64:mean:{k}:wins': str(w)})
            cells.append(f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}] · {w}/20')
        md.append('| four-task mean (equal weight) | ' + ' | '.join(row) + ' | ' + ' | '.join(cells) + ' |')
    md += ['', '### Per triplet (training seed / noise seed): W = 1 / FOCUS-T / FOCUS-D', '']
    for t in TASKS:
        S = {m: snap(*METH[m], t) for m in METH}
        md.append(f'- {NAMES[t]}: ' + '; '.join(
            f"{s} / {noise.get((t, s), '?')}: " + ' / '.join(f'{S[m][s]:.3f}' if s in S[m] else '–' for m in METH) for s in SEEDS))
    md += ['', '### R62 (one seed-zero sigma-4 draw per task; separate, not pooled)', '', '| task | W = 1, K = 8 | FOCUS-T | FOCUS-D |',
           '|:-|-:|-:|-:|']
    for t in TASKS:
        md.append(f'| {NAMES[t]} | ' + ' | '.join(
            (lambda v: f'{np.mean(list(v.values())):.3f}' + (f' (n={len(v)})' if len(v) < len(SEEDS) else '') if v else '–')(snap(*R62[m], t))
            for m in METH) + ' |')
    md += ['', 'Missing or failed: ' + (', '.join(missing) if missing else 'none') + '.']
    open(os.path.join(TABLES, 'r64_matched.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(TABLES, 'r64_matched_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r64_matched.py (writer R64); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
