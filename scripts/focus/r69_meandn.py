"""Writer R69 (6): the mean reward over the bank on R63's sigma-2 corrupted observations, against R63's K = 1 and K = 8 runs on the
same observations (same noise seed per task and training seed; digests checked against results/data/r63_manifest.tsv).

usage: python scripts/focus/r69_meandn.py

Score = protocol return / expert (final policy, 128 clean deterministic episodes). Pairs = training / noise pairs (seeds 100-500).
mean = p23meandn f_fix_win1_mean__anneal__dn2; K1 = p21draws f_fix_win1_k1__anneal__dn2; K8 = p21draws f_fix_win1__anneal__dn2.
Differences mean - K8, mean - K1 (and K8 - K1): mean [95 % paired bootstrap, the five pairs resampled jointly across the three
methods within each task, 10 000 resamples, seed 0] and wins; four-task equal-weight mean from the per-task resamples.
Reading (fixed in R69): the interval of mean - K8 includes zero on the four-task mean -> the gain over K = 1 under noise is
averaging, not selection; mean level with K = 1 (interval of mean - K1 includes zero) and below K = 8 (interval of mean - K8 below
zero) -> selection helps under noise; otherwise reported as is.
Writes results/tables/r69_meandn.md and r69_meandn_values.tex (\\fv{r69m:<task|mean>:<mean|k1|k8>:score},
\\fv{r69m:<task|mean>:<mmk8|mmk1|k8mk1>:<d|lo|hi|wins>}).
"""
import csv
import os

import numpy as np

FOCUS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
DATA, TABLES = os.path.join(FOCUS, 'results/data'), os.path.join(FOCUS, 'results/tables')
TASKS = ('hopper', 'ant', 'humanoid', 'snu_humanoid')
NAMES = {'hopper': 'Hopper', 'ant': 'Ant', 'humanoid': 'Humanoid', 'snu_humanoid': 'SNU Humanoid'}
SEEDS = (100, 200, 300, 400, 500)
METH = {'mean': ('p23meandn', 'f_fix_win1_mean__anneal__dn2'), 'k1': ('p21draws', 'f_fix_win1_k1__anneal__dn2'),
        'k8': ('p21draws', 'f_fix_win1__anneal__dn2')}
DIFFS = {'mmk8': ('mean', 'k8'), 'mmk1': ('mean', 'k1'), 'k8mk1': ('k8', 'k1')}
LABEL = {'mmk8': 'mean - K8', 'mmk1': 'mean - K1', 'k8mk1': 'K8 - K1'}
_cache = {}


def snap(batch, arm, task):
    if batch not in _cache:
        _cache[batch] = list(csv.DictReader(open(os.path.join(DATA, f'snapshot_{batch}.tsv')), delimiter='\t'))
    return {int(r['seed']): float(r['return_norm']) for r in _cache[batch] if r['arm'] == arm and r['task'] == task and int(r['seed']) in SEEDS}


def main():
    rng = np.random.default_rng(0)
    vals, X, out = {}, {}, {}
    for t in TASKS:
        S = {m: snap(*METH[m], t) for m in METH}
        assert all(len(S[m]) == len(SEEDS) for m in METH), (t, {m: len(S[m]) for m in METH})
        X[t] = {m: np.array([S[m][s] for s in SEEDS]) for m in METH}
    idx = {t: rng.integers(0, len(SEEDS), (10000, len(SEEDS))) for t in TASKS}
    md = ['## R69 (6): mean reward over the bank on R63\'s sigma-2 observations, against K = 1 and K = 8 on the same observations', '',
          'Score = protocol return / expert (clean evaluation). Mean [95 % paired bootstrap, the five training / noise pairs resampled '
          'jointly across the three methods] · pairs where the first is higher.', '',
          '| task | mean | K = 1 | K = 8 | ' + ' | '.join(LABEL.values()) + ' |', '|:-|-:|-:|-:|:-|:-|:-|']
    for t in TASKS:
        cells = []
        for k, (a, b) in DIFFS.items():
            d = X[t][a] - X[t][b]
            lo, hi = np.percentile(d[idx[t]].mean(1), [2.5, 97.5])
            w = int((d > 0).sum())
            vals.update({f'r69m:{t}:{k}:d': f'{d.mean():+.3f}', f'r69m:{t}:{k}:lo': f'{lo:+.3f}', f'r69m:{t}:{k}:hi': f'{hi:+.3f}', f'r69m:{t}:{k}:wins': str(w)})
            cells.append(f'{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] · {w}/5')
        vals.update({f'r69m:{t}:{m}:score': f'{X[t][m].mean():.3f}' for m in METH})
        md.append(f'| {NAMES[t]} | ' + ' | '.join(f'{X[t][m].mean():.3f}' for m in METH) + ' | ' + ' | '.join(cells) + ' |')
    cells = []
    for k, (a, b) in DIFFS.items():
        d = np.mean([(X[t][a] - X[t][b]).mean() for t in TASKS])
        bs = np.mean([(X[t][a] - X[t][b])[idx[t]].mean(1) for t in TASKS], axis=0)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        w = sum(int(((X[t][a] - X[t][b]) > 0).sum()) for t in TASKS)
        out[k] = (d, lo, hi)
        vals.update({f'r69m:mean:{k}:d': f'{d:+.3f}', f'r69m:mean:{k}:lo': f'{lo:+.3f}', f'r69m:mean:{k}:hi': f'{hi:+.3f}', f'r69m:mean:{k}:wins': str(w)})
        cells.append(f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}] · {w}/20')
    vals.update({f'r69m:mean:{m}:score': f'{np.mean([X[t][m].mean() for t in TASKS]):.3f}' for m in METH})
    md.append('| four-task mean | ' + ' | '.join(vals[f'r69m:mean:{m}:score'] for m in METH) + ' | ' + ' | '.join(cells) + ' |')
    a, b = out['mmk8'], out['mmk1']
    if a[1] <= 0 <= a[2]:
        reading = 'mean - K8 includes zero on the four-task mean: the gain over K = 1 under noise is averaging, not selection'
    elif b[1] <= 0 <= b[2] and a[2] < 0:
        reading = 'mean level with K = 1 and below K = 8: selection helps under noise'
    else:
        reading = 'neither fixed reading applies: reported as is'
    md += ['', f'Reading (fixed in R69): {reading}.', '', '### Per pair (training seed 100 ... 500): mean / K1 / K8', '']
    for t in TASKS:
        md.append(f'- {NAMES[t]}: ' + '; '.join(f'{s}: {X[t]["mean"][i]:.3f} / {X[t]["k1"][i]:.3f} / {X[t]["k8"][i]:.3f}' for i, s in enumerate(SEEDS)))
    open(os.path.join(TABLES, 'r69_meandn.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(TABLES, 'r69_meandn_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r69_meandn.py (writer R69 (6)); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
