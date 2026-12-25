"""Writer R71: soft selection among eight sampled candidates against the uniform mean of the same eight mapped rewards, on R63's
sigma-2 draws (same noise seed per task and training seed), with K = 1 and the full-bank mean (R69 (6)) on the same pairs.

usage: python scripts/focus/r71_mean8.py

Methods (seeds 100-500): K8 = p21draws f_fix_win1__anneal__dn2 (soft, the default rule); mean8 = p25mean8 f_fix_win1_mean8__anneal__dn2
(mean of the eight mapped rewards, same sampler); K1 = p21draws f_fix_win1_k1__anneal__dn2; meanall = p23meandn f_fix_win1_mean__anneal__dn2.
Checks every p25mean8 run's demos_noise.json against results/data/r63_manifest.tsv (sigma 2). Differences K8 - mean8 (primary),
mean8 - K1, mean8 - meanall: mean [95 % paired bootstrap, the five training / noise pairs resampled jointly across the methods
within each task, 10 000 resamples, seed 0] and wins; four-task equal-weight mean from the per-task resamples. An interval
crossing zero leaves the difference unresolved. Writes results/tables/r71_mean8.md and r71_mean8_values.tex
(\\fv{r71:<task|mean>:<k8|mean8|k1|meanall>:score}, \\fv{r71:<task|mean>:<k8mm8|m8mk1|m8mall>:<d|lo|hi|wins>}).
"""
import csv
import glob
import json
import os

import numpy as np

FOCUS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
DATA, TABLES = os.path.join(FOCUS, 'results/data'), os.path.join(FOCUS, 'results/tables')
RES = os.path.expanduser('~/docker/cluster-supervisor/results')
TASKS = ('hopper', 'ant', 'humanoid', 'snu_humanoid')
NAMES = {'hopper': 'Hopper', 'ant': 'Ant', 'humanoid': 'Humanoid', 'snu_humanoid': 'SNU'}
SEEDS = (100, 200, 300, 400, 500)
METH = {'k8': ('p21draws', 'f_fix_win1__anneal__dn2'), 'mean8': ('p25mean8', 'f_fix_win1_mean8__anneal__dn2'),
        'k1': ('p21draws', 'f_fix_win1_k1__anneal__dn2'), 'meanall': ('p23meandn', 'f_fix_win1_mean__anneal__dn2')}
DIFFS = {'k8mm8': ('k8', 'mean8', 'soft K8 - mean of 8'), 'm8mk1': ('mean8', 'k1', 'mean of 8 - K1'),
         'm8mall': ('mean8', 'meanall', 'mean of 8 - full-bank mean')}


def snap(batch, arm, task):
    rows = csv.DictReader(open(os.path.join(DATA, f'snapshot_{batch}.tsv')), delimiter='\t')
    d = {int(r['seed']): float(r['return_norm']) for r in rows if r['arm'] == arm and r['task'] == task and int(r['seed']) in SEEDS}
    assert len(d) == 5, (batch, arm, task, len(d))
    return np.array([d[s] for s in SEEDS])


def check_digests():
    ref = {(r['task'], r['seed']): (r['noise_seed'], r['obs_digest']) for r in csv.DictReader(open(os.path.join(DATA, 'r63_manifest.tsv')), delimiter='\t')
           if r['sigma'] == '2'}
    latest = {}
    for r in csv.DictReader(open(os.path.join(DATA, 'manifest.tsv')), delimiter='\t'):
        if r['batch'] == 'p25mean8':
            latest[(r['task'], r['seed'])] = r
    ok, bad = 0, []
    for (t, s), r in latest.items():
        f = glob.glob(f"{RES}/{r['run_id']}/results/demos_noise.json")
        d = json.load(open(f[0])) if f else None
        if d and (str(d['noise_seed']), d['obs_digest']) == ref[(t, s)] and d['sigma'] == 2.0:
            ok += 1
        else:
            bad.append((t, s, r['run_id'][:8]))
    return ok, bad


def main():
    rng = np.random.default_rng(0)
    ok, bad = check_digests()
    X = {t: {m: snap(*METH[m], t) for m in METH} for t in TASKS}
    idx = {t: rng.integers(0, 5, (10000, 5)) for t in TASKS}
    vals = {}
    md = ['## R71: soft selection among eight sampled candidates vs the mean of the same eight mapped rewards, R63 sigma-2 draws', '',
          f'Inputs: {ok}/20 p25mean8 runs load R63\'s sigma-2 observations for their pair (noise seed and digest)' + (f'; mismatched: {bad}' if bad else '') + '.',
          'Score = protocol return / expert. Mean [95 % paired bootstrap, the five training / noise pairs resampled jointly across methods] · wins.', '',
          '| task | soft K8 | mean of 8 | K1 | full-bank mean | ' + ' | '.join(v[2] for v in DIFFS.values()) + ' |', '|:-|-:|-:|-:|-:|:-|:-|:-|']
    for t in TASKS:
        cells = []
        for k, (a, b, _) in DIFFS.items():
            d = X[t][a] - X[t][b]
            lo, hi = np.percentile(d[idx[t]].mean(1), [2.5, 97.5])
            w = int((d > 0).sum())
            vals.update({f'r71:{t}:{k}:d': f'{d.mean():+.3f}', f'r71:{t}:{k}:lo': f'{lo:+.3f}', f'r71:{t}:{k}:hi': f'{hi:+.3f}', f'r71:{t}:{k}:wins': str(w)})
            cells.append(f'{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] · {w}/5')
        vals.update({f'r71:{t}:{m}:score': f'{X[t][m].mean():.3f}' for m in METH})
        md.append(f'| {NAMES[t]} | ' + ' | '.join(f'{X[t][m].mean():.3f}' for m in METH) + ' | ' + ' | '.join(cells) + ' |')
    cells = []
    for k, (a, b, _) in DIFFS.items():
        d = np.mean([(X[t][a] - X[t][b]).mean() for t in TASKS])
        bs = np.mean([(X[t][a] - X[t][b])[idx[t]].mean(1) for t in TASKS], axis=0)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        w = sum(int(((X[t][a] - X[t][b]) > 0).sum()) for t in TASKS)
        vals.update({f'r71:mean:{k}:d': f'{d:+.3f}', f'r71:mean:{k}:lo': f'{lo:+.3f}', f'r71:mean:{k}:hi': f'{hi:+.3f}', f'r71:mean:{k}:wins': str(w)})
        cells.append(f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}] · {w}/20')
    vals.update({f'r71:mean:{m}:score': f'{np.mean([X[t][m].mean() for t in TASKS]):.3f}' for m in METH})
    md.append('| four-task mean | ' + ' | '.join(vals[f'r71:mean:{m}:score'] for m in METH) + ' | ' + ' | '.join(cells) + ' |')
    md += ['', '### Per pair (training seed 100 ... 500): soft K8 / mean of 8 / K1 / full-bank mean', '']
    for t in TASKS:
        md.append(f'- {NAMES[t]}: ' + '; '.join(f'{s}: ' + ' / '.join(f'{X[t][m][i]:.3f}' for m in METH) for i, s in enumerate(SEEDS)))
    open(os.path.join(TABLES, 'r71_mean8.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(TABLES, 'r71_mean8_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r71_mean8.py (writer R71); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
