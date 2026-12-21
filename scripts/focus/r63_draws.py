"""Writer R63: best-of-K with single states (W = 1) under five independent corruption draws, from the batch snapshots.

usage: python scripts/focus/r63_draws.py

Score = protocol return / expert (return_norm; final policy, 128 clean deterministic episodes). Seeds 100-500; training seed s
is paired with its own noise seed (make_task_files.R63_NOISE_BASE; results/data/r63_manifest.tsv).
Conditions, same seed IDs: K = 1 / K = 8 clean (p13wink f_fix_win1_k1__anneal / p11window f_fix_win1__anneal); K = 1 / K = 8 at
sigma 2 and K = 8 at sigma 4 with the per-seed draws (p21draws __dn2 / __dn4).
(1) d2 = K8 - K1 at sigma 2 (primary); d0 = K8 - K1 clean; interaction = d2 - d0.
(2) K = 8: clean, sigma 2, sigma 4 and the paired changes sigma 2 - clean, sigma 4 - clean.
Mean [95 % paired bootstrap interval: the five matched training / noise pairs resampled jointly across conditions, 10 000
resamples, seed 0] and wins. Four-task equal-weight mean: each task's pairs resampled independently, then averaged.
These draws measure joint training and corruption variability on the same expert episodes, not corruption alone.
R62 (the one seed-zero corruption: p20noise / p14rob) is shown alongside, never pooled.
Writes results/tables/r63_draws.md and r63_draws_values.tex (\\fv{r63:<task|mean>:<contrast>:<d|lo|hi|wins>}, \\fv{r63:<task|mean>:<cell>:score}).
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
        'k1s2': ('p21draws', 'f_fix_win1_k1__anneal__dn2'), 'k8s2': ('p21draws', 'f_fix_win1__anneal__dn2'),
        'k8s4': ('p21draws', 'f_fix_win1__anneal__dn4')}
R62 = {'k1s2': ('p20noise', 'f_fix_win1_k1__anneal__n2'), 'k8s2': ('p14rob', 'f_fix_win1__anneal__n2'),
       'k8s4': ('p20noise', 'f_fix_win1__anneal__n4')}
CONTRASTS = {'d2': ('k8s2', 'k1s2', None), 'd0': ('k8s0', 'k1s0', None), 'inter': ('k8s2', 'k1s2', ('k8s0', 'k1s0')),
             'k8s2mc': ('k8s2', 'k8s0', None), 'k8s4mc': ('k8s4', 'k8s0', None)}
LABEL = {'d2': 'd2 = K8 - K1 (sigma 2)', 'd0': 'd0 = K8 - K1 (clean)', 'inter': 'interaction d2 - d0',
         'k8s2mc': 'K8: sigma 2 - clean', 'k8s4mc': 'K8: sigma 4 - clean'}
_cache = {}


def snap(batch, arm, task):
    if batch not in _cache:
        p = os.path.join(DATA, f'snapshot_{batch}.tsv')
        _cache[batch] = list(csv.DictReader(open(p), delimiter='\t')) if os.path.exists(p) else []
    return {int(r['seed']): float(r['return_norm']) for r in _cache[batch]
            if r['arm'] == arm and r['task'] == task and int(r['seed']) in SEEDS}


def contrast(X, k):
    a, b, c = CONTRASTS[k]
    d = X[a] - X[b]
    return d - (X[c[0]] - X[c[1]]) if c else d


def main():
    rng = np.random.default_rng(0)
    vals, per_task, missing = {}, {}, []
    for t in TASKS:
        S = {c: snap(b, a, t) for c, (b, a) in COND.items()}
        for c in COND:
            missing += [f'{NAMES[t]} {c} seed {s}' for s in SEEDS if s not in S[c]]
        if all(len(S[c]) == len(SEEDS) for c in COND):
            per_task[t] = {c: np.array([S[c][s] for s in SEEDS]) for c in COND}
    idx = {t: rng.integers(0, len(SEEDS), (10000, len(SEEDS))) for t in TASKS}  # one resample per task, shared by all contrasts

    def cell(d, bs, key):
        lo, hi = np.percentile(bs, [2.5, 97.5])
        w = int((d > 0).sum()) if d is not None else None
        vals.update({f'{key}:d': f'{bs.mean() if d is None else d.mean():+.3f}', f'{key}:lo': f'{lo:+.3f}', f'{key}:hi': f'{hi:+.3f}'})
        m = d.mean() if d is not None else bs.mean()
        if w is not None:
            vals[f'{key}:wins'] = str(w)
        return f'{m:+.3f} [{lo:+.3f}, {hi:+.3f}]' + (f' · {w}/{len(d)}' if w is not None else '')

    md = ['## R63: best-of-K with single states under five independent corruption draws (seeds 100-500)', '',
          'Score = protocol return / expert on clean evaluation episodes. Training seed s is paired with its own noise seed '
          '(Hopper 63001-63005, Ant 63006-63010, Humanoid 63011-63015, SNU 63016-63020); K = 1 and K = 8 see the same corrupted '
          'observations at sigma 2, sigma 4 reuses the draw at twice the amplitude. Mean [95 % paired bootstrap interval, the five '
          'matched training / noise pairs resampled jointly across conditions] · pairs where the difference is positive. The '
          'intervals cover joint training and corruption variability on the same expert episodes, not corruption alone.', '',
          '| task | K1 clean | K8 clean | K1 sigma 2 | K8 sigma 2 | K8 sigma 4 | ' + ' | '.join(LABEL[k] for k in CONTRASTS) + ' |',
          '|:-|' + '-:|' * 5 + ':-|' * len(CONTRASTS)]
    for t in TASKS:
        if t not in per_task:
            md.append(f'| {NAMES[t]} | ' + ' | '.join(f'n={len(snap(*COND[c], t))}' for c in COND) + ' | (incomplete) |' + ' |' * (len(CONTRASTS) - 1))
            continue
        X = per_task[t]
        for c in COND:
            vals[f'r63:{t}:{c}:score'] = f'{X[c].mean():.3f}'
        cells = [cell(contrast(X, k), contrast(X, k)[idx[t]].mean(1), f'r63:{t}:{k}') for k in CONTRASTS]
        md.append(f'| {NAMES[t]} | ' + ' | '.join(f'{X[c].mean():.3f}' for c in COND) + ' | ' + ' | '.join(cells) + ' |')
    if len(per_task) == len(TASKS):
        row = []
        for c in COND:
            m = np.mean([per_task[t][c].mean() for t in TASKS])
            vals[f'r63:mean:{c}:score'] = f'{m:.3f}'
            row.append(f'{m:.3f}')
        cells = []
        for k in CONTRASTS:
            bs = np.mean([contrast(per_task[t], k)[idx[t]].mean(1) for t in TASKS], axis=0)
            d = np.mean([contrast(per_task[t], k).mean() for t in TASKS])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            vals.update({f'r63:mean:{k}:d': f'{d:+.3f}', f'r63:mean:{k}:lo': f'{lo:+.3f}', f'r63:mean:{k}:hi': f'{hi:+.3f}'})
            cells.append(f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]')
        md.append('| four-task mean (equal weight) | ' + ' | '.join(row) + ' | ' + ' | '.join(cells) + ' |')
    md += ['', '### R62 alongside (one seed-zero corruption per sigma; not pooled with R63)', '',
           '| task | K1 sigma 2 (R62) | K8 sigma 2 (R62) | K8 sigma 4 (R62) | d2 (R62) | d2 (R63) | K8 sigma 4 (R63) |', '|:-|-:|-:|-:|-:|-:|-:|']
    for t in TASKS:
        R = {c: snap(b, a, t) for c, (b, a) in R62.items()}
        if not all(len(R[c]) == len(SEEDS) for c in R):
            md.append(f'| {NAMES[t]} | (R62 incomplete) | | | | | |')
            continue
        r = {c: np.array([R[c][s] for s in SEEDS]) for c in R}
        d62 = (r['k8s2'] - r['k1s2']).mean()
        vals.update({f'r63:{t}:r62:{c}:score': f'{r[c].mean():.3f}' for c in r})
        vals[f'r63:{t}:r62:d2:d'] = f'{d62:+.3f}'
        new = per_task.get(t)
        md.append(f'| {NAMES[t]} | {r["k1s2"].mean():.3f} | {r["k8s2"].mean():.3f} | {r["k8s4"].mean():.3f} | {d62:+.3f} | '
                  + (f'{contrast(new, "d2").mean():+.3f} | {new["k8s4"].mean():.3f} |' if new else '– | – |'))
    md += ['', '### Per pair (training seed / noise seed: 100 ... 500)', '']
    for t in TASKS:
        for c, (b, a) in COND.items():
            v = snap(b, a, t)
            md.append(f'- {NAMES[t]} {c} ({b} {a}): ' + ', '.join(f'{v[s]:.3f}' if s in v else '–' for s in SEEDS))
    md += ['', 'Missing or failed: ' + (', '.join(missing) if missing else 'none') + '.']
    open(os.path.join(TABLES, 'r63_draws.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(TABLES, 'r63_draws_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r63_draws.py (writer R63); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
