"""Writer R70: the demonstration and fixed-noise sweeps of single-state FOCUS (default, W = 1, K = 8) next to FOCUS-T and FOCUS-D.

usage: python scripts/focus/r70_sweeps.py

Sources as paper_focused/reproduce/curves.py stress_data (seeds 100-500, final policy, 128 clean deterministic episodes):
  default count: 1 p14rob f_fix_win1_demos1, 2 / 4 / 16 p24sweep f_fix_win1_demos<N>, 8 p11window f_fix_win1 (all __anneal);
  default noise: 0 p11window, 0.3 / 0.6 p24sweep f_fix_win1__anneal__n<s>, 1 / 4 p20noise, 2 p14rob;
  FOCUS-T: p3main f_fix_demos<N>__anneal / f_fix_ot__anneal(__n<s>);
  FOCUS-D: f_fix_adv_sn_demos<N>__anneal (1: p8adv3, Ant / Hopper p8adv4; others p10sndn), f_fix_adv_sn__anneal (p8adv3),
           noise 2 p8adv3, 0.3 / 1 p8adv3x, 0.6 / 4 p10sndn.
Per task: mean [95 % bootstrap over the five seeds]; four-task equal-weight mean with the seeds resampled within each task
(10 000 resamples, seed 8, as the figure), the three methods on the same resampled seed IDs (paired). Fixed-noise intervals condition
on one corruption per task and level. Also default - FOCUS-T and default - FOCUS-D paired by seed (same resamples).
Writes results/tables/r70_sweeps.md and r70_sweeps_values.tex (\\fv{r70:<count|noise>:<setting>:<task|mean>:<w1|ot|sn>:<m|lo|hi>},
\\fv{r70:<count|noise>:<setting>:mean:<w1mot|w1msn>:<d|lo|hi>}).
"""
import csv
import os

import numpy as np

FOCUS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
DATA, TABLES = os.path.join(FOCUS, 'results/data'), os.path.join(FOCUS, 'results/tables')
TASKS = ('hopper', 'ant', 'humanoid', 'snu_humanoid')
NAMES = {'hopper': 'Hopper', 'ant': 'Ant', 'humanoid': 'Humanoid', 'snu_humanoid': 'SNU'}
SEEDS = (100, 200, 300, 400, 500)
_c = {}


def snap(batch, arm, task):
    if batch not in _c:
        _c[batch] = list(csv.DictReader(open(os.path.join(DATA, f'snapshot_{batch}.tsv')), delimiter='\t'))
    d = {int(r['seed']): float(r['return_norm']) for r in _c[batch] if r['arm'] == arm and r['task'] == task and int(r['seed']) in SEEDS}
    assert len(d) == 5, (batch, arm, task, len(d))
    return np.array([d[s] for s in SEEDS])


def source(mode, v, meth, task):
    if meth == 'w1':
        if mode == 'count':
            return {1: ('p14rob', 'f_fix_win1_demos1__anneal'), 8: ('p11window', 'f_fix_win1__anneal')}.get(v, ('p24sweep', f'f_fix_win1_demos{v}__anneal'))
        return {0: ('p11window', 'f_fix_win1__anneal'), 1: ('p20noise', 'f_fix_win1__anneal__n1'), 2: ('p14rob', 'f_fix_win1__anneal__n2'),
                4: ('p20noise', 'f_fix_win1__anneal__n4')}.get(v, ('p24sweep', f'f_fix_win1__anneal__n{v:g}'))
    if meth == 'ot':
        if mode == 'count':
            return ('p3main', 'f_fix_ot__anneal') if v == 8 else ('p3main', f'f_fix_demos{v}__anneal')
        return ('p3main', 'f_fix_ot__anneal') if v == 0 else ('p3main', f'f_fix_ot__anneal__n{v:g}')
    if mode == 'count':
        if v == 8:
            return ('p8adv3', 'f_fix_adv_sn__anneal')
        if v == 1:
            return ('p8adv4' if task in ('ant', 'hopper') else 'p8adv3', 'f_fix_adv_sn_demos1__anneal')
        return ('p10sndn', f'f_fix_adv_sn_demos{v}__anneal')
    if v == 0:
        return ('p8adv3', 'f_fix_adv_sn__anneal')
    return ({2: 'p8adv3', 0.3: 'p8adv3x', 1: 'p8adv3x'}.get(v, 'p10sndn'), f'f_fix_adv_sn__anneal__n{v:g}')


def main():
    rng = np.random.default_rng(8)
    idx = rng.integers(5, size=(10000, 4, 5))
    vals, md = {}, ['## R70: demonstration and fixed-noise sweeps, default (W = 1, K = 8) / FOCUS-T / FOCUS-D (seeds 100-500)', '',
                    'Score = protocol return / expert. Mean [95 % bootstrap over seeds]; four-task mean resamples seeds within each task '
                    '(seed 8, as the figure), the three methods on the same resampled seed IDs. Fixed-noise intervals condition on one '
                    'corruption per task and level.', '']
    for mode, settings in (('count', (1, 2, 4, 8, 16)), ('noise', (0, 0.3, 0.6, 1, 2, 4))):
        md += [f'### {"Demonstrations" if mode == "count" else "Fixed noise sigma"}', '',
               '| setting | method | ' + ' | '.join(NAMES[t] for t in TASKS) + ' | four-task mean |', '|:-|:-|' + '-:|' * 5]
        diffs = []
        for v in settings:
            X = {m: np.stack([snap(*source(mode, v, m, t), t) for t in TASKS]) for m in ('w1', 'ot', 'sn')}  # [4, 5]
            key = f'r70:{mode}:{v:g}'
            for m, label in (('w1', 'default'), ('ot', 'FOCUS-T'), ('sn', 'FOCUS-D')):
                cells = []
                for i, t in enumerate(TASKS):
                    x = X[m][i]
                    bs = x[rng.integers(5, size=(10000, 5))].mean(1)
                    lo, hi = np.quantile(bs, [.025, .975])
                    vals.update({f'{key}:{t}:{m}:m': f'{x.mean():.3f}', f'{key}:{t}:{m}:lo': f'{lo:.3f}', f'{key}:{t}:{m}:hi': f'{hi:.3f}'})
                    cells.append(f'{x.mean():.3f} [{lo:.3f}, {hi:.3f}]')
                s = X[m][np.arange(4)[None, :, None], idx].mean(axis=(1, 2))
                lo, hi = np.quantile(s, [.025, .975])
                vals.update({f'{key}:mean:{m}:m': f'{X[m].mean():.3f}', f'{key}:mean:{m}:lo': f'{lo:.3f}', f'{key}:mean:{m}:hi': f'{hi:.3f}'})
                md.append(f'| {v:g} | {label} | ' + ' | '.join(cells) + f' | {X[m].mean():.3f} [{lo:.3f}, {hi:.3f}] |')
            for k, b in (('w1mot', 'ot'), ('w1msn', 'sn')):
                D = X['w1'] - X[b]
                s = D[np.arange(4)[None, :, None], idx].mean(axis=(1, 2))
                lo, hi = np.quantile(s, [.025, .975])
                vals.update({f'{key}:mean:{k}:d': f'{D.mean():+.3f}', f'{key}:mean:{k}:lo': f'{lo:+.3f}', f'{key}:mean:{k}:hi': f'{hi:+.3f}'})
                diffs.append((v, k, D.mean(), lo, hi))
        md += ['', '| setting | default - FOCUS-T (four-task mean) | default - FOCUS-D (four-task mean) |', '|:-|:-|:-|']
        for v in settings:
            a = [x for x in diffs if x[0] == v]
            md.append(f'| {v:g} | ' + ' | '.join(f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]' for _, _, d, lo, hi in a) + ' |')
        md.append('')
    open(os.path.join(TABLES, 'r70_sweeps.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(TABLES, 'r70_sweeps_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r70_sweeps.py (writer R70); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
