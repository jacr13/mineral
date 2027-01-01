"""Writer R99: selection against averaging among eight fresh valid-frame draws on the second M416C expert (expert 5, run
1894eccd): hard nearest of eight, g(min C) (m416e5_w1hard8), and the mean of the eight mapped rewards, sum g(C_i) / 8
(m416e5_w1mean8), seeds 100-500, with the R96 one-draw (m416e5_w1k1) and soft-eight (m416e5_w1k8) learners as controls.
Expert 4 (R91 m416_w1hard8 / m416_w1mean8 and R55 (3) / R56) is shown separately; experts are never pooled.

usage: python scripts/focus/r99_report.py

Walking test fixed before the runs (R47): at least half of the 64 deterministic replays complete 10 s, mean distance >= 0.75
of the expert's, gait period within 25 % of the expert's (missing period fails); sensitivity at 26 %. Expert 5 reference =
the frozen R96 sampled-action reference (results/data/r96_expert5_reference.json); its deterministic reference is shown as
sensitivity only. Primary: hard eight against mean eight (pass counts, paired outcomes). Secondary: each new arm against
soft eight; paired differences (mean [95 % bootstrap over the valid seed pairs], n pairs, wins) for distance, speed,
absolute relative period error, completion and task return / expert. Config diffs within seed against the soft-eight run.
Writes results/tables/r99.md, r99_values.tex, results/data/r99.tsv.
"""
import csv, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bodies_table as B  # noqa: E402
import r96_report as R96  # noqa: E402

SEEDS = R96.SEEDS
ARMS = {'w1hard8': 'hard nearest of eight, g(min C)', 'w1mean8': 'mean of eight mapped rewards',
        'w1k8': 'soft selection among eight (K = 8)', 'w1k1': 'one fresh uniform draw (K = 1)'}
EXPERTS = {'e5': ('m416e5', 'expert 5 (seed 5, run 1894eccd)'), 'e4': ('m416', 'expert 4 (seed 4, run 5a9fd247; R91 / R55 (3) / R56)')}


def records():
    R96.ARMS = ARMS
    R96.EXPERTS = EXPERTS
    return R96.records()


def main():
    R, refs = records()
    rng = np.random.default_rng(0)
    vals, rows = {}, []
    E5 = refs['e5']
    md = ['## R99: selection against averaging among eight draws on the second 416-muscle expert (seeds 100-500)', '',
          f"Expert 5 reference (frozen R96, sampled actions): {E5['dist']:.2f} m, period {E5['period']:.2f} s, return {E5['ret']:.0f}; "
          f"deterministic sensitivity: {E5['det']['dist']:.2f} m, period {E5['det']['period']:.3f} s. Expert 4 (R47): "
          f"{refs['e4']['dist']:.2f} m, period {refs['e4']['period']:.2f} s. 64 deterministic replays per final policy.", '']
    for e, (pre, elab) in EXPERTS.items():
        E = refs[e]
        md += [f'### {elab}', '', '| arm | seed | distance (m) | speed (m/s) | period (s) [measurable] | abs period error | full 10 s | '
               'return / expert | behaviour (25 %) | 26 % | excluded | train run (commit, GPU) | replay |', '|:-|-:|-:|-:|:-|-:|-:|-:|:-|:-|-:|:-|:-|']
        for arm, lab in ARMS.items():
            for s in SEEDS:
                q = R.get((e, arm, s))
                if q is None:
                    md.append(f'| {lab} | {s} | missing | | | | | | | | | | |')
                    continue
                per = f"{q['period']:.2f}" if np.isfinite(q['period']) else 'none'
                pe = f"{q['period_err']:.2f}" if np.isfinite(q['period_err']) else '-'
                md.append(f"| {lab} | {s} | {q['dist']:.2f} | {q['speed']:.2f} | {per} [{q['period_frac']:.2f}] | {pe} | {q['full']:.2f} | "
                          f"{q['ret']:.2f} | {q['beh']} | {q['beh26']} | {q['excl']} | {q['train_run'][:8]} ({q['commit']}, {q['gpu']}) | {q['replay_run'][:8]} |")
                rows.append(dict(expert=e, arm=arm, seed=s, **{k: q[k] for k in ('dist', 'speed', 'period', 'period_frac', 'period_err', 'full',
                                                                                   'ret', 'excl', 'beh', 'beh26', 'train_run', 'replay_run', 'commit', 'gpu', 'steps')}))
        md += ['', '| arm | walks (25 %) | walks (26 %) | moves | stands | falls |', '|:-|-:|-:|-:|-:|-:|']
        for arm, lab in ARMS.items():
            qs = [R[(e, arm, s)] for s in SEEDS if (e, arm, s) in R]
            c = {b: sum(q['beh'] == b for q in qs) for b in ('walks', 'moves', 'stands', 'falls')}
            c26 = sum(q['beh26'] == 'walks' for q in qs)
            md.append(f"| {lab} | {c['walks']}/{len(qs)} | {c26}/{len(qs)} | {c['moves']}/{len(qs)} | {c['stands']}/{len(qs)} | {c['falls']}/{len(qs)} |")
            vals.update({f'r99:{e}:{arm}:walks': str(c['walks']), f'r99:{e}:{arm}:walkstwentysix': str(c26)})
            if e == 'e5' and qs:
                dcount = 0
                for q in qs:
                    d = q['dist'] >= 0.75 * E['det']['dist'] and np.isfinite(q['period']) and abs(q['period'] - E['det']['period']) <= 0.25 * E['det']['period'] and q['full'] >= 0.5
                    dcount += int(d)
                vals[f'r99:{e}:{arm}:walksdet'] = str(dcount)
        if e == 'e5':
            md.append('Sensitivity only (not the fixed test): against the deterministic expert-5 reference the pass counts would be ' +
                      ', '.join(f"{ARMS[a]} {vals.get(f'r99:e5:{a}:walksdet', '-')}/5" for a in ARMS) + '.')
        for a, b in (('w1hard8', 'w1mean8'), ('w1hard8', 'w1k8'), ('w1mean8', 'w1k8')):
            pairs = [s for s in SEEDS if (e, a, s) in R and (e, b, s) in R]
            if not pairs:
                continue
            out = {'both': 0, f'only {a}': 0, f'only {b}': 0, 'neither': 0}
            for s in pairs:
                x, y = R[(e, a, s)]['beh'] == 'walks', R[(e, b, s)]['beh'] == 'walks'
                out['both' if x and y else f'only {a}' if x else f'only {b}' if y else 'neither'] += 1
            md += ['', f'#### {ARMS[a]} minus {ARMS[b]}', '', 'Paired outcomes (25 % rule): ' +
                   ', '.join(f"s{s}: {R[(e, a, s)]['beh']} / {R[(e, b, s)]['beh']}" for s in pairs) + f" ({', '.join(f'{k} {v}' for k, v in out.items())}).", '',
                   '| measure | per seed | mean [95 % bootstrap] (n) | seeds where the first arm is higher |', '|:-|:-|:-|-:|']
            for k, lab in (('dist', 'distance (m)'), ('speed', 'speed (m/s)'), ('period_err', 'abs period error / expert'),
                           ('full', 'full 10 s'), ('ret', 'return / expert')):
                d = np.array([R[(e, a, s)][k] - R[(e, b, s)][k] for s in pairs], float)
                ok = np.isfinite(d)
                lo, hi = B.boot(d[ok], rng)
                md.append(f"| {lab} | {', '.join(f'{v:+.2f}' if np.isfinite(v) else 'n/a' for v in d)} | {np.nanmean(d):+.2f} [{lo:+.2f}, {hi:+.2f}] "
                          f"({ok.sum()}) | {int((d[ok] > 0).sum())}/{ok.sum()} |")
                vals.update({f'r99:{e}:{a}m{b}:{k}:d': f'{np.nanmean(d):+.2f}', f'r99:{e}:{a}m{b}:{k}:lo': f'{lo:+.2f}',
                             f'r99:{e}:{a}m{b}:{k}:hi': f'{hi:+.2f}', f'r99:{e}:{a}m{b}:{k}:n': str(int(ok.sum()))})
        md.append('')
    md += ['### Config diffs and budgets (expert 5, against the soft-eight run of the same seed)', '',
           '| seed | hard eight vs soft eight | mean eight vs soft eight | agent steps hard / mean |', '|-:|:-|:-|:-|']
    for s in SEEDS:
        k8, h, m = R.get(('e5', 'w1k8', s)), R.get(('e5', 'w1hard8', s)), R.get(('e5', 'w1mean8', s))
        if not (k8 and h and m):
            continue
        md.append(f"| {s} | {R96.diff(R96.cfg(h['train_run']), R96.cfg(k8['train_run']))} | {R96.diff(R96.cfg(m['train_run']), R96.cfg(k8['train_run']))} | "
                  f"{h['steps']} / {m['steps']} |")
    md += ['', 'All expert-5 arms draw only valid frames (states 0-998 of each walk). Experts are reported separately.', '']
    open(os.path.join(B.TABLES, 'r99.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(B.TABLES, 'r99_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r99_report.py (writer R99); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    with open(os.path.join(B.DATA, 'r99.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
