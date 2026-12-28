"""Writer R89 (soft-selection temperature) and R90 (differentiated rollout horizon): sensitivity of FOCUS (W = 1, K = 8,
relative soft selection) on Ant and SNU Humanoid, paired by seed (100-500) with the p11window f_fix_win1__anneal control
(tau 0.1, T = 32). No best-setting selection.

usage: python scripts/focus/r89_90_report.py        (after table.py p38tau / p39horizon have written their snapshots)

Per task and setting: final normalised return (128 deterministic final evaluations, the original 128-episode expert
reference), paired difference from the control (mean, 95 % bootstrap over the five seed pairs, wins), the number of runs
whose periodic evaluations reach 0.9 and their first crossing (agent steps; runs that never reach it are censored at the
budget and shown as '>'), and the number at or above 0.9 at the final test. R90 also: actual interactions, epochs
(= updates), interactions per update (64 envs x T), critic minibatch (64 T / 4), training seconds (evaluation excluded) and
hardware of the runs. Writes results/tables/r89_90.md, r89_90_values.tex, results/data/r89_90.tsv.
"""
import csv, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table  # noqa: E402

SEEDS = (100, 200, 300, 400, 500)
TASKS = ('ant', 'snu_humanoid')
CTRL = ('p11window', 'f_fix_win1__anneal')
SETTINGS = {'R89': ('p38tau', {'tau 0.05': 'f_fix_win1__anneal__tau0.05', 'tau 0.2': 'f_fix_win1__anneal__tau0.2'}, 'tau 0.1'),
            'R90': ('p39horizon', {'T 16': 'f_fix_win1__anneal__T16', 'T 64': 'f_fix_win1__anneal__T64'}, 'T 32')}
RESULTS = os.path.expanduser('~/docker/cluster-supervisor/results')


def snap(batch):
    out = {}
    p = os.path.join(table.DATA, f'snapshot_{batch}.tsv')
    if not os.path.exists(p):
        return out
    for r in csv.DictReader(open(p), delimiter='\t'):
        if r['task'] in TASKS and int(r['seed']) in SEEDS:
            out[(r['task'], r['arm'], int(r['seed']))] = r
    return out


def fnum(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def gpu(rid):
    p = os.path.join(RESULTS, rid, 'pilot.json')
    return json.load(open(p)).get('gpu', '?') if os.path.exists(p) else 'ordinary job'


def main():
    rng = np.random.default_rng(0)
    C = snap(CTRL[0])
    vals, rows = {}, []
    md = ['## R89 / R90: temperature and rollout-horizon sensitivity of FOCUS (W = 1, K = 8, relative soft), Ant and SNU Humanoid', '',
          'Final normalised return = 128 deterministic final evaluations / the original 128-episode expert mean. Paired by seed '
          '(100-500) with the p11window f_fix_win1__anneal control (tau 0.1, T = 32). Reach 0.9 = first periodic evaluation at or '
          'above 0.9 (every 500k steps); never-reaching runs are censored at the budget (">").', '']
    for req, (batch, arms, clab) in SETTINGS.items():
        S = snap(batch)
        md += [f'### {req} ({batch}; control {clab})', '',
               '| task | setting | final return per seed (100-500) | mean | paired vs control [95 % bootstrap], wins | reach 0.9 (periodic) | '
               'first crossing per seed (M steps) | >= 0.9 at final |', '|:-|:-|:-|-:|:-|-:|:-|-:|']
        for task in TASKS:
            for lab, arm in [(clab, CTRL[1])] + list(arms.items()):
                src = C if arm == CTRL[1] else S
                rs = [src.get((task, arm, s)) for s in SEEDS]
                if any(r is None for r in rs):
                    md.append(f'| {task} | {lab} | missing: {[s for s, r in zip(SEEDS, rs) if r is None]} | | | | | |')
                    continue
                f = np.array([fnum(r['return_norm']) for r in rs])
                st = [fnum(r['steps_to_09']) for r in rs]
                bud = float(rs[0]['budget'])
                cross = ', '.join(f'{v / 1e6:.1f}' if np.isfinite(v) else f'>{bud / 1e6:.0f}' for v in st)
                nreach, nfin = sum(np.isfinite(v) for v in st), int((f >= 0.9).sum())
                if arm == CTRL[1]:
                    pair = '(control)'
                else:
                    c = np.array([fnum(C[(task, CTRL[1], s)]['return_norm']) for s in SEEDS])
                    d = f - c
                    lo, hi = np.percentile(d[rng.integers(0, 5, (10000, 5))].mean(1), [2.5, 97.5])
                    pair = f'{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], {int((d > 0).sum())}/5'
                    key = f"{req.lower()}:{task}:{lab.replace(' ', '').replace('.', 'p')}"
                    vals.update({f'{key}:d': f'{d.mean():+.3f}', f'{key}:lo': f'{lo:+.3f}', f'{key}:hi': f'{hi:+.3f}',
                                 f'{key}:mean': f'{f.mean():.3f}', f'{key}:reach': str(nreach), f'{key}:final09': str(nfin)})
                md.append(f"| {task} | {lab} | {', '.join(f'{v:.3f}' for v in f)} | {f.mean():.3f} | {pair} | {nreach}/5 | {cross} | {nfin}/5 |")
                for s, r in zip(SEEDS, rs):
                    rows.append(dict(request=req, task=task, setting=lab, seed=s, run_id=r['run_id'], return_norm=r['return_norm'],
                                     steps_to_09=r['steps_to_09'], agent_steps=r['agent_steps'], train_seconds=r['train_seconds']))
        if req == 'R90':
            md += ['', '| task | T | epochs (= updates) | interactions per update | critic minibatch | actual interactions (median) | '
                   'training hours (median; evaluation excluded) | GPUs |', '|:-|-:|-:|-:|-:|-:|-:|:-|']
            for task in TASKS:
                for lab, arm, T in [('T 32', CTRL[1], 32), ('T 16', arms['T 16'], 16), ('T 64', arms['T 64'], 64)]:
                    src = C if arm == CTRL[1] else S
                    rs = [src.get((task, arm, s)) for s in SEEDS]
                    if any(r is None for r in rs):
                        continue
                    ep = []
                    for r in rs:
                        b = os.path.join(RESULTS, r['run_id'], 'results', 'budget.json')
                        ep.append(json.load(open(b)).get('epochs') if os.path.exists(b) else None)
                    epochs = sorted({e for e in ep if e is not None})
                    md.append(f"| {task} | {T} | {', '.join(map(str, epochs)) or '-'} | {64 * T} | {64 * T // 4} | "
                              f"{int(np.median([fnum(r['agent_steps']) for r in rs])):,} | {np.median([fnum(r['train_seconds']) for r in rs]) / 3600:.2f} | "
                              f"{', '.join(sorted({gpu(r['run_id']) for r in rs}))} |")
        md.append('')
    md.append('Hardware: the control and the new runs ran on Baobab cluster GPUs (Turing / Ampere; new Ant runs packed in pilots, new '
              'SNU runs as ordinary jobs); timings are not on a fixed GPU and are not time-matched.')
    open(os.path.join(table.TABLES, 'r89_90.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r89_90_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r89_90_report.py (writer R89 / R90); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    with open(os.path.join(table.DATA, 'r89_90.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
