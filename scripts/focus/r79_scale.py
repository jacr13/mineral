"""Writer R79: R45's PPO-at-scale runs (p9scale, N 1024 / 4096, discriminator GP and transport rewards) read at the common
available RTX 3090 training time of the current 64-environment FOCUS default (f_fix_win1__anneal), seeds 100-500.

usage (from the code-adv checkout): python scripts/focus/r79_scale.py [--with-w1]

Time axis (training only, evaluation excluded, RTX 3090):
- PPO runs: hours = agent steps / SCALE_RATE_3090[(task, reward, ppo, N)] (make_task_files.py; R45's calibration).
- the default: timematched_default.py's calibration (hours = t5 x train_seconds / train_seconds at s5, from the default's
  p3time timing run on a 3090), verified profiles only (periodic evaluations bracketing s5); T1 = the earliest end of these.
Common cutoff per task: Tc = min(T1, the earliest end of every PPO run of the task on this axis); no extrapolation. Scores
at Tc: each run's periodic deterministic evaluations (return / the expert's 128-episode mean) interpolated linearly on its
hours axis (the default's curve ends with its final protocol score at its final step). Reported per seed with means,
bootstrap intervals and the paired difference to the default by seed. Final protocol scores (128 deterministic episodes at
each run's own budget end: Ant / Humanoid T, SNU 4T for PPO) are reported separately and are not time-matched.
Reproduction check: R45's at-T reading (p9scale_axis.py: the last evaluation at or before T, FOCUS-T's 3090 hours) is
recomputed and compared with the stored \\fv{p9scale:<task>:<arm>:atT} values.
--with-w1 adds R79's new arm sc_w1_mpo_n4096 (p32ppow1) once its runs exist.
Writes results/tables/r79_scale.md, r79_scale_values.tex and results/data/r79_scale.tsv.
"""
import argparse, csv, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOCUS = os.path.abspath(os.path.join(HERE, '../../..'))
sys.path.insert(0, HERE)
import table  # noqa: E402
import timematched as TM  # noqa: E402
import timematched_default as TD  # noqa: E402
from make_task_files import SCALE_RATE_3090, SCALE_T1_HOURS, SCALE_T_HOURS  # noqa: E402

RESULTS = os.path.expanduser('~/docker/cluster-supervisor/results')
TASKS = ['ant', 'humanoid', 'snu_humanoid']
SEEDS = (100, 200, 300, 400, 500)
DEFAULT = 'f_fix_win1__anneal'


def ppo_runs(batches):
    out = {}
    for r in csv.DictReader(open(os.path.join(table.DATA, 'manifest.tsv')), delimiter='\t'):
        if r['batch'] in batches and r['task'] in TASKS and int(r['seed']) in SEEDS:
            out[(r['task'], r['arm'], int(r['seed']))] = r['run_id']
    return out


def ppo_curve(task, arm, rid):
    rew, ppo, n = re.fullmatch(r'sc_(gp|ot|w1)_(mpo|amp)_n(\d+)', arm).groups()
    rate = SCALE_RATE_3090[(task, rew, ppo, int(n))]
    cur = [json.loads(l) for l in open(os.path.join(RESULTS, rid, 'results', 'eval_curve.jsonl'))]
    b = json.load(open(os.path.join(RESULTS, rid, 'results', 'budget.json')))
    s = json.load(open(os.path.join(RESULTS, rid, 'results', 'scores.json')))
    steps = np.array([c['agent_steps'] for c in cur], float)
    score = np.array([table.norm(task, c['mean_return']) for c in cur])
    fin = table.norm(task, float(np.mean(s['eval_scores/episode_rewards'])))
    return dict(hours=steps / rate / 3600, steps=steps, score=score, end=b['max_agent_steps'] / rate / 3600,
                final=fin, rate=rate, budget=b['max_agent_steps'], reached=b['reached_budget'])


def stored_atT():
    p = os.path.join(table.TABLES, 'p9scale_axis_values.tex')
    out = {}
    for m in re.finditer(r'fv@p9scale:([a-z_]+):(sc_[a-z0-9_]+):atT\\endcsname\{([0-9.\-]+)\}', open(p).read()):
        out[(m.group(1), m.group(2))] = float(m.group(3))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--with-w1', action='store_true')
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    runs = ppo_runs({'p9scale'} | ({'p32ppow1'} if a.with_w1 else set()))
    dflt = TD.load_default()
    tim = {(r['task'], r['arm']): (float(r['agent_steps']), float(r['train_seconds'])) for r in TM.rows('timing_p3time.tsv')}
    stored = stored_atT()
    vals, rows = {}, []
    md = ['## R79: PPO at scale (R45 p9scale) at the common RTX 3090 time of the 64-environment single-state default', '',
          'Return / expert. Time = RTX 3090 training hours, evaluation excluded (PPO: R45 step-rate calibration; default: '
          'p3time timing run). Tc = min(T1, earliest PPO run end); scores interpolated on each run\'s periodic evaluations at Tc, '
          'no extrapolation. Final protocol scores are at each run\'s own budget end and are not time-matched.', '']
    for task in TASKS:
        s5 = tim[(task, DEFAULT)][0]
        prof = {s: r for s, r in dflt[task].items() if s in SEEDS and TD.bracketed(r, s5)}
        excl = sorted(s for s in dflt[task] if s in SEEDS and s not in prof)
        dh = {s: TM.hours(r, tim[(task, DEFAULT)]) for s, r in prof.items()}
        T1_5 = min(h[-1] for h in dh.values())
        cells = {}
        for (t, arm, seed), rid in runs.items():
            if t == task:
                cells.setdefault(arm, {})[seed] = ppo_curve(task, arm, rid)
        ppo_end = min(c['end'] for arm in cells.values() for c in arm.values())
        Tc = min(T1_5, ppo_end)
        lim = 'T1 (default, seeds 100-500)' if Tc == T1_5 else 'earliest PPO run end'
        md += [f'### {table.TASK_NAMES.get(task, task)}: Tc = {Tc:.3f} h ({lim}); T1 over seeds 100-500 = {T1_5:.3f} h '
               f'(paper T1 over ten seeds {SCALE_T1_HOURS[task]:.2f} h); T (FOCUS-T) = {SCALE_T_HOURS[task]:.2f} h; '
               f'earliest PPO end {ppo_end:.3f} h' + (f'; default profiles excluded (not bracketing s5): {excl}' if excl else ''), '',
               '| arm | steps at Tc | score at Tc per seed (100-500) | mean [95 % CI] | paired vs default [95 % CI], wins | '
               'final protocol score (own budget end) per seed | mean final | budget end (3090 h) |',
               '|:-|-:|:-|:-|:-|:-|-:|-:|']
        dsc = {s: float(np.interp(Tc, dh[s], prof[s][1])) for s in prof}
        dsteps = np.median([np.interp(Tc, dh[s], prof[s][0]) for s in prof])
        dfin = {s: float(r[1][-1]) for s, r in dflt[task].items() if s in SEEDS}
        m, lo, hi = TM.ci(list(dsc.values()))
        md.append(f"| default f_fix_win1__anneal, N 64 | {dsteps / 1e6:.1f} M (median) | {', '.join(f'{dsc.get(s, float('nan')):.3f}' for s in SEEDS)} | "
                  f"{m:.3f} [{lo:.3f}, {hi:.3f}] | - | {', '.join(f'{dfin[s]:.3f}' for s in SEEDS)} | {np.mean(list(dfin.values())):.3f} | "
                  f"{np.mean([h[-1] for h in dh.values()]):.2f} (mean) |")
        vals.update({f'r79:{task}:Tc': f'{Tc:.2f}', f'r79:{task}:T1five': f'{T1_5:.2f}', f'r79:{task}:default:atTc': f'{m:.3f}',
                     f'r79:{task}:default:steps': f'{dsteps / 1e6:.0f}'})
        for s in SEEDS:
            rows.append(dict(task=task, arm=DEFAULT, seed=s, quantity='atTc', value=dsc.get(s, float('nan'))))
            rows.append(dict(task=task, arm=DEFAULT, seed=s, quantity='final', value=dfin.get(s, float('nan'))))
        for arm in sorted(cells, key=lambda x: (x.split('_')[1], -int(x.split('_n')[-1]))):
            c = cells[arm]
            sc = {s: float(np.interp(Tc, np.r_[0.0, c[s]['hours']], np.r_[c[s]['score'][0], c[s]['score']])) for s in c}
            fin = {s: c[s]['final'] for s in c}
            m, lo, hi = TM.ci(list(sc.values()))
            common = [s for s in SEEDS if s in sc and s in dsc]
            d = np.array([sc[s] - dsc[s] for s in common])
            bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            plo, phi = np.percentile(bs, [2.5, 97.5])
            rate = next(iter(c.values()))['rate']
            md.append(f"| {arm} | {Tc * 3600 * rate / 1e6:.0f} M | {', '.join(f'{sc.get(s, float('nan')):.3f}' for s in SEEDS)} | "
                      f"{m:.3f} [{lo:.3f}, {hi:.3f}] | {d.mean():+.3f} [{plo:+.3f}, {phi:+.3f}], {int((d > 0).sum())}/{len(d)} | "
                      f"{', '.join(f'{fin.get(s, float('nan')):.3f}' for s in SEEDS)} | {np.mean(list(fin.values())):.3f} | "
                      f"{np.mean([x['end'] for x in c.values()]):.2f} |")
            vals.update({f'r79:{task}:{arm}:atTc': f'{m:.3f}', f'r79:{task}:{arm}:atTclo': f'{lo:.3f}', f'r79:{task}:{arm}:atTchi': f'{hi:.3f}',
                         f'r79:{task}:{arm}:dvsdefault': f'{d.mean():+.3f}', f'r79:{task}:{arm}:wins': f'{int((d > 0).sum())}',
                         f'r79:{task}:{arm}:final': f'{np.mean(list(fin.values())):.3f}', f'r79:{task}:{arm}:stepsTc': f'{Tc * 3600 * rate / 1e6:.0f}'})
            for s in c:
                rows += [dict(task=task, arm=arm, seed=s, quantity='atTc', value=sc[s]), dict(task=task, arm=arm, seed=s, quantity='final', value=fin[s])]
        # interaction-matched (writer R79): the default trains 10 M (Ant) / 15 M (Humanoid, SNU) steps; PPO's periodic
        # evaluations start above that, so PPO is read at its first evaluation after step 0 (no interpolation down to the
        # default's budget), next to the default's final score
        dbud = int(np.median([r[0][-1] for r in prof.values()]))
        md += ['', f'Interaction-matched (separate from the time-matched reading above): the default\'s budget is {dbud / 1e6:.0f} M steps; '
               'each PPO arm at its first periodic evaluation (more steps than the default\'s whole budget; PPO is not evaluated earlier).', '',
               '| arm | steps | score per seed | mean |', '|:-|-:|:-|-:|',
               f"| default (final protocol score) | {dbud / 1e6:.0f} M | {', '.join(f'{dfin[s]:.3f}' for s in SEEDS)} | {np.mean(list(dfin.values())):.3f} |"]
        for arm in sorted(cells, key=lambda x: (x.split('_')[1], -int(x.split('_n')[-1]))):
            c = cells[arm]
            fe = {s: (c[s]['steps'][1], c[s]['score'][1]) for s in c if len(c[s]['steps']) > 1}
            st1 = int(np.median([v[0] for v in fe.values()]))
            md.append(f"| {arm} | {st1 / 1e6:.0f} M | {', '.join(f'{fe[s][1]:.3f}' if s in fe else '-' for s in SEEDS)} | "
                      f"{np.mean([v[1] for v in fe.values()]):.3f} |")
            vals[f'r79:{task}:{arm}:first'] = f'{np.mean([v[1] for v in fe.values()]):.3f}'
            vals[f'r79:{task}:{arm}:firststeps'] = f'{st1 / 1e6:.0f}'
        # reproduction of R45's at-T reading
        md += ['', '| reproduction of R45 at T (last evaluation at or before T) | recomputed | stored p9scale_axis (2 decimals) | match (within rounding) |', '|:-|-:|-:|:-|']
        for arm, c in sorted(cells.items()):
            if arm.startswith('sc_w1'):
                continue
            T = SCALE_T_HOURS[task]
            x = np.mean([[sc for sc, h in zip(v['score'], v['hours']) if h <= T + 1e-9][-1] for v in c.values()])
            st = stored.get((task, arm))
            md.append(f"| {arm} | {x:.3f} | {'-' if st is None else f'{st:.3f}'} | {'yes' if st is not None and abs(x - st) <= 0.0051 else 'NO'} |")  # stored values have two decimals
        md.append('')
    open(os.path.join(table.TABLES, 'r79_scale.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r79_scale_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r79_scale.py (writer R79); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    with open(os.path.join(table.DATA, 'r79_scale.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=['task', 'arm', 'seed', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
