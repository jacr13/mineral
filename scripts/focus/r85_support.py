"""Writer R85: independent check of R79's time support (offline, no training). p9scale (20 PPO curves per task), p32ppow1
(5 single-state PPO curves) and the 64-environment default p11window f_fix_win1__anneal (5 curves), seeds 100-500.

usage (from the code-adv checkout): python scripts/focus/r85_support.py

Time axis as R79 (RTX 3090 training hours, evaluation excluded): PPO hours = agent steps / SCALE_RATE_3090 (R45's table for
p9scale, the R79 probe for p32ppow1); default hours from its p3time timing run (timematched_default.py), verified profiles,
its curve ending with the protocol endpoint at its final step. Support of a curve = [its first, its last observed time]; PPO
curves end at their last PERIODIC evaluation (the final 128-episode evaluation at the budget end is not a curve point).
Common cutoff Tc per task = min over all 30 curves of the last observed time (every curve starts at 0); scores by linear
interpolation strictly within support. Per seed scores, median steps at Tc per arm, the limiting run, and the single-state
PPO (sc_w1_mpo_n4096) minus default paired difference with all 5^5 = 3125 ordered resamples of the five seed pairs.
Also the later cutoff T2 for the two single-state arms alone (min over their 10 curves). Final 128-episode evaluations
reported separately. Compared with R79's atTc (which used each PPO run's budget end as its end of support).
Writes results/tables/r85.md, r85_values.tex and results/data/r85.tsv.
"""
import csv, itertools, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table  # noqa: E402
import timematched as TM  # noqa: E402
import timematched_default as TD  # noqa: E402
from make_task_files import SCALE_RATE_3090  # noqa: E402

RESULTS = os.path.expanduser('~/docker/cluster-supervisor/results')
TASKS = ['ant', 'humanoid', 'snu_humanoid']
SEEDS = (100, 200, 300, 400, 500)
DEFAULT = 'f_fix_win1__anneal'
R79_TC = {'ant': 1.230, 'humanoid': 4.034, 'snu_humanoid': 3.648}  # r79_scale.md
MANUSCRIPT = {'ant': 1.150, 'humanoid': 3.831, 'snu_humanoid': 3.648}
ALL = np.array(list(itertools.product(range(5), repeat=5)))  # the 3125 ordered resamples


def ppo(task):
    out = {}
    for r in csv.DictReader(open(os.path.join(table.DATA, 'manifest.tsv')), delimiter='\t'):
        if r['batch'] in ('p9scale', 'p32ppow1') and r['task'] == task and int(r['seed']) in SEEDS:
            rew, p, n = re.fullmatch(r'sc_(gp|ot|w1)_(mpo|amp)_n(\d+)', r['arm']).groups()
            rate = SCALE_RATE_3090[(task, rew, p, int(n))]
            d = os.path.join(RESULTS, r['run_id'], 'results')
            cur = [json.loads(l) for l in open(os.path.join(d, 'eval_curve.jsonl'))]
            fin = json.load(open(os.path.join(d, 'scores.json')))
            out[(r['arm'], int(r['seed']))] = dict(
                h=np.array([c['agent_steps'] for c in cur], float) / rate / 3600, steps=np.array([c['agent_steps'] for c in cur], float),
                score=np.array([table.norm(task, c['mean_return']) for c in cur]), rid=r['run_id'],
                final=table.norm(task, float(np.mean(fin['eval_scores/episode_rewards']))))
    return out


def interp(c, T):
    assert c['h'][0] <= T + 1e-12 and T <= c['h'][-1] + 1e-12, 'outside support'
    return float(np.interp(T, c['h'], c['score'])), float(np.interp(T, c['h'], c['steps']))


def exact(d):
    m = d[ALL].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    dflt = TD.load_default()
    tim = {(r['task'], r['arm']): (float(r['agent_steps']), float(r['train_seconds'])) for r in TM.rows('timing_p3time.tsv')}
    r79 = {}
    p = os.path.join(table.TABLES, 'r79_scale_values.tex')
    for m in re.finditer(r'fv@r79:([a-z_]+):([a-z0-9_]+):atTc\\endcsname\{([0-9.\-]+)\}', open(p).read()):
        r79[(m.group(1), m.group(2))] = float(m.group(3))
    vals, rows = {}, []
    md = ['## R85: time support of R79 rechecked (p9scale, p32ppow1, default p11window; seeds 100-500)', '',
          'RTX 3090 training hours, evaluation excluded. A curve\'s support ends at its last observed point (PPO: last periodic '
          'evaluation; default: its protocol endpoint). Tc = min over all 30 curves; linear interpolation within support only. '
          'Paired single-state PPO minus default: mean [2.5, 97.5 percentiles over all 3125 ordered resamples of the 5 seed pairs].', '']
    for task in TASKS:
        s5 = tim[(task, DEFAULT)][0]
        prof = {s: r for s, r in dflt[task].items() if s in SEEDS and TD.bracketed(r, s5)}
        assert len(prof) == 5, (task, sorted(prof))
        D = {s: dict(h=TM.hours(r, tim[(task, DEFAULT)]), steps=r[0], score=r[1], final=float(r[1][-1])) for s, r in prof.items()}
        P = ppo(task)
        curves = {('default', s): c for s, c in D.items()} | {k: c for k, c in P.items()}
        assert len(curves) == 30, (task, len(curves))
        last = {k: c['h'][-1] for k, c in curves.items()}
        first = max(c['h'][0] for c in curves.values())
        lim = min(last, key=last.get)
        Tc = last[lim]
        single = {k: v for k, v in last.items() if k[0] in ('default', 'sc_w1_mpo_n4096')}
        lim2 = min(single, key=single.get)
        T2 = single[lim2]
        md += [f'### {table.TASK_NAMES.get(task, task)}: Tc = {Tc:.3f} h, limited by {lim[0]} seed {lim[1]}; manuscript {MANUSCRIPT[task]:.3f} h; '
               f'every curve starts at {first:.3f} h. Single-state arms alone: T2 = {T2:.3f} h, limited by {lim2[0]} seed {lim2[1]}.', '',
               '| arm | last observed time per seed (h) | score at Tc per seed | mean at Tc | median steps at Tc | R79 atTc (old support) | '
               'score at T2 per seed | mean at T2 | final 128-episode evaluation (mean) |',
               '|:-|:-|:-|-:|-:|-:|:-|-:|-:|']
        arms = ['default'] + sorted({k[0] for k in P}, key=lambda a: (a.split('_')[1], -int(a.split('_n')[-1])))
        at = {}
        for arm in arms:
            cs = {s: curves[(arm, s)] for s in SEEDS}
            sc = {s: interp(c, Tc) for s, c in cs.items()}
            at[arm] = np.array([sc[s][0] for s in SEEDS])
            t2 = '' if arm not in ('default', 'sc_w1_mpo_n4096') else ', '.join(f'{interp(cs[s], T2)[0]:.3f}' for s in SEEDS)
            m2 = '' if not t2 else f"{np.mean([interp(cs[s], T2)[0] for s in SEEDS]):.3f}"
            old = r79.get((task, arm if arm != 'default' else 'default'))
            md.append(f"| {arm} | {', '.join(f'{cs[s]['h'][-1]:.3f}' for s in SEEDS)} | {', '.join(f'{sc[s][0]:.3f}' for s in SEEDS)} | "
                      f"{at[arm].mean():.3f} | {np.median([sc[s][1] for s in SEEDS]) / 1e6:.1f} M | {'-' if old is None else f'{old:.3f}'} | "
                      f"{t2 or '-'} | {m2 or '-'} | {np.mean([c['final'] for c in cs.values()]):.3f} |")
            vals[f'r85:{task}:{arm}:atTc'] = f'{at[arm].mean():.3f}'
            if m2:
                vals[f'r85:{task}:{arm}:atTtwo'] = m2
            for s in SEEDS:
                rows.append(dict(task=task, arm=arm, seed=s, last_h=cs[s]['h'][-1], atTc=sc[s][0], stepsTc=sc[s][1]))
        d = at['sc_w1_mpo_n4096'] - at['default']
        m, lo, hi = exact(d)
        d2 = np.array([interp(curves[('sc_w1_mpo_n4096', s)], T2)[0] - interp(curves[('default', s)], T2)[0] for s in SEEDS])
        m2, lo2, hi2 = exact(d2)
        T79 = Tc if abs(R79_TC[task] - Tc) < 1e-3 else R79_TC[task]  # SNU: R79's cutoff was T1 = this Tc (rounded in r79_scale.md)
        cov = all(curves[(a, s)]['h'][-1] >= T79 - 1e-12 for a in ('default', 'sc_w1_mpo_n4096') for s in SEEDS)
        held = sorted({k[0] for k, v in last.items() if v < T79 - 1e-12})
        if cov:
            d3 = np.array([interp(curves[('sc_w1_mpo_n4096', s)], T79)[0] - interp(curves[('default', s)], T79)[0] for s in SEEDS])
            m3, lo3, hi3 = exact(d3)
            a3 = {a: np.mean([interp(curves[(a, s)], T79)[0] for s in SEEDS]) for a in ('default', 'sc_w1_mpo_n4096')}
            r79line = (f'At the R79 cutoff {T79:.3f} h (both single-state arms cover it on every seed): default {a3["default"]:.3f}, '
                       f'single-state PPO {a3["sc_w1_mpo_n4096"]:.3f}; per seed {", ".join(f"{v:+.3f}" for v in d3)}; mean {m3:+.3f} '
                       f'[{lo3:+.3f}, {hi3:+.3f}], wins {int((d3 > 0).sum())}/5. ')
            vals.update({f'r85:{task}:w1mdefaultRsev:d': f'{m3:+.3f}', f'r85:{task}:w1mdefaultRsev:lo': f'{lo3:+.3f}',
                         f'r85:{task}:w1mdefaultRsev:hi': f'{hi3:+.3f}'})
        else:
            r79line = f'The R79 cutoff {T79:.3f} h is not covered by every single-state curve. '
        r79line += (f'Curves ending before the R79 cutoff (their R79 atTc held the last evaluation): {", ".join(held) or "none"}.')
        md += ['', r79line]
        md += ['', f'Single-state PPO (N 4096) minus default at Tc: per seed {", ".join(f"{v:+.3f}" for v in d)}; mean {m:+.3f} [{lo:+.3f}, {hi:+.3f}], '
               f'wins {int((d > 0).sum())}/5. At T2 = {T2:.3f} h: per seed {", ".join(f"{v:+.3f}" for v in d2)}; mean {m2:+.3f} [{lo2:+.3f}, {hi2:+.3f}], '
               f'wins {int((d2 > 0).sum())}/5.', '']
        vals.update({f'r85:{task}:Tc': f'{Tc:.3f}', f'r85:{task}:Ttwo': f'{T2:.3f}', f'r85:{task}:w1mdefault:d': f'{m:+.3f}',
                     f'r85:{task}:w1mdefault:lo': f'{lo:+.3f}', f'r85:{task}:w1mdefault:hi': f'{hi:+.3f}',
                     f'r85:{task}:w1mdefault:wins': f'{int((d > 0).sum())}', f'r85:{task}:w1mdefaultTtwo:d': f'{m2:+.3f}',
                     f'r85:{task}:w1mdefaultTtwo:lo': f'{lo2:+.3f}', f'r85:{task}:w1mdefaultTtwo:hi': f'{hi2:+.3f}'})
    open(os.path.join(table.TABLES, 'r85.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r85_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r85_support.py (writer R85); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    with open(os.path.join(table.DATA, 'r85.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=['task', 'arm', 'seed', 'last_h', 'atTc', 'stepsTc'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
