"""Small macro sets of the writer's R37 (6 Dec 2026), from the snapshots and table.py's constants (no new runs).

usage: python scripts/focus/r37_macros.py

Writes results/tables/r37_values.tex:
  (4) the main arm on the five seeds of p7ablate (100-500), from its p3main runs, as p7ablate cells with table.py's
      fields and formats: \\fv{p7ablate:<task>:f_fix_ot__anneal:<mean|lo|hi|iqm|median|fail|n|step|min>};
  (7) the reference returns used to normalise (table.REFERENCE: the expert's 128-episode pool mean), the mean return
      of the eight demonstrations used for training (table.EXPERT), CartPole Swing-Up's random-policy return and the
      SNU Humanoid ratio of the two: \\fv{ref:<task>:return}, \\fv{ref:<task>:demo8}, \\fv{ref:cartpoleswingup:random},
      \\fv{ref:snu_humanoid:ratio};
  (9) per cell of the first-order adversarial batches (p8adv, p8advtune, p8advhard, p8adv2, p8advx, p8adv3, p8adv3x,
      p8adv4, p8adv4st, the ones that exist), the
      runs that reached 0.9 of the expert at a periodic evaluation but ended below 0.5 (collapsed), and the runs ending
      below 0.5: \\fv{<batch>:<task>:<arm>:collapsed}, \\fv{<batch>:<task>:<arm>:below} (counts) and :runs;
  (R40 addendum 3) the hardened-variant tuning runs: \\fv{p8advhard:<task>:<arm>:s<seed>} and :mean.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table  # noqa: E402

MAIN = 'f_fix_ot__anneal'
ADV_BATCHES = ['p8adv', 'p8advtune', 'p8advhard', 'p8adv2', 'p8advx', 'p8adv3', 'p8adv3x', 'p8adv4', 'p8adv4st', 'p8adv5', 'p8adv5x', 'p8adv5xst', 'p9gn', 'p9gnst']


def snapshot(batch):
    path = os.path.join(table.DATA, f'snapshot_{batch}.tsv')
    return table.read_tsv(path) if os.path.exists(path) else []


def main():
    vals = {}
    # (4) the main arm on p7ablate's seeds
    p7 = snapshot('p7ablate')
    p3 = snapshot('p3main')
    # writer R42 (also): the unreported normalisation variants (dnorm) as p7ablate rows too, from their p3main runs
    for arm_ in (MAIN, 'f_fix_ab_dnorm__anneal', 'f_fix_ab_l2_exp_dnorm__anneal'):
      for t in sorted({r['task'] for r in p7}):
          seeds = sorted({int(r['seed']) for r in p7 if r['task'] == t})
          latest = {}
          for r in p3:
              if r['task'] == t and r['arm'] == arm_ and int(r['seed']) in seeds:
                  latest[int(r['seed'])] = r
          ok = [r for r in latest.values() if int(r['reached']) and int(r['deterministic']) and int(r['episodes']) == 128]
          if len(ok) != len(seeds):
              print(f'{t} {arm_}: {len(ok)} of {len(seeds)} runs usable; cell skipped')
              continue
          v = np.array([table.score(r) for r in ok])
          lo, hi = table.bootstrap_ci(v)
          st = dict(mean=v.mean(), lo=lo, hi=hi, iqm=table.iqm(v), median=float(np.median(v)),
                    fail=float((v < 0.5).mean()), n=len(ok), step=min(int(r['agent_steps']) for r in ok), min=float(v.min()))
          for k in ('mean', 'lo', 'hi', 'iqm', 'median', 'fail', 'n', 'step', 'min'):
              val = (f'{st[k]:.3f}' if k not in ('n', 'step', 'fail') else
                     f'{st[k]}' if k == 'n' else f'{st[k] / 1e6:.1f}M' if k == 'step' else f'{st[k]:.0%}'.replace('%', '\\%'))
              vals[f'p7ablate:{t}:{arm_}:{k}'] = val
          print(f'p7ablate {arm_} {t}: seeds {seeds} mean {st["mean"]:.3f}')
    # (7) reference returns
    for t, r in table.REFERENCE.items():
        vals[f'ref:{t}:return'] = f'{r:.1f}'
    for t, r in table.EXPERT.items():
        vals[f'ref:{t}:demo8'] = f'{r:.1f}'
    for t, r in table.RANDOM.items():
        vals[f'ref:{t}:random'] = f'{r:.1f}'
    vals['ref:snu_humanoid:ratio'] = f'{table.EXPERT["snu_humanoid"] / table.REFERENCE["snu_humanoid"]:.3f}'
    # (9) collapse diagnostic of the adversarial runs
    for b in ADV_BATCHES:
        cells = {}
        for r in snapshot(b):
            cells.setdefault((r['task'], r['arm']), {})[r['seed']] = r  # latest launch per seed
        for (t, arm), runs in sorted(cells.items()):
            below = [r for r in runs.values() if table.score(r) < 0.5]
            coll = [r for r in below if str(r.get('steps_to_09', '')) not in ('', 'nan')]
            vals[f'{b}:{t}:{arm}:collapsed'] = str(len(coll))
            vals[f'{b}:{t}:{arm}:below'] = str(len(below))
            vals[f'{b}:{t}:{arm}:runs'] = str(len(runs))
            if below:
                print(f'{b} {t} {arm}: {len(below)} of {len(runs)} below 0.5, {len(coll)} of them reached 0.9 first')
    # R40 addendum (3): the tuning runs of the four hardened variants (p8advhard), per variant and task: each tuning
    # seed's score, the mean and the runs below 0.5 (appendix table of the selection)
    for r in snapshot('p8advhard'):
        vals[f"p8advhard:{r['task']}:{r['arm']}:s{r['seed']}"] = f"{table.score(r):.3f}"
    cells = {}
    for r in snapshot('p8advhard'):
        cells.setdefault((r['task'], r['arm']), []).append(table.score(r))
    for (t, arm), v in cells.items():
        vals[f'p8advhard:{t}:{arm}:mean'] = f'{np.mean(v):.3f}'
    with open(os.path.join(table.TABLES, 'r37_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r37_macros.py; one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print(f'{len(vals)} macros')


if __name__ == '__main__':
    main()
