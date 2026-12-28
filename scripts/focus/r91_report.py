"""Writer R91: two aggregations of the same eight sampled candidates as R56 on the 416-muscle walker (focus-dns 5fa7e3f):
hard nearest of 8, g(min_k C_k) (m416_w1hard8), and the uniform mean of the 8 mapped rewards, sum_k g(C_k) / 8
(m416_w1mean8); against R56's relative soft selection over 8 (m416_w1k8), R55's single draw (m416_w1k1) and R86's
exact mean (m416_w1mean), seeds 100-500. Same structure as r86_report.py, plus the walking test at a 26 % period tolerance.

usage: python scripts/focus/r91_report.py

Per final policy: R47-protocol replay (dns_walk_replay.py, 64 deterministic episodes from the task's starts) and R47's
walking rule from bodies_table.py, unchanged: falls = under half the episodes complete 1,000 steps; stands = distance under
0.3 m; walks like the expert = distance >= 0.75 of the expert's and gait period within 25 % of it; otherwise moves.
Reported per seed: distance (m), |speed| over the second half (m/s), measurable gait period (s) and the share of episodes
with a measurable period, absolute period error relative to the expert, fraction completing ten seconds, task return
(the walking reward, never seen by the imitator, from the training run's protocol evaluation) / expert, behaviour.
Paired differences by seed against both arms (mean [95 % bootstrap over the five seed pairs], seeds where R86 is higher).
Failed seeds stay in every denominator. Writes results/tables/r91.md, r91_values.tex and results/data/r91.tsv.
"""
import csv, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bodies_table as B  # noqa: E402

SEEDS = (100, 200, 300, 400, 500)
ARMS = {'w1hard8': 'hard nearest of 8 sampled (R91)', 'w1mean8': 'uniform mean of 8 mapped rewards (R91)',
        'w1k8': 'relative soft over K = 8 draws (R56)', 'w1k1': 'single draw, K = 1 (R55 (3))',
        'w1mean': 'exact mean of the mapped K = 1 reward (R86)'}
NEW = ('w1hard8', 'w1mean8')


def records(E):
    train = {r['name']: r for r in csv.DictReader(open(os.path.join(B.DATA, 'bodies_runs.tsv')), delimiter='\t')}
    replay = {r['name']: r['replay_run'] for r in csv.DictReader(open(os.path.join(B.DATA, 'bodies_replays.tsv')), delimiter='\t')
              if r['replay_run']}
    out = {}
    for arm in ARMS:
        for s in SEEDS:
            n = f'm416_{arm}_s{s}'
            d = json.load(open(B.local(replay[n], 'replay.json')))['ckpt/final.pth']['deterministic']
            ret = float(np.mean(json.load(open(B.local(train[n]['train_run'], 'scores.json')))['eval_scores/episode_rewards']))
            dist, period = d['distance_mean_m'], d['period']
            if d['full_frac'] < 0.5:
                beh = 'falls'
            elif dist < 0.3:
                beh = 'stands'
            elif dist >= 0.75 * E['dist'] and np.isfinite(period) and abs(period - E['period']) <= 0.25 * E['period']:
                beh = 'walks'
            else:
                beh = 'moves'
            beh26 = beh if beh != 'moves' or not (dist >= 0.75 * E['dist'] and np.isfinite(period) and abs(period - E['period']) <= 0.26 * E['period']) else 'walks'
            out[(arm, s)] = dict(beh26=beh26, dist=dist, speed=abs(d['speed_2nd_half']), period=period, period_frac=d.get('period_frac', np.nan),
                                 period_err=abs(period - E['period']) / E['period'] if np.isfinite(period) else np.nan,
                                 full=d['full_frac'], ret=ret / E['det'], episodes=d['episodes'], beh=beh,
                                 train_run=train[n]['train_run'], replay_run=replay[n], commit=train[n]['commit'])
    return out


def main():
    E = B.expert('M416C-SRC')
    R = records(E)
    rng = np.random.default_rng(0)
    vals, rows = {}, []
    md = ['## R91: hard nearest of 8 and uniform mean of 8 mapped rewards on the 416-muscle walker (seeds 100-500)', '',
          f"Expert (M416C-SRC, run {E['run'][:8]}): {E['dist']:.2f} m in 10 s, {E['speed']:.2f} m/s, period {E['period']:.2f} s, "
          f"deterministic return {E['det']:.0f}. Replays: 64 deterministic episodes per final policy (R47 protocol); R47's "
          'walking rule unchanged. Return = the walking task reward (never seen by the imitators) / expert.', '',
          '| arm | seed | distance (m) | speed (m/s) | period (s) [measurable share] | abs period error / expert | full 10 s | '
          'return / expert | behaviour | train run | replay run |', '|:-|-:|-:|-:|:-|-:|-:|-:|:-|:-|:-|']
    for arm, lab in ARMS.items():
        for s in SEEDS:
            q = R[(arm, s)]
            per = f"{q['period']:.2f}" if np.isfinite(q['period']) else 'none'
            md.append(f"| {lab} | {s} | {q['dist']:.2f} | {q['speed']:.2f} | {per} [{q['period_frac']:.2f}] | "
                      f"{q['period_err']:.2f} | {q['full']:.2f} | {q['ret']:.2f} | {q['beh']} | {q['train_run'][:8]} ({q['commit']}) | {q['replay_run'][:8]} |"
                      if np.isfinite(q['period_err']) else
                      f"| {lab} | {s} | {q['dist']:.2f} | {q['speed']:.2f} | {per} [{q['period_frac']:.2f}] | - | {q['full']:.2f} | "
                      f"{q['ret']:.2f} | {q['beh']} | {q['train_run'][:8]} ({q['commit']}) | {q['replay_run'][:8]} |")
            rows.append(dict(arm=arm, seed=s, **{k: q[k] for k in ('dist', 'speed', 'period', 'period_frac', 'period_err', 'full', 'ret',
                                                                   'episodes', 'beh', 'beh26', 'train_run', 'replay_run', 'commit')}))
    md += ['', '### Primary outcome: policies passing the walking test (failed seeds in the denominator)', '',
           '| arm | walks (25 % period tolerance) | walks at 26 % | moves | stands | falls |', '|:-|-:|-:|-:|-:|-:|']
    for arm, lab in ARMS.items():
        c = {b: sum(R[(arm, s)]['beh'] == b for s in SEEDS) for b in ('walks', 'moves', 'stands', 'falls')}
        c26 = sum(R[(arm, s)]['beh26'] == 'walks' for s in SEEDS)
        md.append(f"| {lab} | {c['walks']}/5 | {c26}/5 | {c['moves']}/5 | {c['stands']}/5 | {c['falls']}/5 |")
        vals[f'r91:{arm}:walks'] = str(c['walks'])
        vals[f'r91:{arm}:walkstwentysix'] = str(c26)
    md += ['', '### Paired differences by seed (new arm minus the other arm); n/a = no measurable period', '',
           '| new arm | vs | quantity | per seed (100-500) | mean [95 % bootstrap] | seeds where the new arm is higher |', '|:-|:-|:-|:-|:-|-:|']
    for new, other in [(n, o) for n in NEW for o in ('w1k8', 'w1k1')]:
        for k, lab in (('dist', 'distance (m)'), ('speed', 'speed (m/s)'), ('period_err', 'abs period error / expert'),
                       ('full', 'full 10 s'), ('ret', 'return / expert')):
            d = np.array([R[(new, s)][k] - R[(other, s)][k] for s in SEEDS], float)
            ok = np.isfinite(d)
            lo, hi = B.boot(d[ok], rng)
            md.append(f"| {ARMS[new]} | {ARMS[other]} | {lab} | {', '.join(f'{v:+.2f}' if np.isfinite(v) else 'n/a' for v in d)} | "
                      f"{np.nanmean(d):+.2f} [{lo:+.2f}, {hi:+.2f}]{'' if ok.all() else f' (n={ok.sum()})'} | {int((d[ok] > 0).sum())}/{ok.sum()} |")
            vals.update({f'r91:{new}:{other}:{k}:d': f'{np.nanmean(d):+.2f}', f'r91:{new}:{other}:{k}:lo': f'{lo:+.2f}', f'r91:{new}:{other}:{k}:hi': f'{hi:+.2f}'})
    for arm in ARMS:
        for k in ('dist', 'speed', 'full', 'ret'):
            vals[f'r91:{arm}:{k}'] = f"{np.mean([R[(arm, s)][k] for s in SEEDS]):.2f}"
    md += ['', 'Exclusions: episodes reported per policy are listed in r91.tsv (64 deterministic each). The R91 arms draw only valid '
           'frames (R56 could draw the post-terminal frame 999 with probability 1/1000 per draw). A difference between the soft and '
           'uniform rules alone does not identify a variance mechanism.', '']
    open(os.path.join(B.TABLES, 'r91.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(B.TABLES, 'r91_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r91_report.py (writer R91); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    with open(os.path.join(B.DATA, 'r91.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
