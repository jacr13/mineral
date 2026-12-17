"""Writer R47 (2): the walking task in DiffNeuSim at the paper's standard (ten reported seeds per method, five for the
constant-reward control), from the replays of each run's final policy (dns_walk_replay.py, 64 deterministic episodes from
the task's starts) and the run's final protocol evaluation.

usage: python scripts/focus/r47_table.py

Index: results/data/r47_runs.tsv (training runs; the latest row of a name wins, relaunches included) and
results/data/r47_replays.tsv (replay runs). Expert values: the R45 (2) macros (results/tables/r45w_values.tex: the
expert's 128 rollouts, deterministic). Per seed: distance / expert, speed / expert, gait period / expert, share of
episodes lasting the whole 1,000 steps, the behaviour by the R39 rule (fixed before reading: falls = under half the
episodes last the whole episode; stands = distance under 0.3 m; walks like the expert = distance at least 0.75 of the
expert's and period within 25 % of it; otherwise moves), and the final deterministic task return / the expert's.
Per arm: mean and 95 % bootstrap interval over seeds (10 000 resamples), and the behaviour counts.

Writes results/tables/r47.md and results/tables/r47_values.tex: \\fv{r47:<arm>:<field>} with fields dist, speed,
period, full, ret (each also _lo / _hi), walks, falls, stands, moves, n; \\fv{r47:expert:<dist|speed|period>}.
Arms: fpaper (FOCUS, transport reward), advsn (FOCUS, spectral-norm discriminator), alive (constant reward), ildsapo
(ILD, its base kept on the tuning seeds), lwail, opolo. A row is written only when all its seeds have a replay.
"""
import csv
import json
import os
import re

import numpy as np

FOCUS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
RESULTS = os.path.expanduser('~/docker/cluster-supervisor/results')
DATA = os.path.join(FOCUS, 'results/data')
TABLES = os.path.join(FOCUS, 'results/tables')
ARMS = [('fpaper', 'FOCUS, transport reward', 10), ('advsn', 'FOCUS, spectral-norm discriminator', 10),
        ('ildsapo', 'ILD (windows)', 10), ('lwail', 'LWAIL', 10), ('opolo', 'OPOLO', 10),
        ('alive', 'constant reward (control)', 5)]
REPORTED = {100, 200, 300, 400, 500, 600, 700, 800, 900, 1000}


def expert():
    E = {}
    for line in open(os.path.join(TABLES, 'r45w_values.tex')):
        m = re.search(r'fv@r45w:expert:(\w+)\\endcsname\{([^}]*)\}', line)
        if m:
            E[m.group(1)] = float(m.group(2))
    return E


def local(run_id, name):
    """A run's result file: the supervisor's local copy, else the small files kept in results/data/r47_cache (the
    local copies of finished runs are released to save disk)."""
    p = os.path.join(RESULTS, run_id, 'results', name)
    return p if os.path.exists(p) else os.path.join(DATA, 'r47_cache', run_id, 'results', name)


def boot(x, rng, n=10000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float('nan'), float('nan')
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    E = expert()
    train = {}
    for r in csv.DictReader(open(os.path.join(DATA, 'r47_runs.tsv')), delimiter='\t'):
        train[r['name']] = r  # latest row wins
    replay = {r['name']: r['replay_run'] for r in csv.DictReader(open(os.path.join(DATA, 'r47_replays.tsv')), delimiter='\t')}
    rng = np.random.default_rng(0)
    vals = {f'r47:expert:{k}': f'{E[k]:.2f}' for k in ('dist', 'speed', 'period')}
    md = ['## R47: walking in DiffNeuSim, ten reported seeds per method', '',
          f"Expert: {E['dist']:.2f} m in 10 s, {E['speed']:.2f} m/s, gait period {E['period']:.2f} s (R45 (2)). Mean [95 % bootstrap "
          'interval] over seeds; 64 deterministic episodes per seed from the task\'s starts. Return: the walking task reward '
          '(speed tracking, effort, head stability), never seen by the imitators, / the expert\'s.', '',
          '| Method | seeds | distance / expert | speed / expert | period / expert | full episodes | task return / expert | behaviour |',
          '|:-|-:|-:|-:|-:|-:|-:|:-|']
    for arm, label, n_exp in ARMS:
        rows = [(n, r) for n, r in train.items() if r['arm'] == arm and int(r['seed']) in REPORTED]
        per = []
        for n, r in sorted(rows, key=lambda x: int(x[1]['seed'])):
            if n not in replay:
                continue
            p = local(replay[n], 'replay.json')
            s = local(r['train_run'], 'scores.json')
            if not (os.path.exists(p) and os.path.exists(s)):
                continue
            d = json.load(open(p))['ckpt/final.pth']['deterministic']
            ret = float(np.mean(json.load(open(s))['eval_scores/episode_rewards']))
            dist, period = d['distance_mean_m'], d['period']
            if d['full_frac'] < 0.5:
                beh = 'falls'
            elif dist < 0.3:
                beh = 'stands'
            elif dist >= 0.75 * E['dist'] and np.isfinite(period) and abs(period - E['period']) <= 0.25 * E['period']:
                beh = 'walks'
            else:
                beh = 'moves'
            per.append(dict(seed=int(r['seed']), dist=dist / E['dist'], speed=d['speed_2nd_half'] / E['speed'],
                            period=period / E['period'], full=d['full_frac'], ret=ret / E['det'], beh=beh))
        if len(per) < n_exp:
            raise SystemExit(f'{arm}: {len(per)} of {n_exp} seeds have their files (fetch them into '
                             f'results/data/r47_cache); nothing written')
        cell = {}
        for k in ('dist', 'speed', 'period', 'full', 'ret'):
            x = [p[k] for p in per if np.isfinite(p[k])]
            m = float(np.mean(x)) if x else float('nan')
            lo, hi = boot(x, rng)
            cell[k] = (m, lo, hi, len(x))
            vals[f'r47:{arm}:{k}'] = f'{m:.2f}' if np.isfinite(m) else '--'
            vals[f'r47:{arm}:{k}_lo'] = f'{lo:.2f}' if np.isfinite(lo) else '--'
            vals[f'r47:{arm}:{k}_hi'] = f'{hi:.2f}' if np.isfinite(hi) else '--'
        counts = {b: sum(p['beh'] == b for p in per) for b in ('walks', 'falls', 'stands', 'moves')}
        for b, c in counts.items():
            vals[f'r47:{arm}:{b}'] = str(c)
        vals[f'r47:{arm}:n'] = str(len(per))
        f = lambda k: (f'{cell[k][0]:.2f} [{cell[k][1]:.2f}, {cell[k][2]:.2f}]' if np.isfinite(cell[k][0]) else '--') + (  # noqa: E731
            f' (n={cell[k][3]})' if cell[k][3] < len(per) else '')
        beh = ', '.join(f'{b} {c}' for b, c in counts.items() if c)
        md.append(f"| {label} | {len(per)} | {f('dist')} | {f('speed')} | {f('period')} | {f('full')} | {f('ret')} | {beh} |")
    md.append('')
    os.makedirs(TABLES, exist_ok=True)
    open(os.path.join(TABLES, 'r47.md'), 'w').write('\n'.join(md))
    with open(os.path.join(TABLES, 'r47_values.tex'), 'w') as fh:
        fh.write('% generated by scripts/focus/r47_table.py (focus-dns); one definition per number\n')
        fh.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            fh.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))
    print(f'{len(vals)} macros')


if __name__ == '__main__':
    main()
