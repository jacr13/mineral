"""Writer R61 (with R56): FOCUS with the reward on single states (W = 1, K = 8) against the 32-state window (W = 32, K = 8,
fpaper) on the three muscle bodies, from the replays of each run's final policy (64 deterministic episodes from the task's
starts, dns_walk_replay.py), as R47.

usage: python scripts/focus/r61_table.py

290 muscles: W = 1 runs walk_w1k8_s<100-1000> (results/data/bodies_runs.tsv / bodies_replays.tsv), W = 32 = R47's walk_fpaper_s<seed>
(r47_runs.tsv / r47_replays.tsv; files from the supervisor copy or results/data/r47_cache); expert = R45 (2) (r45w_values.tex).
356 / 416 muscles: m<356|416>_w1k8_s<100-500> against m<356|416>_fpaper_s<seed> (bodies indices), each body's own expert.
Per seed: distance, speed and gait period / expert, share of full 10 s episodes, task return / expert (deterministic), R47's
behaviour rule (fixed before reading), and the timing error |period / expert period - 1|. Per body: means [95 % bootstrap
interval over seeds], walking count, and W = 1 - W = 32 paired by seed (mean [95 % paired bootstrap interval], seeds where
W = 1 is higher); for timing, the paired difference of the errors and the number of seeds where each window is closer.
Missing periods (no gait found) are counted, not imputed; pairs need both periods.
Writes results/tables/r61.md and r61_values.tex (\\fv{r61:<m290|m356|m416>:<w1|w32>:<field>}, \\fv{r61:<body>:d:<field>[_lo|_hi]},
\\fv{r61:<body>:closer:<w1|w32>}).
"""
import csv
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bodies_table as BT  # noqa: E402

DATA, TABLES, RESULTS = BT.DATA, BT.TABLES, BT.RESULTS
FIELDS = ('dist', 'speed', 'period', 'full', 'ret', 'perr')


def idx(fname, col):
    out = {}
    for r in csv.DictReader(open(os.path.join(DATA, fname)), delimiter='\t'):
        if r.get(col):
            out[r['name']] = r[col]  # latest row wins
    return out


def file_of(rid, name):
    for base in (os.path.join(RESULTS, rid, 'results'), os.path.join(DATA, 'bodies_cache', rid, 'results'),
                 os.path.join(DATA, 'r47_cache', rid, 'results')):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return p
    return None


def per_seed(train, replay, name, E):
    if name not in train or name not in replay:
        return None
    p, s = file_of(replay[name], 'replay.json'), file_of(train[name], 'scores.json')
    if not (p and s):
        return None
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
    pr = period / E['period'] if np.isfinite(period) else float('nan')
    return dict(dist=dist / E['dist'], speed=abs(d['speed_2nd_half']) / E['speed'], period=pr, full=d['full_frac'],
                ret=ret / E['det'], perr=abs(pr - 1) if np.isfinite(pr) else float('nan'), beh=beh)


def r45_expert():
    E = {}
    for line in open(os.path.join(TABLES, 'r45w_values.tex')):
        m = re.search(r'fv@r45w:expert:(\w+)\\endcsname\{([^}]*)\}', line)
        if m:
            E[m.group(1)] = float(m.group(2))
    E['speed'] = abs(E['speed'])
    return E


def main():
    rng = np.random.default_rng(0)
    btrain, brep = idx('bodies_runs.tsv', 'train_run'), idx('bodies_replays.tsv', 'replay_run')
    rtrain, rrep = idx('r47_runs.tsv', 'train_run'), idx('r47_replays.tsv', 'replay_run')
    setups = {
        'm290': ('290 muscles (R47 task)', r45_expert(), list(range(100, 1001, 100)),
                 lambda s: per_seed(btrain, brep, f'walk_w1k8_s{s}', E290), lambda s: per_seed(rtrain, rrep, f'walk_fpaper_s{s}', E290)),
    }
    E290 = setups['m290'][1]
    for tag, (body, label) in BT.BODIES.items():
        E = BT.expert(body)
        setups[tag] = (label, E, [100, 200, 300, 400, 500],
                       (lambda t, EE: (lambda s: per_seed(btrain, brep, f'{t}_w1k8_s{s}', EE)))(tag, E),
                       (lambda t, EE: (lambda s: per_seed(btrain, brep, f'{t}_fpaper_s{s}', EE)))(tag, E))
    vals = {}
    md = ['## R61 / R56: single states (W = 1) against the 32-state window (W = 32), K = 8, on three muscle bodies', '',
          'Per body against its own expert; 64 deterministic replay episodes per seed from the task\'s starts. Mean [95 % '
          'bootstrap interval over seeds]. Timing error = |period / expert period - 1|. Return: the walking task reward / the '
          'expert\'s (never seen by the imitators).', '',
          '| body | window | seeds | distance | speed | period | full episodes | task return | timing error | behaviour |',
          '|:-|:-|-:|-:|-:|-:|-:|-:|-:|:-|']
    pairs_md = ['', '### W = 1 - W = 32, paired by seed (mean [95 % paired bootstrap interval] · seeds where W = 1 is higher)', '',
                '| body | pairs | distance | speed | period | full episodes | task return | timing error (W1 - W32) | closer: W1 / W32 / tie |',
                '|:-|-:|-:|-:|-:|-:|-:|-:|:-|']
    seeds_md = ['', '### Per seed (W = 1 / W = 32): distance, period / expert, behaviour', '']
    for tag, (label, E, seeds, f1, f32) in setups.items():
        P = {'w1': {s: f1(s) for s in seeds}, 'w32': {s: f32(s) for s in seeds}}
        for w in ('w1', 'w32'):
            per = [q for q in P[w].values() if q is not None]
            if len(per) < len(seeds):
                md.append(f'| {label} | {w} | {len(per)} of {len(seeds)} | (waiting for runs / replays) | | | | | | |')
                continue
            cells = {}
            for k in FIELDS:
                x = [q[k] for q in per if np.isfinite(q[k])]
                m = float(np.mean(x)) if x else float('nan')
                lo, hi = BT.boot(x, rng)
                cells[k] = (m, lo, hi, len(x))
                for sfx, v in (('', m), ('_lo', lo), ('_hi', hi)):
                    vals[f'r61:{tag}:{w}:{k}{sfx}'] = f'{v:.2f}' if np.isfinite(v) else '--'
            counts = {b: sum(q['beh'] == b for q in per) for b in ('walks', 'falls', 'stands', 'moves')}
            vals.update({f'r61:{tag}:{w}:{b}': str(c) for b, c in counts.items()})
            vals[f'r61:{tag}:{w}:n'] = str(len(per))
            vals[f'r61:{tag}:{w}:missingperiod'] = str(sum(not np.isfinite(q['period']) for q in per))
            fmt = lambda k: (f'{cells[k][0]:.2f} [{cells[k][1]:.2f}, {cells[k][2]:.2f}]' if np.isfinite(cells[k][0]) else '--') + (  # noqa: E731
                f' (n={cells[k][3]})' if cells[k][3] < len(per) else '')
            beh = ', '.join(f'{b} {c}' for b, c in counts.items() if c)
            md.append(f"| {label} | {'W = 1' if w == 'w1' else 'W = 32'} | {len(per)} | {fmt('dist')} | {fmt('speed')} | {fmt('period')} | "
                      f"{fmt('full')} | {fmt('ret')} | {fmt('perr')} | {beh} |")
        if all(q is not None for w in P for q in P[w].values()):
            cells = []
            for k in FIELDS:
                d = np.array([P['w1'][s][k] - P['w32'][s][k] for s in seeds
                              if np.isfinite(P['w1'][s][k]) and np.isfinite(P['w32'][s][k])])
                if len(d) < 2:
                    cells.append(f'n={len(d)}')
                    continue
                lo, hi = BT.boot(d, rng)
                cells.append(f'{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] · {int((d > 0).sum())}/{len(d)}')
                vals.update({f'r61:{tag}:d:{k}': f'{d.mean():+.2f}', f'r61:{tag}:d:{k}_lo': f'{lo:+.2f}', f'r61:{tag}:d:{k}_hi': f'{hi:+.2f}'})
            valid = [s for s in seeds if np.isfinite(P['w1'][s]['perr']) and np.isfinite(P['w32'][s]['perr'])]
            c1 = sum(P['w1'][s]['perr'] < P['w32'][s]['perr'] for s in valid)
            c32 = sum(P['w1'][s]['perr'] > P['w32'][s]['perr'] for s in valid)
            vals.update({f'r61:{tag}:closer:w1': str(c1), f'r61:{tag}:closer:w32': str(c32), f'r61:{tag}:validpairs': str(len(valid))})
            pairs_md.append(f'| {label} | {len(valid)} of {len(seeds)} | ' + ' | '.join(cells[:5]) + f' | {cells[5]} | '
                            f'{c1} / {c32} / {len(valid) - c1 - c32} |')
            seeds_md.append(f'- {label}: ' + '; '.join(
                f"{s}: {P['w1'][s]['dist']:.2f} / {P['w32'][s]['dist']:.2f}, {P['w1'][s]['period']:.2f} / {P['w32'][s]['period']:.2f}, "
                f"{P['w1'][s]['beh']} / {P['w32'][s]['beh']}" for s in seeds))
    out = md + pairs_md + seeds_md + ['']
    open(os.path.join(TABLES, 'r61.md'), 'w').write('\n'.join(out))
    with open(os.path.join(TABLES, 'r61_values.tex'), 'w') as fh:
        fh.write('% generated by scripts/focus/r61_table.py (focus-dns; writer R61 / R56); one definition per number\n')
        fh.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            fh.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(out))
    print(f'{len(vals)} macros')


if __name__ == '__main__':
    main()
