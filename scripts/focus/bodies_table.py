"""Three-body walking table (Joao, 18-19 Dec): FOCUS (transport reward), FOCUS (spectral-norm discriminator) and the
constant-reward control on the release's three Millard bodies, measured as R47 (r47_table.py).

usage: python scripts/focus/bodies_table.py

290 muscles (M290C-SRC): R47 itself (results/tables/r47_values.tex; seeds 100-1000, the control 100-500).
356 / 416 muscles: results/data/bodies_runs.tsv (training runs) and bodies_replays.tsv (replays; the latest row of a name
wins), seeds 100-500 (control 100-300); each body against its own expert (results/data/bodies_experts.tsv, the chosen
seed's 128 rollouts, deterministic: distance as r45w_table.py, |speed| over the second half, gait period, task return).
Per seed, R47's rule (fixed before reading): falls = under half the episodes last the whole 1,000 steps; stands =
distance under 0.3 m; walks like the expert = distance at least 0.75 of the expert's and period within 25 % of it;
otherwise moves. Mean and 95 % bootstrap interval over seeds (10 000 resamples). A row is written only when all its seeds
have a replay.
Writes results/tables/bodies.md and bodies_values.tex (\\fv{bodies:<m356|m416>:<arm>:<field>}, fields as r47's, and
\\fv{bodies:<m356|m416>:expert:<dist|speed|period|det>}).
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
ARMS = [('fpaper', 'FOCUS, transport reward', 5), ('advsn', 'FOCUS, spectral-norm discriminator', 5),
        ('alive', 'constant reward (control)', 3)]
# writer R55 (3): FOCUS with the reward on single states against one random expert state (W = 1, K = 1), 416 muscles only
EXTRA_ARMS = {'m416': [('w1k1', 'FOCUS, W = 1, K = 1 (R55 (3))', 5), ('w1k8', 'FOCUS, W = 1, K = 8 (R56)', 5),
                       ('w1mean', 'FOCUS, W = 1, exact mean of the mapped K = 1 reward (R86)', 5),
                       ('w1hard8', 'FOCUS, W = 1, hard nearest of 8 (R91)', 5), ('w1mean8', 'FOCUS, W = 1, uniform mean of 8 mapped rewards (R91)', 5)]}
BODIES = {'m356': ('M356C-SRC', '356 muscles (arms, fused hands)'), 'm416': ('M416C-SRC', '416 muscles (arms, hands)')}
FIELDS = ('dist', 'speed', 'period', 'full', 'ret')


def local(run_id, name):
    p = os.path.join(RESULTS, run_id, 'results', name)
    return p if os.path.exists(p) else os.path.join(DATA, 'bodies_cache', run_id, 'results', name)


def boot(x, rng, n=10000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float('nan'), float('nan')
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def expert(body):
    row = next(r for r in csv.DictReader(open(os.path.join(DATA, 'bodies_experts.tsv')), delimiter='\t')
               if r['body'] == body and r['chosen'] == 'yes')
    cache = os.path.join(DATA, 'bodies_cache')
    rid = next(f for f in os.listdir(RESULTS) + os.listdir(cache) if f.startswith(row['run']))
    summ = os.path.join(cache, rid, 'expert_summary.json')  # the expert's values, kept when the run's copy is released
    d = os.path.join(RESULTS, rid, 'results', 'expert', 'rollouts')
    if os.path.exists(os.path.join(d, 'walk_rollouts.npz')):
        s = json.load(open(os.path.join(d, 'walk_rollouts.json')))
        z = np.load(os.path.join(d, 'walk_rollouts.npz'))
        Q, al = z['det_q'], z['det_alive']
        dist = float(np.mean([np.linalg.norm(Q[k - 1, i, :2] - Q[0, i, :2]) for i, k in enumerate(al)]))
        E = dict(det=s['det']['return_mean'], dist=dist, speed=abs(s['det']['speed_2nd_half']), period=s['det']['period'], run=rid)
        os.makedirs(os.path.dirname(summ), exist_ok=True)
        json.dump(E, open(summ, 'w'), indent=1)
        return E
    return json.load(open(summ))


def r47_rows():
    v = {}
    for line in open(os.path.join(TABLES, 'r47_values.tex')):
        m = re.search(r'fv@r47:(\w+):(\w+)\\endcsname\{([^}]*)\}', line)
        if m:
            v[(m.group(1), m.group(2))] = m.group(3)
    return v


def main():
    train = {r['name']: r for r in csv.DictReader(open(os.path.join(DATA, 'bodies_runs.tsv')), delimiter='\t')}
    replay = {}
    for r in csv.DictReader(open(os.path.join(DATA, 'bodies_replays.tsv')), delimiter='\t'):
        if r['replay_run']:
            replay[r['name']] = r['replay_run']  # latest row wins
    rng = np.random.default_rng(0)
    vals, R = {}, r47_rows()
    PER = {}
    md = ['## Walking in DiffNeuSim on three muscle bodies', '',
          'Each body against its own expert (the release\'s walking trainer on that body, the release\'s three starts; '
          '290: the release\'s expert, R47). Mean [95 % bootstrap interval] over seeds; 64 deterministic episodes per seed '
          'from the task\'s starts. Return: the walking task reward, never seen by the imitators, / that body\'s expert.', '',
          '| Body | Method | seeds | distance / expert | speed / expert | period / expert | full episodes | task return / expert | behaviour |',
          '|:-|:-|-:|-:|-:|-:|-:|-:|:-|']
    for arm, label, _ in ARMS:  # 290: R47's values
        f = lambda k: f"{R[(arm, k)]} [{R[(arm, k + '_lo')]}, {R[(arm, k + '_hi')]}]"  # noqa: E731
        beh = ', '.join(f'{b} {R[(arm, b)]}' for b in ('walks', 'falls', 'stands', 'moves') if R.get((arm, b), '0') != '0')
        md.append(f"| 290 muscles (armless), R47 | {label} | {R[(arm, 'n')]} | {f('dist')} | {f('speed')} | {f('period')} | "
                  f"{f('full')} | {f('ret')} | {beh} |")
    for tag, (body, blabel) in BODIES.items():
        E = expert(body)
        vals.update({f'bodies:{tag}:expert:{k}': f'{E[k]:.2f}' for k in ('dist', 'speed', 'period')})
        vals[f'bodies:{tag}:expert:det'] = f"{E['det']:.1f}"
        md.insert(3, f"{blabel}: expert {E['dist']:.2f} m in 10 s, {E['speed']:.2f} m/s, period {E['period']:.2f} s, "
                     f"deterministic return {E['det']:.0f} (run {E['run'][:8]}).")
        for arm, label, n_exp in ARMS + EXTRA_ARMS.get(tag, []):
            per = []
            for n, r in sorted(((n, r) for n, r in train.items() if n.startswith(f'{tag}_{arm}_s')),
                               key=lambda x: int(x[0].rsplit('_s', 1)[1])):
                if n not in replay:
                    continue
                p, s = local(replay[n], 'replay.json'), local(r['train_run'], 'scores.json')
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
                per.append(dict(seed=int(n.rsplit('_s', 1)[1]), dist=dist / E['dist'], speed=abs(d['speed_2nd_half']) / E['speed'], period=period / E['period'],
                                full=d['full_frac'], ret=ret / E['det'], beh=beh))
            if len(per) < n_exp:
                md.append(f'| {blabel} | {label} | {len(per)} of {n_exp} | (waiting for runs / replays) | | | | | |')
                continue
            cell = {}
            for k in FIELDS:
                x = [q[k] for q in per if np.isfinite(q[k])]
                m = float(np.mean(x)) if x else float('nan')
                lo, hi = boot(x, rng)
                cell[k] = (m, lo, hi, len(x))
                for sfx, v in (('', m), ('_lo', lo), ('_hi', hi)):
                    vals[f'bodies:{tag}:{arm}:{k}{sfx}'] = f'{v:.2f}' if np.isfinite(v) else '--'
            counts = {b: sum(q['beh'] == b for q in per) for b in ('walks', 'falls', 'stands', 'moves')}
            vals.update({f'bodies:{tag}:{arm}:{b}': str(c) for b, c in counts.items()})
            vals[f'bodies:{tag}:{arm}:n'] = str(len(per))
            f = lambda k: (f'{cell[k][0]:.2f} [{cell[k][1]:.2f}, {cell[k][2]:.2f}]' if np.isfinite(cell[k][0]) else '--') + (  # noqa: E731
                f' (n={cell[k][3]})' if cell[k][3] < len(per) else '')
            beh = ', '.join(f'{b} {c}' for b, c in counts.items() if c)
            md.append(f"| {blabel} | {label} | {len(per)} | {f('dist')} | {f('speed')} | {f('period')} | {f('full')} | {f('ret')} | {beh} |")
            PER[(tag, arm)] = {q['seed']: q for q in per}
    # R55 (3): seed-matched differences of W = 1, K = 1 against the 416-muscle controls
    for arm_, refs, title in (('w1k1', ('fpaper', 'advsn', 'alive'), 'R55 (3): W = 1, K = 1'),
                              ('w1k8', ('fpaper', 'w1k1'), 'R56: W = 1, K = 8')):
        if ('m416', arm_) not in PER:
            continue
        md += ['', f'### {title} against the 416-muscle runs, matched seeds (difference [95 % bootstrap '
               f'interval] · seeds where {arm_} is higher)', '', '| vs | distance | speed | period | full episodes | task return |',
               '|:-|-:|-:|-:|-:|-:|']
        for ref in refs:
            a, b = PER[('m416', arm_)], PER.get(('m416', ref), {})
            sd = sorted(set(a) & set(b))
            cells = []
            for k in FIELDS:
                d = np.array([a[s_][k] - b[s_][k] for s_ in sd if np.isfinite(a[s_][k]) and np.isfinite(b[s_][k])])
                if len(d) < 2:
                    cells.append(f'n={len(d)}')
                    continue
                lo, hi = boot(d, rng)
                cells.append(f'{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] · {int((d > 0).sum())}/{len(d)}')
                vals[f'bodies:m416:{arm_}:vs{ref}:{k}'] = f'{d.mean():+.2f}'
                vals[f'bodies:m416:{arm_}:vs{ref}:{k}_lo'] = f'{lo:+.2f}'
                vals[f'bodies:m416:{arm_}:vs{ref}:{k}_hi'] = f'{hi:+.2f}'
            md.append(f'| {ref} (seeds {", ".join(map(str, sd))}) | ' + ' | '.join(cells) + ' |')
    md.insert(3, '290 muscles: expert 12.10 m in 10 s, 1.23 m/s, period 1.02 s (R45 (2)).')
    # the experts (bodies_experts.tsv): the standing-keyframe experts (all three bodies, seeds 4-6) and the chosen ones
    ex = list(csv.DictReader(open(os.path.join(DATA, 'bodies_experts.tsv')), delimiter='\t'))
    kf = [r for r in ex if r['start'] == 'keyframe']
    stand = [r for r in kf if abs(float(r['sto_speed'])) < 0.1]
    rets = [float(r['sto_return']) for r in kf]
    vals.update({'bodies:keyframe:n': str(len(kf)), 'bodies:keyframe:stands': str(len(stand)),
                 'bodies:keyframe:maxspeed': f"{max(abs(float(r['sto_speed'])) for r in kf):.2f}",
                 'bodies:keyframe:retmin': f'{min(rets):.0f}', 'bodies:keyframe:retmax': f'{max(rets):.0f}'})
    p3 = [r for r in ex if r['start'] == 'release pose3 mapped']
    vals.update({'bodies:mapped:n': str(len(p3)),
                 'bodies:mapped:walks': str(sum(float(r['sto_full_frac']) >= 0.9 and 1.0 <= abs(float(r['sto_speed'])) <= 1.6 for r in p3)),
                 'bodies:mapped:retmin': f"{min(float(r['sto_return']) for r in p3):.0f}",
                 'bodies:mapped:retmax': f"{max(float(r['sto_return']) for r in p3):.0f}"})
    for r in ex:
        if r['chosen'] == 'yes':
            tag = {'M290C-SRC': 'm290', 'M356C-SRC': 'm356', 'M416C-SRC': 'm416'}[r['body']]
            vals.update({f'bodies:{tag}:expert:sto{k}': f"{abs(float(r[c])):{fmt}}" for k, c, fmt in
                         (('ret', 'sto_return', '.0f'), ('speed', 'sto_speed', '.2f'), ('period', 'sto_period', '.2f'))})
    md += ['', f"Experts from the standing keyframe alone (the release's walking trainer, seeds 4-6 on each body): "
               f"{len(stand)} / {len(kf)} stand still (|speed| <= {vals['bodies:keyframe:maxspeed']} m/s, sampled returns "
               f"{vals['bodies:keyframe:retmin']} to {vals['bodies:keyframe:retmax']}); with the release's starts mapped onto the "
               f"arm bodies {vals['bodies:mapped:walks']} / {len(p3)} walk (returns {vals['bodies:mapped:retmin']}-"
               f"{vals['bodies:mapped:retmax']}). Release 290 expert: sampled return 9275."]
    md.append('')
    open(os.path.join(TABLES, 'bodies.md'), 'w').write('\n'.join(md))
    with open(os.path.join(TABLES, 'bodies_values.tex'), 'w') as fh:
        fh.write('% generated by scripts/focus/bodies_table.py (focus-dns); one definition per number\n')
        fh.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            fh.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))
    print(f'{len(vals)} macros')


if __name__ == '__main__':
    main()
