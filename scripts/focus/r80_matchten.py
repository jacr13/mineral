"""Writer R80: four single-state matching rules on the same ten seeds (100-1000), clean Hopper / Ant / Humanoid / SNU Humanoid.

usage: python scripts/focus/r80_matchten.py

Rules (final policy, 128 deterministic episodes, protocol score = return / the expert's 128-episode mean, unchanged):
  one draw  (K = 1)        p13wink    f_fix_win1_k1__anneal, seeds 100-1000 (R69 (1))
  FOCUS     (K = 8, soft)  p11window  f_fix_win1__anneal, seeds 100-1000
  nearest in the full bank p11nearest f_fix_r49_a2__anneal 100-500 + p33matchten 600-1000
  exact mean of the mapped rewards  p23mean (Hopper / Ant / Humanoid) or p18cand (SNU) f_fix_win1_mean__anneal 100-500
                                    + p33matchten 600-1000
Primary: one draw minus nearest, paired by seed within each task. Secondary: exact mean minus one draw, exact mean minus
FOCUS. Per task: mean, paired mean difference [95 % bootstrap, 10 000 resamples of the task's seed pairs], wins; four-task
equal-weight difference with independent resampling within each task. Reported for the new seeds 600-1000 (replication),
the original 100-500 and all ten. No checkpoint selection (final policies only).
Writes results/tables/r80.md, r80_values.tex, results/data/r80.tsv.
"""
import csv, os

import numpy as np

FOCUS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
DATA, TABLES = os.path.join(FOCUS, 'results/data'), os.path.join(FOCUS, 'results/tables')
TASKS = ('hopper', 'ant', 'humanoid', 'snu_humanoid')
NAMES = {'hopper': 'Hopper', 'ant': 'Ant', 'humanoid': 'Humanoid', 'snu_humanoid': 'SNU Humanoid'}
LO, HI, ALL = tuple(range(100, 501, 100)), tuple(range(600, 1001, 100)), tuple(range(100, 1001, 100))
RULES = {'one': [('p13wink', 'f_fix_win1_k1__anneal')], 'focus': [('p11window', 'f_fix_win1__anneal')],
         'nearest': [('p11nearest', 'f_fix_r49_a2__anneal'), ('p33matchten', 'f_fix_r49_a2__anneal')],
         'mean': [('p23mean', 'f_fix_win1_mean__anneal'), ('p18cand', 'f_fix_win1_mean__anneal'),
                  ('p33matchten', 'f_fix_win1_mean__anneal')]}
LAB = {'one': 'one draw (K = 1)', 'focus': 'FOCUS (K = 8, soft)', 'nearest': 'nearest in the full bank', 'mean': 'exact mean of mapped rewards'}
MEAN_BATCH = {'hopper': 'p23mean', 'ant': 'p23mean', 'humanoid': 'p23mean', 'snu_humanoid': 'p18cand'}


def scores(rule, task):
    out = {}
    for batch, arm in RULES[rule]:
        if rule == 'mean' and batch in ('p23mean', 'p18cand') and batch != MEAN_BATCH[task]:
            continue
        p = os.path.join(DATA, f'snapshot_{batch}.tsv')
        for r in csv.DictReader(open(p), delimiter='\t'):
            if r['arm'] == arm and r['task'] == task and int(r['seed']) in ALL:
                s = int(r['seed'])
                assert s not in out or batch == 'p33matchten' or out[s][1] == batch, (rule, task, s, batch)
                out[s] = (float(r['return_norm']), batch, r['run_id'])
    return out


def main():
    rng = np.random.default_rng(0)
    S = {t: {r: scores(r, t) for r in RULES} for t in TASKS}
    for t in TASKS:
        for r in RULES:
            missing = [s for s in ALL if s not in S[t][r]]
            assert not missing, (t, r, missing)
    rows = [dict(task=t, rule=r, seed=s, score=S[t][r][s][0], batch=S[t][r][s][1], run_id=S[t][r][s][2])
            for t in TASKS for r in RULES for s in ALL]
    with open(os.path.join(DATA, 'r80.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=['task', 'rule', 'seed', 'score', 'batch', 'run_id'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    vals = {}
    md = ['## R80: four single-state matching rules on the same ten seeds', '',
          'Score = protocol return / expert (final policy, 128 deterministic episodes, unchanged denominators). Paired differences '
          'by seed within task: mean [95 % bootstrap over the task\'s seed pairs], wins. Four-task value: equal-weight mean of '
          'the per-task means, bootstrap resampling seeds independently within each task.', '']
    md += ['### Per-seed scores', '', '| task | rule | ' + ' | '.join(str(s) for s in ALL) + ' | mean 100-500 | mean 600-1000 | mean 10 |',
           '|:-|:-|' + '-:|' * len(ALL) + '-:|-:|-:|']
    for t in TASKS:
        for r in RULES:
            x = np.array([S[t][r][s][0] for s in ALL])
            md.append(f"| {NAMES[t]} | {LAB[r]} | " + ' | '.join(f'{v:.3f}' for v in x) +
                      f" | {x[:5].mean():.3f} | {x[5:].mean():.3f} | {x.mean():.3f} |")
            for k, sl in (('lo', slice(0, 5)), ('hi', slice(5, 10)), ('all', slice(0, 10))):
                vals[f'r80:{t}:{r}:{k}'] = f'{x[sl].mean():.3f}'
    md.append('')
    for name, (a, b) in (('one draw minus nearest (primary)', ('one', 'nearest')),
                         ('exact mean minus one draw', ('mean', 'one')), ('exact mean minus FOCUS', ('mean', 'focus'))):
        key = f'{a}m{b}'
        md += [f'### {name}', '', '| seeds | ' + ' | '.join(NAMES[t] for t in TASKS) + ' | four-task (equal weight) |',
               '|:-|' + ':-|' * (len(TASKS) + 1)]
        for lab, seeds in (('600-1000 (new: replication)', HI), ('100-500 (original)', LO), ('all ten', ALL)):
            cells, boots, means = [], [], []
            for t in TASKS:
                d = np.array([S[t][a][s][0] - S[t][b][s][0] for s in seeds])
                bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                w = int((d > 0).sum())
                cells.append(f'{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], {w}/{len(d)}')
                boots.append(bs)
                means.append(d.mean())
                tag = {'600-1000 (new: replication)': 'hi', '100-500 (original)': 'lo', 'all ten': 'all'}[lab]
                vals.update({f'r80:{key}:{t}:{tag}:d': f'{d.mean():+.3f}', f'r80:{key}:{t}:{tag}:lo': f'{lo:+.3f}',
                             f'r80:{key}:{t}:{tag}:hi': f'{hi:+.3f}', f'r80:{key}:{t}:{tag}:wins': f'{w}'})
            fb = np.mean(boots, axis=0)
            flo, fhi = np.percentile(fb, [2.5, 97.5])
            fw = sum(int((np.array([S[t][a][s][0] - S[t][b][s][0] for s in seeds]) > 0).sum()) for t in TASKS)
            cells.append(f'{np.mean(means):+.3f} [{flo:+.3f}, {fhi:+.3f}], {fw}/{4 * len(seeds)}')
            vals.update({f'r80:{key}:four:{tag}:d': f'{np.mean(means):+.3f}', f'r80:{key}:four:{tag}:lo': f'{flo:+.3f}',
                         f'r80:{key}:four:{tag}:hi': f'{fhi:+.3f}', f'r80:{key}:four:{tag}:wins': f'{fw}'})
            md.append(f'| {lab} | ' + ' | '.join(cells) + ' |')
        md.append('')
    open(os.path.join(TABLES, 'r80.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(TABLES, 'r80_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r80_matchten.py (writer R80); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
