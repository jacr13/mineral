"""Writer R95: the two-sided nearest control (R49 arm a3: nearest matching in both directions on the eight expert segments,
W = 32) on the same ten seeds as Table 1's single-state rows, clean Hopper / Ant / Humanoid / SNU Humanoid.

usage (after `table.py p43twoten --expect 5`):  python scripts/focus/r95_report.py

Runs: p11nearest f_fix_r49_a3__anneal seeds 100-500 + p43twoten f_fix_r49_a3__anneal seeds 600-1000 (new).
Comparators on the same seeds: FOCUS-T (p6rerun f_fix_ot__anneal, the paper's `long` / OT-window row, seeds 100-1000) and
nearest in bank (p11nearest f_fix_r49_a2__anneal 100-500 + p33matchten 600-1000, R80).
Score = protocol return / the expert's 128-episode mean (final policy, 128 deterministic episodes, unchanged denominators).
Per task and block (100-500, 600-1000, all ten): per-seed values, mean with 95 % bootstrap interval (10 000 resamples of
seeds), runs below 0.5; paired two-sided minus comparator: mean [95 % bootstrap over seed pairs], wins; four-task
equal-weight difference with independent resampling within each task (R80's method). Checks: every new resolved config
against the seed-100 run of the same task (keys other than run identity / seed / commit), commit and GPU per block.
Writes results/data/r95.tsv, results/tables/r95.md, r95_values.tex (\\fv{r95:...}).
"""
import csv, json, os

import numpy as np
import yaml

FOCUS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
DATA, TABLES = os.path.join(FOCUS, 'results/data'), os.path.join(FOCUS, 'results/tables')
RESULTS = os.path.expanduser('~/docker/cluster-supervisor/results')
TASKS = ('hopper', 'ant', 'humanoid', 'snu_humanoid')
NAMES = {'hopper': 'Hopper', 'ant': 'Ant', 'humanoid': 'Humanoid', 'snu_humanoid': 'SNU Humanoid'}
LO, HI, ALL = tuple(range(100, 501, 100)), tuple(range(600, 1001, 100)), tuple(range(100, 1001, 100))
BLOCKS = (('lo', '100-500', LO), ('hi', '600-1000', HI), ('all', 'all ten', ALL))
RULES = {'twosided': [('p11nearest', 'f_fix_r49_a3__anneal'), ('p43twoten', 'f_fix_r49_a3__anneal')],
         'focust': [('p6rerun', 'f_fix_ot__anneal')],
         'nearest': [('p11nearest', 'f_fix_r49_a2__anneal'), ('p33matchten', 'f_fix_r49_a2__anneal')]}
LAB = {'twosided': 'two-sided nearest (W = 32, eight segments)', 'focust': 'FOCUS-T (p6rerun f_fix_ot__anneal)',
       'nearest': 'nearest in bank (single state)'}
IDENT = ('seed', 'agent.seed', 'resume_exit_code', 'logdir', 'agent.snapshot_steps', 'cluster_run_id', 'git_commit', 'slurm_job_id', 'run_name', 'wandb')


def scores(rule, task):
    out = {}
    for batch, arm in RULES[rule]:
        for r in csv.DictReader(open(os.path.join(DATA, f'snapshot_{batch}.tsv')), delimiter='\t'):
            if r['arm'] == arm and r['task'] == task and int(r['seed']) in ALL:
                s = int(r['seed'])
                assert s not in out, (rule, task, s, batch)
                out[s] = dict(score=float(r['return_norm']), batch=batch, run_id=r['run_id'], commit=r['commit'],
                              steps=float(r['agent_steps']), secs=float(r['train_seconds']))
    return out


def flat(d, p=''):
    out = {}
    for k, v in (d or {}).items():
        out.update(flat(v, f'{p}{k}.')) if isinstance(v, dict) else out.__setitem__(f'{p}{k}', v)
    return out


def cfg(rid):
    p = os.path.join(RESULTS, rid, 'results', 'resolved_config.yaml')
    return flat(yaml.safe_load(open(p))) if os.path.exists(p) else None


def gpu(rid):
    p = os.path.join(RESULTS, rid, 'results', 'info.json')
    if not os.path.exists(p):
        return '?'
    g = json.load(open(p)).get('environment', {}).get('gpus') or [{}]
    return g[0].get('name', '?').replace('NVIDIA ', '').replace('GeForce ', '')


def main():
    rng = np.random.default_rng(0)
    S = {t: {r: scores(r, t) for r in RULES} for t in TASKS}
    for t in TASKS:
        for r in RULES:
            missing = [s for s in ALL if s not in S[t][r]]
            assert not missing, (t, r, missing)
    rows = [dict(task=t, rule=r, seed=s, **S[t][r][s]) for t in TASKS for r in RULES for s in ALL]
    with open(os.path.join(DATA, 'r95.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    vals = {}
    md = ['## R95: two-sided nearest control on the same ten seeds (100-1000)', '',
          'Score = protocol return / expert (final policy, 128 deterministic episodes, unchanged denominators). Seeds 100-500: '
          'p11nearest (R49 a3); 600-1000: p43twoten (new). Comparators on the same seeds: FOCUS-T = p6rerun f_fix_ot__anneal '
          '(the paper\'s OT-window row) and nearest in bank = R80 (p11nearest + p33matchten f_fix_r49_a2__anneal).', '',
          '### Two-sided nearest: per-seed scores', '',
          '| task | ' + ' | '.join(str(s) for s in ALL) + ' | mean 100-500 | mean 600-1000 | mean 10 [95 % bootstrap] | below 0.5 (10) |',
          '|:-|' + '-:|' * len(ALL) + '-:|-:|:-|-:|']
    for t in TASKS:
        x = np.array([S[t]['twosided'][s]['score'] for s in ALL])
        bs = x[rng.integers(0, 10, (10000, 10))].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        md.append(f"| {NAMES[t]} | " + ' | '.join(f'{v:.3f}' for v in x) +
                  f" | {x[:5].mean():.3f} | {x[5:].mean():.3f} | {x.mean():.3f} [{lo:.3f}, {hi:.3f}] | {int((x < 0.5).sum())} |")
        for tag, _, seeds in BLOCKS:
            y = np.array([S[t]['twosided'][s]['score'] for s in seeds])
            vals[f'r95:twosided:{t}:{tag}'] = f'{y.mean():.3f}'
            vals[f'r95:twosided:{t}:{tag}:fail'] = str(int((y < 0.5).sum()))
        vals.update({f'r95:twosided:{t}:all:lo': f'{lo:.3f}', f'r95:twosided:{t}:all:hi': f'{hi:.3f}'})
    md += ['', '| comparator | task | mean 100-500 | mean 600-1000 | mean 10 | below 0.5 (10) |', '|:-|:-|-:|-:|-:|-:|']
    for r in ('focust', 'nearest'):
        for t in TASKS:
            x = np.array([S[t][r][s]['score'] for s in ALL])
            md.append(f'| {LAB[r]} | {NAMES[t]} | {x[:5].mean():.3f} | {x[5:].mean():.3f} | {x.mean():.3f} | {int((x < 0.5).sum())} |')
            for tag, _, seeds in BLOCKS:
                vals[f'r95:{r}:{t}:{tag}'] = f"{np.mean([S[t][r][s]['score'] for s in seeds]):.3f}"
    md.append('')
    for b, name in (('focust', 'two-sided nearest minus FOCUS-T'), ('nearest', 'two-sided nearest minus nearest in bank')):
        key = f'twosidedm{b}'
        md += [f'### {name}', '', '| seeds | ' + ' | '.join(NAMES[t] for t in TASKS) + ' | four-task (equal weight) |',
               '|:-|' + ':-|' * (len(TASKS) + 1)]
        for tag, lab, seeds in BLOCKS:
            cells, boots, means, fw = [], [], [], 0
            for t in TASKS:
                d = np.array([S[t]['twosided'][s]['score'] - S[t][b][s]['score'] for s in seeds])
                bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                w = int((d > 0).sum())
                fw += w
                cells.append(f'{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], {w}/{len(d)}')
                boots.append(bs)
                means.append(d.mean())
                vals.update({f'r95:{key}:{t}:{tag}:d': f'{d.mean():+.3f}', f'r95:{key}:{t}:{tag}:lo': f'{lo:+.3f}',
                             f'r95:{key}:{t}:{tag}:hi': f'{hi:+.3f}', f'r95:{key}:{t}:{tag}:wins': f'{w}'})
            flo, fhi = np.percentile(np.mean(boots, axis=0), [2.5, 97.5])
            cells.append(f'{np.mean(means):+.3f} [{flo:+.3f}, {fhi:+.3f}], {fw}/{4 * len(seeds)}')
            vals.update({f'r95:{key}:four:{tag}:d': f'{np.mean(means):+.3f}', f'r95:{key}:four:{tag}:lo': f'{flo:+.3f}',
                         f'r95:{key}:four:{tag}:hi': f'{fhi:+.3f}', f'r95:{key}:four:{tag}:wins': f'{fw}'})
            md.append(f'| {lab} | ' + ' | '.join(cells) + ' |')
        md.append('')
    # checks: config diff against seed 100 of the same task; build and hardware per block
    md += ['### Runs, builds and hardware (two-sided nearest)', '', '| task | block | commits | GPUs | agent steps (min-max) | '
           'training h (median) | keys differing from seed 100 (identity, seed, commit and resume_exit_code excluded) |', '|:-|:-|:-|:-|:-|-:|:-|']
    problems = []
    for t in TASKS:
        ref = cfg(S[t]['twosided'][100]['run_id'])
        for tag, lab, seeds in BLOCKS[:2]:
            R = [S[t]['twosided'][s] for s in seeds]
            diffs, only = set(), set()
            for s in seeds:
                c = cfg(S[t]['twosided'][s]['run_id'])
                if c is None or ref is None:
                    problems.append(f'config not local: {t} s{s}')
                    continue
                diffs |= {k for k in set(c) & set(ref) if c[k] != ref[k] and not k.startswith(IDENT)}
                only |= {f'{k}={c.get(k, ref.get(k))}' for k in set(c) ^ set(ref) if not k.startswith(IDENT)}
            steps = [r['steps'] for r in R]
            txt = ', '.join(sorted(diffs)) or 'none'
            if only:
                txt += f"; present in one config only (build): {', '.join(sorted(only))}"
            md.append(f"| {NAMES[t]} | {lab} | {', '.join(sorted({r['commit'] for r in R}))} | "
                      f"{', '.join(sorted({gpu(r['run_id']) for r in R}))} | {int(min(steps)):,}-{int(max(steps)):,} | "
                      f"{np.median([r['secs'] for r in R]) / 3600:.2f} | {txt} |")
            if diffs:
                problems.append(f'{t} {lab}: {sorted(diffs)}')
    md += ['', 'Keys present in one config only exist in the newer build (72dfe6c) and not in the seed-100 build; they are at their '
           'defaults and none is used by this arm (segment Chamfer cost, pathwise actor gradients), as in R80. resume_exit_code (run mechanics: the exit code that asks the supervisor to resume) '
           'differs only on the resumable new runs.', '', 'Problems: ' + ('; '.join(problems) if problems else 'none.'), '']
    open(os.path.join(TABLES, 'r95.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(TABLES, 'r95_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r95_report.py (writer R95); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
