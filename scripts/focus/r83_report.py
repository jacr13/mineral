"""Writer R83: the paired drone learning-rate experiment completed on seeds 400 and 500 (p36dronelr45, initial actor lr 0.001,
original linear schedule), with R78 (p31dronestable, lr 0.001, seeds 100-300) and the R77 controls (p30dronerep, lr 0.002,
seeds 100-500). No training, no rollouts beyond r75_eval.py's evaluations.

usage (from the code-adv checkout): python scripts/focus/r83_report.py [--archive]

Final success = share of 128 paired starts / goals (env seed 74000 + seed) strictly within 0.10 m on all final 60 of 300
steps without divergence. Per seed and condition: lr 0.001 vs lr 0.002; lower minus original within each method and
representation; the per-seed paired change averaged over the four direct-reward conditions (FOCUS / FOCUS-T, 18-d and
19-d); FOCUS-D (both representations) separately. Seed groups: new (400, 500; the R77 controls were known when R83 was
designed, so an extension, not a blind replication), original (100-300, R78) and pooled (100-500). Uncertainty over
training seeds only: exact percentile interval over all n^n ordered resamples of the n seed means (flights are not pooled).
Outcome classes per run (never reached / first reach too late / reached but no hold / success). The R77 warning rule,
unchanged (> 700 logged actor pre-clip norms > 1e4 by 6M steps predicts final success < 0.5): warnings, misses (no warning,
failed) and false alarms (warning, succeeded) by method, for the R83 runs and for all lr 0.001 runs (R78 + R83).
Checks: start / goal hashes equal R77's per seed; resolved configs differ from the R77 controls only in the actor lr (and
keys added later at their defaults); hardware per run. Writes results/tables/r83.md, r83_values.tex, results/data/r83/r83.tsv;
with --archive copies each R83 run (checkpoints, config, curve, scores, budget, data.csv.gz) to results/data/r83/runs/.
"""
import argparse, csv, gzip, itertools, json, os, shutil, sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r77_report as R7  # noqa: E402

DATA, TABLES, RESULTS = R7.DATA, R7.TABLES, R7.RESULTS
NEW, ORIG, ALL = (400, 500), (100, 200, 300), (100, 200, 300, 400, 500)
DIRECT, ADV = ('W1', 'W32', 'W1d', 'W32d'), ('D', 'Dd')
IDENT = ('agent.snapshot_steps', 'cluster_run_id', 'git_commit', 'slurm_job_id')  # run identity, reported separately


def logs_any(rid, archive):
    """R7.logs on the local run copy, else on the archived data.csv.gz (runs whose local copy was released)."""
    lg = R7.logs(rid)
    if lg is not None or not os.path.exists(os.path.join(archive, 'data.csv.gz')):
        return lg
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, rid, 'results'))
        with gzip.open(os.path.join(archive, 'data.csv.gz'), 'rb') as fi, open(os.path.join(tmp, rid, 'results', 'data.csv'), 'wb') as fo:
            shutil.copyfileobj(fi, fo)
        old, R7.RESULTS = R7.RESULTS, tmp
        try:
            return R7.logs(rid)
        finally:
            R7.RESULTS = old


def exact_ci(d):
    d = np.asarray(d, float)
    n = len(d)
    if n < 2:
        return float('nan'), float('nan')
    m = d[np.array(list(itertools.product(range(n), repeat=n)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def flat(d, p=''):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(flat(v, f'{p}{k}.'))
        else:
            out[f'{p}{k}'] = v
    return out


def gpu(rid):
    p = os.path.join(RESULTS, rid, 'pilot.json')
    return json.load(open(p)).get('gpu', '?') if os.path.exists(p) else '?'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive', action='store_true')
    a = ap.parse_args()
    e77, e78, e83 = R7.ev('r77'), R7.ev('r78'), R7.ev('r83')
    i77, i83 = R7.ids('p30dronerep'), R7.ids('p36dronelr45', '__alr0.001')
    L83 = {k: R7.logs(v) for k, v in i83.items()}
    L78 = {k: logs_any(v, os.path.join(DATA, 'r78', 'runs', f'{k[0]}_s{k[1]}')) for k, v in R7.ids('p31dronestable', '__alr0.001').items()}
    lo = lambda arm, s: R7.S(e78 if s in ORIG else e83, arm, s)  # noqa: E731  lr 0.001
    hi = lambda arm, s: R7.S(e77, arm, s)  # noqa: E731  lr 0.002
    vals, rows, md, problems = {}, [], [], []
    # hashes
    for arm in R7.ARMS:
        for s in NEW:
            x, y = e83['runs'].get(f'{arm}_s{s}_final'), e77['runs'].get(f'{arm}_s{s}_final')
            if not x or not y or x['start18_md5'] != y['start18_md5'] or x['goal_md5'] != y['goal_md5']:
                problems.append(f'hash {arm} s{s}')
    # config diff against the R77 control (archived resolved configs)
    diffs = set()
    for arm in R7.ARMS:
        for s in NEW:
            c77 = flat(yaml.safe_load(open(os.path.join(DATA, 'r77', 'runs', f'{arm}_s{s}', 'resolved_config.yaml'))))
            c83 = flat(yaml.safe_load(open(os.path.join(RESULTS, i83[(arm, s)], 'results', 'resolved_config.yaml'))))
            for k in set(c77) | set(c83):
                if c77.get(k) != c83.get(k) and not k.startswith(('logdir', 'wandb')) and k not in IDENT:
                    diffs.add((k, str(c77.get(k, '<absent>')), str(c83.get(k, '<absent>'))))
    md += ['## R83: drone learning-rate experiment completed (lr 0.001 vs the R77 lr 0.002 controls), five seeds', '',
           'Final success = share of 128 paired starts / goals (env seed 74000 + seed) within 0.10 m on all final 60 of 300 steps, '
           'no divergence. lr 0.001: seeds 100-300 = R78 (p31dronestable), 400-500 = R83 (p36dronelr45). lr 0.002 = R77 controls '
           '(p30dronerep). Seeds 400-500 extend a grid whose controls were known in advance (not a blind replication).', '',
           f"Checks: start / goal hashes equal R77's for all 12 R83 runs: {'yes' if not problems else 'NO: ' + ', '.join(problems)}. "
           'Resolved-config differences from the R77 control of the same seed (all 12 pairs): ' +
           ('; '.join(f'{k}: {u} -> {v}' for k, u, v in sorted(diffs)) or 'none') + '. Code: R77 eb41817, R83 bbec71d (seed 500) / '
           '3b69b8f (seed 400); mineral/ changed between them only by R82\'s stability options (off by default) and R79\'s PPO '
           'reward arm (not used here).', '',
           '| condition | lr | ' + ' | '.join(f's{s}' for s in ALL) + ' | mean |', '|:-|:-|' + '-:|' * len(ALL) + '-:|']
    for arm in R7.ARMS:
        for lab, f in (('0.001', lo), ('0.002', hi)):
            xs = [f(arm, s) for s in ALL]
            md.append(f"| {R7.ARMS[arm][1]} | {lab} | " + ' | '.join('-' if x is None else f"{x['success']:.2f}" for x in xs) +
                      f" | {np.mean([x['success'] for x in xs if x]):.2f} |")
            for s, x in zip(ALL, xs):
                if x:
                    rows += [dict(arm=arm, lr=lab, seed=s, quantity=k, value=x[k]) for k in
                             ('success', 'd_final_median', 'n_never', 'n_late', 'n_nohold', 'n_success')]
    md += ['', '### Lower minus original rate (success points), by condition', '',
           '| condition | per seed (100-500) | new 400-500 | original 100-300 | pooled 100-500 | improved / tied / worse (pooled) |',
           '|:-|:-|-:|-:|-:|:-|']
    D = {arm: {s: lo(arm, s)['success'] - hi(arm, s)['success'] for s in ALL if lo(arm, s) and hi(arm, s)} for arm in R7.ARMS}
    for arm in R7.ARMS:
        d = D[arm]
        v = np.array([d[s] for s in ALL if s in d])
        md.append(f"| {R7.ARMS[arm][1]} | {', '.join(f'{d[s]:+.2f}' for s in ALL if s in d)} | "
                  f"{np.mean([d[s] for s in NEW if s in d]):+.2f} | {np.mean([d[s] for s in ORIG if s in d]):+.2f} | {v.mean():+.2f} | "
                  f"{int((v > 0.005).sum())} / {int((abs(v) <= 0.005).sum())} / {int((v < -0.005).sum())} |")
        vals[f'r83:{arm}:d'] = f'{v.mean():+.2f}'
    md += ['', '### Paired change per seed, averaged within the seed (training seeds are the unit)', '',
           '| group | per seed: mean over the conditions | new 400-500 | original 100-300 | pooled 100-500 [exact 95 %] |',
           '|:-|:-|-:|-:|:-|']
    for lab, arms, key in (('FOCUS / FOCUS-T, four direct-reward conditions', DIRECT, 'direct'), ('FOCUS-D, both representations', ADV, 'adv')):
        per = {s: np.mean([D[a][s] for a in arms]) for s in ALL}
        v = np.array([per[s] for s in ALL])
        l, h = exact_ci(v)
        ln, hn = exact_ci([per[s] for s in NEW])
        lo3, hi3 = exact_ci([per[s] for s in ORIG])
        md.append(f"| {lab} | {', '.join(f's{s} {per[s]:+.2f}' for s in ALL)} | {np.mean([per[s] for s in NEW]):+.2f} [{ln:+.2f}, {hn:+.2f}] | "
                  f"{np.mean([per[s] for s in ORIG]):+.2f} [{lo3:+.2f}, {hi3:+.2f}] | {v.mean():+.2f} [{l:+.2f}, {h:+.2f}] |")
        vals.update({f'r83:{key}:pooled:d': f'{v.mean():+.2f}', f'r83:{key}:pooled:lo': f'{l:+.2f}', f'r83:{key}:pooled:hi': f'{h:+.2f}',
                     f'r83:{key}:new:d': f"{np.mean([per[s] for s in NEW]):+.2f}", f'r83:{key}:orig:d': f"{np.mean([per[s] for s in ORIG]):+.2f}"})
    md += ['', 'Exact intervals: all n^n ordered resamples of the n seed means (n = 2 gives only 4 resamples: descriptive).', '',
           '### R83 runs: outcome classes (128 flights) and hardware', '',
           '| run | success | never / late / no hold / success | median final distance (m) | GPU (R83) | > 1e4 by 6M | warning (> 700) |',
           '|:-|-:|:-|-:|:-|-:|:-|']
    for arm in R7.ARMS:
        for s in NEW:
            x, lg, rid = lo(arm, s), L83.get((arm, s)), i83[(arm, s)]
            md.append(f"| {R7.ARMS[arm][1]}, s{s} | {x['success']:.2f} | {x['n_never']} / {x['n_late']} / {x['n_nohold']} / {x['n_success']} | "
                      f"{x['d_final_median']:.3f} | {gpu(rid)} | {lg['gt1e4_6m'] if lg else '-'} | {'yes' if lg and lg['gt1e4_6m'] > R7.CUT else 'no'} |")
    md += ['', 'R77 controls: ordinary Bamboo jobs on shared-gpu with COMPUTE_TYPE_AMPERE (RTX 3090 or A100; the exact card is not '
           'recorded). R83 seed 500: RTX 4090 (pc, packed 4 per GPU); seed 400: Baobab pilots (RTX 2080 Ti / RTX 3090, packed 2 per '
           'GPU). Hardware was not matched; seed-400 W1 and Dd restarted from scratch after a stop on the pc (no partial run used).', '',
           '### R77 warning rule, unchanged (> 700 actor pre-clip norms > 1e4 by 6M -> final success < 0.5)', '',
           '| runs | method | runs | warnings | correct | misses (no warning, failed) | false alarms (warning, succeeded) |', '|:-|:-|-:|-:|-:|-:|-:|']
    for lab, L, seeds in (('R83 (seeds 400-500)', L83, NEW), ('all lr 0.001 (R78 + R83, seeds 100-500)', {**L78, **L83}, ALL)):
        for m in ('FOCUS', 'FOCUS-T', 'FOCUS-D'):
            n = w = ok = miss = fa = 0
            for arm in R7.ARMS:
                if R7.METHOD[arm] != m:
                    continue
                for s in seeds:
                    lg, x = L.get((arm, s)), lo(arm, s)
                    if lg is None or x is None:
                        continue
                    warn, succ = lg['gt1e4_6m'] > R7.CUT, x['success'] >= 0.5
                    n += 1
                    w += warn
                    ok += warn != succ
                    miss += (not warn) and (not succ)
                    fa += warn and succ
            md.append(f'| {lab} | {m} | {n} | {w} | {ok} | {miss} | {fa} |')
            vals[f"r83:rule:{'r83' if seeds == NEW else 'lo'}:{m.replace('-', '')}:correct"] = f'{ok}/{n}'
    md.append('')
    open(os.path.join(TABLES, 'r83.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(TABLES, 'r83_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r83_report.py (writer R83); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    with open(os.path.join(DATA, 'r83', 'r83.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=['arm', 'lr', 'seed', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    if a.archive:
        for (arm, seed), rid in i83.items():
            src = os.path.join(RESULTS, rid, 'results')
            dst = os.path.join(DATA, 'r83', 'runs', f'{arm}_s{seed}')
            os.makedirs(os.path.join(dst, 'ckpt'), exist_ok=True)
            for c in R7.CKS:
                if os.path.exists(os.path.join(src, 'ckpt', c + '.pth')):
                    shutil.copy2(os.path.join(src, 'ckpt', c + '.pth'), os.path.join(dst, 'ckpt'))
            for fn in ('resolved_config.yaml', 'eval_curve.jsonl', 'scores.json', 'budget.json'):
                if os.path.exists(os.path.join(src, fn)):
                    shutil.copy2(os.path.join(src, fn), dst)
            with open(os.path.join(src, 'data.csv'), 'rb') as fi, gzip.open(os.path.join(dst, 'data.csv.gz'), 'wb', 6) as fo:
                shutil.copyfileobj(fi, fo)
            open(os.path.join(dst, 'run_id.txt'), 'w').write(rid + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
