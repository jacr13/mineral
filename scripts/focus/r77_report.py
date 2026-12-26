"""Writer R77 / R78 Warp Drone report: fresh seeds 100-500 (p30dronerep) and the actor-learning-rate intervention on seeds
100-300 (p31dronestable), from r75_eval.py outputs (results/data/r77, r78) and the runs' training logs. No training, no rollouts.

usage (from the code-adv checkout): python scripts/focus/r77_report.py [--archive]

R77: per-seed final success (within 0.10 m on all of the final 60 steps, not diverged; 128 starts / goals per seed, env seed
74000 + seed) for the six conditions; mean paired differences by seed for adding distance within each method, FOCUS-T minus
FOCUS within each representation, and the difference of those contrasts (interaction); FOCUS-D shown alongside. Seeds are
the unit: episodes are never pooled across seeds. Prospective check (frozen in R77 before these runs, not refitted): count
of logged actor gradient norms before clipping > 1e4 at global_step <= 6M; predicted final success < 0.5 if the count > 700,
else >= 0.5; confusion matrix and accuracy overall and per method. Also skipped updates (non-finite or pre-clip norm > 1e6,
the shac.py rule that zeroes the gradient) and the number of non-finite gradients (train_stats/diag_actor_grad_nonfinite).
R78: each condition with the actor's initial learning rate 0.001 against its R77 control (lr 0.002) on the same seed: final
success, updates > 1e4 by 6M and by the end, skipped updates, median final distance, outcome classes (never / late / no hold
/ success) and the snapshot trajectory; the pilot rule as a secondary check.
Writes results/tables/r77.md, r77_values.tex, r78.md, r78_values.tex, results/data/r77/r77_report.tsv; with --archive copies
each run's checkpoints, config, curves, scores, budget and data.csv (gzip) to results/data/<r77|r78>/runs/<arm>_s<seed>/.
"""
import argparse, csv, gzip, json, os, shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOCUS = os.path.abspath(os.path.join(HERE, '../../..'))
DATA, TABLES = os.path.join(FOCUS, 'results/data'), os.path.join(FOCUS, 'results/tables')
RESULTS = os.path.expanduser('~/docker/cluster-supervisor/results')
CKS = ('snap_500k', 'snap_1000k', 'snap_1500k', 'snap_2000k', 'snap_3000k', 'snap_4000k', 'final')
CKL = {'snap_500k': '0.5M', 'snap_1000k': '1M', 'snap_1500k': '1.5M', 'snap_2000k': '2M', 'snap_3000k': '3M',
       'snap_4000k': '4M', 'final': '10M'}
ARMS = {'W1': ('f_fix_win1__anneal', 'FOCUS W=1, 18-d'), 'W32': ('f_fix_ot__anneal', 'FOCUS-T W=32, 18-d'),
        'W1d': ('f_fix_win1__anneal__dist', 'FOCUS W=1, 19-d'), 'W32d': ('f_fix_ot__anneal__dist', 'FOCUS-T W=32, 19-d'),
        'D': ('f_fix_adv_sn__anneal', 'FOCUS-D, 18-d'), 'Dd': ('f_fix_adv_sn__anneal__dist', 'FOCUS-D, 19-d')}
METHOD = {'W1': 'FOCUS', 'W1d': 'FOCUS', 'W32': 'FOCUS-T', 'W32d': 'FOCUS-T', 'D': 'FOCUS-D', 'Dd': 'FOCUS-D'}
S77, S78 = (100, 200, 300, 400, 500), (100, 200, 300)
CUT, THR = 700, 1e4


def ids(batch, suffix=''):
    out = {}
    for r in csv.DictReader(open(os.path.join(DATA, 'manifest.tsv')), delimiter='\t'):
        if r['batch'] == batch:
            arm = next(k for k, v in ARMS.items() if v[0] + suffix == r['arm'])
            out[(arm, int(r['seed']))] = r['run_id']
    return out


def ev(sub):
    p = os.path.join(DATA, sub, 'r75_eval.json')
    return json.load(open(p)) if os.path.exists(p) else {'runs': {}, 'stationary': {}}


def S(e, arm, seed, ck='final'):
    v = e['runs'].get(f'{arm}_s{seed}_{ck}')
    return None if v is None or v.get('missing') else v['summary']


def logs(rid):
    for f in (os.path.join(RESULTS, rid, 'results', 'data.csv'),):
        if os.path.exists(f):
            g, nf = [], []
            for r in csv.DictReader(open(f)):
                if r['tag'] == 'train_stats/grad_norm_before_clip/actor':
                    g.append((int(float(r['global_step'])), float(r['value'])))
                elif r['tag'] == 'train_stats/diag_actor_grad_nonfinite':
                    nf.append(float(r['value']))
            g.sort()
            v = np.array([x for _, x in g])
            fin = np.isfinite(v)
            return dict(n=len(v), gt1e4_6m=int(sum(1 for s, x in g if s <= 6_000_000 and (not np.isfinite(x) or x > THR))),
                        gt1e4_all=int((~fin | (v > THR)).sum()), skipped=int((~fin | (v > 1e6)).sum()),
                        nonfinite=int((~fin).sum()), diag_nonfinite=float(np.nansum(nf)) if nf else float('nan'),
                        median=float(np.nanmedian(v)) if fin.any() else float('nan'))
    return None


def boot(d, rng):
    d = np.asarray(d, float)
    if len(d) < 2:
        return float('nan'), float('nan')
    return tuple(np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive', action='store_true')
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    e77, e78 = ev('r77'), ev('r78')
    i77, i78 = ids('p30dronerep'), ids('p31dronestable', '__alr0.001')
    L77, L78 = {k: logs(v) for k, v in i77.items()}, {k: logs(v) for k, v in i78.items()}
    vals, rows, md77, md78 = {}, [], [], []

    # ---- R77 per-seed table
    md77 += ['## R77: Warp Drone on fresh seeds 100-500 (10 M steps, actor lr 0.002)', '',
             'Final success = share of 128 paired starts / goals within 0.10 m over the final 60 steps (env seed 74000 + seed). '
             'Classes: never / first reach after step 241 / reached but no hold / success.', '',
             '| condition | ' + ' | '.join(f's{s}' for s in S77) + ' | mean | seeds >= 0.5 | median final distance per seed (m) |',
             '|:-|' + '-:|' * len(S77) + '-:|-:|:-|']
    for arm in ARMS:
        sc = [S(e77, arm, s) for s in S77]
        succ = [x['success'] if x else np.nan for x in sc]
        md77.append(f"| {ARMS[arm][1]} | " + ' | '.join('-' if np.isnan(v) else f'{v:.2f}' for v in succ) +
                    f" | {np.nanmean(succ):.2f} | {int(np.nansum(np.array(succ) >= 0.5))}/{int(np.sum(~np.isnan(succ)))} | "
                    + ', '.join('-' if x is None else f"{x['d_final_median']:.3f}" for x in sc) + ' |')
        vals[f'r77:{arm}:succ'] = f'{np.nanmean(succ):.2f}'
        vals[f'r77:{arm}:seeds'] = f'{int(np.nansum(np.array(succ) >= 0.5))}'
        for s, x in zip(S77, sc):
            if x:
                rows += [dict(batch='r77', arm=arm, seed=s, quantity=k, value=x[k]) for k in
                         ('success', 'reached', 'n_never', 'n_late', 'n_nohold', 'n_success', 'd_final_median', 'speed_last60_median',
                          'diverged', 'act_sat', 'ret_over_expert')]
    st = e77['stationary']
    md77 += ['', 'Held at start (no training): success ' + ', '.join(f"s{s} {st[str(s)]['summary']['success']:.3f}" for s in S77 if str(s) in st), '']

    # ---- R77 contrasts (seed-paired)
    def contrast(x, y):
        d = []
        for s in S77:
            p, q = S(e77, x, s), S(e77, y, s)
            d.append(np.nan if p is None or q is None else p['success'] - q['success'])
        return np.array(d)
    md77 += ['| paired contrast (by seed, success) | per seed | mean [95 % bootstrap] | wins / ties / losses |', '|:-|:-|:-|:-|']
    cons = {'add distance, FOCUS': ('W1d', 'W1'), 'add distance, FOCUS-T': ('W32d', 'W32'), 'add distance, FOCUS-D': ('Dd', 'D'),
            'FOCUS-T minus FOCUS, 18-d': ('W32', 'W1'), 'FOCUS-T minus FOCUS, 19-d': ('W32d', 'W1d')}
    dd = {}
    for lab, (x, y) in cons.items():
        d = contrast(x, y)
        dd[lab] = d
        ok = d[~np.isnan(d)]
        lo, hi = boot(ok, rng)
        w, t = int((ok > 0.005).sum()), int((abs(ok) <= 0.005).sum())
        md77.append(f"| {lab} | {', '.join('-' if np.isnan(v) else f'{v:+.2f}' for v in d)} | {ok.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] | "
                    f"{w} / {t} / {len(ok) - w - t} |")
        vals[f"r77:eff:{x}-{y}:d"] = f'{ok.mean():+.2f}'
        vals[f"r77:eff:{x}-{y}:wins"] = f'{w}'
    inter = dd['add distance, FOCUS-T'] - dd['add distance, FOCUS']  # = (W32d - W1d) - (W32 - W1)
    ok = inter[~np.isnan(inter)]
    lo, hi = boot(ok, rng)
    md77.append(f"| interaction: (add distance in FOCUS-T) minus (add distance in FOCUS) = (T - F at 19-d) minus (T - F at 18-d) | "
                f"{', '.join('-' if np.isnan(v) else f'{v:+.2f}' for v in inter)} | {ok.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] | - |")
    vals['r77:eff:interaction:d'] = f'{ok.mean():+.2f}'
    md77.append('')

    # ---- prospective check
    def confusion(L, E, seeds, arms):
        cm = np.zeros((2, 2), int)  # rows: predicted fail / success; cols: observed fail / success
        per = {}
        lines = []
        for arm in arms:
            for s in seeds:
                lg, x = L.get((arm, s)), S(E, arm, s)
                if lg is None or x is None:
                    lines.append((arm, s, None, None, None))
                    continue
                pred_ok = lg['gt1e4_6m'] <= CUT
                obs_ok = x['success'] >= 0.5
                cm[int(pred_ok), int(obs_ok)] += 1
                per.setdefault(METHOD[arm], []).append(pred_ok == obs_ok)
                lines.append((arm, s, lg, x, pred_ok == obs_ok))
        return cm, per, lines
    cm, per, lines = confusion(L77, e77, S77, ARMS)
    n = cm.sum()
    md77 += ['### Prospective check (frozen in R77: > 700 actor pre-clip norms > 1e4 by 6M -> final success < 0.5), not refitted', '',
             '| | observed < 0.5 | observed >= 0.5 |', '|:-|-:|-:|',
             f'| predicted < 0.5 (count > 700) | {cm[0, 0]} | {cm[0, 1]} |', f'| predicted >= 0.5 (count <= 700) | {cm[1, 0]} | {cm[1, 1]} |', '',
             f"Accuracy {np.trace(cm)}/{n} = {np.trace(cm) / max(n, 1):.2f}; per method: " +
             ', '.join(f'{m} {sum(v)}/{len(v)}' for m, v in per.items()), '',
             '| run | > 1e4 by 6M | > 1e4 all | skipped (non-finite or > 1e6) | non-finite (norm / diag) | median norm | final success | rule correct |',
             '|:-|-:|-:|-:|:-|-:|-:|:-|']
    vals['r77:rule:acc'] = f'{np.trace(cm) / max(n, 1):.2f}'
    vals['r77:rule:n'] = f'{n}'
    for arm, s, lg, x, okr in lines:
        if lg is None or x is None:
            md77.append(f'| {ARMS[arm][1]}, s{s} | missing |')
            continue
        md77.append(f"| {ARMS[arm][1]}, s{s} | {lg['gt1e4_6m']} | {lg['gt1e4_all']} | {lg['skipped']} | {lg['nonfinite']} / "
                    f"{lg['diag_nonfinite']:.0f} | {lg['median']:.3g} | {x['success']:.2f} | {'yes' if okr else 'NO'} |")
        rows += [dict(batch='r77', arm=arm, seed=s, quantity=k, value=lg[k]) for k in ('gt1e4_6m', 'gt1e4_all', 'skipped', 'nonfinite')]
    md77.append('')

    # ---- R78
    md78 += ['## R78: actor initial learning rate 0.001 vs 0.002 (R77 controls), seeds 100 / 200 / 300', '',
             '| condition, seed | success lr 0.002 -> 0.001 | > 1e4 by 6M | > 1e4 all | skipped | median final distance (m) | '
             'classes never/late/nohold/success | snapshot success 0.5M..10M (lr 0.001) |', '|:-|:-|:-|:-|:-|:-|:-|:-|']
    dif = {}
    for arm in ARMS:
        for s in S78:
            c, t = S(e77, arm, s), S(e78, arm, s)
            lc, lt = L77.get((arm, s)), L78.get((arm, s))
            if c is None or t is None:
                md78.append(f'| {ARMS[arm][1]}, s{s} | missing |')
                continue
            dif.setdefault(arm, []).append(t['success'] - c['success'])
            traj = ' / '.join('-' if S(e78, arm, s, ck) is None else f"{S(e78, arm, s, ck)['success']:.2f}" for ck in CKS)
            f = lambda lg, k: '-' if lg is None else str(lg[k])  # noqa: E731
            md78.append(f"| {ARMS[arm][1]}, s{s} | {c['success']:.2f} -> {t['success']:.2f} | {f(lc, 'gt1e4_6m')} -> {f(lt, 'gt1e4_6m')} | "
                        f"{f(lc, 'gt1e4_all')} -> {f(lt, 'gt1e4_all')} | {f(lc, 'skipped')} -> {f(lt, 'skipped')} | "
                        f"{c['d_final_median']:.3f} -> {t['d_final_median']:.3f} | {c['n_never']}/{c['n_late']}/{c['n_nohold']}/{c['n_success']} -> "
                        f"{t['n_never']}/{t['n_late']}/{t['n_nohold']}/{t['n_success']} | {traj} |")
            for k in ('success', 'd_final_median', 'n_never', 'n_late', 'n_nohold', 'n_success'):
                rows.append(dict(batch='r78', arm=arm, seed=s, quantity=k, value=t[k]))
            if lt:
                rows += [dict(batch='r78', arm=arm, seed=s, quantity=k, value=lt[k]) for k in ('gt1e4_6m', 'gt1e4_all', 'skipped', 'nonfinite')]
    md78 += ['', '| condition | paired change in success (0.001 minus 0.002), per seed | mean | improved / tied / worse |', '|:-|:-|-:|:-|']
    allv = []
    for arm, d in dif.items():
        d = np.array(d)
        allv += list(d)
        md78.append(f"| {ARMS[arm][1]} | {', '.join(f'{v:+.2f}' for v in d)} | {d.mean():+.2f} | {int((d > 0.005).sum())} / "
                    f"{int((abs(d) <= 0.005).sum())} / {int((d < -0.005).sum())} |")
        vals[f'r78:{arm}:d'] = f'{d.mean():+.2f}'
    allv = np.array(allv)
    if len(allv):
        lo, hi = boot(allv, rng)
        md78.append(f"| all {len(allv)} pairs | | {allv.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] | {int((allv > 0.005).sum())} / "
                    f"{int((abs(allv) <= 0.005).sum())} / {int((allv < -0.005).sum())} |")
        vals['r78:all:d'] = f'{allv.mean():+.2f}'
    cm8, per8, _ = confusion(L78, e78, S78, ARMS)
    md78 += ['', f'Secondary: the R77 rule on the R78 runs: accuracy {np.trace(cm8)}/{cm8.sum()} '
             f'(predicted fail & failed {cm8[0, 0]}, predicted fail & succeeded {cm8[0, 1]}, predicted success & failed {cm8[1, 0]}, '
             f'predicted success & succeeded {cm8[1, 1]}).', '']

    open(os.path.join(TABLES, 'r77.md'), 'w').write('\n'.join(md77) + '\n')
    open(os.path.join(TABLES, 'r78.md'), 'w').write('\n'.join(md78) + '\n')
    for rep in ('r77', 'r78'):
        with open(os.path.join(TABLES, f'{rep}_values.tex'), 'w') as f:
            f.write(f'% generated by scripts/focus/r77_report.py (writer {rep.upper()}); one definition per number\n')
            f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
            for k, v in vals.items():
                if k.startswith(rep + ':'):
                    f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    os.makedirs(os.path.join(DATA, 'r77'), exist_ok=True)
    with open(os.path.join(DATA, 'r77', 'r77_report.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=['batch', 'arm', 'seed', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    if a.archive:
        for sub, I in (('r77', i77), ('r78', i78)):
            for (arm, seed), rid in I.items():
                src = os.path.join(RESULTS, rid, 'results')
                if not os.path.isdir(src):
                    print('not local:', sub, arm, seed, rid)
                    continue
                dst = os.path.join(DATA, sub, 'runs', f'{arm}_s{seed}')
                os.makedirs(os.path.join(dst, 'ckpt'), exist_ok=True)
                for c in CKS:
                    if os.path.exists(os.path.join(src, 'ckpt', c + '.pth')):
                        shutil.copy2(os.path.join(src, 'ckpt', c + '.pth'), os.path.join(dst, 'ckpt'))
                for fn in ('resolved_config.yaml', 'eval_curve.jsonl', 'scores.json', 'budget.json'):
                    if os.path.exists(os.path.join(src, fn)):
                        shutil.copy2(os.path.join(src, fn), dst)
                if os.path.exists(os.path.join(src, 'data.csv')):
                    with open(os.path.join(src, 'data.csv'), 'rb') as fi, gzip.open(os.path.join(dst, 'data.csv.gz'), 'wb', 6) as fo:
                        shutil.copyfileobj(fi, fo)
                open(os.path.join(dst, 'run_id.txt'), 'w').write(rid + '\n')
    print('\n'.join(md77))
    print('\n'.join(md78))


if __name__ == '__main__':
    main()
