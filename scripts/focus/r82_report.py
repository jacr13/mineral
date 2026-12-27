"""Writer R82 (Joao, 26 Dec): two gradient-stability options on the Warp Drone, paired with the R77 controls on the same
seeds 100-500 (p35dronestab), with R78 (actor learning rate 0.001, seeds 100-300) alongside. No training, no rollouts.

usage (from the code-adv checkout): python scripts/focus/r82_report.py [--archive]

Options: skip = no optimiser step when the actor's pre-clip gradient norm is non-finite or > 1e4 (actor_skip_norm);
clip = the gradient through each simulator step into the previous state rescaled per environment to norm <= 50
(grad_state_clip). Per condition and seed: final success (128 paired starts / goals, env seed 74000 + seed; within 0.10 m on
the final 60 steps) for R77 (control), skip, clip and R78; paired changes against R77 (improved / tied / worse, mean,
bootstrap over pairs); from the training logs: skipped updates (actor_update_skipped), mean share of clamped state gradients
(diag_state_grad_clipped), actor pre-clip norms > 1e4 by 6M and in total; median final distance and outcome classes.
Missing runs are listed. Writes results/tables/r82.md, r82_values.tex and results/data/r82/r82_report.tsv; with --archive
copies each run's checkpoints, config, curves, scores, budget and data.csv (gzip) to results/data/r82/runs/<arm>_s<seed>/.
"""
import argparse, csv, gzip, json, os, shutil, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r77_report as R7  # noqa: E402

DATA, TABLES, RESULTS = R7.DATA, R7.TABLES, R7.RESULTS
SEEDS = (100, 200, 300, 400, 500)


def ids82():
    out = {}
    for r in csv.DictReader(open(os.path.join(DATA, 'manifest.tsv')), delimiter='\t'):
        if r['batch'] == 'p35dronestab':
            base, opt = r['arm'].rsplit('__', 1)
            arm = next(k for k, v in R7.ARMS.items() if v[0] == base)
            out[(arm, 'skip' if opt.startswith('skip') else 'clip', int(r['seed']))] = r['run_id']
    return out


def extra_logs(rid):
    f = os.path.join(RESULTS, rid, 'results', 'data.csv')
    if not os.path.exists(f):
        return None
    sk, cl = [], []
    for r in csv.DictReader(open(f)):
        if r['tag'] == 'train_stats/actor_update_skipped':
            sk.append(float(r['value']))
        elif r['tag'] == 'train_stats/diag_state_grad_clipped':
            cl.append(float(r['value']))
    return dict(skipped_true=int(round(sum(sk))) if sk else None, clipped_share=float(np.mean(cl)) if cl else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive', action='store_true')
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    e77, e78, e82 = R7.ev('r77'), R7.ev('r78'), R7.ev('r82')
    i77, i82 = R7.ids('p30dronerep'), ids82()
    L77 = {k: R7.logs(v) for k, v in i77.items()}
    L82 = {k: R7.logs(v) for k, v in i82.items()}
    X82 = {k: extra_logs(v) for k, v in i82.items()}
    S82 = lambda arm, opt, s, ck='final': R7.S(e82, arm + opt, s, ck)  # noqa: E731
    rows, vals = [], {}
    md = ['## R82: true skip (> 1e4) and per-step state-gradient clamp (50) against the R77 controls, seeds 100-500', '',
          'Final success = share of 128 paired starts / goals within 0.10 m over the final 60 steps. R78 = actor lr 0.001 (seeds 100-300 only). '
          'Same platform as the R77 control for every run.', '',
          '| condition, seed | R77 | skip | clip | R78 (lr 0.001) | skipped updates (skip run) | clamped share (clip run) | > 1e4 by 6M: R77 / skip / clip | median final distance (m): R77 / skip / clip |',
          '|:-|-:|-:|-:|-:|-:|-:|:-|:-|']
    missing = []
    dif = {'skip': {}, 'clip': {}}
    for arm in R7.ARMS:
        for s in SEEDS:
            c = R7.S(e77, arm, s)
            sk, cp = S82(arm, 'skip', s), S82(arm, 'clip', s)
            r8 = R7.S(e78, arm, s) if s in R7.S78 else None
            for opt, x in (('skip', sk), ('clip', cp)):
                if x is None:
                    missing.append(f'{R7.ARMS[arm][1]} {opt} s{s} ({i82.get((arm, opt, s), "?")[:8]})')
                elif c is not None:
                    dif[opt].setdefault(arm, []).append(x['success'] - c['success'])
                    rows += [dict(batch='r82', arm=arm, option=opt, seed=s, quantity=k, value=x[k])
                             for k in ('success', 'd_final_median', 'n_never', 'n_late', 'n_nohold', 'n_success')]
            f = lambda x: '-' if x is None else f"{x['success']:.2f}"  # noqa: E731
            lg = lambda L, k: '-' if L is None else str(L['gt1e4_6m'])  # noqa: E731
            xs, xc = X82.get((arm, 'skip', s)), X82.get((arm, 'clip', s))
            dd = lambda x: '-' if x is None else f"{x['d_final_median']:.3f}"  # noqa: E731
            md.append(f"| {R7.ARMS[arm][1]}, s{s} | {f(c)} | {f(sk)} | {f(cp)} | {f(r8)} | "
                      f"{'-' if not xs or xs['skipped_true'] is None else xs['skipped_true']} | "
                      f"{'-' if not xc or xc['clipped_share'] is None else f'{xc['clipped_share']:.4f}'} | "
                      f"{lg(L77.get((arm, s)), 0)} / {lg(L82.get((arm, 'skip', s)), 0)} / {lg(L82.get((arm, 'clip', s)), 0)} | "
                      f"{dd(c)} / {dd(sk)} / {dd(cp)} |")
            for opt, L, X in (('skip', L82.get((arm, 'skip', s)), xs), ('clip', L82.get((arm, 'clip', s)), xc)):
                if L:
                    rows += [dict(batch='r82', arm=arm, option=opt, seed=s, quantity=k, value=L[k]) for k in ('gt1e4_6m', 'gt1e4_all', 'skipped', 'nonfinite')]
                if X:
                    rows += [dict(batch='r82', arm=arm, option=opt, seed=s, quantity=k, value=v) for k, v in X.items() if v is not None]
    md += ['', '| option | condition | paired change vs R77 per seed | mean | improved / tied / worse |', '|:-|:-|:-|-:|:-|']
    for opt in ('skip', 'clip'):
        allv = []
        for arm, d in dif[opt].items():
            d = np.array(d)
            allv += list(d)
            md.append(f"| {opt} | {R7.ARMS[arm][1]} | {', '.join(f'{v:+.2f}' for v in d)} | {d.mean():+.2f} | "
                      f"{int((d > 0.005).sum())} / {int((abs(d) <= 0.005).sum())} / {int((d < -0.005).sum())} |")
            vals[f'r82:{opt}:{arm}:d'] = f'{d.mean():+.2f}'
        allv = np.array(allv)
        if len(allv):
            lo, hi = R7.boot(allv, rng)
            md.append(f"| {opt} | all {len(allv)} pairs | | {allv.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] | {int((allv > 0.005).sum())} / "
                      f"{int((abs(allv) <= 0.005).sum())} / {int((allv < -0.005).sum())} |")
            vals.update({f'r82:{opt}:all:d': f'{allv.mean():+.2f}', f'r82:{opt}:all:improved': f'{int((allv > 0.005).sum())}',
                         f'r82:{opt}:all:worse': f'{int((allv < -0.005).sum())}'})
        for lab, sel in (('FOCUS / FOCUS-T (12 conditions x seeds)', ('W1', 'W32', 'W1d', 'W32d')), ('FOCUS-D', ('D', 'Dd'))):
            v = np.array([x for arm in sel for x in dif[opt].get(arm, [])])
            if len(v):
                md.append(f"| {opt} | {lab}: {len(v)} pairs | | {v.mean():+.2f} | {int((v > 0.005).sum())} / {int((abs(v) <= 0.005).sum())} / {int((v < -0.005).sum())} |")
    # success counts per option over the 20 FOCUS / FOCUS-T runs
    md += ['', '| | runs >= 0.5 success: FOCUS / FOCUS-T (20 runs) | FOCUS-D (10 runs) |', '|:-|-:|-:|']
    for lab, E, key in (('R77 control', e77, ''), ('skip', e82, 'skip'), ('clip', e82, 'clip')):
        def cnt(arms):
            xs = [R7.S(E, a + key, s) for a in arms for s in SEEDS]
            return f"{sum(1 for x in xs if x and x['success'] >= 0.5)}/{sum(1 for x in xs if x)}"
        md.append(f"| {lab} | {cnt(('W1', 'W32', 'W1d', 'W32d'))} | {cnt(('D', 'Dd'))} |")
    if missing:
        md += ['', 'Missing (not finished / not evaluated): ' + '; '.join(missing)]
    md.append('')
    open(os.path.join(TABLES, 'r82.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(TABLES, 'r82_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r82_report.py (writer R82); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    os.makedirs(os.path.join(DATA, 'r82'), exist_ok=True)
    with open(os.path.join(DATA, 'r82', 'r82_report.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=['batch', 'arm', 'option', 'seed', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    if a.archive:
        for (arm, opt, seed), rid in i82.items():
            src = os.path.join(RESULTS, rid, 'results')
            if not os.path.isdir(src):
                print('not local:', arm, opt, seed, rid)
                continue
            dst = os.path.join(DATA, 'r82', 'runs', f'{arm}{opt}_s{seed}')
            os.makedirs(os.path.join(dst, 'ckpt'), exist_ok=True)
            for c in R7.CKS:
                if os.path.exists(os.path.join(src, 'ckpt', c + '.pth')):
                    shutil.copy2(os.path.join(src, 'ckpt', c + '.pth'), os.path.join(dst, 'ckpt'))
            for fn in ('resolved_config.yaml', 'eval_curve.jsonl', 'scores.json', 'budget.json'):
                if os.path.exists(os.path.join(src, fn)):
                    shutil.copy2(os.path.join(src, fn), dst)
            if os.path.exists(os.path.join(src, 'data.csv')):
                with open(os.path.join(src, 'data.csv'), 'rb') as fi, gzip.open(os.path.join(dst, 'data.csv.gz'), 'wb', 6) as fo:
                    shutil.copyfileobj(fi, fo)
            open(os.path.join(dst, 'run_id.txt'), 'w').write(rid + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
