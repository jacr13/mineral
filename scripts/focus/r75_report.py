"""Writer R75 / R76 Warp Drone report: tables, paired changes by seed and decline diagnostics from r75_eval.py outputs and the
runs' training logs. No training, no new rollouts.

usage (from the code-adv checkout): python scripts/focus/r75_report.py [--archive]

Inputs: results/data/r75/r75_eval.json (FOCUS W1 / W32, 18-d and 19-d: arms W1, W32, W1d, W32d), results/data/r76/r75_eval.json
(FOCUS-D: D, Dd), results/data/r74/r74_eval.json (R74, 4 M schedule), the manifest (run IDs) and each run's results/data.csv.
Primary outcome: success = within 0.10 m on all of the final 60 steps (128 starts / goals per seed, env seed 74000 + seed).
Paired changes by seed (seed-level success fractions and median final distances, at the 4 M snapshot and the final 10 M
checkpoint): adding distance within each reward, changing W within each representation, FOCUS-D against FOCUS and FOCUS-T
within each representation, and 4 M -> 10 M within each run. Diagnostics per run: outcome classes at every snapshot, actor
gradient norm before clipping (updates above 1e4, first such update, per 0.5 M bin), imitation loss, and for FOCUS-D the
discriminator's loss, logits, reward clipping and near-zero-gradient fractions.
Writes results/tables/r75.md, r75_values.tex, r76.md, r76_values.tex, results/data/r75/r75_report.tsv, r75_logs.tsv; with
--archive copies each run's checkpoints, config, curves, scores, budget and data.csv to results/data/<r75|r76>/runs/<key>/.
"""
import argparse, csv, glob, json, os, shutil, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOCUS = os.path.abspath(os.path.join(HERE, '../../..'))
DATA, TABLES = os.path.join(FOCUS, 'results/data'), os.path.join(FOCUS, 'results/tables')
RESULTS = os.path.expanduser('~/docker/cluster-supervisor/results')
SEEDS = (10, 20, 30)
CKS = ('snap_500k', 'snap_1000k', 'snap_1500k', 'snap_2000k', 'snap_3000k', 'snap_4000k', 'final')
ARMS = {'W1': ('f_fix_win1__anneal', 'FOCUS W=1, 18-d'), 'W32': ('f_fix_ot__anneal', 'FOCUS-T W=32, 18-d'),
        'W1d': ('f_fix_win1__anneal__dist', 'FOCUS W=1, 19-d'), 'W32d': ('f_fix_ot__anneal__dist', 'FOCUS-T W=32, 19-d'),
        'D': ('f_fix_adv_sn__anneal', 'FOCUS-D, 18-d'), 'Dd': ('f_fix_adv_sn__anneal__dist', 'FOCUS-D, 19-d')}
R76 = ('D', 'Dd')


def load():
    ev = {}
    for sub in ('r75', 'r76'):
        j = json.load(open(os.path.join(DATA, sub, 'r75_eval.json')))
        for k, v in j['runs'].items():
            ev[k] = v
        stat = j['stationary']
        ok = j.get('paired_starts_ok', {})
    ids = {}
    for r in csv.DictReader(open(os.path.join(DATA, 'manifest.tsv')), delimiter='\t'):
        if r['batch'] in ('p28drone10m', 'p29drone10madv'):
            ids[(r['arm'], int(r['seed']))] = r['run_id']
    r74 = json.load(open(os.path.join(DATA, 'r74', 'r74_eval.json')))
    return ev, stat, ids, r74


def S(ev, arm, seed, ck):
    v = ev.get(f'{arm}_s{seed}_{ck}')
    return None if v is None or v.get('missing') else v['summary']


def boot(d, rng):
    if len(d) < 2:
        return float('nan'), float('nan')
    bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return tuple(np.percentile(bs, [2.5, 97.5]))


def logs(rid):
    f = os.path.join(RESULTS, rid, 'results', 'data.csv')
    if not os.path.exists(f):
        return None
    v = {}
    for r in csv.DictReader(open(f)):
        t = r['tag']
        if t in ('train_stats/grad_norm_before_clip/actor', 'train_stats/imitation_loss', 'train_stats/value_loss') or 'adv_' in t:
            v.setdefault(t, []).append((int(float(r['global_step'])), float(r['value'])))
    return {k: sorted(x) for k, x in v.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive', action='store_true')
    a = ap.parse_args()
    ev, stat, ids, r74 = load()
    rng = np.random.default_rng(0)
    rows, vals = [], {}
    md = {'r75': [], 'r76': []}

    # 1. primary table: 4 M snapshot and final, per arm and seed, with the stationary reference
    cols = ['success', 'reached', 'n_never', 'n_late', 'n_nohold', 'n_success', 't_first', 't_first_median', 'd_final',
            'd_final_median', 'speed_last60', 'speed_last60_median', 'diverged', 'act_sat', 'ret', 'ret_over_expert']
    hdr = ('| run | ckpt | success | ever reached | never / late (> 241) / no hold / success | first reach mean / median | '
           'final distance mean / median (m) | final-60 speed mean / median (m/s) | diverged | action sat. | return | return / expert |')
    sep = '|:-|:-|-:|-:|:-|:-|:-|:-|-:|-:|-:|-:|'
    for rep, arms in (('r75', ('W1', 'W32', 'W1d', 'W32d')), ('r76', ('D', 'Dd'))):
        L = md[rep]
        L += [f'### {"R75" if rep == "r75" else "R76"}: deterministic paired evaluation, 128 starts / goals per seed', '', hdr, sep]
        for seed in SEEDS:
            st = stat[str(seed)]['summary']
            L.append(f"| held at start, seed {seed} | - | {st['success']:.3f} | {st['reached']:.3f} | {st['n_never']} / {st['n_late']} / "
                     f"{st['n_nohold']} / {st['n_success']} | {st['t_first']:.0f} / {st['t_first_median']:.0f} | {st['d_final']:.2f} / "
                     f"{st['d_final_median']:.2f} | 0 / 0 | 0 | 0 | {st['ret']:.1f} | {st['ret_over_expert']:.2f} |")
            for arm in arms:
                for ck in ('snap_4000k', 'final'):
                    s = S(ev, arm, seed, ck)
                    if s is None:
                        L.append(f'| {ARMS[arm][1]}, seed {seed} | {ck} | missing |')
                        continue
                    L.append(f"| {ARMS[arm][1]}, seed {seed} | {'4M' if ck == 'snap_4000k' else '10M'} | {s['success']:.3f} | "
                             f"{s['reached']:.3f} | {s['n_never']} / {s['n_late']} / {s['n_nohold']} / {s['n_success']} | "
                             f"{s['t_first']:.0f} / {s['t_first_median']:.0f} | {s['d_final']:.2f} / {s['d_final_median']:.3f} | "
                             f"{s['speed_last60']:.2f} / {s['speed_last60_median']:.3f} | {s['diverged']:.3f} | {s['act_sat']:.2f} | "
                             f"{s['ret']:.1f} | {s['ret_over_expert']:.2f} |")
                    for c in cols:
                        rows.append(dict(arm=arm, seed=seed, ckpt=ck, quantity=c, value=s[c]))
        L.append('')

    # 2. seed-level summary per arm (mean over seeds, seeds with success >= 0.5)
    for rep, arms in (('r75', ('W1', 'W32', 'W1d', 'W32d')), ('r76', ('D', 'Dd', 'W1', 'W32', 'W1d', 'W32d'))):
        L = md[rep]
        L += ['| arm | success 4M (per seed) | success 10M (per seed) | mean 10M | seeds >= 0.5 at 10M | median final distance 10M (per seed, m) |',
              '|:-|:-|:-|-:|-:|:-|']
        for arm in arms:
            s4 = [S(ev, arm, s, 'snap_4000k') for s in SEEDS]
            sf = [S(ev, arm, s, 'final') for s in SEEDS]
            f = lambda xs, k, fmt: ', '.join(fmt.format(x[k]) if x else '-' for x in xs)  # noqa: E731
            succ = [x['success'] for x in sf if x]
            L.append(f"| {ARMS[arm][1]}{' (R75, context)' if rep == 'r76' and arm not in R76 else ''} | {f(s4, 'success', '{:.2f}')} | "
                     f"{f(sf, 'success', '{:.2f}')} | {np.mean(succ):.2f} | {sum(x >= 0.5 for x in succ)}/{len(succ)} | "
                     f"{f(sf, 'd_final_median', '{:.3f}')} |")
            vals[f'r75:{arm}:succ10m'] = f'{np.mean(succ):.2f}'
            vals[f'r75:{arm}:seeds10m'] = f'{sum(x >= 0.5 for x in succ)}'
        L.append('')

    # 3. paired changes by seed
    effs = [('r75', 'add distance, W=1', 'W1d', 'W1'), ('r75', 'add distance, W=32', 'W32d', 'W32'),
            ('r75', 'W=32 minus W=1, 18-d', 'W32', 'W1'), ('r75', 'W=32 minus W=1, 19-d', 'W32d', 'W1d'),
            ('r76', 'add distance, FOCUS-D', 'Dd', 'D'), ('r76', 'FOCUS-D minus FOCUS W=1, 18-d', 'D', 'W1'),
            ('r76', 'FOCUS-D minus FOCUS-T W=32, 18-d', 'D', 'W32'), ('r76', 'FOCUS-D minus FOCUS W=1, 19-d', 'Dd', 'W1d'),
            ('r76', 'FOCUS-D minus FOCUS-T W=32, 19-d', 'Dd', 'W32d')]
    for rep in ('r75', 'r76'):
        md[rep] += ['| paired change (by seed) | ckpt | success: per seed | mean [95 % bootstrap] | wins / ties / losses | '
                    'median final distance: per seed (m) |', '|:-|:-|:-|:-|:-|:-|']
    for rep, lab, x, y in effs:
        for ck in ('snap_4000k', 'final'):
            px = [S(ev, x, s, ck) for s in SEEDS]
            py = [S(ev, y, s, ck) for s in SEEDS]
            if any(p is None for p in px + py):
                md[rep].append(f'| {lab} | {ck} | incomplete |')
                continue
            d = np.array([p['success'] - q['success'] for p, q in zip(px, py)])
            dd = [p['d_final_median'] - q['d_final_median'] for p, q in zip(px, py)]
            lo, hi = boot(d, rng)
            w, t = int((d > 0.005).sum()), int((abs(d) <= 0.005).sum())
            md[rep].append(f"| {lab} | {'4M' if ck == 'snap_4000k' else '10M'} | {', '.join(f'{v:+.2f}' for v in d)} | "
                           f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] | {w} / {t} / {3 - w - t} | {', '.join(f'{v:+.3f}' for v in dd)} |")
            key = f"{rep}:eff:{x}-{y}:{'4m' if ck == 'snap_4000k' else '10m'}"
            vals.update({f'{key}:d': f'{d.mean():+.2f}', f'{key}:wins': f'{w}'})
    for rep, arms in (('r75', ('W1', 'W32', 'W1d', 'W32d')), ('r76', ('D', 'Dd'))):
        md[rep] += ['', '| within run: 10M minus 4M | success per seed | median final distance per seed (m) | median first reach per seed |',
                    '|:-|:-|:-|:-|']
        for arm in arms:
            a4 = [S(ev, arm, s, 'snap_4000k') for s in SEEDS]
            af = [S(ev, arm, s, 'final') for s in SEEDS]
            if any(p is None for p in a4 + af):
                continue
            md[rep].append(f"| {ARMS[arm][1]} | {', '.join(f'{q['success'] - p['success']:+.2f}' for p, q in zip(a4, af))} | "
                           f"{', '.join(f'{q['d_final_median'] - p['d_final_median']:+.3f}' for p, q in zip(a4, af))} | "
                           f"{', '.join(f'{p['t_first_median']:.0f} -> {q['t_first_median']:.0f}' for p, q in zip(a4, af))} |")
        md[rep].append('')

    # 4. R74 (4 M schedule, annealed over 4 M) against R75's own 4 M snapshot (schedule at 40 %) and 10 M
    L = md['r75']
    L += ['| R74 vs R75 (different schedules: R74 annealed over 4 M; R75 annealed over 10 M, its 4M snapshot is at 40 % of the schedule) '
          '| seed 10 | seed 20 | seed 30 |', '|:-|-:|-:|-:|']
    for arm, r74arm in (('W1', 'W1'), ('W32', 'W32')):
        r = [r74['runs'].get(f'{r74arm}_s{s}', {}).get('summary', {}).get('success', float('nan')) for s in SEEDS]
        L.append(f"| {ARMS[arm][1]}: R74 final (4M of 4M) | {' | '.join(f'{x:.2f}' for x in r)} |")
        for ck, lab in (('snap_4000k', 'R75 4M of 10M'), ('final', 'R75 10M of 10M')):
            L.append(f"| {ARMS[arm][1]}: {lab} | {' | '.join(f'{S(ev, arm, s, ck)['success']:.2f}' if S(ev, arm, s, ck) else '-' for s in SEEDS)} |")
    L.append('')

    # 5. diagnostics: snapshots and training logs
    lrows = []
    for rep, arms in (('r75', ('W1', 'W32', 'W1d', 'W32d')), ('r76', ('D', 'Dd'))):
        L = md[rep]
        L += ['#### Snapshots: success / median final distance (m) / action saturation (|a| > 0.95) / return per checkpoint', '',
              '| run | ' + ' | '.join({'snap_500k': '0.5M', 'snap_1000k': '1M', 'snap_1500k': '1.5M', 'snap_2000k': '2M', 'snap_3000k': '3M',
                                        'snap_4000k': '4M', 'final': '10M (final)'}[c] for c in CKS) + ' |', '|:-|' + '-:|' * len(CKS)]
        for arm in arms:
            for seed in SEEDS:
                cells = []
                for ck in CKS:
                    s = S(ev, arm, seed, ck)
                    cells.append('-' if s is None else f"{s['success']:.2f} / {s['d_final_median']:.2f} / {s['act_sat']:.2f} / {s['ret']:.0f}")
                L.append(f'| {ARMS[arm][1]}, s{seed} | ' + ' | '.join(cells) + ' |')
        L += ['', '#### Training logs: actor gradient norm before clipping, imitation loss' + (', discriminator' if rep == 'r76' else ''), '',
              '| run | updates | > 1e4 (first at) | > 1e6 | max | median | imitation loss min (at) / last 0.5M mean |'
              + (' D loss / expert logit / learner logit / reward clip / dead (last 0.5M) |' if rep == 'r76' else ''),
              '|:-|-:|:-|-:|-:|-:|:-|' + (':-|' if rep == 'r76' else '')]
        for arm in arms:
            for seed in SEEDS:
                rid = ids.get((ARMS[arm][0], seed))
                lg = logs(rid) if rid else None
                if not lg:
                    L.append(f'| {ARMS[arm][1]}, s{seed} | missing (run files not local) |')
                    continue
                g = lg['train_stats/grad_norm_before_clip/actor']
                gv = np.array([x for _, x in g])
                first = next((s / 1e6 for s, x in g if x > 1e4), None)
                il = lg.get('train_stats/imitation_loss', [])  # FOCUS-D logs no transport loss
                imin = min(il, key=lambda x: x[1]) if il else None
                last = [x for s, x in il if s > il[-1][0] - 5e5] if il else []
                extra = ''
                if rep == 'r76':
                    def lm(t):
                        x = lg.get(f'train_stats/{t}', [])
                        x = [v for s, v in x if s > x[-1][0] - 5e5] if x else []
                        return f'{np.mean(x):.3g}' if x else '-'
                    extra = f" {lm('adv_disc_loss')} / {lm('adv_logit_expert_mean')} / {lm('adv_logit_agent_mean')} / " \
                            f"{lm('adv_reward_clip_frac')} / {lm('adv_reward_dead_frac')} |"
                L.append(f"| {ARMS[arm][1]}, s{seed} | {len(gv)} | {(gv > 1e4).sum()} ({'-' if first is None else f'{first:.2f}M'}) | "
                         f"{(gv > 1e6).sum()} | {gv.max():.2g} | {np.median(gv):.3g} | "
                         + (f"{imin[1]:.3f} ({imin[0] / 1e6:.2f}M) / {np.mean(last):.3f} |" if il else 'n/a (no transport loss) |') + extra)
                for b in range(20):
                    sel = [x for s, x in g if b * 5e5 <= s < (b + 1) * 5e5]
                    isel = [x for s, x in il if b * 5e5 <= s < (b + 1) * 5e5]
                    if sel:
                        lrows.append(dict(arm=arm, seed=seed, run_id=rid, bin_start_M=b * 0.5, n=len(sel),
                                          grad_gt_1e4=int(sum(x > 1e4 for x in sel)), grad_median=float(np.median(sel)),
                                          imitation_loss=float(np.mean(isel)) if isel else float('nan')))
        L += ['', 'Outcome classes: never within 0.10 m / first reach after step 241 (too late to hold the final 60 steps) / reached by '
              'step 241 but not held over the final 60 / success. Action saturation, distance and speed come from the snapshot '
              'evaluations (not logged during training); observation statistics are in each snapshot\'s normaliser.', '']

    os.makedirs(os.path.join(DATA, 'r75'), exist_ok=True)
    with open(os.path.join(DATA, 'r75', 'r75_report.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=['arm', 'seed', 'ckpt', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(DATA, 'r75', 'r75_logs.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=['arm', 'seed', 'run_id', 'bin_start_M', 'n', 'grad_gt_1e4', 'grad_median', 'imitation_loss'],
                           delimiter='\t')
        w.writeheader()
        w.writerows(lrows)
    for rep in ('r75', 'r76'):
        open(os.path.join(TABLES, f'{rep}.md'), 'w').write('\n'.join(md[rep]) + '\n')
        with open(os.path.join(TABLES, f'{rep}_values.tex'), 'w') as f:
            f.write(f'% generated by scripts/focus/r75_report.py (writer {rep.upper()}); one definition per number\n')
            f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
            for k, v in vals.items():
                if k.startswith(rep) or (rep == 'r75' and k.startswith('r75:') and k.split(':')[1] not in R76) or \
                        (rep == 'r76' and k.split(':')[1] in R76):
                    f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    if a.archive:
        for (armname, seed), rid in ids.items():
            arm = next(k for k, v in ARMS.items() if v[0] == armname)
            src = os.path.join(RESULTS, rid, 'results')
            dst = os.path.join(DATA, 'r76' if arm in R76 else 'r75', 'runs', f'{arm}_s{seed}')
            if not os.path.isdir(src):
                print('not local:', rid)
                continue
            os.makedirs(os.path.join(dst, 'ckpt'), exist_ok=True)
            for c in CKS:
                if os.path.exists(os.path.join(src, 'ckpt', c + '.pth')):
                    shutil.copy2(os.path.join(src, 'ckpt', c + '.pth'), os.path.join(dst, 'ckpt'))
            for fn in ('resolved_config.yaml', 'eval_curve.jsonl', 'scores.json', 'budget.json', 'data.csv'):
                if os.path.exists(os.path.join(src, fn)):
                    shutil.copy2(os.path.join(src, fn), dst)
            open(os.path.join(dst, 'run_id.txt'), 'w').write(rid + '\n')
    print('\n'.join(md['r75']))
    print('\n'.join(md['r76']))


if __name__ == '__main__':
    main()
