"""Paired comparisons, the rerun noise floor and the aggregate over tasks, from the batch snapshots.

usage: python scripts/focus/paired.py            (reads results/data/snapshot_{p3main,p4zo}.tsv)

Writes results/tables/paired.{md,tex} and paired_values.tex (writer requests R2, R3, R6, 2026-11-25).

Paired difference: for an arm A and a reference B on one task, d_s = score_A(s) - score_B(s) over the seeds s both
have (normally the 10 reported seeds); reported as mean d with a 95 % bootstrap interval (10 000 resamples of seeds),
the number of seeds where A > B, and a flag when the interval excludes 0. Scores are table.norm (the expert's
128-episode mean). Cells with fewer than 10 paired seeds (5 for mainablation5, the 5-seed batch p7ablate) are skipped,
never printed.

Sets (R2): every ablation arm vs f_main_ot (4 tasks); f_main_dtw, f_main_noalign vs f_main_ot (6 tasks); f_main_ot
vs every baseline (6 tasks); f_ab_demos1 vs every baseline (4 tasks); every noisy arm vs its clean control;
f_zo_ppo, f_zo_sac vs the p4zo control. noterm (R32 (2)): every <arm>__noterm vs <arm>.
advfirstorder: the first-order adversarial arms of p8adv vs FOCUS with the same demonstrations. advbest / advnoterm / advnotermvsfocus / advhard: R38 (3) / (4) / (2), see
main(). noisecost (R37 (2)):
the squared Euclidean cost and the exp map at sigma 2 (5 seeds) vs the main arm at sigma 2. ildanneal (R37 (8)):
bl_ild_tuned__anneal vs the main arm. advfollowup: the p8advx arms (sigma 0.3 / 1, filtered sigma 2, standing insert)
vs FOCUS with the same demonstrations. R3: the p4zo control vs the p3main control (same configuration and seeds,
other run / GPU), the noise floor of "the same configuration run twice".
Since 29 Nov: the main arm f_fix_ot__anneal against the arm as run, its variants, the baselines, its noise and
few-demonstration arms; mainablation (f_fix_ab_<x>__anneal vs the main arm, 4 tasks) and mainrerun (the main arm in
p6rerun vs p3main, 6 tasks; reads snapshot_p6rerun.tsv when it exists).

Aggregate (R6): IQM over task x seed per method, with a stratified bootstrap interval (seeds resampled within each
task, 10 000 times), over the six tasks and over Ant + Humanoid + SNU.

Macros: \\fv{paired:<set>:<task>:<arm>:<ref>:<field>} with field diff, lo, hi, won, n, sig (1/0);
\\fv{agg:<tasks>:<arm>:<field>} with field iqm, lo, hi.
"""
import csv
import os
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table  # noqa: E402

TABLES = table.TABLES
TASKS6 = ['hopper', 'ant', 'humanoid', 'snu_humanoid', 'cheetah', 'cartpoleswingup']
TASKS4 = TASKS6[:4]
HARD = ['ant', 'humanoid', 'snu_humanoid']
BASELINES = ['bl_gaifo_tuned', 'bl_maad_tuned', 'bl_dac', 'bl_opolo', 'bl_pwil_tuned', 'bl_lwail', 'bl_oops_tuned',
             'bl_ild_tuned', 'bl_diffmimic', 'bl_bco', 'bl_gail_tuned', 'bl_bc']
NB = 10_000
MIN_N = {'mainablation5': 5, 'advfirstorder': 5, 'noisecost': 5, 'advfollowup': 5, 'advhardnoise': 5, 'advsnstand': 5, 'advgnstand': 5, 'advgnvssnstand': 5, 'dnormab': 5, 'advsnab': 5, 'advgnab': 5, 'coupmap': 5, 'incvsfull': 5, 'incdisc': 5, 'corr': 5, 'corrvsclean': 5, 'comb': 5}  # paired seeds a cell needs (10 otherwise)


def load(batch):
    out = {}
    with open(os.path.join(table.DATA, f'snapshot_{batch}.tsv')) as f:
        for r in csv.DictReader(f, delimiter='\t'):
            out.setdefault((r['task'], r['arm']), {})[int(r['seed'])] = table.norm(r['task'], float(r['return_raw']))
    return out


def paired(a, b, seed=0):
    k = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in k])
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (NB, len(d)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return dict(diff=d.mean(), lo=lo, hi=hi, won=int((d > 0).sum()), n=len(d), sig=int(lo > 0 or hi < 0))


def iqm(x):
    x = np.sort(x, axis=-1)
    n = x.shape[-1]
    k = int(np.floor(0.25 * n))
    return x[..., k:n - k].mean(-1)


def aggregate(data, arm, tasks, seed=0):
    per = [np.array(list(data[(t, arm)].values())) for t in tasks]
    if any(len(p) < 10 for p in per):
        return None
    rng = np.random.default_rng(seed)
    boot = np.concatenate([p[rng.integers(0, len(p), (NB, len(p)))] for p in per], axis=1)
    lo, hi = np.percentile(iqm(boot), [2.5, 97.5])
    return dict(iqm=iqm(np.concatenate(per)), lo=lo, hi=hi)


def main():
    main_ = load('p3main')
    zo = load('p4zo')
    comps = []  # (set, task, arm, ref, data_arm, data_ref)
    abl = sorted({a for _, a in main_ if a.startswith('f_ab_')})
    for arm in abl:
        for t in TASKS4:
            comps.append(('ablation', t, arm, 'f_main_ot', main_.get((t, arm)), main_.get((t, 'f_main_ot'))))
    for arm in ('f_main_dtw', 'f_main_noalign'):
        for t in TASKS6:
            comps.append(('variant', t, arm, 'f_main_ot', main_.get((t, arm)), main_.get((t, 'f_main_ot'))))
    for bl in BASELINES:
        for t in TASKS6:
            comps.append(('vsbaseline', t, 'f_main_ot', bl, main_.get((t, 'f_main_ot')), main_.get((t, bl))))
        for t in TASKS4:
            comps.append(('demos1vsbaseline', t, 'f_ab_demos1', bl, main_.get((t, 'f_ab_demos1')), main_.get((t, bl))))
    for (t, arm) in sorted(main_):
        if '__n' in arm and '__noterm' not in arm:  # __noterm (R32 (2)) has its own set below
            comps.append(('noisy', t, arm, arm.split('__n')[0], main_.get((t, arm)), main_.get((t, arm.split('__n')[0]))))
    for arm in ('f_zo_ppo', 'f_zo_sac'):
        for t in TASKS6:
            comps.append(('zeroorder', t, arm, 'f_main_ot', zo.get((t, arm)), zo.get((t, 'f_main_ot'))))
    for t in TASKS6:  # R3: same configuration and seeds, run twice (p4zo control vs p3main control)
        comps.append(('rerun', t, 'f_main_ot@p4zo', 'f_main_ot@p3main', zo.get((t, 'f_main_ot')), main_.get((t, 'f_main_ot'))))
    # The main arm since 28 Nov (Joao): fixed actor bootstrap + annealed schedule. The f_main_ot sets above stay (as
    # run); appended after them so their bootstrap seeds (the list index) are unchanged. These are the same comparisons with the main arm, plus its noise and few-demonstration studies.
    M = 'f_fix_ot__anneal'
    for t in TASKS6:
        comps.append(('mainvsasrun', t, M, 'f_main_ot', main_.get((t, M)), main_.get((t, 'f_main_ot'))))
    for arm in ('f_fix_dtw__anneal', 'f_fix_noalign__anneal'):
        for t in TASKS6:
            comps.append(('mainvariant', t, arm, M, main_.get((t, arm)), main_.get((t, M))))
    for bl in BASELINES:
        for t in TASKS6:
            comps.append(('mainvsbaseline', t, M, bl, main_.get((t, M)), main_.get((t, bl))))
    for t in TASKS6:  # the bootstrap fix alone (no schedule change) against the arm as run (R26)
        comps.append(('fixvsasrun', t, 'f_fix_ot', 'f_main_ot', main_.get((t, 'f_fix_ot')), main_.get((t, 'f_main_ot'))))
    for bl in BASELINES:  # one demonstration (main arm) against the baselines with 8 (R26; as demos1vsbaseline)
        for t in TASKS4:
            comps.append(('maindemos1vsbaseline', t, 'f_fix_demos1__anneal', bl, main_.get((t, 'f_fix_demos1__anneal')),
                          main_.get((t, bl))))
    for (t, arm) in sorted(main_):
        if arm.startswith(('f_fix_dtw__anneal__n', 'f_fix_noalign__anneal__n')):  # alignment under the same noise
            ref = M + '__n' + arm.split('__n')[1]
            comps.append(('noisealign', t, arm, ref, main_.get((t, arm)), main_.get((t, ref))))
    for n in (1, 2, 4, 16):
        for t in TASKS4:
            arm = f'f_fix_demos{n}__anneal'
            comps.append(('mainfewdemo', t, arm, M, main_.get((t, arm)), main_.get((t, M))))
    for n in (1, 16):
        for bl in ('bl_lwail', 'bl_opolo', 'bl_ild_tuned'):
            for t in TASKS4:
                arm = f'f_fix_demos{n}__anneal'
                comps.append(('fewdemovsbaseline', t, arm, f'{bl}__d{n}', main_.get((t, arm)),
                              main_.get((t, f'{bl}__d{n}'))))

    # Core ablations rerun on the main arm (Joao 2026-11-29): each against the main arm, same seeds (Table 2 on the main
    # arm); and the main arm run twice (p6rerun vs p3main: same configuration, seeds and commit), its rerun noise floor.
    for arm in sorted({a for _, a in main_ if a.startswith('f_fix_ab_') and a.endswith('__anneal')}):
        # the survival control (R32 (1)) ran on all six tasks (writer R35 (1)); the other ablations on four
        for t in (TASKS6 if arm == 'f_fix_ab_alive__anneal' else TASKS4):
            comps.append(('mainablation', t, arm, M, main_.get((t, arm)), main_.get((t, M))))
    rr = load('p6rerun') if os.path.exists(os.path.join(table.DATA, 'snapshot_p6rerun.tsv')) else {}
    for t in TASKS6:
        comps.append(('mainrerun', t, f'{M}@p6rerun', f'{M}@p3main', rr.get((t, M)), main_.get((t, M))))

    # The other 23 ablations on the main arm (Joao 2026-11-30), first 5 reported seeds (batch p7ablate): each against
    # the main arm of p3main on the same 5 seeds; the only set with 5 paired seeds instead of 10 (MIN_N)
    ab5 = load('p7ablate') if os.path.exists(os.path.join(table.DATA, 'snapshot_p7ablate.tsv')) else {}
    for (t, arm) in sorted(ab5):
        comps.append(('mainablation5', t, arm, M, ab5.get((t, arm)), main_.get((t, M))))

    # R32 (2): trained without early termination (evaluated with it) vs the same arm trained with it, same seeds
    for (t, arm) in sorted(main_):
        if arm.endswith('__noterm'):
            ref = arm[:-len('__noterm')]
            comps.append(('noterm', t, arm, ref, main_.get((t, arm)), main_.get((t, ref))))

    # First-order adversarial baseline (Joao 2026-12-04, branch focus-adv, batch p8adv, 5 seeds): each arm against
    # FOCUS's arm with the same demonstrations (clean, sigma 2, one demonstration), same seeds
    adv = load('p8adv') if os.path.exists(os.path.join(table.DATA, 'snapshot_p8adv.tsv')) else {}
    adv_ref = {'f_fix_adv_gp10__anneal': M, 'f_fix_adv_gp10__anneal__n2': M + '__n2',
               'f_fix_adv_gp10_demos1__anneal': 'f_fix_demos1__anneal'}
    for (t, arm) in sorted(adv):
        if arm in adv_ref:
            comps.append(('advfirstorder', t, arm, adv_ref[arm], adv.get((t, arm)), main_.get((t, adv_ref[arm]))))

    # Follow-ups of the adversarial baseline (batch p8advx, 5 seeds): sigma 0.3 / 1, the filtered sigma 2 and the
    # standing-insert demonstrations, each against FOCUS with the same demonstrations
    advx = load('p8advx') if os.path.exists(os.path.join(table.DATA, 'snapshot_p8advx.tsv')) else {}
    for (t, arm) in sorted(advx):
        if arm.startswith('f_fix_adv_gp10__anneal__'):
            ref = M + arm[len('f_fix_adv_gp10__anneal'):]
            comps.append(('advfollowup', t, arm, ref, advx.get((t, arm)), main_.get((t, ref))))
    # R38 (3), (4) (batch p8adv2, ten seeds): the per-task best of the four tuning settings against FOCUS; the
    # adversarial baseline trained without termination against itself with termination (p8adv) and against FOCUS's
    # __noterm; R38 (2) (batch p8adv3): the selected hardened variant against FOCUS with the same demonstrations
    adv2 = load('p8adv2') if os.path.exists(os.path.join(table.DATA, 'snapshot_p8adv2.tsv')) else {}
    for (t, arm) in sorted(adv2):
        if arm.endswith('__noterm'):
            base = arm[:-len('__noterm')]
            comps.append(('advnoterm', t, arm, base, adv2.get((t, arm)), adv.get((t, base))))
            comps.append(('advnotermvsfocus', t, arm, M + '__noterm', adv2.get((t, arm)), main_.get((t, M + '__noterm'))))
        else:
            comps.append(('advbest', t, arm, M, adv2.get((t, arm)), main_.get((t, M))))
    adv3 = load('p8adv3') if os.path.exists(os.path.join(table.DATA, 'snapshot_p8adv3.tsv')) else {}
    adv3x = load('p8adv3x') if os.path.exists(os.path.join(table.DATA, 'snapshot_p8adv3x.tsv')) else {}
    # writer R40 addendum (5): the spectral-norm arm's new cells (p8adv4: no termination, one demonstration on Hopper /
    # Ant, clean HalfCheetah / CartPole; p8adv4st: standing insert, FOCUS's five seeds), against FOCUS
    adv4 = load('p8adv4') if os.path.exists(os.path.join(table.DATA, 'snapshot_p8adv4.tsv')) else {}
    adv4st = load('p8adv4st') if os.path.exists(os.path.join(table.DATA, 'snapshot_p8adv4st.tsv')) else {}
    for (t, arm) in sorted(adv4):
        if arm == 'f_fix_adv_sn__anneal__noterm':
            comps.append(('advsnnoterm', t, arm, M + '__noterm', adv4.get((t, arm)), main_.get((t, M + '__noterm'))))
        elif arm == 'f_fix_adv_sn_demos1__anneal':
            comps.append(('advsndemo', t, arm, 'f_fix_demos1__anneal', adv4.get((t, arm)), main_.get((t, 'f_fix_demos1__anneal'))))
        elif arm == 'f_fix_adv_sn__anneal':
            comps.append(('advhard', t, arm, M, adv4.get((t, arm)), main_.get((t, M))))
    for (t, arm) in sorted(adv4st):
        ref = M + arm[len('f_fix_adv_sn__anneal'):]
        comps.append(('advsnstand', t, arm, ref, adv4st.get((t, arm)), main_.get((t, ref))))
    for (t, arm) in sorted(adv3x):  # the hardened variant at sigma 0.3 / 1 (5 seeds) vs FOCUS at the same sigma
        if arm.startswith('f_fix_adv_sn__anneal__n'):
            ref = M + arm[len('f_fix_adv_sn__anneal'):]
            comps.append(('advhardnoise', t, arm, ref, adv3x.get((t, arm)), main_.get((t, ref))))
    adv3_ref = {'f_fix_adv_sn__anneal': M, 'f_fix_adv_sn__anneal__n2': M + '__n2',
                'f_fix_adv_sn_demos1__anneal': 'f_fix_demos1__anneal'}
    for (t, arm) in sorted(adv3):
        if arm in adv3_ref:
            comps.append(('advhard', t, arm, adv3_ref[arm], adv3.get((t, arm)), main_.get((t, adv3_ref[arm]))))

    # Joao 2026-12-10, framing (b): the learned reward as a family. The gradient-penalty discriminator without LayerNorm
    # (p8adv5 clean Humanoid / SNU, p8adv5x / p8adv5xst Humanoid no termination / 45 % standing, p9gn, p9gnst) against
    # FOCUS with the same demonstrations (advgn) and against the spectral-norm arm in the same condition (advgnvssn)
    G = 'f_fix_adv_gp10_noln'
    gn = {}
    for b in ('p8adv5', 'p8adv5x', 'p8adv5xst', 'p9gn', 'p9gnst', 'p9gnx'):
        if os.path.exists(os.path.join(table.DATA, f'snapshot_{b}.tsv')):
            gn.update({k: v for k, v in load(b).items() if k[1].startswith(G)})
    sn = {}
    for d in (adv3, adv3x, adv4, adv4st):
        sn.update({k: v for k, v in d.items() if k[1].startswith('f_fix_adv_sn_') or k[1].startswith('f_fix_adv_sn__')})
    for (t, arm) in sorted(gn):
        if arm.startswith(G + '_demos1'):
            ref, sn_arm = 'f_fix_demos1__anneal', 'f_fix_adv_sn_demos1__anneal'
        else:
            suf = arm[len(G + '__anneal'):]
            ref, sn_arm = M + suf, 'f_fix_adv_sn__anneal' + suf
        comps.append(('advgnstand' if '__st' in arm else 'advgn', t, arm, ref, gn.get((t, arm)), main_.get((t, ref))))
        comps.append(('advgnvssnstand' if '__st' in arm else 'advgnvssn', t, arm, sn_arm, gn.get((t, arm)), sn.get((t, sn_arm))))

    # writer R41 (2) / Joao 2026-12-10: ablations of each discriminator (score function, no critic; seeds 100-500)
    # against the full discriminator arm on the same seeds
    for bname, set_, ctrl, ctrl_data in (('p8adv5ab', 'advsnab', 'f_fix_adv_sn__anneal', sn),
                                         ('p9gnab', 'advgnab', G + '__anneal', gn)):
        if not os.path.exists(os.path.join(table.DATA, f'snapshot_{bname}.tsv')):
            continue
        ab = load(bname)
        for (t, arm) in sorted(ab):
            comps.append((set_, t, arm, ctrl, ab.get((t, arm)), ctrl_data.get((t, ctrl))))

    # writer R43 (2): the couplings under two conditions of the map (p9coup, seeds 100-500) against the transport
    # coupling under the same condition (p3main's __noterm / __st45 cells, same seeds)
    if os.path.exists(os.path.join(table.DATA, 'snapshot_p9coup.tsv')):
        coup = load('p9coup')
        for (t, arm) in sorted(coup):
            suf = arm[arm.index('__anneal') + len('__anneal'):]
            comps.append(('coupmap', t, arm, M + suf, coup.get((t, arm)), main_.get((t, M + suf))))
    # writer R43 (1): incomplete states (p9inc, seeds 100-500): each condition against the same reward on the full
    # state (incvsfull), each discriminator against the transport reward under the same condition (incdisc)
    if os.path.exists(os.path.join(table.DATA, 'snapshot_p9inc.tsv')):
        inc = load('p9inc')
        full = {'f_fix_ot': (M, main_), 'f_fix_adv_sn': ('f_fix_adv_sn__anneal', sn), G: (G + '__anneal', gn)}
        for (t, arm) in sorted(inc):
            base, cond = arm[:-len('__anneal')].rsplit('_', 1)
            ref, data = full[base]
            comps.append(('incvsfull', t, arm, ref, inc.get((t, arm)), data.get((t, ref))))
            if base != 'f_fix_ot':
                comps.append(('incdisc', t, arm, f'f_fix_ot_{cond}__anneal', inc.get((t, arm)),
                              inc.get((t, f'f_fix_ot_{cond}__anneal'))))

    # writer R42 (3): structured corruptions (p9corr, seeds 100-500): each discriminator against the transport reward
    # with the same corrupted demonstrations (corr), and each reward against its own clean cell (corrvsclean)
    if os.path.exists(os.path.join(table.DATA, 'snapshot_p9corr.tsv')):
        cor = load('p9corr')
        clean = {'f_fix_ot': (M, main_), 'f_fix_adv_sn': ('f_fix_adv_sn__anneal', sn), G: (G + '__anneal', gn)}
        for (t, arm) in sorted(cor):
            base, suf = arm.split('__anneal')
            ref, data = clean[base]
            comps.append(('corrvsclean', t, arm, ref, cor.get((t, arm)), data.get((t, ref))))
            if base != 'f_fix_ot':
                comps.append(('corr', t, arm, M + suf, cor.get((t, arm)), cor.get((t, M + suf))))

    # writer R44: the normalised transport + SN sum on the reported seeds (p9combx, seeds 100-500) against each single
    # reward under the same condition and seeds (comb): transport (p3main / p9corr / p9inc), SN, GP
    if os.path.exists(os.path.join(table.DATA, 'snapshot_p9combx.tsv')):
        cx = load('p9combx')
        inc_ = load('p9inc') if os.path.exists(os.path.join(table.DATA, 'snapshot_p9inc.tsv')) else {}
        cor_ = load('p9corr') if os.path.exists(os.path.join(table.DATA, 'snapshot_p9corr.tsv')) else {}
        pool = {'t': {**main_, **inc_, **cor_}, 's': {**sn, **inc_, **cor_}, 'g': {**gn, **inc_, **cor_}}
        C = 'f_fix_combn_sn'
        for (t, arm) in sorted(cx):
            if arm.startswith(C + '_demos1'):
                refs = ('f_fix_demos1__anneal', 'f_fix_adv_sn_demos1__anneal', G + '_demos1__anneal')
            elif arm.startswith(C + '_pos'):
                refs = ('f_fix_ot_pos__anneal', 'f_fix_adv_sn_pos__anneal', G + '_pos__anneal')
            else:
                suf = arm[len(C + '__anneal'):]
                refs = (M + suf, 'f_fix_adv_sn__anneal' + suf, G + '__anneal' + suf)
            for k, ref in zip('tsg', refs):
                comps.append(('comb', t, arm, ref, cx.get((t, arm)), pool[k].get((t, ref))))

    # writer R42 (also): the normalisation variants (cost inputs normalised by the demonstrations' fixed mean / std)
    # against the main arm on the same five seeds
    for arm in ('f_fix_ab_dnorm__anneal', 'f_fix_ab_l2_exp_dnorm__anneal'):
        for t in TASKS6:
            comps.append(('dnormab', t, arm, M, main_.get((t, arm)), main_.get((t, M))))

    # R37 (2): FOCUS with the squared Euclidean cost and with the exp map at sigma 2 (5 seeds) against the main arm at
    # sigma 2; R37 (8): ILD in its annealed form against the main arm (ten seeds)
    for arm in ('f_fix_ab_cost_l2__anneal__n2', 'f_fix_ab_rew_exp__anneal__n2'):
        for t in TASKS4:
            comps.append(('noisecost', t, arm, M + '__n2', main_.get((t, arm)), main_.get((t, M + '__n2'))))
    for t in TASKS6:
        comps.append(('ildanneal', t, 'bl_ild_tuned__anneal', M, main_.get((t, 'bl_ild_tuned__anneal')), main_.get((t, M))))

    vals, md, tex = {}, [], []
    cur = None
    for i, (st, t, arm, ref, xa, xb) in enumerate(comps):
        if not xa or not xb or len(set(xa) & set(xb)) < MIN_N.get(st, 10):
            continue
        key = f'paired:{st}:{t}:{arm}:{ref}'
        p = paired(xa, xb, seed=zlib.crc32(key.encode()))  # seeded by the comparison, not its list position
        for f, v in p.items():
            vals[f'{key}:{f}'] = f'{v:+.3f}' if f in ('diff', 'lo', 'hi') else str(v)
        if st != cur:
            md += ['', f'### {st}', '', '| Task | Arm | Reference | Δ [95 % CI] | won | sig |', '|:-|:-|:-|-:|-:|:-|']
            cur = st
        md.append(f'| {table.TASK_NAMES.get(t, t)} | {arm} | {ref} | {p["diff"]:+.3f} [{p["lo"]:+.3f}, {p["hi"]:+.3f}] '
                  f'| {p["won"]}/{p["n"]} | {"*" if p["sig"] else ""} |')
        e = lambda s: s.replace('_', '\\_')  # noqa: E731
        tex.append(f'{e(st)} & {e(t)} & {e(arm)} & {e(ref)} & \\fv{{{key}:diff}} {{\\scriptsize [\\fv{{{key}:lo}}, '
                   f'\\fv{{{key}:hi}}]}} & \\fv{{{key}:won}}/\\fv{{{key}:n}} \\\\')

    md += ['', '### Aggregate: IQM over task x seed, stratified bootstrap 95 % CI', '',
           '| Method | six tasks | Ant + Humanoid + SNU |', '|:-|-:|-:|']
    for arm in ['f_main_ot', 'f_main_dtw', 'f_main_noalign', 'f_fix_ot__anneal', 'f_fix_dtw__anneal',
                'f_fix_noalign__anneal'] + BASELINES:
        cells = []
        for name, tasks in (('all6', TASKS6), ('hard3', HARD)):
            g = aggregate(main_, arm, tasks)
            if g is None:
                cells.append('–')
                continue
            for f, v in g.items():
                vals[f'agg:{name}:{arm}:{f}'] = f'{v:.3f}'
            cells.append(f'{g["iqm"]:.3f} [{g["lo"]:.3f}, {g["hi"]:.3f}]')
        md.append(f'| {arm} | ' + ' | '.join(cells) + ' |')
    # R37 (1): the first-order adversarial baseline (batch p8adv, ten reported seeds)
    for arm in ('f_fix_adv_gp10__anneal',):
        cells = []
        for name, tasks in (('all6', TASKS6), ('hard3', HARD)):
            g = aggregate(adv, arm, tasks) if adv else None
            if g is None:
                cells.append('–')
                continue
            for f, v in g.items():
                vals[f'agg:{name}:{arm}:{f}'] = f'{v:.3f}'
            cells.append(f'{g["iqm"]:.3f} [{g["lo"]:.3f}, {g["hi"]:.3f}]')
        md.append(f'| {arm} (p8adv) | ' + ' | '.join(cells) + ' |')
    # writer R42: the two discriminators of the learned reward (FOCUS-D), clean cells merged over their batches (SN:
    # p8adv3 + p8adv4; GP: p9gn + p8adv5), ten reported seeds
    for arm, data, src in (('f_fix_adv_sn__anneal', sn, 'p8adv3 + p8adv4'), ('f_fix_adv_gp10_noln__anneal', gn, 'p9gn + p8adv5')):
        cells = []
        for name, tasks in (('all6', TASKS6), ('hard3', HARD)):
            g = aggregate(data, arm, tasks) if data else None
            if g is None:
                cells.append('–')
                continue
            for f, v in g.items():
                vals[f'agg:{name}:{arm}:{f}'] = f'{v:.3f}'
            cells.append(f'{g["iqm"]:.3f} [{g["lo"]:.3f}, {g["hi"]:.3f}]')
        md.append(f'| {arm} ({src}) | ' + ' | '.join(cells) + ' |')

    head = ('Paired differences (arm − reference, same seeds), normalised by the expert 128-episode mean; '
            '* = 95 % bootstrap interval excludes 0. Generated by scripts/focus/paired.py.')
    with open(os.path.join(TABLES, 'paired.md'), 'w') as f:
        f.write(head + '\n' + '\n'.join(md) + '\n')
    with open(os.path.join(TABLES, 'paired_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/paired.py; one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    with open(os.path.join(TABLES, 'paired.tex'), 'w') as f:
        f.write('% generated by scripts/focus/paired.py; \\input after paired_values.tex\n')
        f.write('% columns: set & task & arm & reference & difference [95 % CI] & seeds won\n')
        f.write('\n'.join(tex) + '\n')
    print(f'{sum(1 for k in vals if k.endswith(":diff"))} paired cells, '
          f'{sum(1 for k in vals if k.startswith("agg:") and k.endswith(":iqm"))} aggregates')


if __name__ == '__main__':
    main()
