"""Writer R69 (2) and (3): the combining table on Ant (as R55 (1) on SNU) and the mean reward over the bank on Hopper / Ant / Humanoid.

usage (code-adv, CPU): CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/r69_ant.py [--episodes 16] [--draws 16]

Rows (seeds 100-500, W = 1, cosine cost): 8 sampled soft = p11window f_fix_win1; 1 random = p13wink f_fix_win1_k1; all 8,000 nearest =
p11nearest f_fix_r49_a2 (same reward as the hard minimum over BestOfK's whole bank, checked in R69); all 8,000 soft = p23all
f_fix_win1_all; mean reward over all 8,000 = p23mean f_fix_win1_mean (all __anneal). Speed / expert, standing and early weight on the
Ant rows exactly as r55_report.py (each final policy's 16 deterministic episodes; forward velocity = observation 5; standing = speed
below 0.1 of the expert's; early weight = the arm's own rule on expert frames t < 50). R69 (2): per-task score of the mean arm with the
fixed reading (at least 0.8 on 4 of 5 seeds -> walks there; below 0.5 on 4 of 5 -> does not carry over) and its paired differences to
K = 8 and K = 1. R69 (3) reading: all-soft below 0.5 on 4 of 5 AND mean above 0.8 on 4 of 5 -> the select / average contrast holds.
Writes results/data/r69_ant.tsv, results/tables/r69_ant.md and r69_ant_values.tex (\\fv{r69a:<cell>:<stat>}, \\fv{r69m2:<task>:<stat>}).
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cutgap  # noqa: E402
import r42_diag as R42  # noqa: E402
import r55_report as R55  # noqa: E402
import table  # noqa: E402

SEEDS = (100, 200, 300, 400, 500)
DEMO = 'DFlex_ant_demos128_return9318_len1000.pt'
CELLS = {'soft8': ('f_fix_win1__anneal', 'p11window', 'soft8', '8 sampled, relative soft (default)'),
         'k1': ('f_fix_win1_k1__anneal', 'p13wink', None, '1 random (K = 1)'),
         'hardall': ('f_fix_r49_a2__anneal', 'p11nearest', 'hardall', 'all 8,000, nearest (a2)'),
         'softall': ('f_fix_win1_all__anneal', 'p23all', 'softall', 'all 8,000, relative soft'),
         'mean': ('f_fix_win1_mean__anneal', 'p23mean', None, 'all 8,000, mean of the K = 1 reward')}


def snap(batch, arm, task):
    rows = csv.DictReader(open(os.path.join(table.DATA, f'snapshot_{batch}.tsv')), delimiter='\t')
    return {int(r['seed']): float(r['return_norm']) for r in rows if r['arm'] == arm and r['task'] == task and int(r['seed']) in SEEDS}


def boot(d, rng):
    return np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--draws', type=int, default=16)
    ap.add_argument('--threads', type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from mineral.render.render_rollout import load_policy
    rng, gen = np.random.default_rng(0), torch.Generator().manual_seed(0)
    ids = R42.run_ids()
    demos = R42.load_demos(R42.demo_file(DEMO), 0, 8)
    v_exp = float(np.mean([x[:, 5].mean().item() for x in demos]))
    rows, per = [], {}
    for cell, (arm, batch, rule, _) in CELLS.items():
        sc = snap(batch, arm, 'ant')
        for seed in SEEDS:
            R = R42.Reward(ids[('ant', arm, seed)])
            env = R42.env_for(R.cfg, a.episodes, int(R.cfg.seed) + 12345, noterm=False)
            rms = cutgap.load_obs_rms(R.logdir, env, R.cfg)
            act, _ = load_policy(R.logdir, env, 'cpu')
            X, _, lens = R42.rollout(env, act, 1000, noterm=False)
            eps = [X[e, :int(lens[e]) + 1] for e in range(X.shape[0])]
            good = [x for x in eps if bool(torch.isfinite(x).all()) and float(x.abs().max()) <= 1e3]
            speed = float(np.median([x[:, 5].mean().item() for x in good])) / v_exp if good else float('nan')
            q = dict(score=sc[seed], length=float(lens.float().mean()), speed=speed, standing=float(speed < 0.1),
                     exploded=float(len(eps) - len(good)))
            if rule is not None and good:
                norm = (lambda x: rms['obs'].normalize(x)) if rms is not None else (lambda x: x)
                bank = norm(torch.stack([s[:-1] for s in demos]).float())
                L = bank.shape[1]
                bank_flat, frame = bank.reshape(-1, bank.shape[-1]), torch.arange(L).repeat(bank.shape[0])
                rs, ls = [], []
                for x in good:
                    z = norm(x[1:].float())
                    w = R55.early_weight(rule, z, bank_flat, frame, a.draws, gen)
                    step = torch.arange(1, len(z) + 1)
                    rs.append(w[step <= R55.EARLY])
                    ls.append(w[step > R55.EARLY])
                r_, l_ = torch.cat(rs), torch.cat(ls)
                q.update(early_all=float(torch.cat([r_, l_]).mean()), early_first50=float(r_.mean()), early_later=float(l_.mean()))
            per[(cell, seed)] = q
            rows += [dict(cell=cell, seed=seed, quantity=k, value=v) for k, v in q.items()]
            print(f'ant {cell} s{seed}: ' + ', '.join(f'{k} {v:.3f}' for k, v in q.items()), flush=True)
    with open(os.path.join(table.DATA, 'r69_ant.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=['cell', 'seed', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    vals = {}
    md = ['## R69 (3): combining matches on Ant (as R55 (1) on SNU), seeds 100-500', '',
          'Score = protocol return / expert. Speed / expert, standing and early weight from each final policy\'s 16 deterministic CPU '
          'episodes (r55_report.py\'s rules). Early weight: overall / first 50 steps after a reset / later.', '',
          '| candidates and rule | score | per seed | speed | standing | early weight | excluded |', '|:-|-:|:-|-:|-:|:-|-:|']
    for cell, (_, _, rule, label) in CELLS.items():
        g = lambda k: [per[(cell, s)].get(k, float('nan')) for s in SEEDS]  # noqa: E731
        sc, sp, stn, ex = g('score'), g('speed'), g('standing'), g('exploded')
        vals.update({f'r69a:{cell}:score': f'{np.mean(sc):.3f}', f'r69a:{cell}:speed': f'{np.nanmean(sp):.2f}',
                     f'r69a:{cell}:standing': str(int(np.nansum(stn))), f'r69a:{cell}:excluded': str(int(np.sum(ex)))})
        ew = '–'
        if rule is not None:
            e = [np.nanmean(g(k)) for k in ('early_all', 'early_first50', 'early_later')]
            ew = ' / '.join(f'{x:.2f}' for x in e)
            vals.update({f'r69a:{cell}:earlyall': f'{e[0]:.2f}', f'r69a:{cell}:earlyfirst50': f'{e[1]:.2f}', f'r69a:{cell}:earlylater': f'{e[2]:.2f}'})
        md.append(f'| {label} | {np.mean(sc):.3f} | ' + ' '.join(f'{x:.2f}' for x in sc) + f' | {np.nanmean(sp):.2f} | {int(np.nansum(stn))}/5 | {ew} | {int(np.sum(ex))} |')
    S = {c: np.array([per[(c, s)]['score'] for s in SEEDS]) for c in CELLS}
    md += ['', '| effect (paired by seed) | difference [95 % bootstrap] · wins |', '|:-|:-|']
    for name, a_, b_ in (('availability under soft (all - 8)', 'softall', 'soft8'), ('availability under nearest (a2) - 8 soft', 'hardall', 'soft8'),
                          ('selection in the full bank, nearest - soft', 'hardall', 'softall'), ('mean - all soft', 'mean', 'softall'),
                          ('mean - 8 soft', 'mean', 'soft8'), ('mean - 1 random', 'mean', 'k1')):
        d = S[a_] - S[b_]
        lo, hi = boot(d, rng)
        key = f'r69a:eff:{a_}_vs_{b_}'
        vals.update({f'{key}:d': f'{d.mean():+.3f}', f'{key}:lo': f'{lo:+.3f}', f'{key}:hi': f'{hi:+.3f}'})
        md.append(f'| {name} | {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] · {int((d > 0).sum())}/5 |')
    soft_low = int((S['softall'] < 0.5).sum())
    mean_high = int((S['mean'] > 0.8).sum())
    holds = soft_low >= 4 and mean_high >= 4
    md += ['', f'Reading (fixed in R69 (3)): all-soft below 0.5 on {soft_low}/5, mean above 0.8 on {mean_high}/5 -> the contrast between '
           f'selecting and averaging over the full bank {"holds" if holds else "does not hold"} on Ant.', '',
           '## R69 (2): mean reward over the bank on Hopper / Ant / Humanoid (SNU: R58 (3))', '',
           '| task | mean arm | per seed | >= 0.8 | < 0.5 | reading | mean - K8 | mean - K1 |', '|:-|-:|:-|-:|-:|:-|:-|:-|']
    for t in ('hopper', 'ant', 'humanoid'):
        m = snap('p23mean', 'f_fix_win1_mean__anneal', t)
        k8 = snap('p11window', 'f_fix_win1__anneal', t)
        k1 = snap('p13wink', 'f_fix_win1_k1__anneal', t)
        x, y8, y1 = (np.array([d[s] for s in SEEDS]) for d in (m, k8, k1))
        hi_n, lo_n = int((x >= 0.8).sum()), int((x < 0.5).sum())
        reading = 'walks there too' if hi_n >= 4 else ('does not carry over' if lo_n >= 4 else 'reported as is')
        cells = []
        for nm, y in (('k8', y8), ('k1', y1)):
            d = x - y
            l, h = boot(d, rng)
            vals.update({f'r69m2:{t}:mm{nm}:d': f'{d.mean():+.3f}', f'r69m2:{t}:mm{nm}:lo': f'{l:+.3f}', f'r69m2:{t}:mm{nm}:hi': f'{h:+.3f}'})
            cells.append(f'{d.mean():+.3f} [{l:+.3f}, {h:+.3f}]')
        vals.update({f'r69m2:{t}:score': f'{x.mean():.3f}', f'r69m2:{t}:ge08': str(hi_n), f'r69m2:{t}:lt05': str(lo_n)})
        md.append(f'| {t} | {x.mean():.3f} | ' + ' '.join(f'{v:.2f}' for v in x) + f' | {hi_n}/5 | {lo_n}/5 | {reading} | ' + ' | '.join(cells) + ' |')
    open(os.path.join(table.TABLES, 'r69_ant.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r69_ant_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r69_ant.py (writer R69 (2), (3)); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
