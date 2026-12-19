"""Writer R54: the nearest-state reward (R49 a2) on SNU Humanoid with each demonstration without its first 50 steps (start
from rest removed) or without its last 50 (control). Analysis of the final checkpoints of p15trim, no training.

usage (from the code-adv checkout, CPU only):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/r54_trim.py [--episodes 16]

Per run (seeds 100-500): score (protocol return / expert, snapshot_p15trim.tsv), paired differences to the untrimmed a2
(f_fix_r49_a2__anneal, p11nearest) and to the transport reward (f_fix_ot__anneal, p6rerun); from its final policy's own
16 deterministic episodes: length, speed / expert (median of the mean forward velocity, observation 5, / the expert's eight
clean demonstrations), standing = speed below 0.1 of the expert's; and check 1 of R51 (A): the share of the policy's
states whose nearest pooled demonstration state (cosine, in the run's own normalised space, the run's own trimmed bank)
lies in the first 50 steps of the original demonstrations' timeline (trim-start bank: index + 50, so 0 by construction;
trim-end: the index itself).
Writes results/data/r54_trim.tsv, results/tables/r54_trim.md and r54_trim_values.tex (\\fv{r54:<start|end>:<stat>}).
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
import r42_diag as R42  # noqa: E402
import r49_audit as A  # noqa: E402
import table  # noqa: E402
from r51_a2_check import nn_time_index  # noqa: E402

TASK = 'snu_humanoid'
DEMO = 'DFlex_snu_demos128_return6246_len929.pt'
SEEDS = (100, 200, 300, 400, 500)
ARMS = {'start': ('f_fix_r49_a2_trim50start__anneal', 50), 'end': ('f_fix_r49_a2_trim50end__anneal', 0)}
PAIRS = {'a2': ('f_fix_r49_a2__anneal', 'p11nearest'), 'ot': ('f_fix_ot__anneal', 'p6rerun')}


def snap(batch, arm):
    return {int(r['seed']): float(r['return_norm']) for r in csv.DictReader(open(os.path.join(table.DATA, f'snapshot_{batch}.tsv')),
                                                                            delimiter='\t')
            if r['task'] == TASK and r['arm'] == arm and int(r['seed']) in SEEDS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--threads', type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from mineral.render.render_rollout import load_policy

    ids = R42.run_ids()
    demos = [x.numpy() for x in R42.load_demos(R42.demo_file(DEMO), 0, 8)]
    v_exp = float(np.mean([x[:, 5].mean() for x in demos]))
    rows = []
    for short, (arm, off) in ARMS.items():
        sc = snap('p15trim', arm)
        for seed in SEEDS:
            R = A.CostReward(ids[(TASK, arm, seed)], cost='nearest_cosine')
            env = R42.env_for(R.cfg, a.episodes, int(R.cfg.seed) + 12345, noterm=False)
            R.setup(env)
            dc = R.fc.get('demos', {}) or {}  # the run's own bank: its demonstrations as its loader cut them
            ts, ml = int(dc.get('trim_start') or 0), dc.get('max_len')
            assert ts == off, (arm, ts, off)
            R.bank = R.bank[:, ts:] if ml in (None, 'null') else R.bank[:, ts:][:, :int(ml)]
            act, _ = load_policy(R.logdir, env, 'cpu')
            X, _, lens = R42.rollout(env, act, 1000, noterm=False)
            eps = [X[e, :int(lens[e]) + 1] for e in range(X.shape[0])]
            good = [x for x in eps if bool(torch.isfinite(x).all()) and float(x.abs().max()) <= 1e3]
            speed = float(np.median([x[:, 5].mean().item() for x in good])) / v_exp
            ti = nn_time_index(R, good) + off  # time index in the original demonstrations' timeline
            q = dict(score=sc[seed], length=float(lens.float().mean()), speed=speed, standing=float(speed < 0.1),
                     nn_first50=float((ti < 50).mean()), nn_median_index=float(np.median(ti)),
                     exploded_episodes=float(len(eps) - len(good)))
            rows += [dict(arm=short, seed=seed, quantity=k, value=v) for k, v in q.items()]
            print(f'{short} s{seed}: ' + ', '.join(f'{k} {v:.3f}' for k, v in q.items()), flush=True)
    with open(os.path.join(table.DATA, 'r54_trim.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=['arm', 'seed', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    summarize(rows)


def summarize(rows):
    rng = np.random.default_rng(0)
    get = lambda arm, q: {int(r['seed']): float(r['value']) for r in rows if r['arm'] == arm and r['quantity'] == q}  # noqa: E731
    vals, md = {}, ['## R54: nearest-state reward (a2) on SNU Humanoid without the start / the end of the demonstrations '
                    '(seeds 100-500)', '',
                    '| demonstrations | score | per seed | seeds standing | speed / expert | length | nearest in first 50 '
                    'steps | paired vs untrimmed a2 | paired vs transport |', '|:-|-:|:-|-:|-:|-:|-:|:-|:-|']
    lab = {'start': 'without the first 50 steps', 'end': 'without the last 50 steps (control)'}
    for short in ARMS:
        s, sp, ln, st, nn = (get(short, q) for q in ('score', 'speed', 'length', 'standing', 'nn_first50'))
        cells = []
        for pk, (parm, pb) in PAIRS.items():
            p = snap(pb, parm)
            d = np.array([s[k] - p[k] for k in SEEDS])
            bs = d[rng.integers(0, 5, (10000, 5))].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            cells.append(f'{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]')
            vals.update({f'r54:{short}:vs{pk}:d': f'{d.mean():+.3f}', f'r54:{short}:vs{pk}:lo': f'{lo:+.3f}',
                         f'r54:{short}:vs{pk}:hi': f'{hi:+.3f}'})
        m = lambda x: float(np.mean(list(x.values())))  # noqa: E731
        vals.update({f'r54:{short}:score': f'{m(s):.3f}', f'r54:{short}:speed': f'{m(sp):.2f}',
                     f'r54:{short}:standing': f'{int(sum(st.values()))}', f'r54:{short}:nnfirst50': f'{m(nn):.2f}'})
        md.append(f"| {lab[short]} | {m(s):.3f} | {', '.join(f'{s[k]:.2f}' for k in SEEDS)} | {int(sum(st.values()))}/5 | "
                  f"{m(sp):.2f} | {m(ln):.0f} | {m(nn):.2f} | {cells[0]} | {cells[1]} |")
    ex = sum(float(r['value']) for r in rows if r['quantity'] == 'exploded_episodes')
    md += ['', 'Untrimmed a2 (R51 (A)): 0.174; transport (p6rerun): see paired. Nearest in first 50 steps: share of the policy\'s '
           'states whose nearest pooled demonstration state lies in the first 50 steps of the original timeline (the run\'s own '
           f'bank). Episodes left out (state blew up, CPU simulator): {ex:.0f}.']
    open(os.path.join(table.TABLES, 'r54_trim.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r54_trim_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r54_trim.py (writer R54); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
