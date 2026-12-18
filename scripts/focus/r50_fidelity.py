"""Writer R50 (1): how the final policies move — forward speed and stride (gait period) of each run of p12offset and of
its pair, relative to the expert's. Analysis of final checkpoints, no training.

usage (from the code-adv checkout, CPU only):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/r50_fidelity.py [--episodes 16] [--threads 6]

Per run: its final policy, deterministic, in the protocol env (termination on), --episodes episodes of up to 1000
steps. Length = mean episode length. Speed = median over episodes of the mean forward velocity (observation 5, the
root's forward velocity in DFlex's Hopper / Humanoid layout), / the same on the expert's eight clean demonstrations.
Stride = the gait period in steps: the shortest lag (10-200) whose autocorrelation of the standardised states after
step 100 is a local maximum within 80 % of the highest (the highest alone often falls on a multiple of the period;
episodes of at least 300 steps; median over episodes), / the expert's (same measure on its demonstrations); nan when
no episode is long enough or the policy does not move forward (speed below 0.1 of the expert's). Episodes whose state blows up (non-finite or |obs| > 1e3) are counted and left out.
Arms: f_fix_r50_off__anneal (pair f_fix_ot__anneal) and f_fix_r50_off__anneal__st45 (pair f_fix_ot__anneal__st45),
Hopper and Humanoid, seeds 100-500.

Writes results/data/r50_fidelity.tsv, results/tables/r50_offset.md and r50_offset_values.tex
(\\fv{r50off:<task>:<arm>:<score|length|speed|stride>}; arm = off, off_st45, ot, ot_st45).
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
import table  # noqa: E402

ARMS = {'off': 'f_fix_r50_off__anneal', 'off_st45': 'f_fix_r50_off__anneal__st45', 'ot': 'f_fix_ot__anneal',
        'ot_st45': 'f_fix_ot__anneal__st45'}
DEMO = {'hopper': 'DFlex_hopper_demos128_return4812_len1000.pt', 'humanoid': 'DFlex_humanoid_demos128_return8116_len984.pt'}
NAMES = {'hopper': 'Hopper', 'humanoid': 'Humanoid'}
SNAPSHOTS = {'off': 'p12offset', 'off_st45': 'p12offset', 'ot': 'p6rerun', 'ot_st45': 'p3main'}


def period_steps(x, lo=10, hi=200, frac=0.8):
    """Gait period in steps: the shortest lag whose autocorrelation is a local maximum within frac of the highest one
    (the highest alone often falls on a multiple of the period)."""
    x = x[100:].astype(np.float64)
    if len(x) < 300:
        return float('nan')
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    lags = list(range(lo, min(hi, len(x) // 2)))
    ac = np.array([(x[:-L] * x[L:]).sum() / np.sqrt((x[:-L] ** 2).sum() * (x[L:] ** 2).sum() + 1e-12) for L in lags])
    peaks = [i for i in range(1, len(ac) - 1) if ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] > 0]
    if not peaks:
        return float('nan')
    top = max(ac[i] for i in peaks)
    return float(lags[min(i for i in peaks if ac[i] >= frac * top)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--seeds', nargs='+', type=int, default=[100, 200, 300, 400, 500])
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from mineral.render.render_rollout import load_policy

    ids = R42.run_ids()
    rows = []
    for task in ('hopper', 'humanoid'):
        demos = [x.numpy() for x in R42.load_demos(R42.demo_file(DEMO[task]), 0, 8)]
        v_exp = float(np.mean([x[:, 5].mean() for x in demos]))
        p_exp = float(np.nanmedian([period_steps(x) for x in demos]))
        rows.append(dict(task=task, arm='expert', seed='', quantity='speed_raw', value=v_exp))
        rows.append(dict(task=task, arm='expert', seed='', quantity='stride_steps', value=p_exp))
        for short, arm in ARMS.items():
            for seed in a.seeds:
                R = R42.Reward(ids[(task, arm, seed)])
                env = R42.env_for(R.cfg, a.episodes, int(R.cfg.seed) + 12345, noterm=False)
                act, _ = load_policy(R.logdir, env, 'cpu')
                X, _, lens = R42.rollout(env, act, 1000, noterm=False)
                eps = [X[e, :int(lens[e]) + 1].numpy() for e in range(X.shape[0])]
                bad = [bool((~np.isfinite(x)).any() or np.abs(x).max() > 1e3) for x in eps]
                good = [x for x, b in zip(eps, bad) if not b]
                q = dict(length=float(lens.float().mean()), exploded_episodes=float(sum(bad)),
                         speed=float(np.median([x[:, 5].mean() for x in good])) / v_exp if good else float('nan'),
                         stride=float(np.nanmedian([period_steps(x) for x in good])) / p_exp
                         if any(len(x) >= 300 for x in good) else float('nan'))
                if q['speed'] < 0.1:  # a policy that does not move forward has no stride to compare
                    q['stride'] = float('nan')
                for k, v in q.items():
                    rows.append(dict(task=task, arm=short, seed=seed, quantity=k, value=v))
                print(f'{task} {short} s{seed}: ' + ', '.join(f'{k} {v:.3f}' for k, v in q.items()), flush=True)
    out = os.path.join(table.DATA, 'r50_fidelity.tsv')
    with open(out, 'w') as f:
        w = csv.DictWriter(f, fieldnames=['task', 'arm', 'seed', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    summarize(rows)


def summarize(rows):
    agg = {}
    for r in rows:
        agg.setdefault((r['task'], r['arm'], r['quantity']), []).append(float(r['value']))
    for short in ARMS:
        snap = os.path.join(table.DATA, f'snapshot_{SNAPSHOTS[short]}.tsv')
        for r in csv.DictReader(open(snap), delimiter='\t'):
            if r['arm'] == ARMS[short] and r['task'] in DEMO and r['seed'] in ('100', '200', '300', '400', '500'):
                agg.setdefault((r['task'], short, 'score'), []).append(float(r['return_norm']))
    g = lambda *k: float(np.nanmean(agg[k])) if k in agg else float('nan')  # noqa: E731
    vals = {}
    md = ['## R50 (1): stationary-relative transport cost — score, length, speed, stride (seeds 100-500)', '',
          'Score = protocol return / expert. Length, speed and stride from each final policy\'s own rollouts (16 '
          'episodes); speed and stride / the expert\'s (its eight clean demonstrations: forward velocity '
          f"{g('hopper', 'expert', 'speed_raw'):.2f} / {g('humanoid', 'expert', 'speed_raw'):.2f}, gait period "
          f"{g('hopper', 'expert', 'stride_steps'):.0f} / {g('humanoid', 'expert', 'stride_steps'):.0f} steps on Hopper / Humanoid).", '',
          '| task | demonstrations | reward | score | length | speed / expert | stride / expert |', '|:-|:-|:-|-:|-:|-:|-:|']
    label = {'ot': ('clean', 'transport (as in the paper)'), 'off': ('clean', 'transport + offset'),
             'ot_st45': ('45 % standing', 'transport (as in the paper)'), 'off_st45': ('45 % standing', 'transport + offset')}
    for t in DEMO:
        for short in ('ot', 'off', 'ot_st45', 'off_st45'):
            for q in ('score', 'length', 'speed', 'stride', 'exploded_episodes'):
                if (t, short, q) in agg:
                    vals[f'r50off:{t}:{short}:{q}'] = f'{g(t, short, q):.2f}'
            d, r = label[short]
            md.append(f"| {NAMES[t]} | {d} | {r} | {g(t, short, 'score'):.3f} | {g(t, short, 'length'):.0f} | "
                      f"{g(t, short, 'speed'):.2f} | {g(t, short, 'stride'):.2f} |")
    ex = sum(v for (t, s, q), vs in agg.items() if q == 'exploded_episodes' for v in vs)
    md += ['', f'Episodes left out of speed and stride because their state blew up (CPU simulator): {ex:.0f}.']
    open(os.path.join(table.TABLES, 'r50_offset.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r50_offset_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r50_fidelity.py (writer R50 (1)); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))
    print(f'{len(vals)} macros')


if __name__ == '__main__':
    main()
