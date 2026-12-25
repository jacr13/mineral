"""Writer R72: the full-bank soft rule (W = 1, relative soft weighting at tau 0.1, every pooled state) on SNU Humanoid with
each demonstration without its first 50 steps (trim50start, frames 50-999) or without its last 50 (trim50end, frames 0-949).
Analysis of the final checkpoints of p26softtrim and the batch snapshot, no training.

usage (from the code-adv checkout, CPU only):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/r72_report.py [--episodes 16]

Primary: score = protocol return / expert (the 128 deterministic final evaluations, snapshot_p26softtrim.tsv, unchanged
128-episode expert denominator); paired start - end by seed (mean, wins, 95 % bootstrap interval, 10 000 resamples of the
five seed pairs). The standard evaluation records no speed, so motion comes from a separate R55-style replay (labelled as
such): per run, its final policy's own --episodes deterministic episodes on the CPU simulator, speed / expert (median of
the mean forward velocity, observation 5, / the expert's eight clean demonstrations), standing = speed below 0.1 of the
expert's (R55 threshold), mean length, completion = share of episodes reaching 1000 steps, replay exclusions = episodes
whose state blew up (non-finite or |x| > 1e3, CPU simulator). Context, no retraining: R55's untrimmed full-bank soft runs
(p16avail f_fix_win1_all__anneal, r55.tsv cell softall) and R54's nearest-state trims (p15trim, r54_trim.tsv).
Writes results/data/r72.tsv, results/tables/r72.md and r72_values.tex (\\fv{r72:<cell>:<stat>}, \\fv{r72:eff:<name>:<d|lo|hi|wins>}).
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

TASK, DEMO = 'snu_humanoid', 'DFlex_snu_demos128_return6246_len929.pt'
SEEDS = (100, 200, 300, 400, 500)
ARMS = {'start': 'f_fix_win1_all_trim50start__anneal', 'end': 'f_fix_win1_all_trim50end__anneal'}
LAB = {'start': 'soft, full bank without the first 50 steps (frames 50-999)',
       'end': 'soft, full bank without the last 50 steps (frames 0-949)',
       'softall': 'context R55: soft, untrimmed full bank (p16avail)',
       'r54start': 'context R54: nearest state, without the first 50 steps (p15trim)',
       'r54end': 'context R54: nearest state, without the last 50 steps (p15trim)'}


def snap(batch, arm):
    return {int(r['seed']): float(r['return_norm']) for r in csv.DictReader(open(os.path.join(table.DATA, f'snapshot_{batch}.tsv')),
                                                                            delimiter='\t')
            if r['task'] == TASK and r['arm'] == arm and int(r['seed']) in SEEDS}


def load_tsv(name, key, cell):
    out = {}
    for r in csv.DictReader(open(os.path.join(table.DATA, name)), delimiter='\t'):
        if r[key] == cell and int(r['seed']) in SEEDS:
            out.setdefault(r['quantity'], {})[int(r['seed'])] = float(r['value'])
    return out


def boot(d, rng):
    bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return np.percentile(bs, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--summarize-only', action='store_true')
    a = ap.parse_args()
    path = os.path.join(table.DATA, 'r72.tsv')
    if not a.summarize_only:
        torch.set_num_threads(a.threads)
        from mineral.render.render_rollout import load_policy

        ids = R42.run_ids()
        demos = R42.load_demos(R42.demo_file(DEMO), 0, 8)
        v_exp = float(np.mean([x[:, 5].mean().item() for x in demos]))
        rows = []
        for short, arm in ARMS.items():
            sc = snap('p26softtrim', arm)
            for seed in SEEDS:
                rid = ids[(TASK, arm, seed)]
                R = R42.Reward(rid)
                dc = R.fc.get('demos', {}) or {}
                assert (int(dc.get('trim_start') or 0), dc.get('max_len')) == ((50, None) if short == 'start' else (0, 950)), dc
                env = R42.env_for(R.cfg, a.episodes, int(R.cfg.seed) + 12345, noterm=False)
                act, _ = load_policy(R.logdir, env, 'cpu')
                X, _, lens = R42.rollout(env, act, 1000, noterm=False)
                eps = [X[e, :int(lens[e]) + 1] for e in range(X.shape[0])]
                good = [x for x in eps if bool(torch.isfinite(x).all()) and float(x.abs().max()) <= 1e3]
                speed = float(np.median([x[:, 5].mean().item() for x in good])) / v_exp if good else float('nan')
                q = dict(score=sc[seed], replay_length=float(lens.float().mean()), replay_speed=speed,
                         replay_standing=float(speed < 0.1), replay_completion=float((lens >= 1000).float().mean()),
                         replay_exclusions=float(len(eps) - len(good)))
                rows += [dict(arm=short, seed=seed, run_id=rid, quantity=k, value=v) for k, v in q.items()]
                print(f'{short} s{seed} ({rid[:8]}): ' + ', '.join(f'{k} {v:.3f}' for k, v in q.items()), flush=True)
        with open(path, 'w') as f:
            w = csv.DictWriter(f, fieldnames=['arm', 'seed', 'run_id', 'quantity', 'value'], delimiter='\t')
            w.writeheader()
            w.writerows(rows)
    summarize(list(csv.DictReader(open(path), delimiter='\t')))


def summarize(rows):
    rng = np.random.default_rng(0)
    cells = {}
    for short in ARMS:
        g = {}
        for r in rows:
            if r['arm'] == short:
                g.setdefault(r['quantity'].replace('replay_', ''), {})[int(r['seed'])] = float(r['value'])
        cells[short] = g
    r55 = load_tsv('r55.tsv', 'cell', 'softall')
    cells['softall'] = dict(score=r55['score'], speed=r55['speed'], standing=r55['standing'], length=r55['length'],
                            exploded_episodes=r55.get('exploded_episodes', {}))
    for k, arm in (('r54start', 'start'), ('r54end', 'end')):
        r = load_tsv('r54_trim.tsv', 'arm', arm)
        cells[k] = dict(score=r['score'], speed=r['speed'], standing=r['standing'], length=r['length'],
                        exploded_episodes=r.get('exploded_episodes', {}))
    vals = {}
    md = ['## r72: full-bank soft rule on SNU Humanoid without the start / the end of the demonstrations (seeds 100-500)', '',
          'Score = protocol return / expert (128 deterministic final evaluations, unchanged expert denominator). Speed, standing, '
          'length, completion and exclusions come from a separate R55-style replay (16 deterministic episodes of the final '
          'policy, CPU simulator), not from the standard evaluation.', '',
          '| bank | score (mean) | per seed | seeds standing (replay speed < 0.1) | replay speed / expert | replay length | '
          'replay completion | replay exclusions |', '|:-|-:|:-|-:|-:|-:|-:|-:|']
    m = lambda x: float(np.mean([x[s] for s in SEEDS]))  # noqa: E731
    for c in ('start', 'end', 'softall', 'r54start', 'r54end'):
        g = cells[c]
        comp = f"{m(g['completion']):.2f}" if 'completion' in g else 'n/a'
        exc = int(sum(g.get('exclusions', g.get('exploded_episodes', {})).values()))
        md.append(f"| {LAB[c]} | {m(g['score']):.3f} | {', '.join(f'{g['score'][s]:.3f}' for s in SEEDS)} | "
                  f"{int(sum(g['standing'][s] for s in SEEDS))}/5 | {m(g['speed']):.2f} | {m(g['length']):.0f} | {comp} | {exc} |")
        vals.update({f'r72:{c}:score': f"{m(g['score']):.3f}", f'r72:{c}:speed': f"{m(g['speed']):.2f}",
                     f'r72:{c}:standing': f"{int(sum(g['standing'][s] for s in SEEDS))}"})
    md += ['', '| paired effect (by seed) | per-seed differences | mean | 95 % bootstrap | wins |', '|:-|:-|-:|:-|-:|']
    effs = {'start_minus_end': ('start', 'end', 'soft: without the first 50 minus without the last 50'),
            'start_minus_untrimmed': ('start', 'softall', 'soft: without the first 50 minus untrimmed (R55)'),
            'end_minus_untrimmed': ('end', 'softall', 'soft: without the last 50 minus untrimmed (R55)'),
            'soft_minus_nearest_start': ('start', 'r54start', 'without the first 50: soft minus nearest state (R54)'),
            'soft_minus_nearest_end': ('end', 'r54end', 'without the last 50: soft minus nearest state (R54)')}
    for name, (x, y, lab) in effs.items():
        d = np.array([cells[x]['score'][s] - cells[y]['score'][s] for s in SEEDS])
        lo, hi = boot(d, rng)
        wins = int((d > 0).sum())
        md.append(f"| {lab} | {', '.join(f'{v:+.3f}' for v in d)} | {d.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] | {wins}/5 |")
        vals.update({f'r72:eff:{name}:d': f'{d.mean():+.3f}', f'r72:eff:{name}:lo': f'{lo:+.3f}',
                     f'r72:eff:{name}:hi': f'{hi:+.3f}', f'r72:eff:{name}:wins': f'{wins}'})
    open(os.path.join(table.TABLES, 'r72.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r72_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r72_report.py (writer R72); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
