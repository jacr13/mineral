"""Writer R81: R72 on Humanoid. Full-bank relative soft selection (W = 1, tau 0.1) with the untrimmed bank, without the first 50
frames of each of the eight demonstrations (trim50start, frames 50-999) or without the last 50 (trim50end, frames 0-949).
Analysis of the final checkpoints of p34humtrim and its snapshot, no training.

usage (from the code-adv checkout, CPU only):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/r81_report.py [--episodes 16] [--draws 0]

Primary: score = protocol return / expert (128 deterministic final evaluations, unchanged expert denominator); start cut minus
end cut paired by seed (mean, wins, 95 % bootstrap, 10 000 resamples of the five pairs), with the untrimmed row.
R72's separate R55-style replay (labelled as such): per run, 16 deterministic episodes of its final policy on the CPU
simulator; speed / expert (median of the mean forward velocity, observation 5, / the expert's eight demonstrations),
standing = speed below 0.1 of the expert's, mean length, completion = share of episodes reaching 1000 steps, replay
exclusions = episodes whose state blew up. Starting-frame weight: for each policy's replay states, the weight the full-bank
soft rule (relative cosine, tau 0.1, the run's own normaliser) puts on frames t < 50 of the UNCUT bank (8000 states), split
into the policy's first 50 steps after a reset and its later steps. Expert speed early (t < 50) versus later (t >= 50).
Context: R72 (SNU, r72.tsv).
Writes results/data/r81.tsv, results/tables/r81.md and r81_values.tex (\\fv{r81:<cell>:<stat>}, \\fv{r81:eff:<name>:<d|lo|hi|wins>}).
"""
import argparse, csv, os, sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cutgap  # noqa: E402
import r42_diag as R42  # noqa: E402
import table  # noqa: E402
from r55_report import early_weight  # noqa: E402

TASK, DEMO = 'humanoid', 'DFlex_humanoid_demos128_return8116_len984.pt'
SEEDS = (100, 200, 300, 400, 500)
EARLY = 50
ARMS = {'none': ('f_fix_win1_all__anneal', (0, None)), 'start': ('f_fix_win1_all_trim50start__anneal', (50, None)),
        'end': ('f_fix_win1_all_trim50end__anneal', (0, 950))}
LAB = {'none': 'soft, untrimmed full bank (8000 states)', 'start': 'soft, full bank without the first 50 frames (50-999)',
       'end': 'soft, full bank without the last 50 frames (0-949)'}


def snap(arm):
    return {int(r['seed']): float(r['return_norm']) for r in csv.DictReader(open(os.path.join(table.DATA, 'snapshot_p34humtrim.tsv')),
                                                                            delimiter='\t')
            if r['task'] == TASK and r['arm'] == arm and int(r['seed']) in SEEDS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--summarize-only', action='store_true')
    a = ap.parse_args()
    path = os.path.join(table.DATA, 'r81.tsv')
    demos = R42.load_demos(R42.demo_file(DEMO), 0, 8)
    v_exp = float(np.mean([x[:, 5].mean().item() for x in demos]))
    v_early = float(np.mean([x[:EARLY, 5].mean().item() for x in demos])) / v_exp
    v_late = float(np.mean([x[EARLY:, 5].mean().item() for x in demos])) / v_exp
    if not a.summarize_only:
        torch.set_num_threads(a.threads)
        from mineral.render.render_rollout import load_policy

        ids = R42.run_ids()
        rows = []
        for short, (arm, cut) in ARMS.items():
            sc = snap(arm)
            for seed in SEEDS:
                rid = ids[(TASK, arm, seed)]
                R = R42.Reward(rid)
                dc = R.fc.get('demos', {}) or {}
                got = (int(dc.get('trim_start') or 0), None if dc.get('max_len') in (None, 'null') else int(dc['max_len']))
                assert got == cut, (arm, got, cut)
                env = R42.env_for(R.cfg, a.episodes, int(R.cfg.seed) + 12345, noterm=False)
                rms = cutgap.load_obs_rms(R.logdir, env, R.cfg)
                act, _ = load_policy(R.logdir, env, 'cpu')
                X, _, lens = R42.rollout(env, act, 1000, noterm=False)
                eps = [X[e, :int(lens[e]) + 1] for e in range(X.shape[0])]
                good = [x for x in eps if bool(torch.isfinite(x).all()) and float(x.abs().max()) <= 1e3]
                speed = float(np.median([x[:, 5].mean().item() for x in good])) / v_exp if good else float('nan')
                q = dict(score=sc[seed], replay_length=float(lens.float().mean()), replay_speed=speed,
                         replay_standing=float(speed < 0.1), replay_completion=float((lens >= 1000).float().mean()),
                         replay_exclusions=float(len(eps) - len(good)))
                if good:  # starting-frame weight on the UNCUT bank, the run's own normaliser
                    norm = (lambda x: rms['obs'].normalize(x)) if rms is not None else (lambda x: x)
                    bank = norm(torch.stack([s[:-1] for s in demos]).float())  # [8, 1000, d]
                    L = bank.shape[1]
                    bank_flat, frame = bank.reshape(-1, bank.shape[-1]), torch.arange(L).repeat(bank.shape[0])
                    ew_r, ew_l = [], []
                    for x in good:
                        z = norm(x[1:].float())
                        w = early_weight('softall', z, bank_flat, frame, 1, None)
                        step = torch.arange(1, len(z) + 1)
                        ew_r.append(w[step <= EARLY])
                        ew_l.append(w[step > EARLY])
                    q['startw_reset'] = float(torch.cat(ew_r).mean())
                    q['startw_later'] = float(torch.cat(ew_l).mean()) if any(len(e) for e in ew_l) else float('nan')
                rows += [dict(arm=short, seed=seed, run_id=rid, quantity=k, value=v) for k, v in q.items()]
                print(f'{short} s{seed} ({rid[:8]}): ' + ', '.join(f'{k} {v:.3f}' for k, v in q.items()), flush=True)
        with open(path, 'w') as f:
            w = csv.DictWriter(f, fieldnames=['arm', 'seed', 'run_id', 'quantity', 'value'], delimiter='\t')
            w.writeheader()
            w.writerows(rows)
    summarize(list(csv.DictReader(open(path), delimiter='\t')), v_early, v_late)


def summarize(rows, v_early, v_late):
    rng = np.random.default_rng(0)
    g = {}
    for r in rows:
        g.setdefault(r['arm'], {}).setdefault(r['quantity'].replace('replay_', ''), {})[int(r['seed'])] = float(r['value'])
    m = lambda x: float(np.nanmean([x[s] for s in SEEDS if s in x]))  # noqa: E731
    vals = {'r81:expert:speedearly': f'{v_early:.2f}', 'r81:expert:speedlate': f'{v_late:.2f}'}
    md = ['## r81: full-bank soft rule on Humanoid without the start / the end of the demonstrations (seeds 100-500)', '',
          'Score = protocol return / expert (128 deterministic final evaluations, unchanged expert denominator). Speed, standing, '
          'length, completion, exclusions and the starting-frame weight come from a separate R55-style replay (16 deterministic '
          'episodes of the final policy, CPU simulator), not from the standard evaluation.', '',
          f'Expert (eight demonstrations): forward speed in frames t < 50 = {v_early:.2f} of its mean, t >= 50 = {v_late:.2f}.', '',
          '| bank | score (mean) | per seed | seeds standing (replay speed < 0.1) | replay speed / expert | replay length | '
          'replay completion | replay exclusions | weight on uncut-bank frames t < 50: first 50 steps / later |',
          '|:-|-:|:-|-:|-:|-:|-:|-:|:-|']
    for c in ('none', 'start', 'end'):
        x = g[c]
        md.append(f"| {LAB[c]} | {m(x['score']):.3f} | {', '.join(f'{x['score'][s]:.3f}' for s in SEEDS)} | "
                  f"{int(sum(x['standing'][s] for s in SEEDS))}/5 | {m(x['speed']):.2f} | {m(x['length']):.0f} | {m(x['completion']):.2f} | "
                  f"{int(sum(x['exclusions'].values()))}/80 | {m(x.get('startw_reset', {})):.3f} / {m(x.get('startw_later', {})):.3f} |")
        vals.update({f'r81:{c}:score': f"{m(x['score']):.3f}", f'r81:{c}:speed': f"{m(x['speed']):.2f}",
                     f'r81:{c}:standing': f"{int(sum(x['standing'][s] for s in SEEDS))}",
                     f'r81:{c}:startwreset': f"{m(x.get('startw_reset', {})):.3f}", f'r81:{c}:startwlater': f"{m(x.get('startw_later', {})):.3f}"})
    md += ['', '| paired effect (by seed) | per-seed differences | mean | 95 % bootstrap | wins |', '|:-|:-|-:|:-|-:|']
    for name, (p, q, lab) in {'start_minus_end': ('start', 'end', 'without the first 50 minus without the last 50 (primary)'),
                              'start_minus_untrimmed': ('start', 'none', 'without the first 50 minus untrimmed'),
                              'end_minus_untrimmed': ('end', 'none', 'without the last 50 minus untrimmed')}.items():
        d = np.array([g[p]['score'][s] - g[q]['score'][s] for s in SEEDS])
        lo, hi = np.percentile(d[rng.integers(0, 5, (10000, 5))].mean(1), [2.5, 97.5])
        w = int((d > 0).sum())
        md.append(f"| {lab} | {', '.join(f'{v:+.3f}' for v in d)} | {d.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] | {w}/5 |")
        vals.update({f'r81:eff:{name}:d': f'{d.mean():+.3f}', f'r81:eff:{name}:lo': f'{lo:+.3f}', f'r81:eff:{name}:hi': f'{hi:+.3f}',
                     f'r81:eff:{name}:wins': f'{w}'})
    r72 = {}
    p72 = os.path.join(table.DATA, 'r72.tsv')
    if os.path.exists(p72):
        for r in csv.DictReader(open(p72), delimiter='\t'):
            if r['quantity'] == 'score':
                r72.setdefault(r['arm'], []).append(float(r['value']))
        md += ['', 'Context R72 (SNU Humanoid, same rule): without the first 50 ' + f"{np.mean(r72['start']):.3f}, without the last 50 "
               f"{np.mean(r72['end']):.3f}; untrimmed (R55) 0.150."]
    open(os.path.join(table.TABLES, 'r81.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r81_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r81_report.py (writer R81); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
