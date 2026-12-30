"""Writer R93: one random draw (K = 1, W = 1) against nearest in bank on the SNU banks without the first 50 frames and
without the last 50 frames per walk (7600 states each), original expert, first eight clean walks, seeds 100-500, paired.
New: p42drawtrim (one draw, both cuts). Reused: p15trim nearest (both cuts), intact controls p13wink one draw and
p11nearest nearest (same seeds). Analysis only, no training.

usage (from the code-adv checkout, CPU only; after `table.py p42drawtrim --expect 5`):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD .venv/bin/python scripts/focus/r93_report.py [--episodes 16] [--summarize-only]

Primary: one draw minus nearest in final normalised return (128 deterministic final evaluations, unchanged SNU
denominator) on the bank without the first 50 frames, paired by seed: per-seed differences, mean, wins, 95 % bootstrap
(10 000 resamples of the five seed pairs). Same contrast without the last 50 frames and intact; each rule's start-cut
minus end-cut. Checks per new run: resolved config against the intact one-draw run of the same seed (p13wink) with only
the bank keys allowed to differ (run identity reported separately); bank = the first eight demonstrations, frames kept
7600 (8 x 950 from walks of 1000 frames, no padding), equal to the original frames 50-999 / 0-949. Same check for the
reused nearest runs against p11nearest. Hardware (info.json), commit, actual agent steps, training seconds per run.
Replay (exploratory, separate): R72's protocol via r84_report.replay on the ten new policies at 1M / 2M / 4M / 8M and the
final checkpoint (own normalisers): speed / expert, standing (< 0.1), completion, exclusions. The start-frame weight is
not reported for one draw (a uniform draw puts 400 / 8000 = 0.05 of its weight on the uncut first 50 frames whatever
the state). Writes results/data/r93.tsv, results/tables/r93.md, r93_values.tex.
"""
import argparse, csv, json, os, sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r42_diag as R42  # noqa: E402
import r84_report as R84  # noqa: E402
import table  # noqa: E402

TASK, SEEDS, CKS, RESULTS = 'snu_humanoid', (100, 200, 300, 400, 500), R84.CKS, R84.RESULTS
CELLS = {('draw', 'start'): ('p42drawtrim', 'f_fix_win1_k1_trim50start__anneal'),
         ('draw', 'end'): ('p42drawtrim', 'f_fix_win1_k1_trim50end__anneal'),
         ('draw', 'none'): ('p13wink', 'f_fix_win1_k1__anneal'),
         ('near', 'start'): ('p15trim', 'f_fix_r49_a2_trim50start__anneal'),
         ('near', 'end'): ('p15trim', 'f_fix_r49_a2_trim50end__anneal'),
         ('near', 'none'): ('p11nearest', 'f_fix_r49_a2__anneal')}
CUT = {'start': (50, None), 'end': (0, 950), 'none': (0, None)}
RULE = {'draw': 'one random draw (K = 1)', 'near': 'nearest in bank'}
BANK = {'start': 'without the first 50 frames (7600)', 'end': 'without the last 50 frames (7600)', 'none': 'intact (8000)'}
BANK_KEYS = ('agent.focus.demos.trim_start', 'agent.focus.demos.max_len')
IDENT = ('seed', 'logdir', 'agent.snapshot_steps', 'cluster_run_id', 'git_commit', 'slurm_job_id', 'run_name', 'wandb')
MECH = ('resume_exit_code',)  # run mechanics (exit code that asks the supervisor to resume), not a training setting


def snap(batch, arm):
    p = os.path.join(table.DATA, f'snapshot_{batch}.tsv')
    return {int(r['seed']): r for r in csv.DictReader(open(p), delimiter='\t')
            if r['task'] == TASK and r['arm'] == arm and int(r['seed']) in SEEDS} if os.path.exists(p) else {}


def flat(d, p=''):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(flat(v, f'{p}{k}.'))
        else:
            out[f'{p}{k}'] = v
    return out


def cfg(rid):
    p = os.path.join(RESULTS, rid, 'results', 'resolved_config.yaml')
    return flat(yaml.safe_load(open(p))) if os.path.exists(p) else None


def gpu(rid):
    p = os.path.join(RESULTS, rid, 'results', 'info.json')
    if not os.path.exists(p):
        return '?'
    g = json.load(open(p)).get('environment', {}).get('gpus') or [{}]
    return g[0].get('name', '?').replace('NVIDIA ', '').replace('GeForce ', '')


def cfg_diff(a, b):
    """(keys in both with different values, keys present in one config only with their value), identity excluded."""
    both = sorted(k for k in set(a) & set(b) if a[k] != b[k] and not k.startswith(IDENT))
    one = sorted(f'{k}={a.get(k, b.get(k))}' for k in set(a) ^ set(b) if not k.startswith(IDENT))
    return both, one


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--summarize-only', action='store_true')
    a = ap.parse_args()
    path = os.path.join(table.DATA, 'r93.tsv')
    demos = R42.load_demos(R42.demo_file(R84.DEMO), 0, 8)
    assert all(len(x) == 1001 for x in demos), [len(x) for x in demos]
    vexp = float(np.mean([x[:, 5].mean().item() for x in demos]))
    if not a.summarize_only:
        torch.set_num_threads(a.threads)
        rows = []
        for c in ('start', 'end'):
            batch, arm = CELLS[('draw', c)]
            for s, r in sorted(snap(batch, arm).items()):
                rid = r['run_id']
                for ck in CKS:
                    if not os.path.exists(os.path.join(RESULTS, rid, 'results', 'ckpt', ck + '.pth')):
                        continue
                    q, _ = R84.replay(rid, ck, 'hardall', demos, vexp, a.episodes)
                    q = {k: v for k, v in q.items() if not k.startswith('startw')}
                    rows += [dict(cond=c, seed=s, ckpt=ck, run_id=rid, quantity=k, value=v) for k, v in q.items()]
                    print(f'draw {c} s{s} {ck} ({rid[:8]}): ' + ', '.join(f'{k} {v:.3f}' for k, v in q.items()), flush=True)
        with open(path, 'w') as f:
            w = csv.DictWriter(f, fieldnames=['cond', 'seed', 'ckpt', 'run_id', 'quantity', 'value'], delimiter='\t')
            w.writeheader()
            w.writerows(rows)
    summarize(demos, list(csv.DictReader(open(path), delimiter='\t')) if os.path.exists(path) else [])


def summarize(demos, rows):
    rng = np.random.default_rng(0)
    S = {k: snap(*v) for k, v in CELLS.items()}
    sc = {k: {s: float(r['return_norm']) for s, r in v.items()} for k, v in S.items()}
    vals, md = {}, ['## R93: one random draw against nearest in bank on SNU walks without the slow start (seeds 100-500)', '',
                    'Score = protocol return / expert (128 deterministic final evaluations, unchanged SNU denominator). '
                    'Original expert, first eight clean walks; T = 32, 64 environments, 15M interactions.', '']
    md += ['| rule | bank | batch / arm | ' + ' | '.join(f's{s}' for s in SEEDS) + ' | mean | below 0.5 |', '|:-|:-|:-|' + '-:|' * 7]
    for (rule, c), (batch, arm) in CELLS.items():
        x = sc[(rule, c)]
        m = np.mean(list(x.values())) if x else float('nan')
        md.append(f'| {RULE[rule]} | {BANK[c]} | {batch} / {arm} | ' + ' | '.join(f'{x[s]:.3f}' if s in x else '-' for s in SEEDS) +
                  f' | {m:.3f} | {sum(v < 0.5 for v in x.values())}/{len(x)} |')
        vals[f'r93:{rule}:{c}:mean'] = f'{m:.3f}'
    md += ['', '| contrast | per seed | mean [95 % bootstrap] | wins |', '|:-|:-|:-|-:|']
    con = {'start': (('draw', 'start'), ('near', 'start'), 'one draw minus nearest, without the first 50 (primary)'),
           'end': (('draw', 'end'), ('near', 'end'), 'one draw minus nearest, without the last 50'),
           'none': (('draw', 'none'), ('near', 'none'), 'one draw minus nearest, intact (R80 runs)'),
           'draw_se': (('draw', 'start'), ('draw', 'end'), 'one draw: start cut minus end cut'),
           'near_se': (('near', 'start'), ('near', 'end'), 'nearest: start cut minus end cut')}
    for name, (p, q, lab) in con.items():
        ss = [s for s in SEEDS if s in sc[p] and s in sc[q]]
        if len(ss) < 2:
            md.append(f'| {lab} | missing ({len(ss)} pairs) | | |')
            continue
        d = np.array([sc[p][s] - sc[q][s] for s in ss])
        lo, hi = R84.boot(d, rng)
        md.append(f"| {lab} | {', '.join(f'{v:+.3f}' for v in d)} | {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | {int((d > 0).sum())}/{len(ss)} |")
        vals.update({f'r93:{name}:d': f'{d.mean():+.3f}', f'r93:{name}:lo': f'{lo:+.3f}', f'r93:{name}:hi': f'{hi:+.3f}',
                     f'r93:{name}:wins': str(int((d > 0).sum()))})
    # checks: config diffs, banks, hardware, budgets
    md += ['', '### Runs, checks and hardware', '', '| rule | bank | seed | run | commit | GPU | agent steps | training h | '
           'keys differing from the intact run (identity excluded) | bank frames |', '|:-|:-|-:|:-|:-|:-|-:|-:|:-|-:|']
    problems, added = [], {}
    for (rule, c), v in S.items():
        for s in SEEDS:
            r = v.get(s)
            if r is None:
                md.append(f'| {RULE[rule]} | {BANK[c]} | {s} | missing | | | | | | |')
                problems.append(f'missing {rule} {c} s{s}')
                continue
            ca, cb = cfg(r['run_id']), cfg(S[(rule, 'none')][s]['run_id']) if s in S[(rule, 'none')] else None
            if ca is None or cb is None:
                dk, frames = 'config not local', '?'
            else:
                dk, only = cfg_diff(ca, cb)
                if only:
                    added.setdefault(tuple(only), []).append(f'{rule} {c} s{s}')
                ts, ml = int(ca.get('agent.focus.demos.trim_start') or 0), ca.get('agent.focus.demos.max_len')
                ml = None if ml in (None, 'null') else int(ml)
                assert (ts, ml) == CUT[c], (rule, c, s, ts, ml)
                assert int(ca['agent.focus.demos.n_trajs']) == 8 and str(ca['agent.focus.demos.path']).endswith(R84.DEMO), (rule, c, s)
                kept = [x[:-1][ts:ml] for x in demos]
                orig = [x[:-1] for x in demos]
                assert all(torch.equal(k, o[CUT[c][0]:CUT[c][1]]) for k, o in zip(kept, orig))
                frames = sum(len(k) for k in kept)
                if c != 'none' and not set(dk) <= set(BANK_KEYS + MECH):
                    problems.append(f'config {rule} {c} s{s}: {[k for k in dk if k not in BANK_KEYS + MECH]}')
                dk = ', '.join(dk) or 'none'
            md.append(f"| {RULE[rule]} | {BANK[c]} | {s} | {r['run_id'][:8]} | {r['commit']} | {gpu(r['run_id'])} | "
                      f"{int(float(r['agent_steps'])):,} | {float(r['train_seconds']) / 3600:.2f} | {dk} | {frames} |")
    for only, who in added.items():
        md.append(f"Keys present in only one of the two configs (build difference; value shown): {', '.join(only)} ({len(who)} runs: {', '.join(who)}).")
    md += ['', 'Problems: ' + ('; '.join(problems) if problems else 'none (all twenty runs present; only the bank keys differ '
                                                                        'from the intact run of the same rule and seed, plus resume_exit_code (run mechanics) on the reused nearest runs).'), '']
    # replays
    g = {}
    for r in rows:
        g.setdefault((r['cond'], r['ckpt']), {}).setdefault(r['quantity'].replace('replay_', ''), {})[int(r['seed'])] = float(r['value'])
    if g:
        md += ['### Replays of the new one-draw policies (exploratory; R72 protocol, 16 deterministic CPU episodes per checkpoint)', '',
               '| bank | checkpoint | speed / expert per seed | standing (< 0.1) | completion | exclusions |', '|:-|:-|:-|-:|-:|-:|']
        for c in ('start', 'end'):
            for ck in CKS:
                x = g.get((c, ck))
                if not x:
                    continue
                sp = x.get('speed', {})
                md.append(f"| {BANK[c]} | {ck} | {', '.join(f'{sp[s]:.2f}' if s in sp else '-' for s in SEEDS)} | "
                          f"{int(sum(x.get('standing', {}).values()))}/{len(sp)} | "
                          f"{float(np.mean(list(x.get('completion', {}).values()))):.2f} | "
                          f"{int(sum(x.get('exclusions', {}).values()))}/{16 * len(sp)} |")
                vals[f'r93:replay:{c}:{ck}:standing'] = str(int(sum(x.get('standing', {}).values())))
        md.append('')
    open(os.path.join(table.TABLES, 'r93.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r93_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r93_report.py (writer R93); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
