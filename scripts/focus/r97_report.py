"""Writer R97: R93 on DFlex Ant and Humanoid, each task separately: one random draw (K = 1, W = 1) against nearest in bank
on the banks without the first 50 frames and without the last 50 frames of each of the first eight clean demonstrations
(7600 states each), seeds 100-500, paired. New: p44drawtrimah (one draw, both cuts). Reused: R59 p15trim (nearest, both
cuts) and R80 intact controls p13wink (one draw) and p11nearest (nearest), same seeds. Analysis only, no training.

usage (from the code-adv checkout, CPU only; after `table.py p44drawtrimah --expect 5`):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD .venv/bin/python scripts/focus/r97_report.py [--episodes 16] [--summarize-only]

Per task: final normalised return (128 deterministic final evaluations, the task's original expert denominator). Primary:
one draw minus nearest without the first 50 frames. Also: the same gap intact and without the last 50 frames, each rule's
start-cut minus end-cut, and the change in the gap (start gap minus end gap; start gap minus intact gap). Per-seed values,
means, wins, 95 % intervals from all 3,125 ordered resamples of the five seed pairs (exact enumeration, as Table 24a),
conditional on the demonstrations. Checks: resolved config of every new run against the intact p13wink run of the same task
and seed (bank keys, snapshot list and run mechanics allowed), bank = first eight demonstrations of 1,000 frames, kept frames
tensor-equal to the original 50-999 / 0-949 (8 x 950, no padding); the same for the reused nearest cuts against p11nearest.
GPU, commit, agent steps, training hours per run. Replays (exploratory, separate): r84_report.replay (R72 / R93 protocol, 16
deterministic CPU episodes, own normaliser) of the 20 new policies at 1M / 2M / 4M / 8M and final: speed / expert
(observation 5), standing (< 0.1), completion, exclusions. Writes results/data/r97.tsv, results/tables/r97.md, r97_values.tex.
"""
import argparse, csv, itertools, json, os, sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r42_diag as R42  # noqa: E402
import r84_report as R84  # noqa: E402
import table  # noqa: E402

SEEDS, CKS, RESULTS = (100, 200, 300, 400, 500), R84.CKS, R84.RESULTS
TASKS = {'ant': 'DFlex_ant_demos128_return9318_len1000.pt', 'humanoid': 'DFlex_humanoid_demos128_return8116_len984.pt'}
NAMES = {'ant': 'Ant', 'humanoid': 'Humanoid'}
CELLS = {('draw', 'start'): ('p44drawtrimah', 'f_fix_win1_k1_trim50start__anneal'),
         ('draw', 'end'): ('p44drawtrimah', 'f_fix_win1_k1_trim50end__anneal'),
         ('draw', 'none'): ('p13wink', 'f_fix_win1_k1__anneal'),
         ('near', 'start'): ('p15trim', 'f_fix_r49_a2_trim50start__anneal'),
         ('near', 'end'): ('p15trim', 'f_fix_r49_a2_trim50end__anneal'),
         ('near', 'none'): ('p11nearest', 'f_fix_r49_a2__anneal')}
CUT = {'start': (50, None), 'end': (0, 950), 'none': (0, None)}
RULE = {'draw': 'one random draw (K = 1)', 'near': 'nearest in bank'}
BANK = {'start': 'without the first 50 frames (7600)', 'end': 'without the last 50 frames (7600)', 'none': 'intact (8000)'}
ALLOWED = ('agent.focus.demos.trim_start', 'agent.focus.demos.max_len', 'agent.snapshot_steps', 'resume_exit_code')
IDENT = ('seed', 'agent.seed', 'logdir', 'cluster_run_id', 'git_commit', 'slurm_job_id', 'run_name', 'wandb')
RESAMPLES = np.array(list(itertools.product(range(5), repeat=5)))  # all 3,125 ordered resamples of five pairs


def boot_exact(d):
    m = np.asarray(d, float)[RESAMPLES].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def snap(task, batch, arm):
    p = os.path.join(table.DATA, f'snapshot_{batch}.tsv')
    out = {}
    if os.path.exists(p):
        for r in csv.DictReader(open(p), delimiter='\t'):
            if r['task'] == task and r['arm'] == arm and int(r['seed']) in SEEDS:
                out[int(r['seed'])] = r  # file order: a relaunch row replaces the cancelled one
    return out


def flat(d, p=''):
    out = {}
    for k, v in (d or {}).items():
        out.update(flat(v, f'{p}{k}.')) if isinstance(v, dict) else out.__setitem__(f'{p}{k}', v)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--summarize-only', action='store_true')
    a = ap.parse_args()
    path = os.path.join(table.DATA, 'r97.tsv')
    demos = {t: R42.load_demos(R42.demo_file(f), 0, 8) for t, f in TASKS.items()}
    for t, d in demos.items():
        assert all(len(x) == 1001 for x in d), (t, [len(x) for x in d])
    vexp = {t: float(np.mean([x[:, 5].mean().item() for x in d])) for t, d in demos.items()}
    if not a.summarize_only:
        torch.set_num_threads(a.threads)
        rows = []
        for t in TASKS:
            for c in ('start', 'end'):
                for s, r in sorted(snap(t, *CELLS[('draw', c)]).items()):
                    rid = r['run_id']
                    for ck in CKS:
                        if not os.path.exists(os.path.join(RESULTS, rid, 'results', 'ckpt', ck + '.pth')):
                            continue
                        q, _ = R84.replay(rid, ck, 'hardall', demos[t], vexp[t], a.episodes)
                        q = {k: v for k, v in q.items() if not k.startswith('startw')}
                        rows += [dict(task=t, cond=c, seed=s, ckpt=ck, run_id=rid, quantity=k, value=v) for k, v in q.items()]
                        print(f'{t} draw {c} s{s} {ck} ({rid[:8]}): ' + ', '.join(f'{k} {v:.3f}' for k, v in q.items()), flush=True)
        with open(path, 'w') as f:
            w = csv.DictWriter(f, fieldnames=['task', 'cond', 'seed', 'ckpt', 'run_id', 'quantity', 'value'], delimiter='\t')
            w.writeheader()
            w.writerows(rows)
    summarize(demos, list(csv.DictReader(open(path), delimiter='\t')) if os.path.exists(path) else [])


def summarize(demos, rows):
    vals, md = {}, ['## R97: one random draw against nearest in bank without the start or the end, Ant and Humanoid (seeds 100-500)', '',
                    'Score = protocol return / the task\'s expert (128 deterministic final evaluations, original denominators). '
                    'Intervals: 2.5 / 97.5 percentiles of the mean over all 3,125 ordered resamples of the five seed pairs, '
                    'conditional on the demonstrations. Tasks are reported separately.', '']
    problems = []
    for t in TASKS:
        S = {k: snap(t, *v) for k, v in CELLS.items()}
        sc = {k: {s: float(r['return_norm']) for s, r in v.items()} for k, v in S.items()}
        md += [f'### {NAMES[t]}', '', '| rule | bank | batch / arm | ' + ' | '.join(f's{s}' for s in SEEDS) + ' | mean | below 0.5 |',
               '|:-|:-|:-|' + '-:|' * 7]
        for (rule, c), (batch, arm) in CELLS.items():
            x = sc[(rule, c)]
            m = np.mean(list(x.values())) if x else float('nan')
            md.append(f'| {RULE[rule]} | {BANK[c]} | {batch} / {arm} | ' + ' | '.join(f'{x[s]:.3f}' if s in x else '-' for s in SEEDS) +
                      f' | {m:.3f} | {sum(v < 0.5 for v in x.values())}/{len(x)} |')
            vals[f'r97:{t}:{rule}:{c}:mean'] = f'{m:.3f}'
        gap = lambda c: {s: sc[('draw', c)][s] - sc[('near', c)][s] for s in SEEDS if s in sc[('draw', c)] and s in sc[('near', c)]}  # noqa: E731
        G = {c: gap(c) for c in CUT}
        con = {'start': (G['start'], 'one draw minus nearest, without the first 50 (primary)'),
               'end': (G['end'], 'one draw minus nearest, without the last 50'),
               'none': (G['none'], 'one draw minus nearest, intact (R80 runs)'),
               'draw_se': ({s: sc[('draw', 'start')][s] - sc[('draw', 'end')][s] for s in SEEDS if s in sc[('draw', 'start')] and s in sc[('draw', 'end')]},
                           'one draw: start cut minus end cut'),
               'near_se': ({s: sc[('near', 'start')][s] - sc[('near', 'end')][s] for s in SEEDS if s in sc[('near', 'start')] and s in sc[('near', 'end')]},
                           'nearest: start cut minus end cut'),
               'gap_se': ({s: G['start'][s] - G['end'][s] for s in SEEDS if s in G['start'] and s in G['end']},
                          'change in the gap: start-cut gap minus end-cut gap'),
               'gap_sn': ({s: G['start'][s] - G['none'][s] for s in SEEDS if s in G['start'] and s in G['none']},
                          'change in the gap: start-cut gap minus intact gap')}
        md += ['', '| contrast | per seed (100-500) | mean [95 %, all 3,125 resamples] | wins |', '|:-|:-|:-|-:|']
        for name, (d, lab) in con.items():
            if len(d) < 5:
                md.append(f'| {lab} | missing ({len(d)} pairs) | | |')
                continue
            v = np.array([d[s] for s in SEEDS])
            lo, hi = boot_exact(v)
            md.append(f"| {lab} | {', '.join(f'{x:+.3f}' for x in v)} | {v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | {int((v > 0).sum())}/5 |")
            vals.update({f'r97:{t}:{name}:d': f'{v.mean():+.3f}', f'r97:{t}:{name}:lo': f'{lo:+.3f}', f'r97:{t}:{name}:hi': f'{hi:+.3f}',
                         f'r97:{t}:{name}:wins': str(int((v > 0).sum()))})
        md += ['', '| rule | bank | seed | run | commit | GPU | agent steps | training h | keys differing from the intact run '
               '(beyond identity) | bank frames |', '|:-|:-|-:|:-|:-|:-|-:|-:|:-|-:|']
        only_all = {}
        for (rule, c), v in S.items():
            for s in SEEDS:
                r = v.get(s)
                if r is None:
                    md.append(f'| {RULE[rule]} | {BANK[c]} | {s} | missing | | | | | | |')
                    problems.append(f'missing {t} {rule} {c} s{s}')
                    continue
                ca = cfg(r['run_id'])
                cb = cfg(S[(rule, 'none')][s]['run_id']) if s in S[(rule, 'none')] else None
                if ca is None or cb is None:
                    dk, frames = 'config not local', '?'
                else:
                    both = sorted(k for k in set(ca) & set(cb) if ca[k] != cb[k] and not k.startswith(IDENT))
                    one = sorted(f'{k}={ca.get(k, cb.get(k))}' for k in set(ca) ^ set(cb) if not k.startswith(IDENT))
                    if one:
                        only_all.setdefault(tuple(one), []).append(f'{rule} {c} s{s}')
                    ts, ml = int(ca.get('agent.focus.demos.trim_start') or 0), ca.get('agent.focus.demos.max_len')
                    ml = None if ml in (None, 'null') else int(ml)
                    assert (ts, ml) == CUT[c], (t, rule, c, s, ts, ml)
                    assert int(ca['agent.focus.demos.n_trajs']) == 8 and str(ca['agent.focus.demos.path']).endswith(TASKS[t]), (t, rule, c, s)
                    kept = [x[:-1][ts:ml] for x in demos[t]]
                    assert all(torch.equal(k, x[:-1][CUT[c][0]:CUT[c][1]]) for k, x in zip(kept, demos[t]))
                    frames = sum(len(k) for k in kept)
                    if c != 'none' and not set(both) <= set(ALLOWED):
                        problems.append(f'config {t} {rule} {c} s{s}: {[k for k in both if k not in ALLOWED]}')
                    dk = ', '.join(both) or 'none'
                md.append(f"| {RULE[rule]} | {BANK[c]} | {s} | {r['run_id'][:8]} | {r['commit']} | {gpu(r['run_id'])} | "
                          f"{int(float(r['agent_steps'])):,} | {float(r['train_seconds']) / 3600:.2f} | {dk} | {frames} |")
        for one, who in only_all.items():
            md.append(f"Keys present in only one of the two configs (build difference; value shown): {', '.join(one)} ({len(who)} runs: {', '.join(who)}).")
        md.append('')
    md += ['Problems: ' + ('; '.join(problems) if problems else 'none (all forty cells present; beyond identity only the bank keys, '
                                                                 'the snapshot list and resume_exit_code differ from the intact run).'), '']
    g = {}
    for r in rows:
        g.setdefault((r['task'], r['cond'], r['ckpt']), {}).setdefault(r['quantity'].replace('replay_', ''), {})[int(r['seed'])] = float(r['value'])
    if g:
        md += ['### Replays of the new one-draw policies (exploratory; R72 / R93 protocol, 16 deterministic CPU episodes per checkpoint)', '',
               '| task | bank | checkpoint | speed / expert per seed | standing (< 0.1) | completion | exclusions |', '|:-|:-|:-|:-|-:|-:|-:|']
        for t in TASKS:
            for c in ('start', 'end'):
                for ck in CKS:
                    x = g.get((t, c, ck))
                    if not x:
                        continue
                    sp = x.get('speed', {})
                    md.append(f"| {NAMES[t]} | {BANK[c]} | {ck} | {', '.join(f'{sp[s]:.2f}' if s in sp else '-' for s in SEEDS)} | "
                              f"{int(sum(x.get('standing', {}).values()))}/{len(sp)} | {float(np.mean(list(x.get('completion', {}).values()))):.2f} | "
                              f"{int(sum(x.get('exclusions', {}).values()))}/{16 * len(sp)} |")
                    vals[f'r97:{t}:replay:{c}:{ck}:standing'] = str(int(sum(x.get('standing', {}).values())))
        md.append('')
    open(os.path.join(table.TABLES, 'r97.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r97_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r97_report.py (writer R97); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
