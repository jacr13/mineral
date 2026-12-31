"""Writer R98: does the discriminator need two consecutive poses? Spectral-normalised FOCUS-D with D(s, s') (transition,
reused) against D(s') (outcome only, new: p45advout), on the full observation and on pose features, DFlex Humanoid and SNU
Humanoid, seeds 100-500, each body separately. Analysis fixed before the runs.

usage (after `table.py p45advout --expect 5`):  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD .venv/bin/python scripts/focus/r98_report.py [--replay]
  --replay: first replay every final policy of the four cells (r84_report.replay, R72 / R55 protocol: 16 deterministic CPU
  episodes, the checkpoint's own normaliser; speed / expert from observation 5 against the body's eight demonstrations,
  standing < 0.1, completion, exclusions) into results/data/r98_replay.tsv; diagnostics only, kept apart from the returns.

Cells: transition full = p8adv3 f_fix_adv_sn__anneal; transition pose = f_fix_adv_sn_pos__anneal (p9inc on Humanoid, p14pos
on SNU); single full = p45advout f_fix_adv_sn_out__anneal; single pose = p45advout f_fix_adv_sn_pos_out__anneal.
Score = final normalised return (128 deterministic final evaluations, original expert denominators). Per body and seed:
full gap = transition full - single full; pose gap = transition pose - single pose; primary = pose gap - full gap (the
interaction); also single full - single pose. Per-seed values, means, wins, 95 % intervals from all 3,125 ordered resamples
of the five seed pairs, conditional on the demonstrations. Checks: every new resolved config against its paired control's
(beyond identity only adv_disc_input may differ; keys present in one build only are listed), D input width from the run log,
GPU, commit, agent steps. Writes results/data/r98.tsv, results/tables/r98.md, r98_values.tex.
"""
import argparse, csv, itertools, json, os, re, sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table  # noqa: E402

RESULTS = os.path.expanduser('~/docker/cluster-supervisor/results')
SEEDS = (100, 200, 300, 400, 500)
BODIES = {'humanoid': 'Humanoid', 'snu_humanoid': 'SNU Humanoid'}
POSE_BATCH = {'humanoid': 'p9inc', 'snu_humanoid': 'p14pos'}
CELLS = {'tfull': lambda t: ('p8adv3', 'f_fix_adv_sn__anneal'), 'tpose': lambda t: (POSE_BATCH[t], 'f_fix_adv_sn_pos__anneal'),
         'sfull': lambda t: ('p45advout', 'f_fix_adv_sn_out__anneal'), 'spose': lambda t: ('p45advout', 'f_fix_adv_sn_pos_out__anneal')}
LAB = {'tfull': 'transition D(s, s\'), full observation', 'tpose': 'transition D(s, s\'), pose features',
       'sfull': 'single state D(s\'), full observation', 'spose': 'single state D(s\'), pose features'}
PAIR = {'sfull': 'tfull', 'spose': 'tpose'}
IDENT = ('seed', 'agent.seed', 'logdir', 'resume_exit_code', 'git_commit', 'cluster_run_id', 'slurm_job_id', 'run_name', 'wandb')
RESAMPLES = np.array(list(itertools.product(range(5), repeat=5)))
DEMO = {'humanoid': 'DFlex_humanoid_demos128_return8116_len984.pt', 'snu_humanoid': 'DFlex_snu_demos128_return6246_len929.pt'}


def run_replays(episodes=16):
    import torch
    sys.path.insert(0, os.getcwd())
    import r42_diag as R42
    import r84_report as R84
    torch.set_num_threads(6)
    out = []
    for t in BODIES:
        demos = R42.load_demos(R42.demo_file(DEMO[t]), 0, 8)
        assert all(len(x) == 1001 for x in demos), (t, [len(x) for x in demos])
        vexp = float(np.mean([x[:, 5].mean().item() for x in demos]))
        for k, f in CELLS.items():
            for s, r in sorted(snap(t, *f(t)).items()):
                q, _ = R84.replay(r['run_id'], 'final', 'hardall', demos, vexp, episodes)
                q = {a: b for a, b in q.items() if not a.startswith('startw')}
                out += [dict(task=t, cell=k, seed=s, run_id=r['run_id'], quantity=a, value=b) for a, b in q.items()]
                print(f"{t} {k} s{s} ({r['run_id'][:8]}): " + ', '.join(f'{a} {b:.3f}' for a, b in q.items()), flush=True)
    with open(os.path.join(table.DATA, 'r98_replay.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=['task', 'cell', 'seed', 'run_id', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(out)


def boot_exact(d):
    m = np.asarray(d, float)[RESAMPLES].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def snap(task, batch, arm):
    p = os.path.join(table.DATA, f'snapshot_{batch}.tsv')
    out = {}
    for r in csv.DictReader(open(p), delimiter='\t'):
        if r['task'] == task and r['arm'] == arm and int(r['seed']) in SEEDS:
            out[int(r['seed'])] = r  # file order: a relaunch replaces the cancelled row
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


def d_input(rid):
    p = os.path.join(RESULTS, rid, 'results', 'log.txt')
    if not os.path.exists(p):
        return '?'
    m = re.search(r'FOCUS adversarial: (\d+) expert transitions.*?input (\w+)', open(p, errors='ignore').read())
    return f'{m.group(2)} ({m.group(1)} expert rows)' if m else 'transition (log predates the key)'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--replay', action='store_true')
    if ap.parse_args().replay:
        run_replays()
    vals, rows, problems = {}, [], []
    md = ['## R98: transition against single-state discriminator, full observation and pose features (seeds 100-500)', '',
          'Score = protocol return / expert (128 deterministic final evaluations, original denominators). Intervals: 2.5 / 97.5 '
          'percentiles of the mean over all 3,125 ordered resamples of the five seed pairs, conditional on the demonstrations. '
          'Bodies are reported separately.', '']
    for t, name in BODIES.items():
        S = {k: snap(t, *f(t)) for k, f in CELLS.items()}
        sc = {k: {s: float(r['return_norm']) for s, r in v.items()} for k, v in S.items()}
        md += [f'### {name}', '', '| discriminator | batch / arm | ' + ' | '.join(f's{s}' for s in SEEDS) + ' | mean | below 0.5 |',
               '|:-|:-|' + '-:|' * 7]
        for k in CELLS:
            b, a = CELLS[k](t)
            x = sc[k]
            m = np.mean(list(x.values())) if x else float('nan')
            md.append(f'| {LAB[k]} | {b} / {a} | ' + ' | '.join(f'{x[s]:.3f}' if s in x else '-' for s in SEEDS) +
                      f' | {m:.3f} | {sum(v < 0.5 for v in x.values())}/{len(x)} |')
            vals[f'r98:{t}:{k}:mean'] = f'{m:.3f}'
            for s, r in S[k].items():
                rows.append(dict(task=t, cell=k, seed=s, score=sc[k][s], batch=b, arm=a, run_id=r['run_id'], commit=r['commit'],
                                 agent_steps=r['agent_steps'], gpu=gpu(r['run_id'])))
        ok = all(len(sc[k]) == 5 for k in CELLS)
        md += ['', '| contrast | per seed (100-500) | mean [95 %, all 3,125 resamples] | wins |', '|:-|:-|:-|-:|']
        if ok:
            full = np.array([sc['tfull'][s] - sc['sfull'][s] for s in SEEDS])
            pose = np.array([sc['tpose'][s] - sc['spose'][s] for s in SEEDS])
            con = {'fullgap': (full, 'full gap: transition minus single state, full observation'),
                   'posegap': (pose, 'pose gap: transition minus single state, pose features'),
                   'interaction': (pose - full, 'interaction (primary): pose gap minus full gap'),
                   'singlefullmpose': (np.array([sc['sfull'][s] - sc['spose'][s] for s in SEEDS]), 'single state: full minus pose')}
            for key, (v, lab) in con.items():
                lo, hi = boot_exact(v)
                md.append(f"| {lab} | {', '.join(f'{x:+.3f}' for x in v)} | {v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | {int((v > 0).sum())}/5 |")
                vals.update({f'r98:{t}:{key}:d': f'{v.mean():+.3f}', f'r98:{t}:{key}:lo': f'{lo:+.3f}', f'r98:{t}:{key}:hi': f'{hi:+.3f}',
                             f'r98:{t}:{key}:wins': str(int((v > 0).sum()))})
        else:
            md.append('| (incomplete) | ' + ', '.join(f'{k} {len(sc[k])}/5' for k in CELLS) + ' | | |')
        md += ['', '| cell | seed | run | commit | GPU | agent steps | D input (run log) | keys differing from the paired transition run |',
               '|:-|-:|:-|:-|:-|-:|:-|:-|']
        for k in ('sfull', 'spose', 'tfull', 'tpose'):
            for s in SEEDS:
                r = S[k].get(s)
                if r is None:
                    md.append(f'| {LAB[k]} | {s} | missing | | | | | |')
                    continue
                dk = ''
                if k in PAIR and s in S[PAIR[k]]:
                    a, b = cfg(r['run_id']), cfg(S[PAIR[k]][s]['run_id'])
                    if a is None or b is None:
                        dk = 'config not local'
                        problems.append(f'{t} {k} s{s}: config not local')
                    else:
                        both = sorted(x for x in set(a) & set(b) if a[x] != b[x] and not x.startswith(IDENT))
                        one = sorted(f'{x}={a.get(x, b.get(x))}' for x in set(a) ^ set(b) if not x.startswith(IDENT))
                        dk = (', '.join(both) or 'none') + (f"; in one build only: {', '.join(one)}" if one else '')
                        if not set(both) <= {'agent.focus.adv_disc_input'} and a.get('agent.focus.adv_disc_input') != 'outcome':
                            problems.append(f'{t} {k} s{s}: {both}')
                        if a.get('agent.focus.adv_disc_input') != 'outcome':
                            problems.append(f'{t} {k} s{s}: adv_disc_input {a.get("agent.focus.adv_disc_input")}')
                md.append(f"| {LAB[k]} | {s} | {r['run_id'][:8]} | {r['commit']} | {gpu(r['run_id'])} | {int(float(r['agent_steps'])):,} | "
                          f"{d_input(r['run_id'])} | {dk} |")
        md.append('')
    md += ['Problems: ' + ('; '.join(problems) if problems else 'none.'), '']
    rp = os.path.join(table.DATA, 'r98_replay.tsv')
    if os.path.exists(rp):
        g = {}
        for r in csv.DictReader(open(rp), delimiter='\t'):
            g.setdefault((r['task'], r['cell']), {}).setdefault(r['quantity'].replace('replay_', ''), {})[int(r['seed'])] = float(r['value'])
        md += ['### Replays of the final policies (diagnostics only, separate from the returns; 16 deterministic CPU episodes each)', '',
               '| body | discriminator | speed / expert per seed (100-500) | standing (< 0.1) | completion | exclusions |', '|:-|:-|:-|-:|-:|-:|']
        for t, name in BODIES.items():
            for k in CELLS:
                x = g.get((t, k))
                if not x:
                    continue
                sp = x.get('speed', {})
                md.append(f"| {name} | {LAB[k]} | {', '.join(f'{sp[s]:.2f}' if s in sp else '-' for s in SEEDS)} | "
                          f"{int(sum(x.get('standing', {}).values()))}/{len(sp)} | {float(np.mean(list(x.get('completion', {}).values()))):.2f} | "
                          f"{int(sum(x.get('exclusions', {}).values()))}/{16 * len(sp)} |")
                vals[f'r98:{t}:{k}:standing'] = str(int(sum(x.get('standing', {}).values())))
        md.append('')
    open(os.path.join(table.TABLES, 'r98.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r98_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r98_report.py (writer R98); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    with open(os.path.join(table.DATA, 'r98.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
