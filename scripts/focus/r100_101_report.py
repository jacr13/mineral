"""Writers R100 (SNU Humanoid) and R101 (Humanoid): one fresh uniform draw (K = 1, W = 1) against nearest in the retained bank
on the banks without the first 50 / last 50 frames of the original eight walks, extended to seeds 600-1000, with the ten
intact R80 pairs. Each task separately; analysis only, no training.

usage (from the code-adv checkout, CPU only; after `table.py p46snutrimten` / `table.py p47humtrimten`):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD .venv/bin/python scripts/focus/r100_101_report.py --task snu_humanoid|humanoid [--summarize-only]

Cells (seeds 100-500 / 600-1000): one draw cut: p42drawtrim (SNU) or p44drawtrimah (Humanoid) / p46snutrimten or
p47humtrimten; nearest cut: p15trim / p46snutrimten or p47humtrimten; intact one draw: p13wink (both blocks); intact
nearest: p11nearest / p33matchten. Score = final normalised return (128 deterministic final evaluations, the task's
original denominator). Contrasts per seed: one draw - nearest on each bank (primary: without the first 50), each rule's
start - end, change in the gap end -> start and intact -> start. Blocks reported separately (seeds 600-1000 first, then
100-500) and combined: five-seed intervals from all 3,125 ordered resamples; ten-seed intervals from 10,000 paired
bootstrap resamples (RNG seed 0). Checks: bank tensor equality (8 x 950, indices 50-999 / 0-949, no padding), resolved
config of every new run against the seed-100 run of the same cell (beyond identity / snapshot list / run mechanics),
GPU, commit, agent steps. Replays (separate): r84_report.replay, 16 deterministic CPU episodes per final policy of the
new runs (and 1M / 2M / 4M / 8M snapshots where kept): speed / expert, standing (< 0.1), completion, exclusions.
Writes results/data/r<100|101>.tsv (replays), results/tables/r<100|101>.md, r<100|101>_values.tex.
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

RESULTS, CKS = R84.RESULTS, R84.CKS
LO, HI = (100, 200, 300, 400, 500), (600, 700, 800, 900, 1000)
ALL = LO + HI
SPEC = {'snu_humanoid': dict(req='r100', demo='DFlex_snu_demos128_return6246_len929.pt', draw_lo='p42drawtrim', new='p46snutrimten'),
        'humanoid': dict(req='r101', demo='DFlex_humanoid_demos128_return8116_len984.pt', draw_lo='p44drawtrimah', new='p47humtrimten')}
ARM = {'draw': {'start': 'f_fix_win1_k1_trim50start__anneal', 'end': 'f_fix_win1_k1_trim50end__anneal', 'none': 'f_fix_win1_k1__anneal'},
       'near': {'start': 'f_fix_r49_a2_trim50start__anneal', 'end': 'f_fix_r49_a2_trim50end__anneal', 'none': 'f_fix_r49_a2__anneal'}}
CUT = {'start': (50, None), 'end': (0, 950), 'none': (0, None)}
RULE = {'draw': 'one random draw (K = 1)', 'near': 'nearest in bank'}
BANK = {'start': 'without the first 50 (7600)', 'end': 'without the last 50 (7600)', 'none': 'intact (8000)'}
ALLOWED = ('agent.snapshot_steps', 'resume_exit_code')
IDENT = ('seed', 'agent.seed', 'logdir', 'cluster_run_id', 'git_commit', 'slurm_job_id', 'run_name', 'wandb')
RESAMPLES = np.array(list(itertools.product(range(5), repeat=5)))


def batches(task, rule, cut):
    s = SPEC[task]
    if cut == 'none':
        return [('p13wink', LO + HI)] if rule == 'draw' else [('p11nearest', LO), ('p33matchten', HI)]
    return [(s['draw_lo'] if rule == 'draw' else 'p15trim', LO), (s['new'], HI)]


def scores(task):
    out = {}
    for rule in ARM:
        for cut in CUT:
            d = {}
            for b, seeds in batches(task, rule, cut):
                p = os.path.join(table.DATA, f'snapshot_{b}.tsv')
                if not os.path.exists(p):
                    continue
                for r in csv.DictReader(open(p), delimiter='\t'):
                    if r['task'] == task and r['arm'] == ARM[rule][cut] and int(r['seed']) in seeds:
                        d[int(r['seed'])] = dict(r, batch=b)  # file order: a relaunch replaces the cancelled row
            out[(rule, cut)] = d
    return out


def boot5(v):
    m = np.asarray(v, float)[RESAMPLES].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot10(v):
    rng = np.random.default_rng(0)
    v = np.asarray(v, float)
    m = v[rng.integers(0, len(v), (10000, len(v)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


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
    ap.add_argument('--task', required=True, choices=list(SPEC))
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--summarize-only', action='store_true')
    a = ap.parse_args()
    sp = SPEC[a.task]
    demos = R42.load_demos(R42.demo_file(sp['demo']), 0, 8)
    assert all(len(x) == 1001 for x in demos), [len(x) for x in demos]
    vexp = float(np.mean([x[:, 5].mean().item() for x in demos]))
    path = os.path.join(table.DATA, f"{sp['req']}.tsv")
    S = scores(a.task)
    if not a.summarize_only:
        torch.set_num_threads(a.threads)
        rows = []
        for rule in ARM:
            for cut in ('start', 'end'):
                for s in HI:
                    r = S[(rule, cut)].get(s)
                    if r is None:
                        continue
                    for ck in CKS:
                        if not os.path.exists(os.path.join(RESULTS, r['run_id'], 'results', 'ckpt', ck + '.pth')):
                            continue
                        q, _ = R84.replay(r['run_id'], ck, 'hardall', demos, vexp, a.episodes)
                        q = {k: v for k, v in q.items() if not k.startswith('startw')}
                        rows += [dict(rule=rule, cond=cut, seed=s, ckpt=ck, run_id=r['run_id'], quantity=k, value=v) for k, v in q.items()]
                        print(f"{rule} {cut} s{s} {ck} ({r['run_id'][:8]}): " + ', '.join(f'{k} {v:.3f}' for k, v in q.items()), flush=True)
        with open(path, 'w') as f:
            w = csv.DictWriter(f, fieldnames=['rule', 'cond', 'seed', 'ckpt', 'run_id', 'quantity', 'value'], delimiter='\t')
            w.writeheader()
            w.writerows(rows)
    summarize(a.task, S, demos, list(csv.DictReader(open(path), delimiter='\t')) if os.path.exists(path) else [])


def summarize(task, S, demos, rows):
    sp = SPEC[task]
    req = sp['req']
    sc = {k: {s: float(r['return_norm']) for s, r in v.items()} for k, v in S.items()}
    vals, problems = {}, []
    md = [f'## {req.upper()}: one random draw against nearest in bank without the start or the end, {task}, seeds 100-1000', '',
          'Score = protocol return / expert (128 deterministic final evaluations, original denominator). Intervals: five-seed blocks '
          'from all 3,125 ordered resamples; ten seeds from 10,000 paired bootstrap resamples (RNG seed 0); conditional on the '
          'demonstrations. Seeds 600-1000 first, then 100-500, then all ten.', '',
          '| rule | bank | ' + ' | '.join(f's{s}' for s in ALL) + ' | mean 600-1000 | mean 100-500 | mean 10 |', '|:-|:-|' + '-:|' * 13]
    for rule in ARM:
        for cut in CUT:
            x = sc[(rule, cut)]
            mh = np.mean([x[s] for s in HI if s in x]) if any(s in x for s in HI) else float('nan')
            ml = np.mean([x[s] for s in LO if s in x]) if any(s in x for s in LO) else float('nan')
            ma = np.mean([x[s] for s in ALL if s in x]) if x else float('nan')
            md.append(f'| {RULE[rule]} | {BANK[cut]} | ' + ' | '.join(f'{x[s]:.3f}' if s in x else '-' for s in ALL) + f' | {mh:.3f} | {ml:.3f} | {ma:.3f} |')
            vals.update({f'{req}:{rule}:{cut}:hi': f'{mh:.3f}', f'{req}:{rule}:{cut}:lo': f'{ml:.3f}', f'{req}:{rule}:{cut}:all': f'{ma:.3f}'})
    gap = lambda cut, s: sc[('draw', cut)][s] - sc[('near', cut)][s]  # noqa: E731
    con = {'start': ('one draw - nearest, without the first 50 (primary)', lambda s: gap('start', s)),
           'end': ('one draw - nearest, without the last 50', lambda s: gap('end', s)),
           'none': ('one draw - nearest, intact (R80)', lambda s: gap('none', s)),
           'draw_se': ('one draw: start cut - end cut', lambda s: sc[('draw', 'start')][s] - sc[('draw', 'end')][s]),
           'near_se': ('nearest: start cut - end cut', lambda s: sc[('near', 'start')][s] - sc[('near', 'end')][s]),
           'gap_se': ('change in gap: start gap - end gap', lambda s: gap('start', s) - gap('end', s)),
           'gap_sn': ('change in gap: start gap - intact gap', lambda s: gap('start', s) - gap('none', s))}
    for tag, lab, seeds in (('hi', 'seeds 600-1000 (new block)', HI), ('lo', 'seeds 100-500 (existing)', LO), ('all', 'all ten seeds', ALL)):
        md += ['', f'### Contrasts, {lab}', '', '| contrast | per seed | mean [95 %] | wins |', '|:-|:-|:-|-:|']
        for name, (clab, f) in con.items():
            try:
                v = np.array([f(s) for s in seeds])
            except KeyError:
                md.append(f'| {clab} | missing | | |')
                continue
            lo, hi = boot5(v) if len(seeds) == 5 else boot10(v)
            md.append(f"| {clab} | {', '.join(f'{x:+.3f}' for x in v)} | {v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | {int((v > 0).sum())}/{len(v)} |")
            vals.update({f'{req}:{name}:{tag}:d': f'{v.mean():+.3f}', f'{req}:{name}:{tag}:lo': f'{lo:+.3f}', f'{req}:{name}:{tag}:hi': f'{hi:+.3f}',
                         f'{req}:{name}:{tag}:wins': str(int((v > 0).sum()))})
    md += ['', '### New runs: checks, hardware', '', '| rule | bank | seed | run | commit | GPU | agent steps | keys differing from the seed-600 run '
           'of the cell (beyond identity) | bank frames |', '|:-|:-|-:|:-|:-|:-|-:|:-|-:|']
    for rule in ARM:
        for cut in ('start', 'end'):
            ref = S[(rule, cut)].get(600)
            for s in HI:
                r = S[(rule, cut)].get(s)
                if r is None:
                    md.append(f'| {RULE[rule]} | {BANK[cut]} | {s} | missing | | | | | |')
                    problems.append(f'missing {rule} {cut} s{s}')
                    continue
                ca, cb = cfg(r['run_id']), cfg(ref['run_id']) if ref else None
                dk, frames = 'config not local', '?'
                if ca is not None:
                    ts, ml = int(ca.get('agent.focus.demos.trim_start') or 0), ca.get('agent.focus.demos.max_len')
                    ml = None if ml in (None, 'null') else int(ml)
                    assert (ts, ml) == CUT[cut], (rule, cut, s, ts, ml)
                    assert int(ca['agent.focus.demos.n_trajs']) == 8 and str(ca['agent.focus.demos.path']).endswith(sp['demo'])
                    kept = [x[:-1][ts:ml] for x in demos]
                    assert all(torch.equal(k, x[:-1][CUT[cut][0]:CUT[cut][1]]) for k, x in zip(kept, demos))
                    frames = sum(len(k) for k in kept)
                    if cb is not None:
                        both = sorted(k for k in set(ca) & set(cb) if ca[k] != cb[k] and not k.startswith(IDENT))
                        dk = ', '.join(both) or 'none'
                        if not set(both) <= set(ALLOWED):
                            problems.append(f'config {rule} {cut} s{s}: {[k for k in both if k not in ALLOWED]}')
                md.append(f"| {RULE[rule]} | {BANK[cut]} | {s} | {r['run_id'][:8]} | {r['commit']} | {gpu(r['run_id'])} | "
                          f"{int(float(r['agent_steps'])):,} | {dk} | {frames} |")
    md += ['', 'Problems: ' + ('; '.join(problems) if problems else 'none.'), '']
    g = {}
    for r in rows:
        g.setdefault((r['rule'], r['cond'], r['ckpt']), {}).setdefault(r['quantity'].replace('replay_', ''), {})[int(r['seed'])] = float(r['value'])
    if g:
        md += ['### Replays of the new policies (separate from the final outcomes; 16 deterministic CPU episodes per checkpoint)', '',
               '| rule | bank | checkpoint | speed / expert per seed (600-1000) | standing (< 0.1) | completion | exclusions |', '|:-|:-|:-|:-|-:|-:|-:|']
        for rule in ARM:
            for cut in ('start', 'end'):
                for ck in CKS:
                    x = g.get((rule, cut, ck))
                    if not x:
                        continue
                    sp_ = x.get('speed', {})
                    md.append(f"| {RULE[rule]} | {BANK[cut]} | {ck} | {', '.join(f'{sp_[s]:.2f}' if s in sp_ else '-' for s in HI)} | "
                              f"{int(sum(x.get('standing', {}).values()))}/{len(sp_)} | {float(np.mean(list(x.get('completion', {}).values()))):.2f} | "
                              f"{int(sum(x.get('exclusions', {}).values()))}/{16 * len(sp_)} |")
                    vals[f'{req}:replay:{rule}:{cut}:{ck}:standing'] = str(int(sum(x.get('standing', {}).values())))
        md.append('')
    open(os.path.join(table.TABLES, f'{req}.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, f'{req}_values.tex'), 'w') as f:
        f.write(f'% generated by scripts/focus/r100_101_report.py (writer {req.upper()}); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
