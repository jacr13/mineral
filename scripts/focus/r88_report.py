"""Writer R88: R84's three full-bank relative soft banks (intact, without the first 50 frames, without the last 50) on two
independently trained SNU experts (SAPO 10M, seeds 7001 / 7002; their first eight full-length evaluation episodes),
learner seeds 100-500 (p40r88), each expert separately. Analysis only, no training.

usage (from the code-adv checkout, CPU only):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/r88_report.py [--episodes 16] [--summarize-only]

Primary: score = raw protocol return (128 deterministic final evaluations, snapshot_p40r88.tsv) / the expert's fixed
denominator, its 128-episode deterministic mean before cuts (s7001 6419.1, s7002 6571.6). Per expert: first-50 cut minus
last-50 cut and both against intact, paired by learner seed (mean, 95 % bootstrap over the five seed pairs, wins). The
two experts and the original experiment (R72 / R84) are shown separately; learner seeds are never pooled across experts.
Bank check per run: the expert's eight demonstrations (episodes of length 1000), frames kept 8000 / 7600 / 7600.
Replay (exploratory, separate): r84_report.replay, i.e. R72's protocol: 16 deterministic CPU episodes per checkpoint
(1M / 2M / 4M / 8M snapshots and final), each checkpoint's own normaliser; speed / expert (that expert's eight walks),
standing < 0.1, completion, exclusions; match weight on that expert's intact first 50 frames (full-bank relative soft
rule) in learner steps 1-50 and later. Writes results/data/r88.tsv, results/tables/r88.md, r88_values.tex.
"""
import argparse, csv, os, sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r42_diag as R42  # noqa: E402
import r84_report as R84  # noqa: E402
import table  # noqa: E402

TASK, SEEDS, CKS = 'snu_humanoid', (100, 200, 300, 400, 500), R84.CKS
SHARED = os.path.abspath(os.path.join(table.DATA, '../../../shared/demos/r88'))
EXPERTS = {'r88s7001': ('DFlex_snu_r88s7001_full8_return6951_len1000.pt', 6419.1),
           'r88s7002': ('DFlex_snu_r88s7002_full8_return6856_len1000.pt', 6571.6)}
CONDS = {'none': ('f_fix_win1_all__anneal', (0, None), 8000), 'start': ('f_fix_win1_all_trim50start__anneal', (50, None), 7600),
         'end': ('f_fix_win1_all_trim50end__anneal', (0, 950), 7600)}
LAB = {'none': 'intact (8000)', 'start': 'without the first 50 (7600)', 'end': 'without the last 50 (7600)'}


def raw_scores():
    p = os.path.join(table.DATA, 'snapshot_p40r88.tsv')
    out = {}
    for r in csv.DictReader(open(p), delimiter='\t'):
        out[(r['arm'], int(r['seed']))] = (float(r['return_raw']), r['run_id'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--summarize-only', action='store_true')
    a = ap.parse_args()
    path = os.path.join(table.DATA, 'r88.tsv')
    demos = {e: R42.load_demos(os.path.join(SHARED, f), 0, 8) for e, (f, _) in EXPERTS.items()}
    for e, d in demos.items():
        assert all(len(x) == 1001 for x in d), (e, [len(x) for x in d])
    vexp = {e: float(np.mean([x[:, 5].mean().item() for x in d])) for e, d in demos.items()}
    if not a.summarize_only:
        torch.set_num_threads(a.threads)
        ids = R42.run_ids()
        rows = []
        for e in EXPERTS:
            for c, (arm, cut, frames) in CONDS.items():
                for s in SEEDS:
                    rid = ids.get((TASK, f'{arm}__{e}', s))
                    if rid is None or not os.path.exists(os.path.join(R84.RESULTS, rid, 'results', 'ckpt', 'final.pth')):
                        rows.append(dict(expert=e, cond=c, seed=s, ckpt='final', run_id=rid or '', quantity='missing', value=1.0))
                        continue
                    for ck in CKS:
                        if not os.path.exists(os.path.join(R84.RESULTS, rid, 'results', 'ckpt', ck + '.pth')):
                            continue
                        q, R = R84.replay(rid, ck, 'softall', demos[e], vexp[e], a.episodes)
                        if ck == 'final':
                            dc = R.fc.get('demos', {}) or {}
                            got = (int(dc.get('trim_start') or 0), None if dc.get('max_len') in (None, 'null') else int(dc['max_len']))
                            assert got == cut and str(dc.get('path', '')).endswith(EXPERTS[e][0]) and int(dc.get('n_trajs')) == 8, (e, c, s, dc)
                            q['bank_frames'] = float(sum(min(len(x) - 1, got[1] or 10**9) - got[0] for x in demos[e]))
                            assert q['bank_frames'] == frames, (e, c, s, q['bank_frames'])
                        rows += [dict(expert=e, cond=c, seed=s, ckpt=ck, run_id=rid, quantity=k, value=v) for k, v in q.items()]
                        print(f'{e} {c} s{s} {ck} ({rid[:8]}): ' + ', '.join(f'{k} {v:.3f}' for k, v in q.items()), flush=True)
        with open(path, 'w') as f:
            w = csv.DictWriter(f, fieldnames=['expert', 'cond', 'seed', 'ckpt', 'run_id', 'quantity', 'value'], delimiter='\t')
            w.writeheader()
            w.writerows(rows)
    summarize(list(csv.DictReader(open(path), delimiter='\t')) if os.path.exists(path) else [])


def summarize(rows):
    rng = np.random.default_rng(0)
    RS = raw_scores()
    vals = {}
    md = ['## R88: removing the opening pause with independently trained SNU experts (seeds 600-1000 of R84 / R72 shown separately)', '',
          'Score = raw protocol return (128 deterministic final evaluations) / the expert\'s own 128-episode mean before cuts '
          '(s7001 6419.1, s7002 6571.6). Hardware: expert 7001 runs on Bamboo RTX 5090 (cu128), expert 7002 runs on Baobab '
          'pilots (cu126); all three conditions of an expert share hardware.', '']
    g = {}
    for r in rows:
        g.setdefault((r['expert'], r['cond'], r['ckpt']), {}).setdefault(r['quantity'].replace('replay_', ''), {})[int(r['seed'])] = float(r['value'])
    for e, (f, den) in EXPERTS.items():
        sc = {c: {s: RS[(f'{arm}__{e}', s)][0] / den for s in SEEDS if (f'{arm}__{e}', s) in RS} for c, (arm, _, _) in CONDS.items()}
        md += [f'### Expert {e[-4:]} (denominator {den})', '', '| condition | ' + ' | '.join(f's{s}' for s in SEEDS) + ' | mean |', '|:-|' + '-:|' * 6]
        for c in CONDS:
            x = sc[c]
            md.append(f"| {LAB[c]} | " + ' | '.join(f'{x[s]:.3f}' if s in x else '-' for s in SEEDS) +
                      f" | {np.mean(list(x.values())) if x else float('nan'):.3f} |")
            vals[f'r88:{e}:{c}:mean'] = f"{np.mean(list(x.values())) if x else float('nan'):.3f}"
        md += ['', '| contrast | per seed | mean [95 % bootstrap] | wins |', '|:-|:-|:-|-:|']
        for name, (p, q, lab) in {'start_minus_end': ('start', 'end', 'first-50 cut minus last-50 cut (primary)'),
                                  'start_minus_none': ('start', 'none', 'first-50 cut minus intact'),
                                  'end_minus_none': ('end', 'none', 'last-50 cut minus intact')}.items():
            ss = [s for s in SEEDS if s in sc[p] and s in sc[q]]
            if len(ss) < 2:
                md.append(f'| {lab} | missing ({len(ss)} pairs) | | |')
                continue
            d = np.array([sc[p][s] - sc[q][s] for s in ss])
            lo, hi = R84.boot(d, rng)
            md.append(f"| {lab} | {', '.join(f'{v:+.3f}' for v in d)} | {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | {int((d > 0).sum())}/{len(ss)} |")
            vals.update({f'r88:{e}:{name}:d': f'{d.mean():+.3f}', f'r88:{e}:{name}:lo': f'{lo:+.3f}', f'r88:{e}:{name}:hi': f'{hi:+.3f}',
                         f'r88:{e}:{name}:wins': str(int((d > 0).sum()))})
        md += ['', '| condition | checkpoint | speed / expert per seed | standing (< 0.1) | completion | exclusions | weight on intact frames t < 50: steps 1-50 / later |',
               '|:-|:-|:-|-:|-:|-:|:-|']
        for c in CONDS:
            for ck in CKS:
                x = g.get((e, c, ck))
                if not x:
                    continue
                sp = x.get('speed', {})
                m = lambda k: float(np.nanmean([x.get(k, {}).get(s, np.nan) for s in SEEDS]))  # noqa: E731
                md.append(f"| {LAB[c]} | {ck} | {', '.join(f'{sp[s]:.2f}' if s in sp else '-' for s in SEEDS)} | "
                          f"{int(sum(x.get('standing', {}).values()))}/{len(sp)} | {m('completion'):.2f} | "
                          f"{int(sum(x.get('exclusions', {}).values()))}/{16 * len(sp)} | {m('startw_reset'):.3f} / {m('startw_later'):.3f} |")
        md.append('')
    md.append('Original expert (R72 seeds 100-500, R84 seeds 600-1000): see r84.md; not pooled with these experts.')
    open(os.path.join(table.TABLES, 'r88.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r88_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r88_report.py (writer R88); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
