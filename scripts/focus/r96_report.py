"""Writer R96: one fresh uniform draw (K = 1, R55 (3)) against soft selection among eight (K = 8, R56) on a second,
independent M416C expert (training seed 5, run 1894eccd; demonstrations DiffNeuSim_walk_m416p3s5_demos128.pt), learner seeds
100-500, paired by seed. Expert 4 (R55 (3) / R56, unchanged) is shown separately; experts are never pooled.

usage: python scripts/focus/r96_report.py

Walking test (R47, fixed before training): a policy passes if at least half of its 64 deterministic replays complete 10 s,
its mean distance reaches 0.75 of the expert's and its gait period is within 25 % of the expert's (missing period fails);
otherwise falls (< half complete), stands (distance < 0.3 m) or moves. Sensitivity: the 26 % period tolerance. References:
expert 4 = bodies_table.expert('M416C-SRC') (R47, deterministic, unchanged); expert 5 = the demonstrated gait frozen in
results/data/r96_expert5_reference.json before training (Joao, 30 Dec: the sampled rollouts the demonstrations come from),
its deterministic values shown as context. Task return / expert: the training run's protocol evaluation (walking reward,
never seen by the imitators) divided by the reference return (expert 4: deterministic 8,861 as R47; expert 5: sampled 9,295).
Per seed: distance, speed, period [measurable share], absolute relative period error, completion, return / expert,
behaviour, exclusions (64 minus reported episodes). Paired K = 8 minus K = 1 (mean [95 % bootstrap over seed pairs], wins)
per expert; paired outcomes per learner. Config diffs within each pair and against the expert-4 run of the same arm and
seed; hardware, commit and actual agent steps per run. Writes results/tables/r96.md, r96_values.tex, results/data/r96.tsv.
"""
import csv, json, os, sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bodies_table as B  # noqa: E402

SEEDS = (100, 200, 300, 400, 500)
EXPERTS = {'e4': ('m416', 'expert 4 (seed 4, run 5a9fd247; R55 (3) / R56)'),
           'e5': ('m416e5', 'expert 5 (seed 5, run 1894eccd; R96)')}
ARMS = {'w1k1': 'one fresh uniform draw (K = 1)', 'w1k8': 'soft selection among eight (K = 8)'}
IDENT = ('seed', 'agent.seed', 'logdir', 'resume_exit_code', 'git_commit', 'cluster_run_id', 'slurm_job_id', 'run_name', 'wandb')


def reference(e):
    if e == 'e4':
        E = B.expert('M416C-SRC')
        return dict(dist=E['dist'], period=E['period'], speed=E['speed'], ret=E['det'], run=E['run'], kind='deterministic (R47)')
    r = json.load(open(os.path.join(B.DATA, 'r96_expert5_reference.json')))
    return dict(dist=r['dist'], period=r['period'], speed=r['speed'], ret=r['ret'], run=r['run'], kind='demonstrated gait (sampled)',
                det=r['deterministic_context'], demos=r['demos'], frozen=r['frozen'])


def judge(d, E, tol):
    dist, period = d['distance_mean_m'], d['period']
    if d['full_frac'] < 0.5:
        return 'falls'
    if dist < 0.3:
        return 'stands'
    if dist >= 0.75 * E['dist'] and np.isfinite(period) and abs(period - E['period']) <= tol * E['period']:
        return 'walks'
    return 'moves'


def flat(d, p=''):
    out = {}
    for k, v in (d or {}).items():
        out.update(flat(v, f'{p}{k}.')) if isinstance(v, dict) else out.__setitem__(f'{p}{k}', v)
    return out


def cfg(rid):
    p = B.local(rid, 'resolved_config.yaml')
    return flat(yaml.safe_load(open(p))) if os.path.exists(p) else None


def diff(a, b):
    if a is None or b is None:
        return 'config not local'
    both = sorted(k for k in set(a) & set(b) if a[k] != b[k] and not k.startswith(IDENT))
    one = sorted(k for k in set(a) ^ set(b) if not k.startswith(IDENT))
    return (', '.join(both) or 'none') + (f"; in one config only: {', '.join(one)}" if one else '')


def gpu(rid):
    p = B.local(rid, 'info.json')
    if not os.path.exists(p):
        return '?'
    g = json.load(open(p)).get('environment', {}).get('gpus') or [{}]
    return g[0].get('name', '?').replace('NVIDIA ', '').replace('GeForce ', '')


def records():
    train, replay = {}, {}
    for r in csv.DictReader(open(os.path.join(B.DATA, 'bodies_runs.tsv')), delimiter='\t'):
        train[r['name']] = r  # file order: the latest launch wins (relaunches)
    for r in csv.DictReader(open(os.path.join(B.DATA, 'bodies_replays.tsv')), delimiter='\t'):
        if r['replay_run']:
            replay[r['name']] = r['replay_run']
    R, refs = {}, {e: reference(e) for e in EXPERTS}
    for e, (pre, _) in EXPERTS.items():
        E = refs[e]
        for arm in ARMS:
            for s in SEEDS:
                n = f'{pre}_{arm}_s{s}'
                if n not in replay or not os.path.exists(B.local(replay[n], 'replay.json')):
                    continue  # not replayed yet
                d = json.load(open(B.local(replay[n], 'replay.json')))['ckpt/final.pth']['deterministic']
                tr = train[n]['train_run']
                ret = float(np.mean(json.load(open(B.local(tr, 'scores.json')))['eval_scores/episode_rewards']))
                bud = B.local(tr, 'budget.json')
                steps = json.load(open(bud)).get('agent_steps') if os.path.exists(bud) else None
                per = d['period']
                R[(e, arm, s)] = dict(dist=d['distance_mean_m'], speed=abs(d['speed_2nd_half']), period=per,
                                      period_frac=d.get('period_frac', np.nan), full=d['full_frac'], ret=ret / E['ret'],
                                      period_err=abs(per - E['period']) / E['period'] if np.isfinite(per) else np.nan,
                                      excl=64 - int(d['episodes']), beh=judge(d, E, 0.25), beh26=judge(d, E, 0.26),
                                      train_run=tr, replay_run=replay[n], commit=train[n]['commit'], gpu=gpu(tr), steps=steps, name=n)
    return R, refs


def main():
    R, refs = records()
    rng = np.random.default_rng(0)
    vals, rows = {}, []
    E5 = refs['e5']
    md = ['## R96: one draw against soft selection among eight on a second 416-muscle expert (learner seeds 100-500)', '',
          f"Expert 5 reference (frozen {E5['frozen']}, before training; Joao: the demonstrated gait): {E5['dist']:.2f} m in 10 s, "
          f"period {E5['period']:.2f} s, {E5['speed']:.2f} m/s, return {E5['ret']:.0f} (128 sampled episodes, all complete). "
          f"Deterministic context: {E5['det']['dist']:.2f} m, period {E5['det']['period']:.3f} s, {E5['det']['full_frac']:.0%} complete, "
          f"return {E5['det']['ret']:.0f}. Demonstrations {E5['demos']['file']} (md5 {E5['demos']['md5'][:8]}), episodes 0-7: "
          f"{E5['demos']['dist']:.2f} m, period {E5['demos']['period']:.2f} s.",
          f"Expert 4 reference (R47, unchanged): {refs['e4']['dist']:.2f} m, period {refs['e4']['period']:.2f} s, return {refs['e4']['ret']:.0f}.",
          'Replays: 64 deterministic episodes per final policy from the task\'s starts (R47 protocol). Experts are reported '
          'separately and never pooled.', '']
    for e, (pre, elab) in EXPERTS.items():
        md += [f'### {elab}', '', '| arm | seed | distance (m) | speed (m/s) | period (s) [measurable] | abs period error / expert | '
               'full 10 s | return / expert | behaviour (25 %) | 26 % | excluded | train run (commit, GPU) | replay |',
               '|:-|-:|-:|-:|:-|-:|-:|-:|:-|:-|-:|:-|:-|']
        for arm, lab in ARMS.items():
            for s in SEEDS:
                q = R.get((e, arm, s))
                if q is None:
                    md.append(f'| {lab} | {s} | missing | | | | | | | | | | |')
                    continue
                per = f"{q['period']:.2f}" if np.isfinite(q['period']) else 'none'
                pe = f"{q['period_err']:.2f}" if np.isfinite(q['period_err']) else '-'
                md.append(f"| {lab} | {s} | {q['dist']:.2f} | {q['speed']:.2f} | {per} [{q['period_frac']:.2f}] | {pe} | {q['full']:.2f} | "
                          f"{q['ret']:.2f} | {q['beh']} | {q['beh26']} | {q['excl']} | {q['train_run'][:8]} ({q['commit']}, {q['gpu']}) | {q['replay_run'][:8]} |")
                rows.append(dict(expert=e, arm=arm, seed=s, **{k: q[k] for k in ('dist', 'speed', 'period', 'period_frac', 'period_err', 'full',
                                                                                   'ret', 'excl', 'beh', 'beh26', 'train_run', 'replay_run',
                                                                                   'commit', 'gpu', 'steps')}))
        md += ['', '| arm | walks (25 %) | walks (26 %) | moves | stands | falls |', '|:-|-:|-:|-:|-:|-:|']
        for arm, lab in ARMS.items():
            qs = [R[(e, arm, s)] for s in SEEDS if (e, arm, s) in R]
            c = {b: sum(q['beh'] == b for q in qs) for b in ('walks', 'moves', 'stands', 'falls')}
            c26 = sum(q['beh26'] == 'walks' for q in qs)
            md.append(f"| {lab} | {c['walks']}/5 | {c26}/5 | {c['moves']}/5 | {c['stands']}/5 | {c['falls']}/5 |")
            vals.update({f'r96:{e}:{arm}:walks': str(c['walks']), f'r96:{e}:{arm}:walkstwentysix': str(c26)})
            for k in ('dist', 'speed', 'full', 'ret'):
                vals[f'r96:{e}:{arm}:{k}'] = f"{np.mean([q[k] for q in qs]):.2f}" if qs else 'nan'
        pairs = [s for s in SEEDS if (e, 'w1k1', s) in R and (e, 'w1k8', s) in R]
        out = {'both': 0, 'only K = 8': 0, 'only K = 1': 0, 'neither': 0}
        for s in pairs:
            a, b = R[(e, 'w1k8', s)]['beh'] == 'walks', R[(e, 'w1k1', s)]['beh'] == 'walks'
            out['both' if a and b else 'only K = 8' if a else 'only K = 1' if b else 'neither'] += 1
        md += ['', 'Paired outcomes per learner seed (passes under the 25 % rule): ' +
               ', '.join(f"s{s}: K8 {R[(e, 'w1k8', s)]['beh']} / K1 {R[(e, 'w1k1', s)]['beh']}" for s in pairs) +
               f" ({', '.join(f'{k} {v}' for k, v in out.items())}).", '',
               '| K = 8 minus K = 1 | per seed (100-500) | mean [95 % bootstrap] | seeds where K = 8 is higher |', '|:-|:-|:-|-:|']
        for k, lab in (('dist', 'distance (m)'), ('speed', 'speed (m/s)'), ('period_err', 'abs period error / expert'),
                       ('full', 'full 10 s'), ('ret', 'return / expert')):
            d = np.array([R[(e, 'w1k8', s)][k] - R[(e, 'w1k1', s)][k] for s in pairs], float)
            ok = np.isfinite(d)
            lo, hi = B.boot(d[ok], rng)
            md.append(f"| {lab} | {', '.join(f'{v:+.2f}' if np.isfinite(v) else 'n/a' for v in d)} | {np.nanmean(d):+.2f} [{lo:+.2f}, {hi:+.2f}]"
                      f"{'' if ok.all() else f' (n={ok.sum()})'} | {int((d[ok] > 0).sum())}/{ok.sum()} |")
            vals.update({f'r96:{e}:k8mk1:{k}:d': f'{np.nanmean(d):+.2f}', f'r96:{e}:k8mk1:{k}:lo': f'{lo:+.2f}', f'r96:{e}:k8mk1:{k}:hi': f'{hi:+.2f}'})
        md.append('')
    # config diffs and budgets (expert 5)
    md += ['### Config diffs, budgets (expert 5)', '', '| seed | K = 8 vs K = 1 (same seed) | K = 1 vs expert-4 K = 1 | K = 8 vs expert-4 K = 8 | agent steps K1 / K8 |',
           '|-:|:-|:-|:-|:-|']
    for s in SEEDS:
        a, b = R.get(('e5', 'w1k1', s)), R.get(('e5', 'w1k8', s))
        o1, o8 = R.get(('e4', 'w1k1', s)), R.get(('e4', 'w1k8', s))
        if not (a and b and o1 and o8):
            continue
        md.append(f"| {s} | {diff(cfg(b['train_run']), cfg(a['train_run']))} | {diff(cfg(a['train_run']), cfg(o1['train_run']))} | "
                  f"{diff(cfg(b['train_run']), cfg(o8['train_run']))} | {a['steps']} / {b['steps']} |")
    md += ['', 'Sampler: the R96 arms draw only valid frames (states 0-998 of each walk, loss_valid_frames); the expert-4 runs '
           '(R55 (3), R56) drew uniformly over all 1,000 frames, including the post-terminal frame 999 (probability 1/1000 per draw).', '']
    open(os.path.join(B.TABLES, 'r96.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(B.TABLES, 'r96_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r96_report.py (writer R96); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    with open(os.path.join(B.DATA, 'r96.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
