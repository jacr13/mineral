"""Diagnosis of the Chamfer-cost control f_fix_ab_cost_chamfer__anneal (writer request R36 item 4, 3 Dec 2026).
Analysis only, no training.

usage (from the code checkout, CPU only):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/chamfer_diag.py \\
      [--tasks hopper ant humanoid snu_humanoid] [--episodes 16] [--threads 2] [--cache DIR] [--no-write]

Needs RESULTS_DIR/<run_id>/results/{data.csv,eval_curve.jsonl,scores.json,resolved_config.yaml,ckpt/final.pth} of the
three p3main arms below (fetch them with the cluster supervisor first). Per-run extracts and rollouts are cached in
--cache, so the run files can be released afterwards and tasks can run in parallel processes (--no-write), followed by
one run without --no-write that reads the caches and writes the outputs.

Arms (batch p3main, the same ten seeds): chamfer = f_fix_ab_cost_chamfer__anneal (ILD's pooled two-sided
nearest-neighbour cost per step, chamfer_loss.ChamferPooledPerStep, no segments, no coupling), main = f_fix_ot__anneal,
alive = f_fix_ab_alive__anneal (constant reward 1).

1. Training logs (data.csv): train_stats/{per_step_cost_mean, per_step_cost_std, pseudo_reward_mean, pseudo_reward_std,
   reward_dead_frac} and train_scores/episode_lengths, nan-aware mean per run in bins of 1.5 M agent steps, then mean
   and standard deviation over seeds. per_step_cost_std / pseudo_reward_std are the within-batch spread (all envs and
   steps of one actor update).
2. Reward map (FOCUS._build_pseudo_rewards with the run's config: log_exp, no cost subtraction, no normalisation, scale
   1): r(c) = -log(1 - exp(-c) + 1e-7). Cap r(0) = 16.1; slope dr/dc = -exp(-c) / (1 - exp(-c) + 1e-7), which falls
   below 0.01 in magnitude for c > 4.6 (and 0.05 for c > 3.0). The per-step distribution is not logged, so the shares
   of steps at the cap (r > 0.99 r(0)) or with |dr/dc| below 0.01 / 0.05 are measured on (3).
3. Offline Chamfer terms: each run's final policy (deterministic protocol_act) rolled out in the protocol env
   (cutgap.rollout: seed + 12345, --episodes envs, first episode each), cut into T = 32-step windows (full windows,
   offset 0), every window scored alone as in training: states and the 8 training demonstrations normalised with the
   chamfer run's final obs_rms, ground cost squared Euclidean / d, deviation_t = min_j D(x_t, y_j), coverage share
   cov_t = (T / M) sum_{j: argmin = t} min_t D(x_t, y_j), cost_t = deviation_t + alpha cov_t (alpha = 1, scale = 1).
   The same scoring (chamfer run's obs_rms of the same seed) is applied to the rollouts of the main and alive policies
   of that seed and to 16 held-out expert episodes (demonstrations 8..23 of the same file, never used in training),
   so the four rows differ only in the states scored. Also the episode-level ILD terms (one window = the whole
   episode).
4. Final evaluation: scores.json (128 protocol episodes) mean return and length; from the rollouts the mean forward
   velocity (obs index 5 on all four tasks) and torso height (index 0), against the demonstrations'.

Writes results/data/chamfer_diag.tsv (per run), results/tables/chamfer_diag.md and
results/tables/chamfer_diag_values.tex (\\fv{chamdiag:<task>:<key>}).
"""

import argparse
import json
import math
import os
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table  # noqa: E402

TASKS = ['hopper', 'ant', 'humanoid', 'snu_humanoid']
ARMS = {'chamfer': 'f_fix_ab_cost_chamfer__anneal', 'main': 'f_fix_ot__anneal', 'alive': 'f_fix_ab_alive__anneal'}
BIN = 1_500_000
T = 32
TAGS = ['train_stats/per_step_cost_mean', 'train_stats/per_step_cost_std', 'train_stats/pseudo_reward_mean',
        'train_stats/pseudo_reward_std', 'train_stats/reward_dead_frac', 'train_scores/episode_lengths']
R_CAP = -math.log(1e-7)  # log_exp reward at c = 0
VX, HEIGHT = 5, 0  # obs indices on all four DFlex tasks (forward velocity, torso height)
N_HELDOUT = 16


def runs(tasks):
    rows = [r for r in table.read_tsv(os.path.join(table.DATA, 'snapshot_p3main.tsv'))
            if r['batch'] == 'p3main' and r['task'] in tasks and r['arm'] in ARMS.values() and r['reached'] == '1']
    latest = {}
    for r in rows:
        latest[(r['task'], r['arm'], int(r['seed']))] = r
    return latest


def logdir_of(rid):
    return os.path.join(table.RESULTS_DIR, rid, 'results')


# ------------------------------------------------------------------ 1. training logs
def extract_logs(rid, cache):
    path = os.path.join(cache, f'logs_{rid[:12]}.json')
    if os.path.exists(path):
        return json.load(open(path))
    import pandas as pd

    df = pd.read_csv(os.path.join(logdir_of(rid), 'data.csv'), usecols=['global_step', 'tag', 'value'])
    df = df[df.tag.isin(TAGS)]
    out = {}
    for tag in TAGS:
        d = df[df.tag == tag]
        out[tag] = [d.global_step.astype(float).tolist(), d.value.astype(float).tolist()]
    json.dump(out, open(path, 'w'))
    return out


def bin_series(series, budget):
    nb = int(math.ceil(budget / BIN))
    steps, vals = (np.asarray(x, dtype=float) for x in series)
    res = np.full(nb, np.nan)
    for b in range(nb):
        m = (steps >= b * BIN) & (steps < (b + 1) * BIN) & np.isfinite(vals)
        if m.any():
            res[b] = vals[m].mean()
    return res


# ------------------------------------------------------------------ 3. chamfer terms
def log_exp(c):
    return -torch.log(1 - torch.exp(-c) + 1e-7)


def log_exp_slope(c):
    return torch.exp(-c) / (1 - torch.exp(-c) + 1e-7)


@torch.no_grad()
def chamfer_terms(W, Y, alpha=1.0, scale=1.0, chunk=64):
    """W [n, T, d] windows, Y [M, d] pooled demo states (normalised) -> deviation [n, T], coverage share [n, T],
    mean coverage per demo state [n]; cost = scale * (dev + alpha * cov_t), as ChamferPooledPerStep."""
    d = W.shape[-1]
    M = Y.shape[0]
    devs, covs, covm = [], [], []
    for i in range(0, len(W), chunk):
        X = W[i:i + chunk]
        D = torch.cdist(X, Y.unsqueeze(0).expand(X.shape[0], -1, -1)).pow(2) / d
        dev = D.min(dim=2).values
        cov, arg = D.min(dim=1)
        cov_t = torch.zeros_like(dev).scatter_add_(1, arg, cov) * (X.shape[1] / M)
        devs.append(scale * dev)
        covs.append(scale * alpha * cov_t)
        covm.append(cov.mean(1))
    return torch.cat(devs), torch.cat(covs), torch.cat(covm)


@torch.no_grad()
def episode_terms(X, Y):
    """ILD's terms with the whole episode as one window: mean deviation over the episode, mean coverage over Y."""
    D = torch.cdist(X, Y).pow(2) / X.shape[-1]
    return float(D.min(1).values.mean()), float(D.min(0).values.mean())


def windows(X, lens):
    out = []
    for e in range(len(lens)):
        L = int(lens[e])
        for s in range(0, L - T + 1, T):
            out.append(X[e, s:s + T])
    return torch.stack(out) if out else torch.zeros(0, T, X.shape[-1])


def finite_lens(X, lens):
    lens = lens.clone()
    finite = torch.isfinite(X).all(-1)
    for e in range(len(lens)):
        bad = (~finite[e, :int(lens[e])]).nonzero().flatten()
        if len(bad):
            lens[e] = int(bad[0])
    return lens


def get_rollout(rid, task, seed, n_eps, cache):
    from omegaconf import OmegaConf

    from cutgap import rollout

    path = os.path.join(cache, f'roll_{task}_{seed}_{rid[:8]}_n{n_eps}.pt')
    if os.path.exists(path):
        return torch.load(path)
    run_cfg = OmegaConf.load(os.path.join(logdir_of(rid), 'resolved_config.yaml'))
    X, lens, ret = rollout(logdir_of(rid), run_cfg, n_eps)
    out = {'X': X, 'lens': lens, 'ret': ret}
    torch.save(out, path)
    return out


def demos_of(run_cfg):
    from omegaconf import OmegaConf

    from mineral.common.demos import get_demos

    dcfg = OmegaConf.to_container(run_cfg.agent.focus.demos, resolve=True)
    if not os.path.isabs(dcfg['path']):
        dcfg['path'] = os.path.join(os.getcwd(), dcfg['path'])
    train = get_demos('cpu', **dcfg)['obs']
    train = train['obs'] if isinstance(train, dict) else train
    raw = torch.load(dcfg['path'], map_location='cpu')['obs']
    raw = raw['obs'] if isinstance(raw, dict) else raw
    n = int(dcfg['n_trajs'])
    held = raw[n:n + N_HELDOUT].float()
    return train.float(), held, n


def score_seed(task, seed, rows, n_eps, cache):
    """All offline numbers of one seed: the chamfer run's normaliser and demos, rollouts of the three arms' policies and
    held-out expert episodes scored with the chamfer criterion."""
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from cutgap import load_obs_rms

    path = os.path.join(cache, f'score_{task}_{seed}_n{n_eps}.pt')
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    ch = rows['chamfer']
    run_cfg = OmegaConf.load(os.path.join(logdir_of(ch['run_id']), 'resolved_config.yaml'))
    fc = OmegaConf.to_container(run_cfg.agent.focus, resolve=True)
    assert fc['imitation_loss_type'] == 'chamfer_pooled' and fc['critic_reward_mapping'] == 'log_exp'
    assert not fc.get('critic_reward_minus_cost') and not fc.get('critic_reward_normalize')
    assert float(fc.get('critic_reward_scale', 1.0)) == 1.0 and fc.get('loss_norm', 'agent') == 'agent'
    alpha, scale = float(fc.get('loss_chamfer_alpha', 1.0)), float(fc.get('loss_chamfer_scale', 1.0))
    train, held, n_train = demos_of(run_cfg)
    rms = load_obs_rms(logdir_of(ch['run_id']), SimpleNamespace(num_obs=train.shape[-1]), run_cfg)
    norm = (lambda x: rms['obs'].normalize(x).float()) if rms is not None else (lambda x: x)
    Yraw = train.reshape(-1, train.shape[-1])
    Yraw = Yraw[torch.isfinite(Yraw).all(-1)]
    from mineral.agents.diffil.chamfer_loss import ChamferPooledPerStep

    out = {'demo_vx': float(Yraw[:, VX].mean()), 'demo_h': float(Yraw[:, HEIGHT].mean()), 'n_train_demos': n_train}
    sources = {}
    for arm in ('chamfer', 'main', 'alive'):
        r = rows[arm]
        ro = get_rollout(r['run_id'], task, seed, n_eps, cache)
        sources[arm] = (ro['X'], finite_lens(ro['X'], ro['lens']), ro['lens'], ro['ret'])
    hl = torch.tensor([int(torch.isfinite(held[e]).all(-1).sum()) for e in range(len(held))])
    sources['expert'] = (held, hl, hl, torch.full((len(held),), float('nan')))
    # second normaliser (robustness): the demonstrations' fixed mean / std, std floored at the median std (as
    # loss_norm "demos" with loss_norm_std_floor 1.0); not what the run trained with
    dm, dsd = Yraw.mean(0), Yraw.std(0)
    dsd = dsd.clamp_min(dsd.median()).clamp_min(1e-6)
    norms = {'agent': norm, 'demos': lambda x: ((x - dm) / dsd).float()}
    for nname, nf in norms.items():
        Yn = nf(Yraw)
        res = {}
        for name, (X, lens, ep_lens, ret) in sources.items():
            W = nf(windows(X, lens))
            dev, cov, covm = chamfer_terms(W, Yn, alpha, scale)
            if nname == 'agent' and name == 'chamfer' and len(W):
                ref = ChamferPooledPerStep(alpha=alpha, scale=scale)(W[:16], Yn.unsqueeze(0))[1]['per_step_costs']
                assert torch.allclose(ref, (dev + cov)[:16], rtol=1e-4, atol=1e-4), 'split differs from the module'
            c = dev + cov
            ep = [episode_terms(nf(X[e, :int(lens[e])]), Yn) for e in range(len(lens)) if int(lens[e]) > 0]
            vx = torch.cat([X[e, :int(lens[e]), VX] for e in range(len(lens))])
            h = torch.cat([X[e, :int(lens[e]), HEIGHT] for e in range(len(lens))])
            res[name] = dict(cost=c.flatten().numpy(), dev=dev.flatten().numpy(), cov=cov.flatten().numpy(),
                             cov_per_demo_state=covm.numpy(), ep_dev=np.array([a for a, _ in ep]),
                             ep_cov=np.array([b for _, b in ep]), ep_len=ep_lens.float().numpy(),
                             ret=ret.double().numpy(), vx=float(vx.mean()), h=float(h.mean()),
                             n_windows=int(len(W)))
        if nname == 'agent':
            out.update(res)
        else:
            out['demos_norm'] = res
    torch.save(out, path)
    return out


# ------------------------------------------------------------------ output
def ms(x, d=3):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 'n/a'
    return f'{x.mean():.{d}f} ± {x.std(ddof=1) if len(x) > 1 else 0:.{d}f}'


def g(x, d=3):
    return f'{x:.{d}g}'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--tasks', nargs='+', default=TASKS)
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--cache', default=os.path.join(tempfile.gettempdir(), 'chamfer_diag_cache'))
    ap.add_argument('--seeds', nargs='+', type=int, default=None)
    ap.add_argument('--skip-rollouts', action='store_true', help='training logs only')
    ap.add_argument('--no-write', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.cache, exist_ok=True)
    t0 = time.time()
    latest = runs(args.tasks)
    seeds = {t: sorted({s for (tt, a, s) in latest if tt == t and a == ARMS['chamfer']}) for t in args.tasks}
    per_run, logs, scores = [], {}, {}
    for task in args.tasks:
        for seed in seeds[task]:
            if args.seeds and seed not in args.seeds:
                continue
            rows = {k: latest[(task, a, seed)] for k, a in ARMS.items()}
            for k, r in rows.items():
                lg = extract_logs(r['run_id'], args.cache)
                logs[(task, k, seed)] = {tag: bin_series(lg[tag], int(r['budget'])) for tag in TAGS}
                ld = logdir_of(r['run_id'])
                sj = os.path.join(ld, 'scores.json')
                evl = None
                if os.path.exists(sj):
                    s = json.load(open(sj))
                    evl = (float(np.mean(s['eval_scores/episode_rewards'])), float(np.mean(s['eval_scores/episode_lengths'])))
                per_run.append(dict(task=task, arm=k, seed=seed, run_id=r['run_id'], return_raw=float(r['return_raw']),
                                    return_norm=float(r['return_norm']),
                                    eval_return=evl[0] if evl else float('nan'),
                                    eval_len=evl[1] if evl else float('nan')))
            if not args.skip_rollouts:
                t1 = time.time()
                scores[(task, seed)] = sc = score_seed(task, seed, rows, args.episodes, args.cache)
                print(f'{task} {seed}: ' + ' '.join(
                    f'{a} c={sc[a]["cost"].mean():.2f} dev={sc[a]["dev"].mean():.2f} cov={sc[a]["cov"].mean():.2f} '
                    f'len={sc[a]["ep_len"].mean():.0f} vx={sc[a]["vx"]:.2f}' for a in ('chamfer', 'main', 'alive', 'expert'))
                    + f' [{time.time() - t1:.0f} s]', flush=True)
    if args.no_write:
        print(f'done in {(time.time() - t0) / 60:.1f} min')
        return
    write(args, per_run, logs, scores, seeds)
    print(f'done in {(time.time() - t0) / 60:.1f} min')


def write(args, per_run, logs, scores, seeds):
    vals = {}
    md = ['# Diagnosis of the Chamfer-cost control (R36 item 4)', '',
          'Generated by `scripts/focus/chamfer_diag.py`. Arms of batch p3main, ten seeds each: chamfer = '
          '`f_fix_ab_cost_chamfer__anneal`, main = `f_fix_ot__anneal`, alive = `f_fix_ab_alive__anneal` (r = 1). '
          'Reward map of the chamfer and main arms: log_exp, r(c) = -log(1 - e^-c + 1e-7), no cost subtraction, '
          f'cap r(0) = {R_CAP:.1f}; |dr/dc| < 0.01 for c > 4.6, < 0.05 for c > 3.0. Values are mean ± sd over seeds.', '']
    # per-run tsv
    cols = ['task', 'arm', 'seed', 'run_id', 'return_raw', 'return_norm', 'eval_return', 'eval_len']
    extra = ['off_cost', 'off_dev', 'off_cov', 'off_reward', 'share_slope_lt_0.01', 'share_slope_lt_0.05',
             'share_cap', 'ep_dev', 'ep_cov', 'roll_len', 'roll_vx', 'roll_h']
    for r in per_run:
        sc = scores.get((r['task'], r['seed']))
        if sc is None:
            continue
        a = sc[r['arm']]
        c = torch.as_tensor(a['cost'])
        sl = log_exp_slope(c)
        r.update(off_cost=float(c.mean()), off_dev=float(a['dev'].mean()), off_cov=float(a['cov'].mean()),
                 off_reward=float(log_exp(c).mean()), **{'share_slope_lt_0.01': float((sl < 0.01).float().mean()),
                                                         'share_slope_lt_0.05': float((sl < 0.05).float().mean())},
                 share_cap=float((log_exp(c) > 0.99 * R_CAP).float().mean()), ep_dev=float(a['ep_dev'].mean()),
                 ep_cov=float(a['ep_cov'].mean()), roll_len=float(a['ep_len'].mean()), roll_vx=a['vx'], roll_h=a['h'])
    table.write_tsv(os.path.join(table.DATA, 'chamfer_diag.tsv'),
                    [{k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()} for r in per_run],
                    cols + [c for c in extra if any(c in r for r in per_run)])

    for task in args.tasks:
        name = table.TASK_NAMES.get(task, task)
        md += [f'## {name}', '']
        pr = {k: [r for r in per_run if r['task'] == task and r['arm'] == k] for k in ARMS}
        # 1. training logs
        nb = len(next(iter(logs[(task, 'chamfer', seeds[task][0])].values())))
        md += ['### Training logs (bins of 1.5 M agent steps; per bin: mean ± sd over seeds of the per-run mean)', '',
               '| Bin (M steps) | cost chamfer | cost main | within-batch sd chamfer | within-batch sd main '
               '| reward chamfer | reward main | reward sd chamfer | reward sd main | dead frac chamfer '
               '| train ep. len chamfer | main | alive |', '|:-|' + '-:|' * 12]
        for b in range(nb):
            def col(arm, tag, d=3):
                return ms([logs[(task, arm, s)][tag][b] for s in seeds[task] if (task, arm, s) in logs], d)
            md.append(f'| {b * 1.5:.1f}–{(b + 1) * 1.5:.1f} | {col("chamfer", TAGS[0])} | {col("main", TAGS[0])} | '
                      f'{col("chamfer", TAGS[1])} | {col("main", TAGS[1])} | {col("chamfer", TAGS[2])} | '
                      f'{col("main", TAGS[2])} | {col("chamfer", TAGS[3])} | {col("main", TAGS[3])} | '
                      f'{col("chamfer", TAGS[4])} | {col("chamfer", TAGS[5], 0)} | {col("main", TAGS[5], 0)} | '
                      f'{col("alive", TAGS[5], 0)} |')
        for arm in ('chamfer', 'main'):
            last = np.array([logs[(task, arm, s)][TAGS[0]][-1] for s in seeds[task]])
            first = np.array([logs[(task, arm, s)][TAGS[0]][0] for s in seeds[task]])
            rl = np.array([logs[(task, arm, s)][TAGS[2]][-1] for s in seeds[task]])
            rsd = np.array([logs[(task, arm, s)][TAGS[3]][-1] for s in seeds[task]])
            vals[f'chamdiag:{task}:{arm}:cost0'] = g(np.nanmean(first))
            vals[f'chamdiag:{task}:{arm}:costend'] = g(np.nanmean(last))
            vals[f'chamdiag:{task}:{arm}:rewend'] = g(np.nanmean(rl))
            vals[f'chamdiag:{task}:{arm}:rewsdend'] = g(np.nanmean(rsd))
        vals[f'chamdiag:{task}:chamfer:deadend'] = g(np.nanmean(
            [logs[(task, 'chamfer', s)][TAGS[4]][-1] for s in seeds[task]]))
        md.append('')
        if not scores:
            continue
        sc = [scores[(task, s)] for s in seeds[task] if (task, s) in scores]
        # 2/3. offline terms
        md += ['### Final policies scored with the Chamfer criterion (the chamfer run\'s normaliser and demos per seed; '
               f'{args.episodes} episodes, 32-step windows)', '',
               '| States scored | windows | cost / step | deviation / step | coverage share / step | reward / step '
               '| share \\|dr/dc\\| < 0.01 | < 0.05 | at cap | cost p10 / p50 / p90 | episode-level deviation '
               '| episode-level coverage |', '|:-|' + '-:|' * 11]
        for src, label in (('chamfer', 'chamfer policy'), ('main', 'main-arm policy'), ('alive', 'alive policy'),
                           ('expert', f'held-out expert ({N_HELDOUT} demos)')):
            cs = [torch.as_tensor(x[src]['cost']) for x in sc]
            per_seed = lambda f: [float(f(x, c)) for x, c in zip(sc, cs)]  # noqa: E731
            allc = torch.cat(cs)
            p = np.percentile(allc.numpy(), [10, 50, 90])
            s01 = per_seed(lambda x, c: (log_exp_slope(c) < 0.01).float().mean())
            s05 = per_seed(lambda x, c: (log_exp_slope(c) < 0.05).float().mean())
            cap = per_seed(lambda x, c: (log_exp(c) > 0.99 * R_CAP).float().mean())
            md.append(f'| {label} | {sum(x[src]["n_windows"] for x in sc)} | {ms(per_seed(lambda x, c: c.mean()), 2)} | '
                      f'{ms([x[src]["dev"].mean() for x in sc], 2)} | {ms([x[src]["cov"].mean() for x in sc], 2)} | '
                      f'{ms(per_seed(lambda x, c: log_exp(c).mean()), 3)} | {ms(s01, 2)} | {ms(s05, 2)} | {ms(cap, 3)} | '
                      f'{p[0]:.2f} / {p[1]:.2f} / {p[2]:.2f} | {ms([x[src]["ep_dev"].mean() for x in sc], 2)} | '
                      f'{ms([x[src]["ep_cov"].mean() for x in sc], 2)} |')
            k = f'chamdiag:{task}:off:{src}'
            vals[f'{k}:cost'] = g(np.mean(per_seed(lambda x, c: c.mean())))
            vals[f'{k}:dev'] = g(np.mean([x[src]['dev'].mean() for x in sc]))
            vals[f'{k}:cov'] = g(np.mean([x[src]['cov'].mean() for x in sc]))
            vals[f'{k}:rew'] = g(np.mean(per_seed(lambda x, c: log_exp(c).mean())))
            vals[f'{k}:flatpct'] = f'{100 * np.mean(s01):.0f}'
            vals[f'{k}:flatfivepct'] = f'{100 * np.mean(s05):.0f}'
            vals[f'{k}:cappct'] = f'{100 * np.mean(cap):.1f}'
            vals[f'{k}:epdev'] = g(np.mean([x[src]['ep_dev'].mean() for x in sc]))
            vals[f'{k}:epcov'] = g(np.mean([x[src]['ep_cov'].mean() for x in sc]))
        md.append('')
        md += ['Robustness, the same states scored with the demonstrations\' own fixed normaliser (mean / std of the 8 '
               'demos, std floored at the median std) in place of the run\'s obs_rms:', '',
               '| States scored | cost / step | deviation / step | coverage share / step | reward / step '
               '| share \\|dr/dc\\| < 0.01 |', '|:-|-:|-:|-:|-:|-:|']
        for src in ('chamfer', 'main', 'alive', 'expert'):
            cs = [torch.as_tensor(x['demos_norm'][src]['cost']) for x in sc]
            md.append(f'| {src} | {ms([c.mean() for c in cs], 2)} | {ms([x["demos_norm"][src]["dev"].mean() for x in sc], 2)} | '
                      f'{ms([x["demos_norm"][src]["cov"].mean() for x in sc], 2)} | '
                      f'{ms([log_exp(c).mean() for c in cs], 3)} | {ms([(log_exp_slope(c) < 0.01).float().mean() for c in cs], 2)} |')
            vals[f'chamdiag:{task}:dnorm:{src}:rew'] = g(np.mean([float(log_exp(c).mean()) for c in cs]))
            vals[f'chamdiag:{task}:dnorm:{src}:dev'] = g(np.mean([x['demos_norm'][src]['dev'].mean() for x in sc]))
        md.append('')
        # 4. evaluation
        md += ['### Final evaluation and gait', '',
               '| Arm | return (norm.) | eval length (scores.json, 128 ep.) | rollout length | forward velocity '
               '| torso height |', '|:-|-:|-:|-:|-:|-:|']
        for arm in ('chamfer', 'main', 'alive'):
            md.append(f'| {arm} | {ms([r["return_norm"] for r in pr[arm]], 3)} | {ms([r["eval_len"] for r in pr[arm]], 0)} | '
                      f'{ms([x[arm]["ep_len"].mean() for x in sc], 0)} | {ms([x[arm]["vx"] for x in sc], 2)} | '
                      f'{ms([x[arm]["h"] for x in sc], 2)} |')
            vals[f'chamdiag:{task}:{arm}:evallen'] = f'{np.nanmean([r["eval_len"] for r in pr[arm]]):.0f}'
            vals[f'chamdiag:{task}:{arm}:vx'] = g(np.mean([x[arm]['vx'] for x in sc]))
            vals[f'chamdiag:{task}:{arm}:height'] = g(np.mean([x[arm]['h'] for x in sc]))
        md.append(f'| demonstrations (8 used in training) | 1 | – | – | {sc[0]["demo_vx"]:.2f} | {sc[0]["demo_h"]:.2f} |')
        vals[f'chamdiag:{task}:demo:vx'] = g(sc[0]['demo_vx'])
        md.append('')
    with open(os.path.join(table.TABLES, 'chamfer_diag_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/chamfer_diag.py; one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    out = os.path.join(table.TABLES, 'chamfer_diag.md')
    marker = '<!-- tables generated by scripts/focus/chamfer_diag.py below this line -->'
    keep = ''
    if os.path.exists(out):  # the hand-written verdict above the marker is kept across reruns
        txt = open(out).read()
        if marker in txt:
            keep = txt[:txt.index(marker)]
    with open(out, 'w') as f:
        f.write(keep + marker + '\n\n' + '\n'.join(md) + '\n')


if __name__ == '__main__':
    main()
