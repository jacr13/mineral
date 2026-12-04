"""Restart gap of the FOCUS reward (writer request R30 (1), 30 Nov 2026). Evaluation only, no training.

usage (from the code checkout, CPU only):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/cutgap.py \\
      [--tasks hopper ...] [--episodes 16] [--draws 20] [--cache DIR]

Needs RESULTS_DIR/<run_id>/results/{resolved_config.yaml,ckpt/final.pth} of the main arm's runs (fetch them with the
cluster supervisor first; scores.json is read when present, as a check of the rollouts).

For the main arm f_fix_ot__anneal, final checkpoint, every task and reported seed (results/data/snapshot_p3main.tsv,
reached = 1, latest run per seed):
  rollout   the run's policy, rebuilt as mineral/render/render_rollout.load_policy does (deterministic protocol_act,
            actions clamped to [-1, 1]), in the protocol's evaluation env (Agent._protocol_get_env: the task's standard
            settings, stochastic_init, seed = run seed + 12345) with --episodes envs; the first episode of every env is
            kept, with its length if it terminates early. x_t is the observation after the action of step t
            (t = 0..L-1; the terminal observation before the auto-reset at the last step), which is what FOCUS puts
            in its windows during training (the reset observation x_{-1} never enters a window). An episode ended
            by a diverged simulation (non-finite terminal observation, seen on SNU Humanoid) keeps its states up to
            the last finite one.
  windows   for each offset o in OFFSETS, the episode is cut into T = 32-step windows starting at o, o + 32, ... (full
            windows only). Every window is scored on its own, as training scores one window: normalised with the
            run's obs_rms (final checkpoint), the demonstrations (agent.focus.demos, n_trajs 8, loaded by get_demos)
            normalised with the same statistics, FOCUS's best-of-K criterion built by build_focus_loss from the run's
            focus config (K fresh segments per window, Sinkhorn ε / iterations, cosine ground cost, step cost
            "expected", relative softmin with τ), and per-step rewards by FOCUS._build_pseudo_rewards (mapping,
            shaping, scale and the SHAC reward_shaper from the run's config). Each window gets its own K-segment draw;
            the whole scoring is repeated --draws times with fresh draws.
  return    G_o = sum_{t=32}^{E-1} γ^(t-32) r_t^(o), γ = 0.99, on the same steps [32, E) for every offset, with
            E = min_o (o + 32 * floor((L - o) / 32)), the end of the last full window of the offset that ends first
            (the first window of an offset o > 0 starts before step 32; only its steps >= 32 count). Episodes with
            E <= 32 are excluded and counted.
  window    "mean discounted reward of one window": mean over all full windows (every offset, episode and draw) of
            sum_{k=0}^{31} γ^k r_k.
Per seed: mean G_o over episodes and draws; abs = max_o - min_o; rel = abs / mean window return. Per task: the mean
over seeds of G_o with a bootstrap 95 % interval over seeds, abs and rel of the seed means (with bootstrap intervals
over seeds), n = seeds x episodes used. Draw noise: the standard error of the task mean G_o over the draws (the
episodes are shared by all offsets, so the offset differences only carry segment-draw noise); the range of 8 means
with no true difference is about 2.85 x that SE.

--arm / --ckpt (R30 (1), early checkpoint, 4 Dec): score another arm of the snapshot (e.g. f_fix_ot__anneal__ck10,
whose runs keep a checkpoint every 10 % of training) at a periodic checkpoint instead of final.pth: --ckpt P takes the
epochs*_steps*k_*.pth whose step count is closest to P % of the run's budget (policy and obs_rms both from it).
Outputs then get the name cutgap_<arm suffix>_p<P> (files and macro prefix), so the final-checkpoint ones are kept.

Writes results/data/cutgap.tsv (per seed), results/tables/cutgap.md and results/tables/cutgap_values.tex
(\\fv{cutgap:<task>:abs|rel|n}, plus :absci / :relci / :win / :o<offset>). Rollouts and per-seed scores are
cached in --cache: tasks can be scored in parallel processes (--no-write), then one run without --no-write reads the
caches and writes the outputs.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table  # noqa: E402

TASKS = ['hopper', 'ant', 'humanoid', 'snu_humanoid', 'cheetah', 'cartpoleswingup']
ARM = 'f_fix_ot__anneal'
OFFSETS = [0, 1, 2, 4, 8, 16, 24, 31]
T, GAMMA, START = 32, 0.99, 32
CHUNK = 2000  # windows per criterion call (must not equal the number of demonstrations, see BestOfK.forward)


def runs(tasks, arm=ARM):
    rows = [r for r in table.read_tsv(os.path.join(table.DATA, 'snapshot_p3main.tsv'))
            if r['arm'] == arm and r['task'] in tasks and r['reached'] == '1']
    latest = {}
    for r in rows:  # one row per seed in the snapshot; keep the last one if a seed appears twice
        latest[(r['task'], int(r['seed']))] = r
    return [latest[k] for k in sorted(latest, key=lambda k: (tasks.index(k[0]), k[1]))]


def protocol_env(run_cfg, num_envs):
    """The evaluation env of Agent._protocol_get_env (64 envs there; num_envs here), seed = run seed + 12345."""
    from mineral.render.render_rollout import make_env

    return make_env(str(run_cfg.task.env.env_name), num_envs, 'cpu', seed=int(run_cfg.seed) + 12345, run_cfg=run_cfg)


def pick_ckpt(logdir, pct, budget):
    """final.pth, or the periodic checkpoint whose step count is closest to pct % of the budget."""
    if pct is None:
        return 'final.pth'
    import re

    found = []
    for f in os.listdir(os.path.join(logdir, 'ckpt')):
        m = re.match(r'epochs\d+_steps(\d+)k_.*\.pth$', f)
        if m:
            found.append((abs(int(m.group(1)) * 1000 - pct / 100 * budget), f))
    if not found:
        raise FileNotFoundError(f'{logdir}: no periodic checkpoint')
    return min(found)[1]


def load_obs_rms(logdir, env, run_cfg, ckpt_name='final.pth'):
    """The run's observation normaliser, rebuilt as SHAC builds it and loaded from the checkpoint."""
    from omegaconf import OmegaConf

    from mineral.render.render_rollout import _rms

    net = OmegaConf.to_container(run_cfg.agent.network, resolve=True)
    if net.get('tanh_clamp', False):
        rms_config = {'eps': 1e-5, 'correction': 0, 'initial_count': 1e-4, 'dtype': torch.float32}
    else:
        rms_config = {'eps': 1e-5, 'initial_count': 1, 'dtype': torch.float64}
    rms = _rms({'obs': (env.num_obs,)}, net, rms_config)
    if rms is None:
        return None
    sd = torch.load(os.path.join(logdir, 'ckpt', ckpt_name), map_location='cpu', weights_only=False)
    rms.load_state_dict(sd['obs_rms'])
    return rms


@torch.no_grad()
def rollout(logdir, run_cfg, n_eps, ckpt_name='final.pth'):
    """First episode of each of n_eps envs: observations [n, Lmax, d] (x_t after the action of step t), lengths,
    returns."""
    from mineral.render.render_rollout import load_policy

    env = protocol_env(run_cfg, n_eps)
    act, _ = load_policy(logdir, env, 'cpu', ckpt_name=ckpt_name)
    obs = env.reset()
    max_len = int(getattr(env, 'episode_length', getattr(env, 'max_episode_length', 1000)))
    X = torch.zeros(n_eps, max_len, env.num_obs)
    lens = torch.zeros(n_eps, dtype=torch.long)
    ret = torch.zeros(n_eps, dtype=torch.float64)
    live = torch.ones(n_eps, dtype=torch.bool)
    for t in range(max_len + 5):
        obs, rew, done, info = env.step(act(obs))
        done = done.view(-1).bool().cpu()
        x = obs.detach().cpu().float().clone()
        if done.any():
            ob = info.get('obs_before_reset', None)
            if ob is None:
                raise RuntimeError('env returns no obs_before_reset; the terminal observation would be lost')
            x[done] = ob.detach().cpu().float()[done]
        X[live, t] = x[live]
        ret[live] += rew.detach().cpu().double().view(-1)[live]
        ended = live & done
        lens[ended] = t + 1
        live &= ~done
        if not live.any():
            break
    if live.any():
        raise RuntimeError(f'{int(live.sum())} episodes did not end within {max_len + 5} steps')
    return X, lens, ret


def common_end(L):
    return min(o + T * ((L - o) // T) for o in OFFSETS)


def build_scorer(run_cfg, feature_dim):
    """FOCUS's training criterion and reward map from the run's config (as FOCUS.__init__ / compute_actor_loss)."""
    from omegaconf import OmegaConf

    from mineral.agents.diffil.focus import FOCUS
    from mineral.agents.diffil.reward import build_focus_loss
    from mineral.common.reward_shaper import RewardShaper

    fc = OmegaConf.to_container(run_cfg.agent.focus, resolve=True)
    assert fc.get('loss_mlp_features_dim') is None and fc.get('loss_feature_dims') is None, 'main arm: identity features'
    assert fc.get('input_type', 'state') == 'state'
    assert run_cfg.agent.network.get('encoder') is None, 'main arm: no encoder (actor_encoder = x["obs"])'
    lt = fc.get('imitation_loss_type', 'ot')
    if lt == 'index':
        lt = 'cosine' if fc.get('loss_ot_cost_type', 'l2') == 'cosine' else 'l2'
    cfg = dict(fc, imitation_loss_type=lt)
    horizon = int(run_cfg.agent.shac.horizon_len)
    assert horizon == T, f'horizon_len {horizon} != {T}'
    loss_fn = build_focus_loss(cfg, horizon, feature_dim, 'cpu')
    shell = SimpleNamespace(
        critic_reward_mapping=fc.get('critic_reward_mapping', 'log_exp'),
        critic_reward_shapping=fc.get('critic_reward_shapping', True),
        critic_reward_minus_cost=fc.get('critic_reward_minus_cost', None),
        critic_reward_normalize=fc.get('critic_reward_normalize', False),
        critic_reward_scale=fc.get('critic_reward_scale', 1.0),
        focus_config=fc,
        reward_shaper=RewardShaper(**OmegaConf.to_container(run_cfg.agent.shac.reward_shaper, resolve=True)),
    )

    @torch.no_grad()
    def score(windows, bank):
        """windows [W, T, d], bank [M, N, d] (both normalised) -> per-step rewards [W, T], one K-draw per window."""
        out = []
        for i in range(0, len(windows), CHUNK):
            w = windows[i:i + CHUNK]
            pad = w.shape[0] == bank.shape[0]  # BestOfK treats B == M as per-row experts, never the case in training
            if pad:
                w = torch.cat([w, w[:1]])
            _, info = loss_fn(w, bank, sim_is_window=True)
            r = FOCUS._build_pseudo_rewards(shell, info['per_step_costs'])
            out.append(r[:-1] if pad else r)
        return torch.cat(out)

    return score, fc


def measure(X, lens, rms, demos_obs, score, draws, gen_seed):
    """Per-offset returns [draws, episodes, offsets] on [32, E), window returns, kept-episode mask."""
    norm = (lambda x: rms['obs'].normalize(x)) if rms is not None else (lambda x: x)
    bank = norm(demos_obs)
    disc = GAMMA ** torch.arange(T, dtype=torch.float64)
    keep = [i for i in range(len(lens)) if common_end(int(lens[i])) > START]
    wins, index = [], []  # index: (episode slot, offset slot, start)
    for ei, e in enumerate(keep):
        L = int(lens[e])
        xe = norm(X[e, :L])
        for oi, o in enumerate(OFFSETS):
            for s in range(o, L - T + 1, T):
                wins.append(xe[s:s + T])
                index.append((ei, oi, s))
    W = torch.stack(wins)
    torch.manual_seed(gen_seed)
    G = np.zeros((draws, len(keep), len(OFFSETS)))
    win_ret = []
    for d in range(draws):
        r = score(W, bank).double()  # [nW, T]
        win_ret.append((r * disc).sum(1))
        steps = {}
        for (ei, oi, s), rw in zip(index, r):
            steps.setdefault((ei, oi), {})[s] = rw
        for ei, e in enumerate(keep):
            E = common_end(int(lens[e]))
            for oi, o in enumerate(OFFSETS):
                seq = torch.cat([steps[(ei, oi)][s] for s in sorted(steps[(ei, oi)])])  # steps o .. o + 32 n - 1
                seq = seq[START - o:E - o]  # steps 32 .. E - 1
                G[d, ei, oi] = float((seq * GAMMA ** torch.arange(len(seq), dtype=torch.float64)).sum())
    return G, torch.cat(win_ret).numpy(), keep


def fmt(x, d=2):
    return f'{x:.{d}f}'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--tasks', nargs='+', default=TASKS)
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--draws', type=int, default=20)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--cache', default=os.path.join(tempfile.gettempdir(), 'cutgap_cache'))
    ap.add_argument('--seeds', nargs='+', type=int, default=None, help='subset of seeds (smoke tests)')
    ap.add_argument('--no-write', action='store_true')
    ap.add_argument('--arm', default=ARM, help='arm of snapshot_p3main.tsv (default: the main arm)')
    ap.add_argument('--ckpt', type=float, default=None,
                    help='percent of the budget: periodic checkpoint closest to it (default: final.pth)')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    from omegaconf import OmegaConf

    from mineral.common.demos import get_demos

    os.makedirs(args.cache, exist_ok=True)
    out_name = 'cutgap' + ('' if args.arm == ARM else '_' + args.arm.replace(ARM, '').strip('_')) + \
        ('' if args.ckpt is None else f'_p{args.ckpt:g}')
    ck_tag = '' if args.ckpt is None else f'_p{args.ckpt:g}'
    t_start = time.time()
    per_seed, task_G, task_draw, task_win = [], {}, {}, {}
    configs = {}
    for r in runs(args.tasks, args.arm):
        task, seed, rid = r['task'], int(r['seed']), r['run_id']
        if args.seeds and seed not in args.seeds:
            continue
        logdir = os.path.join(table.RESULTS_DIR, rid, 'results')
        run_cfg = OmegaConf.load(os.path.join(logdir, 'resolved_config.yaml'))
        assert str(run_cfg.git_commit).startswith(r['commit']), (rid, run_cfg.git_commit)
        ckpt_name = pick_ckpt(logdir, args.ckpt, float(r['budget']))
        t0 = time.time()
        cache = os.path.join(args.cache, f'{task}_{seed}_{rid[:8]}{ck_tag}_n{args.episodes}.pt')
        if os.path.exists(cache):
            X, lens, ret = (torch.load(cache)[k] for k in ('X', 'lens', 'ret'))
        else:
            X, lens, ret = rollout(logdir, run_cfg, args.episodes, ckpt_name)
            torch.save({'X': X, 'lens': lens, 'ret': ret}, cache)
        t_roll = time.time() - t0
        # an episode that ends because the simulation diverged (SNU Humanoid) has a non-finite terminal observation:
        # keep its states up to the last finite one (training would get a non-finite cost there)
        ep_lens = lens.clone()
        finite = torch.isfinite(X).all(-1)
        for e in range(len(lens)):
            bad = (~finite[e, :int(lens[e])]).nonzero().flatten()
            if len(bad):
                lens[e] = int(bad[0])
        n_cut = int((lens < ep_lens).sum())
        env_dims = X.shape[-1]
        rms = load_obs_rms(logdir, SimpleNamespace(num_obs=env_dims), run_cfg, ckpt_name)
        dcfg = OmegaConf.to_container(run_cfg.agent.focus.demos, resolve=True)
        dcfg['path'] = os.path.join(os.getcwd(), dcfg['path']) if not os.path.isabs(dcfg['path']) else dcfg['path']
        demos = get_demos('cpu', **dcfg)
        dobs = demos['obs']['obs'] if isinstance(demos['obs'], dict) else demos['obs']
        score, fc = build_scorer(run_cfg, env_dims)
        key = {k: fc[k] for k in sorted(fc) if k != 'demos'}
        configs.setdefault(task, json.dumps(key, sort_keys=True))
        assert configs[task] == json.dumps(key, sort_keys=True), f'{task}: focus config differs between seeds'
        res = cache.replace('.pt', f'_d{args.draws}_res.pt')  # per-seed scores, so a run can resume or be split
        if os.path.exists(res):
            G, wr, keep = (torch.load(res, weights_only=False)[k] for k in ('G', 'wr', 'keep'))
        else:
            G, wr, keep = measure(X, lens, rms, dobs.float(), score, args.draws, gen_seed=seed)
            torch.save({'G': G, 'wr': wr, 'keep': keep}, res)
        sj = os.path.join(logdir, 'scores.json')
        ref = float(np.mean(json.load(open(sj))['eval_scores/episode_rewards'])) if os.path.exists(sj) else float('nan')
        if ckpt_name != 'final.pth':
            ref = float('nan')  # scores.json evaluates the final policy, not this checkpoint
        Gm = G.mean((0, 1))  # per offset
        win = float(wr.mean())
        row = dict(task=task, seed=seed, run_id=rid, ckpt=ckpt_name, episodes=len(lens), used=len(keep), excluded=len(lens) - len(keep),
                   mean_len=float(ep_lens.float().mean()), nonfinite_end=n_cut, mean_E=float(np.mean([common_end(int(lens[e])) for e in keep]))
                   if keep else float('nan'), env_return=float(ret.mean()), scores_json_return=ref, win_return=win,
                   **{f'G_o{o}': float(Gm[i]) for i, o in enumerate(OFFSETS)},
                   abs=float(Gm.max() - Gm.min()), rel=float((Gm.max() - Gm.min()) / win),
                   argmax=OFFSETS[int(Gm.argmax())], argmin=OFFSETS[int(Gm.argmin())])
        per_seed.append(row)
        task_G.setdefault(task, []).append(Gm)
        task_draw.setdefault(task, []).append(G.mean(1))  # [draws, offsets]
        task_win.setdefault(task, []).append(win)
        print(f'{task} {seed} {ckpt_name} used {len(keep)}/{len(lens)} cut {n_cut} len {row["mean_len"]:.0f} E {row["mean_E"]:.0f} '
              f'ret {row["env_return"]:.1f} (scores.json {ref:.1f}) win {win:.3f} '
              f'G {" ".join(fmt(g) for g in Gm)} abs {row["abs"]:.3f} rel {row["rel"]:.4f} '
              f'[rollout {t_roll:.0f} s, scoring {time.time() - t0 - t_roll:.0f} s]', flush=True)

    if args.no_write:
        return
    cols = list(per_seed[0])
    table.write_tsv(os.path.join(table.DATA, f'{out_name}.tsv'), [{k: (f'{v:.6g}' if isinstance(v, float) else v)
                                                              for k, v in r.items()} for r in per_seed], cols)
    vals = {}
    md = ['# Restart gap of the FOCUS reward (R30 (1))', '',
          f'Generated by `scripts/focus/cutgap.py` (arm `{args.arm}`, '
          + ('final checkpoints, ' if args.ckpt is None else f'periodic checkpoint closest to {args.ckpt:g} % of the budget, ')
          + f'{args.episodes} evaluation episodes per seed, {args.draws} segment draws per window, γ = {GAMMA}). '
          'CPU only; about 1 min of rollout and 2.5 min of scoring per seed on 10 threads.', '',
          '## Summary', '',
          '| Task | n (seeds × episodes) | excluded | mean window return | abs = max − min over offsets [95 % CI] '
          '| rel = abs / window [95 % CI] | draw SE of G_o | range from draws alone (2.85 × SE) | argmax / argmin offset |',
          '|:-|-:|-:|-:|-:|-:|-:|-:|:-|']
    detail = []
    rng = np.random.default_rng(0)
    for task in [t for t in args.tasks if t in task_G]:
        Gs = np.array(task_G[task])  # [seeds, offsets]
        wins = np.array(task_win[task])
        rows = [r for r in per_seed if r['task'] == task]
        n = sum(r['used'] for r in rows)
        excl = sum(r['excluded'] for r in rows)
        Gm = Gs.mean(0)
        win = wins.mean()
        gap = Gm.max() - Gm.min()
        rel = gap / win
        idx = rng.integers(0, len(Gs), (10_000, len(Gs)))
        bG = Gs[idx].mean(1)  # [boot, offsets]
        bgap = bG.max(1) - bG.min(1)
        brel = bgap / wins[idx].mean(1)
        draw = np.array(task_draw[task]).mean(0)  # [draws, offsets], mean over seeds
        se = draw.std(0, ddof=1) / np.sqrt(draw.shape[0])
        ci = lambda b: (np.percentile(b, 2.5), np.percentile(b, 97.5))  # noqa: E731
        vals[f'{out_name}:{task}:abs'] = f'{gap:.3g}'
        vals[f'{out_name}:{task}:rel'] = f'{rel:.3g}'
        vals[f'{out_name}:{task}:relpct'] = f'{100 * rel:.2g}'
        vals[f'{out_name}:{task}:n'] = str(n)
        vals[f'{out_name}:{task}:win'] = f'{win:.3g}'
        a_lo, a_hi = ci(bgap)
        r_lo, r_hi = ci(brel)
        vals[f'{out_name}:{task}:absci'] = f'[{a_lo:.3g}, {a_hi:.3g}]'
        vals[f'{out_name}:{task}:relci'] = f'[{r_lo:.3g}, {r_hi:.3g}]'
        vals[f'{out_name}:{task}:drawse'] = f'{se.max():.2g}'
        vals[f'{out_name}:{task}:noise'] = f'{2.85 * se.max():.2g}'
        for i, o in enumerate(OFFSETS):
            vals[f'{out_name}:{task}:o{o}'] = f'{Gm[i]:.4g}'
        name = table.TASK_NAMES.get(task, task)
        md.append(f'| {name} | {n} | {excl} | {win:.3f} | {gap:.3f} [{a_lo:.3f}, {a_hi:.3f}] | '
                  f'{rel:.4f} [{r_lo:.4f}, {r_hi:.4f}] | {se.max():.3f} | {2.85 * se.max():.3f} | '
                  f'{OFFSETS[int(Gm.argmax())]} / {OFFSETS[int(Gm.argmin())]} |')
        detail += [f'### {name}', '',
                   f'Mean episode length {np.mean([r["mean_len"] for r in rows]):.0f}, mean common end E '
                   f'{np.mean([r["mean_E"] for r in rows]):.0f}; episodes ended by a diverged simulation (cut at the '
                   f'last finite state): {sum(r["nonfinite_end"] for r in rows)}; rollout return {np.mean([r["env_return"] for r in rows]):.1f} '
                   f'(scores.json, 128 protocol episodes: {np.mean([r["scores_json_return"] for r in rows]):.1f}).', '',
                   '| Offset | mean G_o [95 % CI over seeds] | G_o − mean over offsets |', '|-:|-:|-:|']
        for i, o in enumerate(OFFSETS):
            lo, hi = ci(bG[:, i])
            detail.append(f'| {o} | {Gm[i]:.3f} [{lo:.3f}, {hi:.3f}] | {Gm[i] - Gm.mean():+.3f} |')
        detail += ['', 'Per seed (abs, rel): ' + ', '.join(f'{r["seed"]}: {r["abs"]:.3f}, {r["rel"]:.4f}' for r in rows),
                   '']
    md += ['', '## Per offset', ''] + detail
    md += ['## Method', '',
           '- Policy: the checkpoint above, deterministic `protocol_act`, actions clamped to [-1, 1], rebuilt by '
           '`mineral/render/render_rollout.load_policy`; protocol evaluation env (task standard settings, '
           'stochastic_init, seed = run seed + 12345) with one env per episode, first episode of each env kept.',
           '- States: x_t = observation after the action of step t (terminal observation before the auto-reset), as '
           'in the training windows; normalised with the same checkpoint\'s `obs_rms`; demonstrations (8, `get_demos`) '
           'normalised with the same statistics.',
           '- Rewards: `build_focus_loss` from the run\'s focus config (OT, cosine ground cost, step cost "expected", '
           'ε = 0.1, 60 Sinkhorn iterations, K = 8, relative softmin τ = 0.1) and `FOCUS._build_pseudo_rewards` '
           '(log_exp, no cost subtraction, no normalisation, scale 1). Each window is scored alone with its own '
           f'K-segment draw; {args.draws} independent draws.',
           f'- Offsets {OFFSETS}: windows start at o, o + 32, ... (full windows only). Return over the common steps '
           '[32, E), E = min over offsets of o + 32·floor((L − o)/32); γ = 0.99, discounted from step 32. Episodes '
           'with E ≤ 32 excluded. An episode ended by a diverged simulation (non-finite terminal observation) '
           'keeps its states up to the last finite one.',
           '- abs = max − min over offsets of the mean (over seeds) return; rel = abs / mean discounted reward of one '
           'window (sum over its 32 steps of γ^k r_k, mean over all windows, offsets, episodes and draws). Intervals: '
           'bootstrap over seeds (10 000 resamples). Draw SE: largest standard error of a G_o over the draws; with '
           'no true offset effect the range of 8 offsets would be about 2.85 × SE. A max − min is biased upward by '
           'this noise: the per-seed values (one seed, SE about √10 times larger) and the lower ends of the bootstrap '
           'intervals carry it; compare abs with the draw-noise range.',
           ] + (['- Not done: the early checkpoint (about 10 % of training); no intermediate checkpoints were kept '
                 '(only final.pth, and best_rewards*.pth), and the request excludes training.'] if args.ckpt is None and args.arm == ARM
                else [f'- Checkpoints used: ' + ', '.join(sorted({r["ckpt"] for r in per_seed})) + '.']) + ['']
    with open(os.path.join(table.TABLES, f'{out_name}.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, f'{out_name}_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/cutgap.py; one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print(f'done in {(time.time() - t_start) / 60:.1f} min')


if __name__ == '__main__':
    main()
