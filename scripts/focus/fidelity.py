"""Writer R45 (4): motion fidelity of the final policies against the expert. Analysis of final checkpoints, no training.

usage (from the code-adv checkout, CPU only):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/fidelity.py [--tasks humanoid snu_humanoid]
      [--arms ...] [--seeds 100 200 300] [--episodes 16] [--threads 4] [--out TSV]
  ... fidelity.py --summarize TSV [TSV ...]          # merge per-invocation TSVs -> fidelity.tsv / .md / _values.tex
  ... fidelity.py --strips [--strip-seed 100]        # optional frame strips, Humanoid (matplotlib, CPU)

Runs. Humanoid and SNU Humanoid, seeds 100 / 200 / 300, final checkpoint ckpt/final.pth; from results/data/manifest.tsv,
the latest launch of each (task, arm, seed) in the batch the arm is reported from (BATCH: p3main for transport and the
baselines, p8adv3 for sn, p8adv5 for gp). The three rewards: f_fix_ot__anneal (transport, FOCUS),
f_fix_adv_sn__anneal (spectral-norm discriminator), f_fix_adv_gp10_noln__anneal (gradient-penalty discriminator without
LayerNorm). The two best baselines, by this rule: among the standard-budget baseline arms of the main table
(p3main_values.tex, bl_<method> without a variant suffix; bl_gail_tuned and bl_bc, which use expert actions, and the
ILD bc variant excluded), the two with the highest mean normalised final return averaged over Humanoid and SNU Humanoid
(10 seeds): bl_ild_tuned (0.819 / 0.222 -> 0.521) and bl_lwail (0.774 / 0.007 -> 0.391); next bl_opolo (0.359).

Rollouts. Each final policy, deterministic (mineral.render.render_rollout.load_policy: the agent's protocol_act), in
the protocol's evaluation env (env_config: the task's standard settings, stochastic_init on, method-specific changes
undone), --episodes worlds, seed run seed + 12345 (as r42_diag). Standard termination: an episode ends at a fall
(torso height below the task's termination height) or at 1000 steps; the first episode of each world is used,
states s_1 .. s_L (L its length). The expert: the 64 held-out clean demonstrations (episodes 8..71 of the clean file;
the policies were trained on episodes 0..7), states s_1 .. s_L likewise. The simulator also ends an episode when its
state turns non-finite (a numerical blow-up of the upright body); that last state s_L is dropped (column nonfinite
counts such episodes: 2/64 held-out Humanoid and 21/64 SNU Humanoid demonstrations, and many policy episodes).

Measures (per episode, then the mean over episodes; per run; means over seeds in the tables):
  len      episode length L in steps (60 Hz control, dt = env.dt = 1/60 s).
  speed    mean forward speed: obs[5] averaged over the episode's steps. obs[5:8] is the torso linear velocity in the
           world frame (dflex/envs/humanoid.py:323-327,340; snu_humanoid.py:398-402,415); the forward axis is world x,
           the target direction (targets = [200, 0, 0], humanoid.py:116; [10000, 0, 0], snu_humanoid.py:120) and the
           axis of the task's progress reward (rew = obs[:, 5] + ..., humanoid.py:358, snu_humanoid.py:434). m/s.
  period   gait (stride) period of one leg: the autocorrelation peak of the right knee angle (Humanoid right_knee,
           humanoid.xml; SNU Humanoid TibiaR, assets/snu/human.xml: one joint, so one full stride is the first peak)
           over lags 0.4 .. 2.0 s (r39_table.ac_period on that one column); NaN when the best lag is at the lower edge
           of the range (monotone decay) or the episode is too short (lag up to L / 2). period = mean over episodes with
           a period; period_share = share of episodes with one. (Until 12 Dec the pooled autocorrelation of all joints
           was used: on SNU Humanoid it locked onto two strides (~1.0 s instead of 0.5 s) in 16 % of the expert's
           held-out episodes and in some policy episodes, inflating the period; on Humanoid both give the same stride.)
  poseerr  pose error after time alignment, dynamic time warping. Joint angles: Humanoid the 21 hinge angles
           (obs[11:32] = joint_q[7:]); SNU Humanoid the 18 joint dofs (obs[11:33] = joint_q[7:]: 6 hinge angles and 4
           ball joints, each quaternion (xyzw) turned into its rotation vector, radians). Sequences every 2nd step
           (30 Hz). An episode of length L is aligned to each held-out expert episode's first L steps (both start from
           the reset distribution; the common length min(L, L_expert)), DTW with per-frame cost
           ||q_a - q_b||^2 / n_joints, end points fixed, Sakoe-Chiba band +-1 s (30 frames); error =
           sqrt(path cost / path length) of the optimal path (path-averaged RMS joint error, rad); poseerr = the minimum
           over the 64 expert episodes. The expert's own value: each held-out expert episode against the other 63.
  *_rel    the arm's (seed-mean) value over the expert's value.

Writes results/data/fidelity.tsv (one row per run and one per task for the expert), results/tables/fidelity.md
(means over seeds and per-seed values) and results/tables/fidelity_values.tex (\\fv{fid:<task>:<arm>:<field>},
fields speed, speed_rel, period, period_rel, period_share, poseerr, poseerr_rel, len, n; \\fv{fid:<task>:expert:<field>}).
--strips writes results/figures/fidelity_humanoid_<arm>.png (and _expert): six frames, steps 200, 210, .., 250 of the
first world (the 2D side view of render_rollout.render_video).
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
import r42_diag  # noqa: E402
import table  # noqa: E402

REWARDS = {'f_fix_ot__anneal': 'transport', 'f_fix_adv_sn__anneal': 'sn', 'f_fix_adv_gp10_noln__anneal': 'gp'}
BASELINES = {'bl_ild_tuned': 'ILD', 'bl_lwail': 'LWAIL'}
ARMS = list(REWARDS) + list(BASELINES)
# the batch each arm is reported from (the main table's runs; not the timing reruns p3time / p8advtime / p9gntime or
# the rerun-gap batch p6rerun of the same seeds)
BATCH = {'f_fix_ot__anneal': 'p3main', 'f_fix_adv_sn__anneal': 'p8adv3', 'f_fix_adv_gp10_noln__anneal': 'p8adv5',
         'bl_ild_tuned': 'p3main', 'bl_lwail': 'p3main'}
TASKS = ('humanoid', 'snu_humanoid')
NAMES = {'humanoid': 'Humanoid', 'snu_humanoid': 'SNU Humanoid'}
DT = 1.0 / 60.0
STRIDE = 2  # DTW at 30 Hz
BAND = 30  # +-1 s at 30 Hz
FIELDS = ['task', 'arm', 'seed', 'run_id', 'episodes', 'len', 'speed', 'period', 'period_share', 'poseerr', 'nonfinite']


def run_ids():
    """(task, arm, seed) -> run_id: the latest launch of the cell in the arm's reported batch (as table.py)."""
    last = {}
    with open(os.path.join(table.DATA, 'manifest.tsv')) as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if BATCH.get(r['arm']) == r['batch']:
                last[(r['task'], r['arm'], int(r['seed']))] = r['run_id']
    return last


# ------------------------------------------------------------------ measures ----

def joint_map(env):
    """obs columns of the joint coordinates and the ball joints among them (from the model of env 0)."""
    jt = env.model.joint_type.tolist()
    qs = env.model.joint_q_start.tolist()
    n_j = len(jt) // env.num_envs
    hinges, balls = [], []
    for j in range(1, n_j):  # joint 0 is the free root (joint_q[0:7])
        o = 11 + qs[j] - 7  # obs[11:] = joint_q[7:]
        if jt[j] == 1:
            hinges.append(o)
        elif jt[j] == 2:
            balls.append(o)
        else:
            raise ValueError(f'joint type {jt[j]}')
    return hinges, balls


def joint_angles(states, jm):
    """[T, d] states -> [T, n_dof] joint angles (hinges; ball joints as rotation vectors), float64."""
    hinges, balls = jm
    x = states.double()
    parts = [x[:, hinges]]
    for o in balls:
        q = x[:, o:o + 4]  # xyzw
        q = q * torch.where(q[:, 3:4] < 0, -1.0, 1.0)
        v = q[:, :3]
        s = v.norm(dim=-1, keepdim=True)
        ang = 2 * torch.atan2(s, q[:, 3:4])
        parts.append(torch.where(s > 1e-9, v / s.clamp_min(1e-12) * ang, 2 * v))
    return torch.cat(parts, -1).numpy()


# column of the right knee in joint_angles' output (hinges first, in joint order): Humanoid hinge 6 (abdomen z / y / x,
# right hip x / z / y, right knee), SNU Humanoid hinge 0 (TibiaR, the first hinge after the ball joint FemurR)
KNEE = {'humanoid': 6, 'snu_humanoid': 0}


def ac_period(x, lo=0.4, hi=2.0, dt=DT):
    """r39_table.ac_period (code-dns), dt as an argument."""
    x = x - x.mean(0)
    best = (float('nan'), 0.0)
    for L in range(int(lo / dt) + 1, min(int(hi / dt), len(x) // 2)):
        a = (x[:-L] * x[L:]).sum() / np.sqrt((x[:-L] ** 2).sum() * (x[L:] ** 2).sum() + 1e-12)
        if a > best[1]:
            best = (L * dt, float(a))
    return best if best[0] > lo + 2 * dt else (float('nan'), best[1])


def dtw_batch(A, B, n, band=BAND):
    """Banded DTW of P pairs. A, B [P, N, J] (padded), n [P] common lengths (both sequences of pair p are its first
    n_p frames). Cost per frame ||a - b||^2 / J; returns sqrt(cost / path length) of the optimal path, [P]."""
    P, N, J = A.shape
    W = 2 * band + 1
    inf = np.inf
    Bp = np.concatenate([np.full((P, band, J), np.nan), B, np.full((P, band, J), np.nan)], 1)
    D = np.full((P, W), inf)
    Ln = np.zeros((P, W))
    out_c, out_l = np.full(P, np.nan), np.full(P, np.nan)
    rows = np.arange(P)
    for i in range(N):
        b = Bp[:, i:i + W]  # j = i + k - band
        c = ((A[:, i:i + 1] - b) ** 2).sum(-1) / J  # [P, W]
        j = i + np.arange(W) - band
        valid = (j[None] >= 0) & (j[None] < n[:, None]) & (i < n[:, None])
        c = np.where(valid & np.isfinite(c), c, inf)
        if i == 0:
            Dn = np.full((P, W), inf)
            Lnn = np.zeros((P, W))
            Dn[:, band] = c[:, band]
            Lnn[:, band] = 1
        else:
            up = np.concatenate([D[:, 1:], np.full((P, 1), inf)], 1)  # (i-1, j): k + 1
            upL = np.concatenate([Ln[:, 1:], np.zeros((P, 1))], 1)
            take_up = up < D
            prev = np.where(take_up, up, D)
            prevL = np.where(take_up, upL, Ln)
            Dn = c + prev
            Lnn = prevL + 1
        for k in range(1, W):  # (i, j - 1): k - 1, sequential
            h = c[:, k] + Dn[:, k - 1]
            better = h < Dn[:, k]
            Dn[:, k] = np.where(better, h, Dn[:, k])
            Lnn[:, k] = np.where(better, Lnn[:, k - 1] + 1, Lnn[:, k])
        D, Ln = Dn, Lnn
        end = (n - 1 == i)
        if end.any():
            out_c[end] = D[rows[end], band]
            out_l[end] = Ln[rows[end], band]
    return np.sqrt(out_c / out_l)


def pose_errors(queries, experts, exclude_self=False):
    """min over expert episodes of the DTW error, for each query; queries / experts lists of [T, J] (60 Hz)."""
    qs = [q[::STRIDE] for q in queries]
    es = [e[::STRIDE] for e in experts]
    J = qs[0].shape[1]
    N = max(len(x) for x in qs + es)
    pairs = [(a, b) for a in range(len(qs)) for b in range(len(es)) if not (exclude_self and a == b)]
    out = np.full((len(qs), len(es)), np.inf)
    for s in range(0, len(pairs), 1024):
        pp = pairs[s:s + 1024]
        n = np.array([min(len(qs[a]), len(es[b])) for a, b in pp])
        A = np.zeros((len(pp), N, J))
        B = np.zeros((len(pp), N, J))
        for p, (a, b) in enumerate(pp):
            A[p, :n[p]] = qs[a][:n[p]]
            B[p, :n[p]] = es[b][:n[p]]
        e = dtw_batch(A[:, :n.max()], B[:, :n.max()], n)
        for p, (a, b) in enumerate(pp):
            out[a, b] = e[p]
    return out.min(1)


def finite_prefix(s):
    """Cut an episode before its first non-finite state (two held-out demonstrations end in one; s_0 is finite)."""
    ok = torch.isfinite(s).all(-1)
    return s if ok.all() else s[:int((~ok).nonzero()[0])]


def measures(episodes, jm, experts_q, knee):
    """episodes: list of [L + 1, d] states s_0 .. s_L. Returns the per-run means and the per-episode values."""
    cut = sum(not bool(torch.isfinite(s).all()) for s in episodes)
    episodes = [finite_prefix(s) for s in episodes]
    q = [joint_angles(s[1:], jm) for s in episodes]
    lens = [len(s) - 1 for s in episodes]
    speed = [float(s[1:, 5].mean()) for s in episodes]
    per = [ac_period(x[:, [knee]])[0] for x in q]
    pe = pose_errors(q, experts_q, exclude_self=experts_q is None) if experts_q is not None else None
    return q, dict(len=float(np.mean(lens)), speed=float(np.mean(speed)),
                   period=float(np.nanmean(per)) if np.isfinite(per).any() else float('nan'),
                   period_share=float(np.mean(np.isfinite(per))),
                   poseerr=float(np.mean(pe)) if pe is not None else float('nan'), nonfinite=cut)


# --------------------------------------------------------------------- runs ----

def expert_for(task, ids, seeds):
    """Held-out clean demonstrations of the task (episodes 8..71 of the clean file the runs trained on)."""
    from omegaconf import OmegaConf

    rid = ids[(task, ARMS[0], seeds[0])]
    cfg = OmegaConf.load(os.path.join(r42_diag.RESULTS, rid, 'results', 'resolved_config.yaml'))
    fc = cfg.agent.focus
    path = str(fc.demos.path) if 'demos' in fc else str(cfg.agent.demos.path)
    name = os.path.basename(path).split('_noise')[0].split('_stand')[0]
    name = name if name.endswith('.pt') else name + '.pt'
    return r42_diag.load_demos(r42_diag.demo_file(name), 8, 64), name


def run_task(task, arms, ids, seeds, n_eps, rows):
    from omegaconf import OmegaConf

    from mineral.render.render_rollout import load_policy

    demos, dname = expert_for(task, ids, seeds)
    env0 = None
    exp_q = None
    for arm in arms:
        for seed in seeds:
            rid = ids[(task, arm, seed)]
            logdir = os.path.join(r42_diag.RESULTS, rid, 'results')
            cfg = OmegaConf.load(os.path.join(logdir, 'resolved_config.yaml'))
            env = r42_diag.env_for(cfg, n_eps, int(cfg.seed) + 12345, noterm=False)
            assert abs(env.dt * getattr(env, 'inv_control_freq', 1) - DT) < 1e-9
            jm = joint_map(env)
            if exp_q is None:
                exp_q, ex = measures(demos, jm, None, KNEE[task])
                ex['poseerr'] = float(np.mean(pose_errors(exp_q, exp_q, exclude_self=True)))
                rows.append(dict(task=task, arm='expert', seed='', run_id=dname, episodes=len(demos), **ex))
                print(f'{task} expert ({dname}): ' + ', '.join(f'{k} {v:.3f}' for k, v in ex.items()), flush=True)
            try:
                act, _ = load_policy(logdir, env, 'cpu')
            except Exception as e:  # noqa: BLE001
                print(f'{task} {arm} s{seed}: load_policy failed: {e!r}', flush=True)
                raise
            X, _, lens = r42_diag.rollout(env, act, 1000, noterm=False)
            eps = [X[e, :int(lens[e]) + 1] for e in range(X.shape[0])]
            _, m = measures(eps, jm, exp_q, KNEE[task])
            rows.append(dict(task=task, arm=arm, seed=seed, run_id=rid, episodes=len(eps), **m))
            print(f'{task} {arm} s{seed}: ' + ', '.join(f'{k} {v:.3f}' for k, v in m.items()), flush=True)
            del env


# ------------------------------------------------------------------ tables ----

def summarize(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += list(csv.DictReader(f, delimiter='\t'))
    seen = set()  # one expert row per task (every invocation writes one)
    rows = [r for r in rows if not (r['arm'] == 'expert' and (r['task'] in seen or seen.add(r['task'])))]
    with open(os.path.join(table.DATA, 'fidelity.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    q = ['len', 'speed', 'period', 'period_share', 'poseerr']
    vals, md = {}, ['## R45 (4): motion fidelity of the final policies', '',
                    'Final checkpoints, seeds 100 / 200 / 300, 16 deterministic episodes per run (standard termination); '
                    'expert = 64 held-out clean demonstrations. Means over seeds; ratio to the expert in brackets. '
                    'speed: mean forward (world x) torso velocity, m/s; period: stride period of one leg, the '
                    'autocorrelation peak of the right knee angle in 0.4-2.0 s (share of episodes with a period); pose error: DTW-aligned RMS joint-angle error '
                    '(rad, 30 Hz, band +-1 s, prefix of equal length, min over expert episodes); len: episode length '
                    '(steps). See scripts/focus/fidelity.py.', '']
    for t in TASKS:
        trows = [r for r in rows if r['task'] == t]
        if not trows:
            continue
        ex = [r for r in trows if r['arm'] == 'expert'][0]
        exv = {k: float(ex[k]) for k in q}
        for k in q:
            vals[f'fid:{t}:expert:{k}'] = exv[k]
        vals[f'fid:{t}:expert:n'] = int(ex['episodes'])
        md += [f'### {NAMES[t]}', '', '| arm | speed | period | pose error | length | n |', '|:-|-:|-:|-:|-:|-:|',
               f"| expert | {exv['speed']:.2f} | {exv['period']:.2f} ({exv['period_share']:.0%}) | {exv['poseerr']:.3f} | "
               f"{exv['len']:.0f} | {ex['episodes']} eps |"]
        per_seed = []
        for arm in ARMS:
            rs = [r for r in trows if r['arm'] == arm]
            if not rs:
                continue
            m = {k: float(np.nanmean([float(r[k]) for r in rs])) if np.isfinite([float(r[k]) for r in rs]).any()
                 else float('nan') for k in q}
            for k in q:
                vals[f'fid:{t}:{arm}:{k}'] = m[k]
            for k in ('speed', 'period', 'poseerr'):
                vals[f'fid:{t}:{arm}:{k}_rel'] = m[k] / exv[k]
            vals[f'fid:{t}:{arm}:n'] = len(rs)
            label = REWARDS.get(arm, BASELINES.get(arm))
            md.append(f"| {label} ({arm}) | {m['speed']:.2f} ({m['speed'] / exv['speed']:.2f}) | {m['period']:.2f} "
                      f"({m['period'] / exv['period']:.2f}; {m['period_share']:.0%}) | {m['poseerr']:.3f} "
                      f"({m['poseerr'] / exv['poseerr']:.2f}) | {m['len']:.0f} | {len(rs)} |")
            for r in sorted(rs, key=lambda r: int(r['seed'])):
                per_seed.append(f"| {label} | {r['seed']} | {float(r['speed']):.2f} | {float(r['period']):.2f} "
                                f"({float(r['period_share']):.0%}) | {float(r['poseerr']):.3f} | {float(r['len']):.0f} | "
                                f"{r['run_id']} |")
        md += ['', 'Per seed:', '', '| arm | seed | speed | period | pose error | length | run |',
               '|:-|-:|-:|-:|-:|-:|:-|'] + per_seed + ['']
    fmt = {'speed': 2, 'speed_rel': 2, 'period': 2, 'period_rel': 2, 'period_share': 2, 'poseerr': 3,
           'poseerr_rel': 2, 'len': 0}
    with open(os.path.join(table.TABLES, 'fidelity.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'fidelity_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/fidelity.py (writer R45 (4)); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            field = k.split(':')[-1]
            s = str(v) if field == 'n' else ('--' if not np.isfinite(v) else f'{v:.{fmt[field]}f}')
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{s}}}\n')
    print('\n'.join(md))
    print(f'{len(vals)} macros')


# ------------------------------------------------------------------ strips ----

def strips(ids, seed, steps=(200, 210, 220, 230, 240, 250)):
    """One strip of frames per arm (and the expert) on Humanoid: render_rollout's 2D side view, frames collected
    in memory instead of a video."""
    import imageio.v2 as imageio
    from omegaconf import OmegaConf
    from PIL import Image

    from mineral.render import render_rollout as rr

    figs = os.path.join(table.FOCUS, 'results', 'figures')
    os.makedirs(figs, exist_ok=True)
    task = 'humanoid'

    class Collect:
        def __init__(self):
            self.frames = []

        def append_data(self, x):
            self.frames.append(np.array(x))

        def close(self):
            pass

    def save(frames, label, out):
        col = Collect()
        orig = imageio.get_writer
        imageio.get_writer = lambda *a, **k: col
        try:
            rr.render_video([frames], [label], out, track=True, dpi=80)
        finally:
            imageio.get_writer = orig
        Image.fromarray(np.concatenate(col.frames, 1)).save(out)
        print(f'wrote {out}', flush=True)

    jobs = [(arm, os.path.join(r42_diag.RESULTS, ids[(task, arm, seed)], 'results')) for arm in ARMS]
    for arm, logdir in jobs:
        cfg = OmegaConf.load(os.path.join(logdir, 'resolved_config.yaml'))
        env = r42_diag.env_for(cfg, 1, int(cfg.seed) + 12345, noterm=False)
        frames, _, info = rr.frames_from_policy(env, logdir, max(steps) + 1, style='capsule')
        label = f'{REWARDS.get(arm, BASELINES.get(arm))}, steps {steps[0]}-{steps[-1]} (resets: {info["resets"][0]})'
        save([frames[s] for s in steps], label, os.path.join(figs, f'fidelity_{task}_{arm}.png'))
    demos, dname = expert_for(task, ids, [seed])
    cfg = OmegaConf.load(os.path.join(jobs[0][1], 'resolved_config.yaml'))
    env = r42_diag.env_for(cfg, 1, 0, noterm=False)
    frames, _, _ = rr.frames_from_demo(env, task, r42_diag.demo_file(dname), max(steps) + 1, traj=8, style='capsule')
    save([frames[s] for s in steps], f'expert (held-out demo 8), steps {steps[0]}-{steps[-1]}', os.path.join(figs, f'fidelity_{task}_expert.png'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', nargs='+', default=list(TASKS))
    ap.add_argument('--arms', nargs='+', default=ARMS)
    ap.add_argument('--seeds', nargs='+', type=int, default=[100, 200, 300])
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(table.DATA, 'fidelity.tsv'))
    ap.add_argument('--summarize', nargs='+', default=None, metavar='TSV', help='only write the tables from these TSVs')
    ap.add_argument('--strips', action='store_true', help='only render the Humanoid frame strips')
    ap.add_argument('--strip-seed', type=int, default=100)
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.summarize)
    torch.set_num_threads(a.threads)
    ids = run_ids()
    if a.strips:
        return strips(ids, a.strip_seed)
    rows = []
    for t in a.tasks:
        run_task(t, a.arms, ids, a.seeds, a.episodes, rows)
    with open(a.out, 'w') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {a.out} ({len(rows)} rows)')
    if os.path.abspath(a.out) == os.path.abspath(os.path.join(table.DATA, 'fidelity.tsv')):
        summarize([a.out])


if __name__ == '__main__':
    main()
