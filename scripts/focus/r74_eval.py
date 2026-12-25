"""R74 Warp Drone pilot: deterministic final evaluation of p27drone runs on fresh starts / goals.

usage (from the checkout): python scripts/focus/r74_eval.py --runs ARM:SEED:RESULTS_DIR ... [--out DIR] [--device cpu]

Per run: its ckpt/final.pth (actor + observation normaliser, rebuilt by mineral.render.render_rollout.load_policy, the
action of the evaluation protocol: deterministic, clamped to [-1, 1]) flies 128 episodes of 300 steps from starts /
goals drawn with env seed 74000 + training seed (the same 128 for both arms of a seed, none seen in training).
Per episode: success (within 0.10 m on every one of the final 60 steps, the env's own criterion), ever within 0.10 m,
time to first reach (misses counted as 300 steps), initial / final distance, divergence (beyond 100 m or non-finite),
mean speed (all steps / final 60), raw return and return / expert (expert = mean return of the 128 demonstrations,
251.5 on other starts). Reference without training: the drone held at its start (distance constant, velocities zero).
Writes <out>/r74_eval.json (per-run summaries, hashes), <out>/<arm>_s<seed>.npz (per-episode metrics, distances
[128, 300], observations [128, 301, 18], actions [128, 300, 4]) and prints a table.
"""
import argparse, hashlib, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from mineral.envs.drone import DroneEnv  # noqa: E402
from mineral.render.render_rollout import load_policy  # noqa: E402

R_SUCC, HOLD, T = 0.1, 60, 300


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def fly(env, act):
    o = env.reset()['obs']
    n = o.shape[0]
    X = torch.full((n, T + 1, 18), float('nan'))
    A = torch.full((n, T, 4), float('nan'))
    Dst = torch.full((n, T), float('nan'))
    rew = torch.zeros(n)
    live = torch.ones(n, dtype=torch.bool)
    div = torch.zeros(n, dtype=torch.bool)
    X[:, 0] = o.cpu()
    for t in range(T):
        a = act(o)
        o2, r, done, info = env.step(a)
        x = info['obs_before_reset'].detach().cpu()
        A[live, t] = a.cpu()[live]
        X[live, t + 1] = x[live]
        Dst[live, t] = info['dist'].cpu()[live]
        rew[live] += r.detach().cpu()[live]
        div |= live & info['termination'].cpu()
        live &= ~done.cpu().bool()
        o = o2['obs']
    return X, A, Dst, rew, div


def metrics(X, Dst, rew, div, expert):
    d0 = X[:, 0, 0:3].norm(dim=-1)
    within = Dst < R_SUCC
    succ = (~div) & within[:, -HOLD:].all(1)
    reached = within.any(1)
    first = torch.where(reached, within.float().argmax(1) + 1, torch.full_like(d0, T, dtype=torch.long))
    last = torch.tensor([Dst[i][torch.isfinite(Dst[i])][-1] for i in range(len(Dst))])
    spd = X[:, 1:, 12:15].norm(dim=-1)
    return dict(success=succ.float(), reached=reached.float(), t_first=first.float(), d_init=d0, d_final=last,
                diverged=div.float(), speed=torch.nanmean(spd, 1), speed_last60=torch.nanmean(spd[:, -HOLD:], 1),
                ret=rew, ret_over_expert=rew / expert)


def stationary(d0, expert):
    r = torch.exp(-2 * d0) - 0.1 * d0.clamp(max=20.0)  # reward with v = w = 0 at a constant distance
    succ = (d0 < R_SUCC).float()
    return dict(success=succ, reached=succ, t_first=torch.where(d0 < R_SUCC, 1.0, float(T)), d_init=d0, d_final=d0,
                diverged=torch.zeros_like(d0), speed=torch.zeros_like(d0), speed_last60=torch.zeros_like(d0),
                ret=T * r, ret_over_expert=T * r / expert)


def summary(m):
    # means are dominated by the rare diverged episode (~100 m), so medians of distance / speed are reported too
    return {k: float(v.float().mean()) for k, v in m.items()} | {
        't_first_median': float(m['t_first'].median()), 'd_final_median': float(m['d_final'].median()),
        'speed_last60_median': float(m['speed_last60'].median())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True, help='ARM:SEED:RESULTS_DIR (folder with ckpt/final.pth)')
    p.add_argument('--demos', default='experts/demos/Warp_Drone_demos128_return251_len300.pt')
    p.add_argument('--out', default='../../results/data/r74')
    p.add_argument('--device', default='cpu')
    p.add_argument('--n', type=int, default=128)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = torch.load(a.demos, map_location='cpu', weights_only=False)
    expert = float(D['rew'].sum(1).mean())
    rec = dict(expert_return=expert, demos=a.demos, demos_md5=md5(a.demos), n_episodes=a.n, steps=T,
               eval_env_seed='74000 + training seed', runs={}, stationary={})
    rows = []
    for spec in a.runs:
        arm, seed, d = spec.split(':', 2)
        seed = int(seed)
        env = DroneEnv(a.n, a.device, seed=74000 + seed, no_grad=True, obs_frame='relative')
        act, info = load_policy(d, env, device=a.device)
        X, A, Dst, rew, div = fly(env, act)
        m = metrics(X, Dst, rew, div, expert)
        s = summary(m)
        key = f'{arm}_s{seed}'
        np.savez_compressed(os.path.join(a.out, key + '.npz'), dist=Dst.numpy(), obs=X.numpy(), act=A.numpy(),
                            **{k: v.numpy() for k, v in m.items()})
        rec['runs'][key] = dict(arm=arm, seed=seed, results_dir=os.path.abspath(d), final_pth_md5=md5(os.path.join(d, 'ckpt', 'final.pth')),
                                resolved_config_md5=md5(os.path.join(d, 'resolved_config.yaml')),
                                start_md5=hashlib.md5(X[:, 0].numpy().tobytes()).hexdigest(), summary=s)
        if seed not in rec['stationary']:
            st = stationary(X[:, 0, 0:3].norm(dim=-1), expert)
            rec['stationary'][seed] = dict(start_md5=rec['runs'][key]['start_md5'], summary=summary(st))
            rows.append((f'held at start (s{seed})', summary(st)))
        rows.append((key, s))
    json.dump(rec, open(os.path.join(a.out, 'r74_eval.json'), 'w'), indent=1)
    cols = ['success', 'reached', 't_first', 't_first_median', 'd_init', 'd_final', 'd_final_median', 'diverged', 'speed', 'speed_last60', 'speed_last60_median', 'ret', 'ret_over_expert']
    print(f'expert return (demos) {expert:.1f}')
    print('| run | ' + ' | '.join(cols) + ' |')
    print('|:-|' + '-:|' * len(cols))
    for k, s in rows:
        print(f'| {k} | ' + ' | '.join(f'{s[c]:.3f}' for c in cols) + ' |')


if __name__ == '__main__':
    main()
