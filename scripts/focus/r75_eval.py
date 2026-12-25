"""R75 / R76 Warp Drone: deterministic paired evaluation of the 10 M runs at every kept checkpoint.

usage (from the checkout):
  python scripts/focus/r75_eval.py --runs ARM:SEED:RESULTS_DIR ... [--ckpts snap_500k ... final] [--out DIR]

Protocol of R74 (scripts/focus/r74_eval.py): 128 starts / goals per training seed drawn with env seed 74000 + seed, the
same for every arm and checkpoint of a seed (checked: md5 of the first 18 channels of the initial observations and of
the goals), the run's own observation frame (18-d relative or 19-d with the distance, read from resolved_config.yaml),
the action of the evaluation protocol (deterministic, clamped to [-1, 1]), one 300-step episode each.
Per episode: success (within 0.10 m on all of the final 60 steps, not diverged), ever within 0.10 m, first reach (misses
300), the outcome class (never reached / first reach after step 241, too late for the 60-step hold / reached by step 241
but hold failed / success), minimum, initial and final distance, divergence, speed (all steps, final 60), action
saturation (fraction of action components with |a| > 0.95) and mean |a|, raw return and return / expert (R74's expert mean, the 128
demonstrations' mean return).
Writes <out>/<arm>_s<seed>_<ckpt>.npz (per-episode metrics, distances [128, 300], observations, actions),
<out>/r75_eval.json (summaries, hashes, the stationary reference) and prints a table.
"""
import argparse, hashlib, json, os, sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.getcwd())
from mineral.envs.drone import DroneEnv  # noqa: E402
from mineral.render.render_rollout import load_policy  # noqa: E402

R_SUCC, HOLD, T = 0.1, 60, 300
LAST_START = T - HOLD + 1  # 241: the latest first reach that can still be held for the final 60 steps
CKPTS = ['snap_500k', 'snap_1000k', 'snap_1500k', 'snap_2000k', 'snap_3000k', 'snap_4000k', 'final']


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def thash(x):
    return hashlib.md5(np.ascontiguousarray(x.detach().cpu().numpy()).tobytes()).hexdigest()


@torch.no_grad()
def fly(env, act):
    o = env.reset()['obs']
    goal = env.target.clone()
    n, D = o.shape
    X = torch.full((n, T + 1, D), float('nan'))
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
    return X, A, Dst, rew, div, goal


def metrics(X, A, Dst, rew, div, expert):
    d0 = X[:, 0, 0:3].norm(dim=-1)
    within = Dst < R_SUCC
    succ = (~div) & within[:, -HOLD:].all(1)
    reached = within.any(1)
    first = torch.where(reached, within.float().argmax(1) + 1, torch.full_like(d0, T, dtype=torch.long))
    last = torch.tensor([Dst[i][torch.isfinite(Dst[i])][-1] for i in range(len(Dst))])
    dmin = torch.tensor([Dst[i][torch.isfinite(Dst[i])].min() for i in range(len(Dst))])
    spd = X[:, 1:, 12:15].norm(dim=-1)
    # outcome classes: 0 never reached, 1 first reach after step 241, 2 reached by 241 but no 60-step final hold, 3 success
    cls = torch.where(~reached, 0, torch.where(first > LAST_START, 1, torch.where(succ, 3, 2)))
    # the deterministic action stays below ~0.98 in magnitude (squashed mean), so saturation is counted at |a| > 0.95
    sat = torch.nanmean((A.abs() > 0.95).float().masked_fill(torch.isnan(A), float('nan')).flatten(1), 1)
    amag = torch.nanmean(A.abs().flatten(1), 1)
    return dict(success=succ.float(), reached=reached.float(), t_first=first.float(), outcome=cls.float(), d_init=d0,
                d_final=last, d_min=dmin, diverged=div.float(), speed=torch.nanmean(spd, 1),
                speed_last60=torch.nanmean(spd[:, -HOLD:], 1), act_sat=sat, act_abs=amag, ret=rew, ret_over_expert=rew / expert)


def stationary(d0, expert):
    r = torch.exp(-2 * d0) - 0.1 * d0.clamp(max=20.0)  # reward with v = w = 0 at a constant distance
    s = (d0 < R_SUCC).float()
    return dict(success=s, reached=s, t_first=torch.where(d0 < R_SUCC, 1.0, float(T)), outcome=3 * s, d_init=d0,
                d_final=d0, d_min=d0, diverged=torch.zeros_like(d0), speed=torch.zeros_like(d0),
                speed_last60=torch.zeros_like(d0), act_sat=torch.zeros_like(d0), act_abs=torch.zeros_like(d0), ret=T * r, ret_over_expert=T * r / expert)


def summary(m):
    s = {k: float(v.float().mean()) for k, v in m.items() if k != 'outcome'}
    s.update(t_first_median=float(m['t_first'].median()), d_final_median=float(m['d_final'].median()),
             speed_last60_median=float(m['speed_last60'].median()))
    for c, name in enumerate(('n_never', 'n_late', 'n_nohold', 'n_success')):
        s[name] = int((m['outcome'] == c).sum())
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True, help='ARM:SEED:RESULTS_DIR (folder with resolved_config.yaml, ckpt/)')
    p.add_argument('--ckpts', nargs='+', default=CKPTS)
    p.add_argument('--demos', default='experts/demos/Warp_Drone_demos128_return251_len300.pt')
    p.add_argument('--out', default='../../results/data/r75')
    p.add_argument('--device', default='cpu')
    p.add_argument('--n', type=int, default=128)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = torch.load(a.demos, map_location='cpu', weights_only=False)
    expert = float(D['rew'].sum(1).mean())
    jpath = os.path.join(a.out, 'r75_eval.json')
    rec = json.load(open(jpath)) if os.path.exists(jpath) else dict(runs={}, stationary={})
    rec.update(expert_return=expert, demos_md5=md5(a.demos), n_episodes=a.n, steps=T, eval_env_seed='74000 + training seed')
    rows = []
    for spec in a.runs:
        arm, seed, d = spec.split(':', 2)
        seed = int(seed)
        frame = yaml.safe_load(open(os.path.join(d, 'resolved_config.yaml')))['task']['env'].get('obs_frame', 'relative')
        for ck in a.ckpts:
            f = os.path.join(d, 'ckpt', ck + '.pth')
            key = f'{arm}_s{seed}_{ck}'
            if not os.path.exists(f):
                rec['runs'][key] = dict(arm=arm, seed=seed, ckpt=ck, missing=True)
                print(f'missing {f}')
                continue
            env = DroneEnv(a.n, a.device, seed=74000 + seed, no_grad=True, obs_frame=frame)
            act, _ = load_policy(d, env, device=a.device, ckpt_name=ck + '.pth')
            X, A, Dst, rew, div, goal = fly(env, act)
            m = metrics(X, A, Dst, rew, div, expert)
            s = summary(m)
            steps = int(torch.load(f, map_location='cpu', weights_only=False).get('agent_steps', -1))
            np.savez_compressed(os.path.join(a.out, key + '.npz'), dist=Dst.numpy(), obs=X.numpy(), act=A.numpy(),
                                goal=goal.cpu().numpy(), **{k: v.numpy() for k, v in m.items()})
            rec['runs'][key] = dict(arm=arm, seed=seed, ckpt=ck, agent_steps=steps, obs_frame=frame,
                                    results_dir=os.path.abspath(d), ckpt_md5=md5(f),
                                    resolved_config_md5=md5(os.path.join(d, 'resolved_config.yaml')),
                                    start18_md5=thash(X[:, 0, :18]), goal_md5=thash(goal), summary=s)
            if str(seed) not in rec['stationary']:
                st = stationary(X[:, 0, 0:3].norm(dim=-1), expert)
                rec['stationary'][str(seed)] = dict(start18_md5=thash(X[:, 0, :18]), goal_md5=thash(goal), summary=summary(st))
            rows.append((key, s))
            json.dump(rec, open(jpath, 'w'), indent=1)  # after every evaluation: a long job keeps what it has
    # pairing check: one start / goal hash per seed over every arm and checkpoint
    for seed in sorted({v['seed'] for v in rec['runs'].values()}):
        hs = {(v['start18_md5'], v['goal_md5']) for v in rec['runs'].values() if v['seed'] == seed and not v.get('missing')}
        hs.add((rec['stationary'][str(seed)]['start18_md5'], rec['stationary'][str(seed)]['goal_md5']))
        rec.setdefault('paired_starts_ok', {})[str(seed)] = len(hs) == 1
        print(f'seed {seed}: identical physical starts and goals across arms / checkpoints: {len(hs) == 1}')
    json.dump(rec, open(jpath, 'w'), indent=1)
    cols = ['success', 'reached', 'n_never', 'n_late', 'n_nohold', 'n_success', 't_first', 't_first_median', 'd_final',
            'd_final_median', 'diverged', 'speed_last60', 'speed_last60_median', 'act_sat', 'act_abs', 'ret', 'ret_over_expert']
    print(f'expert return (demos) {expert:.1f}')
    print('| run | ' + ' | '.join(cols) + ' |')
    print('|:-|' + '-:|' * len(cols))
    for k, s in rows:
        print(f'| {k} | ' + ' | '.join(f'{s[c]}' if c.startswith('n_') else f'{s[c]:.3f}' for c in cols) + ' |')


if __name__ == '__main__':
    main()
