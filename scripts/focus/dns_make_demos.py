"""Make FOCUS demos from a converted DiffNeuSim clip (one trajectory, the clip's states at the control rate).

    python scripts/focus/dns_make_demos.py --refs /clips/KIT_8_WalkingStraightForwards09_poses.npz \
        --out experts/demos/DiffNeuSim_kit8_demos1.pt [--set KEY=VALUE ...] [--time-obs]
        [--from-expert expert_rollouts.npz]

--from-expert: the demos are the DiffNeuSim expert's own trajectories (scripts/focus/dns_expert.py mode=rollout) in place of
the clip: states the simulator reaches, with their real fibre lengths l_ce. Only the trajectories that reach the clip's end
are kept (one length); their tracking reward under this suite's metric (the release's DeepMimic reward) is printed.

The output derives from AMASS (MuscleMimic's retargets): it stays local (experts/demos is git-ignored) and is
never shared. Prints the observation layout and the loss_feature_dims (q and qd, without the l_ce block).
"""

import argparse

import torch
from omegaconf import OmegaConf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-file", default="mineral/cfgs/diffneusim/oneclip_kit8.toml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="extra release settings")
    ap.add_argument("--time-obs", action="store_true", help="the env's time_obs column (task.env.time_obs: true)")
    ap.add_argument("--from-expert", default=None, help="expert_rollouts.npz (dns_expert.py mode=rollout)")
    a = ap.parse_args()
    cfg = OmegaConf.create(
        {
            "seed": 0,
            "logdir": "workdir/dns_make_demos",
            "task": {
                "env": {
                    "numEnvs": 1,
                    "horizon": 32,
                    "task_file": a.task_file,
                    "refs": a.refs,
                    "reset": "start",
                    "time_obs": a.time_obs,
                    "settings": dict(kv.split("=", 1) for kv in a.set),
                }
            },
        }
    )
    from mineral.envs import diffneusim

    env = diffneusim.make_envs(cfg)
    if a.from_expert:
        return from_expert(env, a)
    demos = diffneusim.make_demos(env, a.out)
    n_feat = env.num_q_obs + env.num_qd_obs
    obs0 = env.reset()
    # the env's first observation is the clip's frame 0 (reset: start): same q / qd block as the demo's first state
    gap = (obs0[0, :n_feat].cpu() - demos["obs"]["obs"][0, 0, :n_feat]).abs().max().item()
    print(f"[dns_make_demos] obs {env.num_obs}: q[2:] 0..{env.num_q_obs - 1}, qd {env.num_q_obs}..{n_feat - 1}, "
          f"l_ce {n_feat}..{env.num_obs - 1}; reset vs demo frame 0, max |d| over q, qd: {gap:.2e}")
    print(f"loss_feature_dims: [0..{n_feat - 1}] ({n_feat} dims)")
    assert gap < 1e-4, gap
    assert torch.isfinite(demos["obs"]["obs"]).all()


def from_expert(env, a):
    import pathlib
    import sys

    import numpy as np

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from dns_replay import reward_terms

    z = np.load(a.from_expert)
    n = int(z["n"])
    task, T = env.imitation_task, env.clip_steps
    keep, rows = [], []
    for i in range(n):
        q, qd, lce, act, ph = (torch.tensor(z[f"t{i}_{k}"], dtype=torch.float32, device=env.device) for k in ("q", "qd", "lce", "act", "phase"))
        L = len(q)
        with torch.no_grad():  # the suite's metric on the expert's states (states 1.. are the post-step ones, as the env scores)
            t = reward_terms(task, q[1:].t(), qd[1:].t(), act[1:].t(), ph[1:])
        ret = float(sum(t[k].sum() for k in ("pose", "vel", "feet", "com_z", "effort")))
        dist = float((q[1:, :2] - q[0, :2]).norm(dim=1).max())
        rows.append((i, bool(z[f"t{i}_det"]), bool(z[f"t{i}_clip_end"]), L, ret, dist, {k: float(t[k].mean()) for k in ("pose", "vel", "feet", "com_z", "effort")}))
        states = [q[:, 2:], qd, lce]
        if env.time_obs:
            states.append(ph[:, None])
        S = torch.cat(states, dim=1)
        assert S.shape[1] == env.num_obs, (S.shape, env.num_obs)
        if bool(z[f"t{i}_clip_end"]):
            keep.append(S)
    for i, det, ce, L, ret, dist, pt in rows:
        print(f"[dns_make_demos] expert trajectory {i} ({'det' if det else 'sto'}): {L} states, clip end {ce}, "
              f"return {ret:.1f}, distance {dist:.2f} m, per step {({k: round(v, 3) for k, v in pt.items()})}", flush=True)
    assert keep, "no expert trajectory reached the clip's end"
    Lmin = min(len(S) for S in keep)
    X = torch.stack([S[:Lmin] for S in keep]).cpu()  # [N, Lmin, D]
    N = len(keep)
    demos = {
        "obs": {"obs": X[:, :-1]},
        "next_obs": {"obs": X[:, 1:]},
        "act": torch.zeros(N, Lmin - 1, env.num_actions),
        "done": torch.zeros(N, Lmin - 1),
        "rew": torch.zeros(N, Lmin - 1),
    }
    demos["done"][:, -1] = 1.0
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(demos, out)
    assert torch.isfinite(X).all()
    print(f"[dns_make_demos] {N} of {n} expert trajectories (those reaching the clip end), {Lmin - 1} transitions each -> {out} "
          f"(local only: derived from AMASS)", flush=True)


if __name__ == "__main__":
    main()
