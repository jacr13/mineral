"""Make FOCUS demos from a converted DiffNeuSim clip (one trajectory, the clip's states at the control rate).

    python scripts/focus/dns_make_demos.py --refs /clips/KIT_8_WalkingStraightForwards09_poses.npz \
        --out experts/demos/DiffNeuSim_kit8_demos1.pt [--set KEY=VALUE ...]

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


if __name__ == "__main__":
    main()
