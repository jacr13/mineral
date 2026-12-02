"""Replay a FOCUS policy on DiffNeuSim and split the release's tracking reward into its terms.

    python scripts/focus/dns_replay.py run_dir=RESULTS_DIR ckpts=[ckpt/final.pth,...] logdir=OUT_DIR [episodes=64]
        [task.env.refs=diffneusim_clips/KIT_8_WalkingStraightForwards09_poses.npz ...]

key=value arguments, as the spawner writes them (spawner --entry 'python scripts/focus/dns_replay.py'): dotted keys
override the run's config, run/seed/max_runtime/wandb.mode are ignored. RESULTS_DIR is a finished run's results/
(its resolved_config.yaml is reused). Writes OUT_DIR/replay.json (summary) and OUT_DIR/<ckpt stem>_rollout.npz: the deterministic episode's own states (q, qd, lce, activation,
the per-step terms), the policy's motion only. Nothing from the clip is saved: the render adds the reference
from the local clip (dns_render.py).

The reward (diffneusim_experiments rl/imitation.py, ImitationTask.reward, DeepMimic form):
    r = WP exp(-AP e_pose) + WV exp(-AV e_vel) + WE exp(-AE e_ee) + WC exp(-AC e_com) + ACT_PEN sum(a_mean^2)
Each term is recomputed here with the task's own members on the same inputs the env passes; their sum is
checked against the env's reward (an extra term switched on by a setting would show as a mismatch).
"""

import json
import pathlib
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # the repository root (mineral)


def reward_terms(task, q, qd, a_mean, phase):
    """The weighted terms of ImitationTask.reward (non-MuscleMimic path), each (n,)."""
    q_ref, qd_ref = task.ref_at(phase)
    e_pose = task.pose_error(q, q_ref, w=task._pose_w, scale=task._pose_scale)
    e_vel = ((qd - qd_ref) ** 2).sum(0)
    pos, quat, com = task.monitor.body_poses_subset(q, task._fk_bodies, task._fk_need_com)
    i0, i1, wf = task.frame_idx(phase)

    def lerp(A):
        return A[..., i0] * (1.0 - wf) + A[..., i1] * wf

    root = pos[task.m.root_body]
    ee_ref = [lerp(e) for e in task._ref_ee]
    e_ee = torch.stack([(((pos[b] - root) - ee_ref[k]) ** 2).sum(0) for k, b in enumerate(task.m.feet)], 0).sum(0)
    e_com = (com[2] - lerp(task._ref_com_z)) ** 2
    return {
        "pose": task.IM_WP * torch.exp(-task.IM_AP * e_pose),
        "vel": task.IM_WV * torch.exp(-task.IM_AV * e_vel),
        "feet": task.IM_WE * torch.exp(-task.IM_AE * e_ee),
        "com_z": task.IM_WC * torch.exp(-task.IM_AC * e_com),
        "effort": task.IM_ACT_PEN * (a_mean**2).t().sum(dim=1),
        "e_pose": e_pose,
        "e_vel": e_vel,
        "e_feet_m2": e_ee,
        "e_com_z_m2": e_com,
    }


def main():
    args = OmegaConf.from_dotlist([x.lstrip("+") for x in sys.argv[1:]])
    run_dir = pathlib.Path(args.pop("run_dir"))
    ckpts = list(args.pop("ckpts"))
    out = pathlib.Path(args.pop("logdir"))
    episodes = int(args.pop("episodes", 64))  # sampled-action episodes (one world each)
    for k in ("run", "seed", "max_runtime", "wandb"):
        args.pop(k, None)
    out.mkdir(parents=True, exist_ok=True)

    cfg = OmegaConf.load(run_dir / "resolved_config.yaml")
    cfg = OmegaConf.merge(cfg, args)
    cfg.logdir = str(out / "workdir")
    cfg.task.env.numEnvs = episodes
    cfg.agent.shac.num_actors = episodes  # the agent asserts num_actors == the env's worlds
    if "wandb" in cfg:
        cfg.wandb.mode = "disabled"
    for k in ("ckpt", "resume_from"):
        if k in cfg:
            cfg[k] = None

    from mineral import agents
    from mineral.scripts.run import make_datasets, make_envs  # the construction run.py uses

    env = make_envs(cfg)
    datasets = make_datasets(cfg, env)
    agent = getattr(agents, cfg.agent.algo)(cfg, logdir=cfg.logdir, accelerator=None, datasets=datasets, env=env)
    task = env.imitation_task
    T = env.clip_steps

    # wrap the env's reward call: record the terms of every step (the inputs are the env's own)
    log = {}

    orig = task.reward

    def reward_logged(q, qd, a_mean, phase, *args, **kw):
        r = orig(q, qd, a_mean, phase, *args, **kw)
        with torch.no_grad():
            t = reward_terms(task, q.detach(), qd.detach(), a_mean.detach(), phase.detach())
            t["reward"] = r.detach()
        log["last"] = {k: v.float().cpu() for k, v in t.items()}
        return r

    task.reward = reward_logged

    summary = {"run_dir": str(run_dir), "clip_steps": T, "weights": {
        "pose": task.IM_WP, "vel": task.IM_WV, "feet": task.IM_WE, "com_z": task.IM_WC, "act_pen": task.IM_ACT_PEN}}
    for ck in ckpts:
        agent.load(str(run_dir / ck))
        agent.set_eval()
        res = {}
        for mode, sample in (("deterministic", False), ("stochastic", True)):
            obs = env.reset()
            alive = torch.ones(env.num_envs, dtype=torch.bool)
            length = torch.zeros(env.num_envs, dtype=torch.long)
            sums = {}
            rec = {k: [] for k in ("q", "qd", "lce", "activation", "action_std")}
            per_step = []
            xy0 = env.q[:2].detach().clone()  # [2, n] root position at the start (reset)
            dist = torch.zeros(env.num_envs)  # distance from the start while alive (root x, y)
            with torch.no_grad():
                for t in range(T):
                    o = {"obs": obs}
                    if agent.obs_rms is not None:
                        o = {k: agent.obs_rms[k].normalize(v) for k, v in o.items()}
                    act, mu, sigma, _ = agent.get_actions(o, sample=sample, dist=True)
                    obs, rew, done, info = env.step(act)
                    terms = log["last"]
                    for k, v in terms.items():
                        sums[k] = sums.get(k, torch.zeros_like(v)) + torch.where(alive, v, torch.zeros_like(v))
                    length += alive.long()
                    if mode == "deterministic":
                        rec["q"].append(env.q[:, 0].detach().cpu().numpy())
                        rec["qd"].append(env.qd[:, 0].detach().cpu().numpy())
                        rec["lce"].append(env.lce[:, 0].detach().cpu().numpy())
                        rec["activation"].append(env.a[:, 0].detach().cpu().numpy())
                        rec["action_std"].append(float(sigma[0].mean()))
                        per_step.append({k: float(v[0]) for k, v in terms.items()})
                        mism = abs(float(terms["reward"][0]) - sum(float(terms[k][0]) for k in ("pose", "vel", "feet", "com_z", "effort")))
                        assert mism < 1e-3 * max(1.0, abs(float(terms["reward"][0]))), (t, mism, per_step[-1])
                    if t + 1 < T:  # (after a done the env has reset: the state is no longer this episode's)
                        d_now = (env.q[:2].detach() - xy0).norm(dim=0).cpu()
                        dist = torch.where(alive & ~done.bool().cpu(), d_now, dist)
                    alive &= ~done.bool().cpu()
                    if not alive.any():
                        break
            n = length.float().clamp(min=1)
            res[mode] = {
                "episodes": int(env.num_envs),
                "length_mean": float(length.float().mean()),
                "full_clip_frac": float((length >= T).float().mean()),
                "return_mean": float(sums["reward"].mean()),
                "per_step_mean": {k: float((sums[k] / n).mean()) for k in sums},
                "action_std_mean": float(np.mean(rec["action_std"])) if rec["action_std"] else None,
                "distance_mean_m": float(dist.mean()),  # root x,y distance from the start at the episode's last alive step
                "distance_p10_p90_m": [float(dist.quantile(0.1)), float(dist.quantile(0.9))],
            }
            if mode == "deterministic":
                L = int(length[0])
                stem = pathlib.Path(ck).stem
                np.savez_compressed(
                    out / f"{stem}_rollout.npz",
                    q=np.stack(rec["q"])[:L], qd=np.stack(rec["qd"])[:L], lce=np.stack(rec["lce"])[:L],
                    activation=np.stack(rec["activation"])[:L], dt=np.float32(env.SUBSTEPS * env.dt),
                    **{f"term_{k}": np.array([p[k] for p in per_step])[:L] for k in per_step[0]},
                )
                res[mode]["episode0_length"] = L
        summary[ck] = res
        print(json.dumps({ck: res}, indent=1), flush=True)
    (out / "replay.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
