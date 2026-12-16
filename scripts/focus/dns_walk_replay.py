"""Writer R45 (2): replay a walking imitator's final policy and measure how it moves (no clip, no reference).

    python scripts/focus/dns_walk_replay.py run_dir=RESULTS_DIR ckpts=[ckpt/final.pth] logdir=OUT_DIR [episodes=64]

key=value arguments as the spawner writes them (spawner --entry 'python scripts/focus/dns_walk_replay.py'). RESULTS_DIR is
a finished run's results/ (its resolved_config.yaml is reused: the walking env of mineral/envs/diffneusim.py, task.env.walk).
Per mode (deterministic = mean action, stochastic = sampled), `episodes` worlds from the task's starts, up to DN_EPISODE
steps, ended by the task's fall test:
  length_mean, full_frac (episodes that last the whole DN_EPISODE steps), return_mean (the walking task reward),
  distance_mean_m (root x, y distance from the start at the episode's last state before its done),
  speed_2nd_half (root x speed over the second half of each episode that lasts >= 200 steps, m/s),
  period (gait period: dns_walk.ac_period on the joint coordinates q[7:] of the episode, as for the expert),
  period_frac (episodes >= 400 steps with a period).
The state after an episode's last step (the env's reset) is never used. Writes OUT_DIR/replay.json and
OUT_DIR/<ckpt stem>_rollout.npz and _rollout_median.npz (deterministic episode 0 and the episode of median
 distance: q, qd, lce, activation).
"""

import json
import pathlib
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dns_walk import DT, ac_period  # noqa: E402


def main():
    args = OmegaConf.from_dotlist([x.lstrip("+") for x in sys.argv[1:]])
    run_dir = pathlib.Path(args.pop("run_dir"))
    ckpts = list(args.pop("ckpts"))
    out = pathlib.Path(args.pop("logdir"))
    episodes = int(args.pop("episodes", 64))
    for k in ("run", "seed", "max_runtime", "wandb"):
        args.pop(k, None)
    out.mkdir(parents=True, exist_ok=True)

    cfg = OmegaConf.load(run_dir / "resolved_config.yaml")
    cfg = OmegaConf.merge(cfg, args)
    assert cfg.task.env.get("walk", False), "a walking run (task.env.walk)"
    cfg.logdir = str(out / "workdir")
    cfg.task.env.numEnvs = episodes
    for fam in ("shac", "ddpg", "sac"):  # FOCUS / ILD (SHAC family), LWAIL (DDPG), OPOLO (SAC)
        if fam in cfg.agent and "num_actors" in cfg.agent[fam]:
            cfg.agent[fam].num_actors = episodes
    if "wandb" in cfg:
        cfg.wandb.mode = "disabled"
    for k in ("ckpt", "resume_from"):
        if k in cfg:
            cfg[k] = None

    from mineral import agents
    from mineral.scripts.run import make_datasets, make_envs

    env = make_envs(cfg)
    datasets = make_datasets(cfg, env)
    agent = getattr(agents, cfg.agent.algo)(cfg, logdir=cfg.logdir, accelerator=None, datasets=datasets, env=env)
    T = int(env.episode_length)
    import inspect

    # SHAC-family agents (FOCUS, ILD): normalise here and take the actor's mean / a sample, as before; the off-policy
    # baselines act through protocol_act (raw observations; deterministic actor, or its exploration when sampled)
    shac_like = "dist" in inspect.signature(agent.get_actions).parameters
    J = list(range(7, env.nq))
    summary = {"run_dir": str(run_dir), "episode_steps": T}
    for ck in ckpts:
        agent.load(str(run_dir / ck))
        agent.set_eval()
        res = {}
        for mode, sample in (("deterministic", False), ("stochastic", True)):
            obs = env.reset()
            n = env.num_envs
            alive = torch.ones(n, dtype=torch.bool)
            length = torch.zeros(n, dtype=torch.long)
            ret = torch.zeros(n)
            Q = [env.q.detach().t().cpu().numpy().copy()]  # [n, nq] per step, states 0 .. (the reset state after a done is masked)
            QD, L = [env.qd.detach().t().cpu().numpy().copy()], [env.lce.detach().t().cpu().numpy().copy()]
            A = [env.a.detach().t().cpu().numpy().copy()]  # muscle activations, for renders
            with torch.no_grad():
                for t in range(T):
                    o = {"obs": obs}
                    if shac_like:
                        if agent.obs_rms is not None:
                            o = {k: agent.obs_rms[k].normalize(v) for k, v in o.items()}
                        act, mu, sigma, _ = agent.get_actions(o, sample=sample, dist=True)
                    else:
                        act = agent.protocol_act(o, sample=sample)
                    obs, rew, done, info = env.step(act)
                    d = done.bool().cpu()
                    ret += torch.where(alive, rew.detach().float().cpu(), torch.zeros(n))
                    length += alive.long()
                    alive &= ~d
                    Q.append(env.q.detach().t().cpu().numpy().copy())
                    QD.append(env.qd.detach().t().cpu().numpy().copy())
                    L.append(env.lce.detach().t().cpu().numpy().copy())
                    A.append(env.a.detach().t().cpu().numpy().copy())
                    if not alive.any():
                        break
            Q = np.stack(Q)  # [steps + 1, n, nq]; state k of episode i is valid for k < length[i] (k = length is the reset)
            lens = length.numpy()
            dist = np.array([np.linalg.norm(Q[k - 1, i, :2] - Q[0, i, :2]) for i, k in enumerate(lens)])
            speed = [(Q[k - 1, i, 0] - Q[k // 2, i, 0]) / ((k - 1 - k // 2) * DT) for i, k in enumerate(lens) if k >= 200]
            per = [ac_period(Q[1:k, i][:, J]) for i, k in enumerate(lens) if k >= 400]
            res[mode] = {
                "episodes": int(n),
                "length_mean": float(lens.mean()),
                "full_frac": float((lens >= T).mean()),
                "return_mean": float(ret.mean()),
                "distance_mean_m": float(dist.mean()),
                "distance_p10_p90_m": [float(np.quantile(dist, 0.1)), float(np.quantile(dist, 0.9))],
                "speed_2nd_half": float(np.mean(speed)) if speed else float("nan"),
                "period": float(np.nanmedian(per)) if per and np.isfinite(per).any() else float("nan"),
                "period_frac": float(np.isfinite(per).mean()) if per else 0.0,
            }
            if mode == "deterministic":
                # episode 0 and the episode of median distance (for renders: q, qd, lce, activation)
                med = int(np.argsort(dist)[len(dist) // 2])
                for tag, i in (("", 0), ("_median", med)):
                    k = int(lens[i])
                    np.savez_compressed(out / f"{pathlib.Path(ck).stem}_rollout{tag}.npz", q=Q[:k, i],
                                        qd=np.stack(QD)[:k, i], lce=np.stack(L)[:k, i], activation=np.stack(A)[:k, i],
                                        dt=np.float32(DT), episode=np.int64(i))
        summary[ck] = res
        print(json.dumps({ck: res}, indent=1), flush=True)
    (out / "replay.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
