"""Writer R45 (2): a cyclic, task-reward expert in DiffNeuSim, imitated without a clock.

The expert is the release's reference-free walking policy (walk_x016p1_s4: M290C body, SAPO, 512 worlds, 2,000 epochs,
the walking task reward with a fixed 1.3 m/s command), trained with the release's own trainer, unchanged. Its starts are
the task's own (pose3_scone: SCONE's gait start, its mirror, a standing keyframe): no motion capture anywhere.

Three modes, key=value arguments (spawner --entry 'python scripts/focus/dns_walk.py', or by hand):

  mode=train toml=mineral/cfgs/diffneusim/walk_x016p1_s4.toml logdir=/results
      python -m diffneusim_experiments.run <toml> --out <logdir>/expert (no clip).

  mode=rollout toml=... ckpt=.../fullbody_sapo_ep2000.pt out=DIR [n=128] [seed=4242]
      n worlds from the task's starts, the expert as trained (its mirror frame and command observation; the EMA actor if
      the checkpoint has one), episodes of DN_EPISODE steps ended by the task's fall test; once with the mean action and
      once with sampled actions. Writes DIR/walk_rollouts.npz: per mode the states after reset and after every step (q, qd,
      lce; [T + 1, n, .]), the per-step task reward, the steps survived, and DIR/walk_rollouts.json (returns, survival,
      forward speed, gait period).

  mode=demos rollouts=DIR/walk_rollouts.npz out=experts/demos/DiffNeuSim_walk_demos128.pt [policy=auto]
      the demonstrations in the imitation env's observation layout [q[2:], qd, l_ce] (no command, no mirror), in DFlex's
      demo format (128 episodes; obs / next_obs / done / lengths / zero act and rew; the expert's return in rew's sum).
      policy=auto takes the mode (mean or sampled) with more episodes surviving the whole episode, then the higher return.
"""

import json
import pathlib
import subprocess
import sys

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from mineral.envs.diffneusim import _apptainer_build_dirs  # noqa: E402

_apptainer_build_dirs()
DT = 0.01


def _args():
    return OmegaConf.from_dotlist([x.lstrip("+") for x in sys.argv[1:]])


def ac_period(x, lo=0.4, hi=2.0):
    """Gait period (s): the autocorrelation peak of the joint trajectories in [lo, hi] (as r39_table.py); nan if none."""
    x = x - x.mean(0)
    best = (float("nan"), 0.0)
    for L in range(int(lo / DT) + 1, min(int(hi / DT), len(x) // 2)):
        a = (x[:-L] * x[L:]).sum() / np.sqrt((x[:-L] ** 2).sum() * (x[L:] ** 2).sum() + 1e-12)
        if a > best[1]:
            best = (L * DT, float(a))
    return best[0] if best[0] > lo + 2 * DT else float("nan")


def train(a):
    toml = str(pathlib.Path(a.toml).resolve())
    out = pathlib.Path(a.logdir).resolve() / "expert"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "diffneusim_experiments.run", toml, "--out", str(out)], check=True)
    ckpts = sorted(out.rglob("*.pt"), key=lambda p: p.stat().st_mtime)
    assert ckpts, f"no checkpoint under {out}"
    print(f"[dns_walk] checkpoints: {[c.name for c in ckpts]}", flush=True)
    if a.get("rollout", True):  # the rollouts of the final checkpoint in the same job
        rollout(OmegaConf.create(dict(toml=a.toml, ckpt=str(ckpts[-1]), out=str(out / "rollouts"), n=a.get("n", 128))))


def rollout(a):
    import dataclasses

    import torch

    from diffneusim_experiments.train import rl_algorithm_suite as S

    from mineral.envs import diffneusim

    n = int(a.get("n", 128))
    cfg = OmegaConf.create({"seed": int(a.get("seed", 4242)), "logdir": str(pathlib.Path(a.out).resolve()),
                            "task": {"env": {"numEnvs": n, "horizon": 0, "task_file": a.toml, "walk": True,
                                             "keep_command": True, "settings": {"DN_MIRROR_SYM": "1", "E0_ENV14_KINLATCH": "1"}}}})
    env = diffneusim.make_envs(cfg)  # the expert's own observation (mirror frame, command)
    from diffneusim_experiments._paths import LEARN_ROOT

    scfg = dataclasses.replace(S.DEFAULT_CONFIGS["fullbody"], n_env=n, episode_length=int(env.episode_length))
    from diffneusim_experiments.env import env14

    with diffneusim._cwd(LEARN_ROOT):
        algo = S.make_algo("sapo", env, scfg, 1)
        assert env14.install_from_env(env, 1) is not None
    ck = torch.load(str(pathlib.Path(a.ckpt).resolve()), map_location="cuda", weights_only=False)
    actor = ck.get("actor_ema") or ck["actor"]
    algo.actor.load_state_dict(actor)
    r = ck["obs_rms"]
    algo.obs_rms.mean, algo.obs_rms.var, algo.obs_rms.count = r["mean"], r["var"], r["count"]
    print(f"[dns_walk] expert {a.ckpt}: {'EMA actor' if 'actor_ema' in ck else 'actor'}, epoch {ck.get('epoch')}", flush=True)
    out = pathlib.Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rec, summ = {}, {}
    grab = lambda t: t.detach().cpu().numpy().T.copy()  # noqa: E731  (dim, n) -> (n, dim)
    for mode, det in (("det", True), ("sto", False)):
        torch.manual_seed(0)
        obs = env.reset()
        qs, qds, lces, rews = [grab(env.q)], [grab(env.qd)], [grab(env.lce)], []
        acts = [grab(env.a)]  # muscle activations (renders colour the muscles by them)
        alive = np.zeros(n, dtype=np.int64)
        live = np.ones(n, dtype=bool)
        with torch.no_grad():
            for _ in range(int(env.episode_length)):
                obs, rew, done, _ = env.step(torch.tanh(S.policy_action(env, algo, obs, det)))
                rews.append(np.where(live, rew.detach().cpu().numpy(), 0.0))
                alive += live
                live &= ~done.detach().cpu().numpy().astype(bool)
                qs.append(grab(env.q)), qds.append(grab(env.qd)), lces.append(grab(env.lce)), acts.append(grab(env.a))
                if not live.any():
                    break
        Q, QD, L, R = np.stack(qs), np.stack(qds), np.stack(lces), np.stack(rews)
        rec.update({f"{mode}_q": Q, f"{mode}_qd": QD, f"{mode}_lce": L, f"{mode}_rew": R, f"{mode}_alive": alive,
                    f"{mode}_act": np.stack(acts)})
        rec[f"{mode}_alive"] = alive
        summ[mode] = summarize(Q, R, alive, int(env.episode_length))
        print(f"[dns_walk] {mode}: {json.dumps(summ[mode])}", flush=True)
    np.savez_compressed(out / "walk_rollouts.npz", nq=env.nq, episode_length=int(env.episode_length), **rec)
    (out / "walk_rollouts.json").write_text(json.dumps(dict(ckpt=str(a.ckpt), n=n, **summ), indent=2))
    print(f"[dns_walk] wrote {out / 'walk_rollouts.npz'}", flush=True)


def summarize(Q, R, alive, T):
    """Returns, survival, forward speed over the second half (root x, m/s) and gait period. The state recorded after an
    episode's last step (index alive) is the env's reset state, not the episode's: states 0 .. alive - 1 are used."""
    ret = R.sum(0)
    speed = [(Q[k - 1, i, 0] - Q[k // 2, i, 0]) / ((k - 1 - k // 2) * DT) for i, k in enumerate(alive) if k >= 200]
    J = list(range(7, Q.shape[2]))  # joint coordinates (root position and orientation left out)
    per = [ac_period(Q[1:k, i][:, J]) for i, k in enumerate(alive) if k >= 400]
    return dict(return_mean=float(ret.mean()), return_std=float(ret.std()), alive_mean=float(alive.mean()),
                full_frac=float((alive >= T).mean()),
                speed_2nd_half=float(np.mean(speed)) if speed else float("nan"),
                period=float(np.nanmedian(per)) if per and np.isfinite(per).any() else float("nan"),
                period_frac=float(np.isfinite(per).mean()) if per else 0.0)


def demos(a):
    import torch

    z = np.load(a.rollouts)
    T = int(z["episode_length"])
    pick = a.get("policy", "auto")
    if pick == "auto":
        key = lambda m: ((z[f"{m}_alive"] >= T).mean(), z[f"{m}_rew"].sum(0).mean())  # noqa: E731
        pick = max(("det", "sto"), key=key)
    Q, QD, L, R, alive = (z[f"{pick}_{k}"] for k in ("q", "qd", "lce", "rew", "alive"))
    # the state recorded after an episode's last step is the env's reset state: an episode of k steps keeps its states
    # 0 .. k - 1, i.e. k - 1 transitions (and the rewards of its first k - 1 steps)
    alive = alive - 1
    n = Q.shape[1]
    X = np.concatenate([Q[:, :, 2:], QD, L], axis=2)  # [T + 1, n, D]: the imitation env's observation
    S = torch.zeros(n, T + 1, X.shape[2])
    S[:, : X.shape[0]] = torch.tensor(X.transpose(1, 0, 2), dtype=torch.float32)
    done = torch.zeros(n, T)
    rew = torch.zeros(n, T)
    for i, k in enumerate(alive):
        k = int(k)
        done[i, k - 1] = 1.0
        rew[i, :k] = torch.tensor(R[:k, i], dtype=torch.float32)
        S[i, k + 1 :] = S[i, k]  # padding after the episode's last state (masked by done / lengths)
    d = {"obs": {"obs": S[:, :-1]}, "next_obs": {"obs": S[:, 1:]}, "act": torch.zeros(n, T, 1), "rew": rew, "done": done,
         "lengths": torch.tensor([int(k) for k in alive])}
    assert torch.isfinite(S).all()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(d, out)
    ret = rew.sum(1)
    print(f"[dns_walk] demos from the {pick} rollouts: {n} episodes, obs {X.shape[2]} (q[2:] {Q.shape[2] - 2}, qd "
          f"{QD.shape[2]}, l_ce {L.shape[2]}), lengths mean {float(alive.mean()):.0f}, full {(alive + 1 >= T).mean():.2f}, "
          f"return {float(ret.mean()):.1f} (first 8: {float(ret[:8].mean()):.1f}) -> {out}", flush=True)
    print(f"loss_feature_dims (q, qd): [0..{Q.shape[2] - 2 + QD.shape[2] - 1}]", flush=True)


if __name__ == "__main__":
    a = _args()
    {"train": train, "rollout": rollout, "demos": demos}[a.pop("mode")](a)
