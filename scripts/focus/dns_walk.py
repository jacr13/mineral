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
    """The release's trainer on the task file (mode=trainer, a subprocess: diffneusim_bodies.apply() holds for it, the arm
    bodies' walking-reward addresses and mirror maps; '@mineral/' settings resolved in this checkout), then the rollouts of
    its final checkpoint. epochs=N: a copy of the task file with N epochs (smoke test)."""
    import re

    toml = pathlib.Path(a.toml).resolve()
    out = pathlib.Path(a.logdir).resolve() / "expert"
    out.mkdir(parents=True, exist_ok=True)
    edits = {k: int(a[k]) for k in ("epochs", "seed") if a.get(k) is not None}
    if edits:  # a copy of the task file with another epoch count (smoke test) / training seed ([run] epochs, seed)
        txt = toml.read_text()
        for k, v in edits.items():
            txt, c = re.subn(rf"^{k} = \d+", f"{k} = {v}", txt, flags=re.M)
            assert c == 1, f"no single {k} line in the task file"
        toml = out.parent / (toml.stem + "".join(f"_{k}{v}" for k, v in edits.items()) + ".toml")
        toml.write_text(txt)
    # the trainer in its own process (its 512 worlds' memory and global settings end with it), with the patches
    subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve()), "mode=trainer", f"toml={toml}", f"out={out}"], check=True)
    ckpts = sorted(out.rglob("*.pt"), key=lambda p: p.stat().st_mtime)
    assert ckpts, f"no checkpoint under {out}"
    print(f"[dns_walk] checkpoints: {[c.name for c in ckpts]}", flush=True)
    if a.get("rollout", True):  # the rollouts of the final checkpoint in the same job
        rollout(OmegaConf.create(dict(toml=str(toml), ckpt=str(ckpts[-1]), out=str(out / "rollouts"), n=a.get("n", 128))))


def trainer(a):
    """(train's subprocess) diffneusim_bodies.apply(), then the release's Task.run on the task file, '@mineral/' settings
    resolved in this checkout."""
    from diffneusim_experiments.tasks import Task

    from mineral.envs import diffneusim_bodies

    out = pathlib.Path(a.out)
    task = Task.load(str(a.toml))
    s, _ = task.resolved(out=out / "_settings", refs=None, case=None, init=None)
    diffneusim_bodies.apply()  # patches at import: the release's modules are imported by its own trainer, in its order
    over = {k: v for k, v in diffneusim_bodies.resolve(dict(s)).items() if s.get(k) != v}
    print(f"[dns_walk] trainer {pathlib.Path(a.toml).name}: settings resolved in this checkout: {over}", flush=True)
    if "TASKWALK_INIT_REF" in over:  # our start-pose list (the arm bodies): the trainer's pinned pose set is ours
        _pose_set_for_trainer(over["TASKWALK_INIT_REF"], s.get("D16_TW_RESET"))
    task.with_settings(**over).run(str(out), case=None, refs=None, init=None)


def _pose_set_for_trainer(lst, name):
    """The walking trainer (train_tw14, run by the release as __main__) pins its start-pose set by name to the release's
    files (POSE_SETS, md5s). For the arm bodies the set of that name is our mapped clips (dns_pose3_bodies.py): the
    trainer's source is run with POSE_SETS[name] set to our list and its md5s, appended after its definition; its check
    of the files is otherwise unchanged."""
    import runpy

    from mineral.envs import diffneusim_bodies

    entry = diffneusim_bodies.pose_set(lst)
    orig = runpy.run_module

    def run_module(mod_name, *args, **kw):
        if mod_name != "diffneusim_experiments.train.train_tw14":
            return orig(mod_name, *args, **kw)
        import importlib.util
        import sys as _sys
        import types

        spec = importlib.util.find_spec(mod_name)
        src = spec.loader.get_source(mod_name)
        anchor = "\nfrom diffneusim_experiments.tasks.paths import announce as _announce\n"
        assert src.count(anchor) == 1 and src.index(anchor) > src.index("POSE_SETS = {"), "train_tw14 changed: no anchor"
        src = src.replace(anchor, f"\nPOSE_SETS[{name!r}] = {entry!r}  # mineral: the arm body's mapped starts\n" + anchor)
        mod = types.ModuleType("__main__")
        mod.__file__, mod.__spec__, mod.__package__ = spec.origin, spec, spec.parent
        saved = _sys.modules.get("__main__")
        _sys.modules["__main__"] = mod
        try:
            exec(compile(src, spec.origin, "exec"), mod.__dict__)
        finally:
            if saved is not None:
                _sys.modules["__main__"] = saved
        return mod.__dict__

    runpy.run_module = run_module
    print(f"[dns_walk] train_tw14 POSE_SETS[{name!r}] = our list {lst} ({len(entry[2])} clips, md5-pinned)", flush=True)


def smoke(a):
    """Smoke test of a body (Joao, 18 Dec, three bodies): the mirror gate (its own process), then train with epochs=N and the
    rollouts of its last checkpoint (n worlds)."""
    out = pathlib.Path(a.logdir).resolve()
    subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve()), "mode=gate", f"body={a.body}", f"out={out / 'gate'}"],
                   check=True)
    train(a)


def gate(a):
    """The mirror maps against the simulator (the release's own gate on its maps): n worlds from the body's standing
    keyframe plus noise; world pairs (s, mirror(s)) stepped with (u, mirror(u)) for `steps` control steps; reports the
    largest |mirror(state of the first) - state of the second| over q, v and fibre lengths, and the same for the fibre
    equilibrium at reset. Calibrate on M290C-SRC (the release's shipped map). One body per process (one engine build)."""
    import torch

    import diffneusim as dn
    from diffneusim_experiments.rl.mirror_symmetry import load_maps

    from mineral.envs import diffneusim_bodies

    body, n, steps = a.body, int(a.get("n", 8)), int(a.get("steps", 50))
    m = dn.Model.load(body)  # sets the body's build (D16_BODY) before apply() imports env14
    diffneusim_bodies.apply()
    from diffneusim_experiments.rl import mirror_symmetry

    qp, qs, vp, vs, mp = (torch.as_tensor(x, device="cuda") for x in load_maps(m.model_path))
    print(f"[gate] {body}: maps from {mirror_symmetry.LEARN_ROOT}, nq {m.nq} nv {m.nv} muscles {m.nmus}", flush=True)
    assert (len(qp), len(vp), len(mp)) == (m.nq, m.nv, m.nmus), (len(qp), len(vp), len(mp))
    d = dn.Data(m, n=2 * n)
    g = torch.Generator(device="cuda").manual_seed(int(a.get("seed", 0)))
    q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float32, device="cuda")
    from diffneusim.model import read_model

    balls = {x["qadr"] + k for x in read_model(m.model_path)["bodies"] if x["joint"] == "ball" for k in range(4)}
    hinge = torch.tensor([i for i in range(7, m.nq) if i not in balls], device="cuda")
    q = q0.expand(n, -1).clone()
    q[:, hinge] += 0.05 * torch.randn(n, len(hinge), generator=g, device="cuda")  # hinges only (root, ball quaternions kept)
    mq = lambda x: x[:, qp] * qs  # noqa: E731
    q = torch.cat([q, mq(q)])
    dn.reset(m, d, q)
    rep = {"reset_lce": float((d.lce[:n][:, mp] - d.lce[n:]).abs().max())}
    u = torch.rand(n, m.nmus, generator=g, device="cuda") * 0.3
    errs = {"q": 0.0, "v": 0.0, "lce": 0.0}
    for t in range(1, steps + 1):
        dn.step(m, d, torch.cat([u, u[:, mp]]))
        errs["q"] = max(errs["q"], float((mq(d.q[:n]) - d.q[n:]).abs().max()))
        errs["v"] = max(errs["v"], float((d.v[:n][:, vp] * vs - d.v[n:]).abs().max()))
        errs["lce"] = max(errs["lce"], float((d.lce[:n][:, mp] - d.lce[n:]).abs().max()))
        if t in (1, 5, 20, steps):
            rep[f"step{t}"] = dict(errs)
    scale = {"q": float(d.q[:n, 7:].abs().max()), "v": float(d.v[:n].abs().max()), "lce": float(d.lce.abs().max())}
    rep.update({f"max_err_{k}": v for k, v in errs.items()}, **{f"scale_{k}": v for k, v in scale.items()})
    print(f"[gate] {body} over {steps} steps, {n} pairs: {json.dumps(rep)}", flush=True)
    out = pathlib.Path(a.get("out", "gate")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / f"gate_{body}.json").write_text(json.dumps(dict(body=body, steps=steps, n=n, **rep), indent=1))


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
    {"train": train, "trainer": trainer, "rollout": rollout, "demos": demos, "gate": gate, "smoke": smoke}[a.pop("mode")](a)
