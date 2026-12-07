"""A DiffNeuSim expert for FOCUS's demonstrations: the release's own one-clip imitation policy.

Two modes, key=value arguments (spawner --entry 'python scripts/focus/dns_expert.py', or by hand):

  mode=train toml=mineral/cfgs/diffneusim/oneclip_kit8.toml refs=diffneusim_clips/KIT_8_...npz logdir=/results
      trains it with the release's trainer, unchanged (python -m diffneusim_experiments.run; the task's own [run] section:
      SAPO, 1,024 worlds, stopped at epoch 1,417), then scores the last checkpoint with the release's scorer (det and sto).
      The expert observes the reference (MuscleMimic goal) and trains on its tracking reward: it is the expert, not the method
      under test; only its states are used.

  mode=rollout toml=... refs=... ckpt=.../fullbody_sapo_ep<N>.pt out=DIR [n_sto=16]
      rolls the expert out from the clip's first frame with the release scorer's construction (one world), once with the mean
      action and n_sto times with sampled actions (seeds 0..n_sto-1), and writes DIR/expert_rollouts.npz: per trajectory the
      states after reset and after every step (q, qd, lce, activation, phase) and whether it reached the clip's end.
      dns_make_demos.py --from-expert turns that file into FOCUS demos (in the env's observation layout).

Everything here derives from AMASS (the clip): local machines only, never shared.
"""

import pathlib
import subprocess
import sys

import numpy as np
from omegaconf import OmegaConf

# Under Apptainer (Baobab jobs) the release's trainer, a subprocess, must not build its CUDA extension in the 64 MB /tmp:
# the adapter's setup (TMPDIR, TORCH_EXTENSIONS_DIR) is exported to the environment the subprocess inherits.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from mineral.envs.diffneusim import _apptainer_build_dirs  # noqa: E402

_apptainer_build_dirs()


def _args():
    return OmegaConf.from_dotlist([x.lstrip("+") for x in sys.argv[1:]])


def train(a):
    toml = str(pathlib.Path(a.toml).resolve())
    refs = str(pathlib.Path(a.refs).resolve())
    out = pathlib.Path(a.logdir).resolve() / "expert"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "diffneusim_experiments.run", toml, "--out", str(out), "--refs", refs], check=True)
    ckpts = sorted(out.rglob("*.pt"), key=lambda p: p.stat().st_mtime)  # the last one written is the final policy
    assert ckpts, f"no checkpoint under {out}"
    print(f"[dns_expert] checkpoints: {[c.name for c in ckpts]}", flush=True)
    lst = out / "refs.txt"
    lst.write_text(refs + "\n")
    for mode in ("det", "sto"):
        subprocess.run([sys.executable, "-m", "diffneusim_experiments.score", toml, str(ckpts[-1]), "--refs", str(lst),
                        "--out", str(out / "score"), "--mode", mode], check=True)


def rollout(a):
    import torch

    from diffneusim_experiments.score import imitation as SC

    toml = str(pathlib.Path(a.toml).resolve())
    refs = str(pathlib.Path(a.refs).resolve())
    ckpt = str(pathlib.Path(a.ckpt).resolve())
    out = pathlib.Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lst = out / "refs.txt"
    lst.write_text(refs + "\n")
    paths, _ = SC.setup(toml, str(lst))
    env, task, algo, S = SC.build(paths)
    ck = torch.load(ckpt, map_location="cuda")
    algo.actor.load_state_dict(ck["actor"])
    r = ck["obs_rms"]
    algo.obs_rms.mean, algo.obs_rms.var, algo.obs_rms.count = r["mean"], r["var"], r["count"]
    T = int(task.clip_T.max())
    trajs = []
    for k, (det, seed) in enumerate([(True, 0)] + [(False, s) for s in range(int(a.get("n_sto", 16)))]):
        torch.manual_seed(seed)
        obs = env.reset()
        env.eval_mode = True
        rec = {key: [] for key in ("q", "qd", "lce", "act", "phase")}

        def snap():
            rec["q"].append(env.q[:, 0].detach().cpu().numpy().copy())
            rec["qd"].append(env.qd[:, 0].detach().cpu().numpy().copy())
            rec["lce"].append(env.lce[:, 0].detach().cpu().numpy().copy())
            rec["act"].append(env.a[:, 0].detach().cpu().numpy().copy())
            rec["phase"].append(float(env.phase[0]))

        snap()
        ended, clip_end = 0, False
        with torch.no_grad():
            for t in range(T):
                act = S.policy_action(env, algo, obs, det)
                obs, rew, done, extra = env.step(torch.tanh(act))
                if bool(done[0]):
                    clip_end = bool(extra["term_clip_end"][0])  # (the state at a done is the reset's: not recorded)
                    ended = t + 1
                    break
                snap()
        n = len(rec["q"])
        print(f"[dns_expert] trajectory {k} ({'det' if det else f'sto seed {seed}'}): {n} states, "
              f"{'clip end' if clip_end else 'ended at step ' + str(ended) if ended else 'no end'}", flush=True)
        trajs.append(dict(det=det, seed=seed, clip_end=clip_end, **{key: np.stack(v) for key, v in rec.items()}))
    np.savez_compressed(out / "expert_rollouts.npz", n=len(trajs),
                        **{f"t{i}_{key}": v for i, tr in enumerate(trajs) for key, v in tr.items()})
    print(f"[dns_expert] wrote {out / 'expert_rollouts.npz'} ({len(trajs)} trajectories; local only: derived from AMASS)", flush=True)


if __name__ == "__main__":
    a = _args()
    {"train": train, "rollout": rollout}[a.pop("mode")](a)
