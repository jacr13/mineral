"""DiffNeuSim (neumovelab/diffneusim) musculoskeletal full body as a mineral task suite (task.suite: diffneusim).

The env is DiffNeuSim's own ``GpuFullBodyVecEnv`` on its Engine14 (the release's one-clip imitation setup:
M356 body, 100 Hz control, 5 substeps), which already has the DFlex/SHAC interface the diffrl agents use (step,
reset, initialize_trajectory, clear_grad, ``obs_before_reset``). This module sets the release's settings from a
task file, builds the env, installs the engine for the agent's horizon and adds what mineral reads
(observation/action spaces, max_episode_length).

State-only imitation: the reference stays out of everything the agent sees or is cut by.
- observation: ``[q[2:], qd, l_ce]`` only (the release's base observation; no phase clock, no MuscleMimic goal:
  DN_IM_MIMIC=0, and the phase observation is disabled in the release);
- terminations: falls (root height, upright, divergence, non-finite) and the clip's end (a truncation, the
  episode's time limit); the release's reference-deviation ("desync") termination is off (``eval_mode``);
- reward: the release's tracking reward, used only as the evaluation metric (FOCUS trains on its own cost);
- reset: every episode starts on the clip's first frame (``reset: start``); ``reset: rsi`` keeps the release's
  reference-state init at a random phase (episodes then end at different lengths).

The clips derive from AMASS through MuscleMimic's retargets (licence: non-commercial research, no redistribution
of the data or of files derived from it). Clips and the demos made from them stay local and are mounted at run
time; nothing derived from them is put in this repository or in an image.
"""

import contextlib
import os
import pathlib

import numpy as np
import torch
from omegaconf import OmegaConf


def _apptainer_build_dirs():
    """Under Apptainer --containall (Baobab jobs) /tmp is a 64 MB tmpfs: nvcc crashes (segfault) building the engine's
    CUDA extension there. Send the build's temporary files to the run's source folder (/workspace, on the cluster's
    disk, not archived) and the compiled extensions to the job's per-image cache (/cache/warp, published to the shared
    cache at the end of the job, so later runs skip the build). Leaves explicit settings and other hosts alone."""
    if not os.path.exists("/.singularity.d"):
        return
    import tempfile

    if "TMPDIR" not in os.environ and os.access("/workspace", os.W_OK):
        os.makedirs("/workspace/.tmp", exist_ok=True)
        os.environ["TMPDIR"] = "/workspace/.tmp"
        tempfile.tempdir = None  # re-read TMPDIR
    if "TORCH_EXTENSIONS_DIR" not in os.environ:
        for d in ("/cache/warp/torch_extensions_dns", "/workspace/.torch_extensions"):
            parent = os.path.dirname(d)
            if os.path.isdir(parent) and os.access(parent, os.W_OK):
                os.makedirs(d, exist_ok=True)
                os.environ["TORCH_EXTENSIONS_DIR"] = d
                break


_apptainer_build_dirs()

_STATE = {"settings": None}


@contextlib.contextmanager
def _cwd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _apply_settings(task_toml, refs, out_dir, overrides):
    """The settings part of diffneusim_experiments.tasks.Task.run, without running its trainer (one task per process)."""
    if _STATE["settings"] is not None:
        return _STATE["settings"]
    from diffneusim import options as engine_options
    from diffneusim_experiments.settings_store import SETTINGS
    from diffneusim_experiments.tasks import Task

    task = Task.load(task_toml).with_settings(**{k: str(v) for k, v in overrides.items()})
    out_dir = pathlib.Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    refs = None if refs is None else str(pathlib.Path(refs).resolve())  # walking tasks take no clip
    settings, _ = task.resolved(out=out_dir, refs=refs, case=None, init=None)
    from mineral.envs import diffneusim_bodies

    diffneusim_bodies.resolve(settings)  # '@mineral/' paths (the arm bodies' mass files) in this checkout
    SETTINGS.update(settings)
    engine_options.set(**{k: v for k, v in settings.items() if k in engine_options.ENGINE_OPTIONS})
    _STATE["settings"] = settings
    return settings


# The release's one-clip settings this suite changes (the task file keeps the rest).
STATE_ONLY_OVERRIDES = {
    "DN_IM_MIMIC": "0",  # no MuscleMimic goal in the observation, no MuscleMimic deviation termination
    "DN_MIMIC_COMPILE": "0",  # compiles DN_IM_MIMIC's reward only
    "E0_ENV14_REW14": "0",  # the fused reward + obs node is the MuscleMimic path (it also ran the activation)
    "E0_ENV14_ACT14": "1",  # so the activation runs on the engine's op, per substep (as the release's scoring jobs)
    "E0_REW14_SKIP_ENV_ACT": "0",  # (the fused node's skip of the env's activation: one owner of the activation)
    "E0_P3": "0",  # the release trainer's captured actor window (not used by mineral)
    "E0_P4": "0",
    "E0_P4B": "0",
    "E0SPEED_LEVERS": "",
}


def _clip_steps(task, dt_ctrl, device):
    """Control steps from the clip's first frame to its end (the step at which clip_end is first true)."""
    ph = torch.zeros(1, device=device)
    k = 0
    while not bool(task.clip_end(ph, dt_ctrl)[0]):
        ph, _ = task.advance_phase(ph, dt_ctrl)
        k += 1
        assert k < 10**6, "the clip never ends"
    return k


def _box(shape, low, high):
    import gym

    return gym.spaces.Box(low=low, high=high, shape=shape, dtype=np.float32)


def make_envs(config):
    env_cfg = OmegaConf.to_container(config.task.env, resolve=True)
    num_envs = int(env_cfg.pop("numEnvs"))
    env_cfg.pop("env_name", None)  # a label for run names
    # set by the agents' protocol evaluation (agent._protocol_get_env), which runs under torch.no_grad: no effect here
    is_protocol_eval = "no_grad" in env_cfg or "render" in env_cfg
    for k in ("no_grad", "render", "stochastic_init"):
        env_cfg.pop(k, None)
    horizon = int(env_cfg.pop("horizon"))
    task_toml = env_cfg.pop("task_file")
    if bool(env_cfg.pop("walk", False)):
        return _make_walk_env(config, env_cfg, num_envs, horizon, task_toml)
    env_cfg.pop("keep_command", None)  # a walking-only key (task config default false)
    refs = env_cfg.pop("refs")
    reset = env_cfg.pop("reset", "start")
    eval_reset = env_cfg.pop("eval_reset", None)  # the protocol evaluation's reset (e.g. start, while training uses rsi)
    if is_protocol_eval and eval_reset not in (None, "null", "none"):
        reset = eval_reset
    time_obs = bool(env_cfg.pop("time_obs", False))
    overrides = {**STATE_ONLY_OVERRIDES, **{k: str(v) for k, v in (env_cfg.pop("settings", None) or {}).items()}}
    assert not env_cfg, f"unknown task.env keys {sorted(env_cfg)}"
    assert reset in ("start", "rsi"), reset
    assert os.path.exists(refs), f"the clip {refs} is not there (clips are mounted, never committed: AMASS licence)"

    from diffneusim_experiments._paths import LEARN_ROOT

    out_dir = pathlib.Path(config.get("logdir", "workdir")) / "diffneusim"
    task_toml = str(pathlib.Path(task_toml).resolve())
    settings = _apply_settings(task_toml, refs, out_dir, overrides)

    from diffneusim_experiments.env import env14
    from diffneusim_experiments.rl.gpu_fullbody_vec_env import GpuFullBodyVecEnv

    # the release's make_env (train/rl_algorithm_suite.py), its data paths relative to the package root
    with _cwd(LEARN_ROOT):
        env = GpuFullBodyVecEnv(
            num_envs=num_envs,
            device="cuda",
            episode_length=int(settings.get("DN_EPISODE", "30000")),
            seed=int(config.seed),
            stochastic_init=True,
            control_hz=float(settings.get("DN_CONTROL_HZ", "30")),
            substeps=int(settings.get("DN_SUBSTEPS", "20")),
        )
        assert env.imitation and env.imitation_task is not None, "the task file must set DN_IMITATION=1 and DN_REF"
        assert not env.imitation_task.IM_MIMIC
        e14 = env14.install_from_env(env, horizon)
        assert e14 is not None, "E0_ENGINE14=1 (the release's engine) is required"

    env.eval_mode = True  # its only effect here: no reference-deviation (desync) termination
    base_obs = (env.nq - 2) + env.nv + env.nm
    assert env.num_obs == base_obs, (env.num_obs, base_obs, "the observation must not carry reference blocks")
    env.time_obs = time_obs
    if time_obs:
        _add_time_obs(env)

    dt_ctrl = env.SUBSTEPS * env.dt
    clip_steps = _clip_steps(env.imitation_task, dt_ctrl, env.device)
    if reset == "start":
        _start_on_first_frame(env)
    # the clip's end is the episode's time limit: SHAC bootstraps V(s') when an episode reaches max_episode_length
    # (with reset: rsi, episodes started mid-clip end earlier and are then treated as terminations)
    env.max_episode_length = clip_steps
    env.episode_length = min(env.episode_length, clip_steps)
    env.clip_steps = clip_steps
    env.num_q_obs = env.nq - 2
    env.num_qd_obs = env.nv
    env.observation_space = _box((env.num_obs,), -np.inf, np.inf)
    env.action_space = _box((env.num_actions,), -1.0, 1.0)
    env.env_name = pathlib.Path(refs).stem
    print(
        f"[diffneusim] {num_envs} worlds, H {horizon}, obs {env.num_obs} (q {env.nq - 2}, qd {env.nv}, l_ce {env.nm}), "
        f"actions {env.num_actions}, clip {env.env_name}: {clip_steps} control steps at {1.0 / dt_ctrl:.0f} Hz, reset {reset}"
        f"{', time obs' if time_obs else ''}",
        flush=True,
    )
    obs = env.reset()
    assert obs.shape == (num_envs, env.num_obs), tuple(obs.shape)
    return env


# Walking (writer R45 (2)): the release's reference-free walking task (DN_TASKWALK, M290C body) as an imitation task. The
# imitators get no command and no mirror frame: DN_MIRROR_SYM off (the expert's canonical frame is a policy device), the
# commanded speed (fixed, TASKWALK_V_FIXED) dropped from the observation. Episodes start from the task's own starts
# (pose3_scone: SCONE's gait start, its mirror, a standing keyframe; not motion capture), end at a fall (the task's test)
# or after DN_EPISODE steps. The env's reward (the walking task reward) is only the evaluation metric.
# E0_ENV14_KINLATCH only feeds the mirror's heel-strike latch from the engine's contact (env14: env._mirror_down); with no
# mirror it has nothing to drive and env14 refuses it, so it goes with the mirror (the contact law, E0_ENV14_GROUND14, stays)
WALK_IMITATION_OVERRIDES = {"DN_MIRROR_SYM": "0", "E0_ENV14_KINLATCH": "0"}


def _make_walk_env(config, env_cfg, num_envs, horizon, task_toml):
    env_cfg.pop("refs", None)
    overrides = {**WALK_IMITATION_OVERRIDES, **{k: str(v) for k, v in (env_cfg.pop("settings", None) or {}).items()}}
    keep_command = bool(env_cfg.pop("keep_command", False))  # the expert's own observation (rollouts only)
    for k in ("reset", "eval_reset", "time_obs"):
        assert env_cfg.pop(k, None) in (None, "start", False), f"task.env.{k} is not used by the walking task"
    assert not env_cfg, f"unknown task.env keys {sorted(env_cfg)}"

    from diffneusim_experiments._paths import LEARN_ROOT

    out_dir = pathlib.Path(config.get("logdir", "workdir")) / "diffneusim"
    settings = _apply_settings(str(pathlib.Path(task_toml).resolve()), None, out_dir, overrides)
    from mineral.envs import diffneusim_bodies

    diffneusim_bodies.apply()  # after the settings (the body's build); the arm bodies' reward addresses, mirror maps, M356 law
    assert settings.get("DN_TASKWALK") == "1", "task_file must be a walking task (DN_TASKWALK=1)"

    from diffneusim_experiments.env import env14
    from diffneusim_experiments.rl.gpu_fullbody_vec_env import GpuFullBodyVecEnv

    with _cwd(LEARN_ROOT):
        env = GpuFullBodyVecEnv(
            num_envs=num_envs,
            device="cuda",
            episode_length=int(settings.get("DN_EPISODE", "1000")),
            seed=int(config.seed),
            stochastic_init=True,
            control_hz=float(settings.get("DN_CONTROL_HZ", "100")),
            substeps=int(settings.get("DN_SUBSTEPS", "5")),
        )
        assert env.taskwalk is not None and not env.imitation
        assert env.mirror is None or keep_command, "the imitation observation has no mirror frame"
        if horizon > 0:  # horizon 0: the caller installs the engine (after building the release's algorithm, as its scorer)
            e14 = env14.install_from_env(env, horizon)
            assert e14 is not None, "E0_ENGINE14=1 (the release's engine) is required"
    base_obs = (env.nq - 2) + env.nv + env.nm
    assert not getattr(env, "_tw_heading_on", False)
    assert env.num_obs == base_obs + 1, (env.num_obs, base_obs, "expected [q[2:], qd, l_ce, v_tgt]")
    if not keep_command:
        obs_fn = env._obs
        env._obs = lambda: obs_fn()[:, :base_obs]
        env.num_obs = base_obs
    env.num_q_obs, env.num_qd_obs = env.nq - 2, env.nv
    env.max_episode_length = env.episode_length
    env.observation_space = _box((env.num_obs,), -np.inf, np.inf)
    env.action_space = _box((env.num_actions,), -1.0, 1.0)
    env.env_name = "walk"
    print(f"[diffneusim] walking: {num_envs} worlds, H {horizon}, obs {env.num_obs} (q {env.nq - 2}, qd {env.nv}, "
          f"l_ce {env.nm}{', v_tgt' if keep_command else ''}), actions {env.num_actions}, episode {env.episode_length} steps at "
          f"{1.0 / (env.SUBSTEPS * env.dt):.0f} Hz", flush=True)
    obs = env.reset()
    assert obs.shape == (num_envs, env.num_obs), tuple(obs.shape)
    return env


def _add_time_obs(env):
    """time_obs: true appends the clip phase (the episode time over the clip's duration, 0 -> 1) as the last observation.

    A clock, not the reference: no state of the clip enters the observation. It makes the time of a non-periodic clip
    observable (e.g. when to start walking from a standstill), for an objective anchored in time
    (focus.loss_time_sigma). The release's own (sin, cos) phase clock is disabled in its code (phase_obs returns None).
    """
    obs_fn = env._obs

    def _obs():
        o = obs_fn()
        return torch.cat([o, env.phase.to(o.dtype)[:, None]], dim=1)

    env._obs = _obs
    env.num_obs += 1


def _start_on_first_frame(env):
    """reset: start, on the clip's first frame.

    The release's RSI draw is kept (the env's RNG stream is unchanged); the state is the clip's frame 0, exactly (the
    release's one-clip configs set DN_RSI_NO_NOISE, so their RSI starts exactly on the clip too).
    """
    task = env.imitation_task
    rsi = task.rsi

    def rsi_start(n, rng, stochastic):
        _, _, phi, cid = rsi(n, rng, stochastic)
        phi0 = torch.zeros_like(phi)
        prev, task.clip_id = task.clip_id, cid
        try:
            q0, qd0 = task.ref_at(phi0)
        finally:
            task.clip_id = prev
        return q0, qd0, phi0, cid

    task.rsi = rsi_start


def make_demos(env, path):
    """The clip's states at the control rate, in the env's observation layout: one trajectory of clip_steps states.

    l_ce is not in the clip: its block is the optimal fibre length (a placeholder) and the task's
    focus.loss_feature_dims leave it out of the imitation cost. No actions (zeros) and no rewards (zeros).
    """
    task = env.imitation_task
    dt_ctrl = env.SUBSTEPS * env.dt
    T = env.clip_steps
    ph = torch.zeros(1, device=env.device)
    qs, qds, phases = [], [], []
    for _ in range(T + 1):
        phases.append(ph[0].clone())
        q, qd = task.ref_at(ph)
        qs.append(q[:, 0])
        qds.append(qd[:, 0])
        ph, _ = task.advance_phase(ph, dt_ctrl)
    q = torch.stack(qs)  # [T+1, nq]
    qd = torch.stack(qds)
    lce = env.l_opt.view(1, -1).expand(T + 1, -1)
    states = torch.cat([q[:, 2:], qd, lce], dim=1).float()
    if getattr(env, "time_obs", False):  # the clock column (_add_time_obs): the phase of each frame
        states = torch.cat([states, torch.stack(phases)[:, None].to(states)], dim=1)
    assert states.shape[1] == env.num_obs
    demos = {
        "obs": {"obs": states[None, :-1].cpu()},  # keyed as the agents' observation dict (_convert_obs)
        "next_obs": {"obs": states[None, 1:].cpu()},
        "act": torch.zeros(1, T, env.num_actions),
        "done": torch.zeros(1, T),
        "rew": torch.zeros(1, T),
    }
    demos["done"][0, -1] = 1.0
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(demos, path)
    print(f"[diffneusim] demos {tuple(demos['obs']['obs'].shape)} -> {path} (local only: derived from AMASS)", flush=True)
    return demos
