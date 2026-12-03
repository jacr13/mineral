"""Rollouts of DFlex demonstrations and trained policies, as per-frame geometry for the renderers.

Two sources of motion, both turned into frames by the same code path so the clips are comparable:

* ``--source demo``   -- the recorded demonstrations. The stored observations are invertible to the simulator's
  *position* state (each DFlex env exposes ``observation_from_state``; we invert the joint_q part of it), and dflex
  runs forward kinematics on ``state_in.joint_q`` *before* integrating, so one step after writing joint_q gives the
  exact FK of the recorded pose -- no dynamics and no drift. The root translation along the ground is not part of the
  observation; it is recovered by integrating the root velocity that is (see ``integrate_root``), so a demonstration
  moves over the ground like a policy rollout instead of running on the spot.
* ``--source policy`` -- a trained actor from a run directory (``resolved_config.yaml`` + ``ckpt/final.pth``), rolled
  out in the evaluation env of the protocol (``Agent._protocol_get_env``: the task's standard settings,
  ``stochastic_init`` on, no method-specific changes) with the agent's own ``protocol_act``, i.e. the deterministic
  policy that the reported returns were measured with.

Several bodies can share one scene (``--bodies N --spacing S``): N envs of the same policy, or N demonstration
trajectories, each shifted sideways so they run side by side as in a vectorized simulation.

Rendering does not go through dflex's USD path, which would need a GL renderer. ``render3d.py`` draws the frames in
shaded 3D with three.js in headless Chromium; ``render_video`` below is the older flat 2D (matplotlib) side view.

Run from the repository root, for example::

    python -m mineral.render.render_rollout --source demo --env hopper \\
        --demos experts/demos/DFlex_hopper_demos128_return4812_len1000.pt --out hopper_expert.mp4
    python -m mineral.render.render_rollout --source policy --env hopper --logdir <run>/results \\
        --bodies 4 --out hopper_focus_multi.mp4
"""

import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------- geometry ----

GEO_SPHERE, GEO_BOX, GEO_CAPSULE, GEO_MESH = 0, 1, 2, 3

TASKS = ["hopper", "ant", "humanoid", "snu_humanoid", "cheetah", "cartpoleswingup"]


def _quat_rotate(q, v):
    """Rotate v by quaternion q, both as (..., 4)/(..., 3) numpy arrays.

    Same convention as dflex.util.quat_rotate (xyzw, Shepperd form).
    """
    axis = q[..., :3]
    w = q[..., 3:4]
    return (
        v * (2.0 * w * w - 1.0)
        + np.cross(axis, v) * w * 2.0
        + axis * np.sum(axis * v, axis=-1, keepdims=True) * 2.0
    )


def _quat_mul(a, b):
    ax, ay, az, aw = (a[..., i] for i in range(4))
    bx, by, bz, bw = (b[..., i] for i in range(4))
    return np.stack(
        (
            aw * bx + bw * ax + ay * bz - by * az,
            aw * by + bw * ay + az * bx - bz * ax,
            aw * bz + bw * az + ax * by - bx * ay,
            aw * bw - ax * bx - ay * by - az * bz,
        ),
        axis=-1,
    )


class Frame:
    """Geometry of one rendered frame, every body already in world space (lateral offsets applied).

    segs:    [(p0, p1, radius)]           capsules (p0 == p1: sphere)
    boxes:   [(centre, quat_xyzw, half)]  boxes (the cart-pole)
    muscles: [(points (k, 3), activation)] or None
    bones:   [(body, name, pos, quat)]    SNU bone-mesh placements, or None
    roots:   (n_bodies, 3) root positions, for the camera
    """

    __slots__ = ("segs", "boxes", "muscles", "bones", "roots")

    def __init__(self, segs, boxes=(), muscles=None, bones=None, roots=None):
        self.segs, self.boxes, self.muscles, self.bones = list(segs), list(boxes), muscles, bones
        self.roots = np.zeros((1, 3)) if roots is None else np.asarray(roots, dtype=float)

    # the 2D renderer and older callers unpack a frame as (segments, muscles)
    def __iter__(self):
        return iter((self.segs, self.muscles))

    def __getitem__(self, i):
        return (self.segs, self.muscles)[i]


class ShapeSet:
    """Static collision geometry of a dflex model, grouped per environment."""

    def __init__(self, model, num_envs):
        self.shape_body = model.shape_body.detach().cpu().numpy().astype(int)
        self.geo_type = model.shape_geo_type.detach().cpu().numpy().astype(int)
        self.geo_scale = model.shape_geo_scale.detach().cpu().numpy()
        self.xform = model.shape_transform.detach().cpu().numpy()
        self.link_count = int(model.link_count)
        self.num_envs = int(num_envs)
        self.links_per_env = self.link_count // self.num_envs
        # dflex packs every env into one model; shapes of env e are attached to links [e*L, (e+1)*L).
        self.keep_env = [
            np.where((self.shape_body >= e * self.links_per_env) & (self.shape_body < (e + 1) * self.links_per_env))[0]
            for e in range(self.num_envs)
        ]
        self.keep = self.keep_env[0]

    def _links(self, env):
        return range(env * self.links_per_env, (env + 1) * self.links_per_env)

    def skeleton_segments(self, body_X_sc, joint_parent, env=0, offset=None):
        """Link-tree segments for one env: each body origin joined to its parent.

        The SNU Humanoid's *collision* geometry is 11 coarse boxes dominated by two large torso blocks (its visual
        model in dflex is a mesh, drawn by ``snu_bones``), so collision silhouettes read as blobs. The link tree gives
        a legible stick figure for any model.
        """
        off = np.zeros(3) if offset is None else offset
        pos = body_X_sc[:, :3]
        lo, hi = env * self.links_per_env, (env + 1) * self.links_per_env
        segs = []
        for i in range(lo, hi):
            par = int(joint_parent[i])
            if par < lo or par >= hi:
                continue
            segs.append((pos[par] + off, pos[i] + off, 0.022))
        return segs

    def muscle_polylines(self, body_X_sc, muscle_start, muscle_links, muscle_points,
                         activation, strengths, env=0, offset=None):
        """World-space muscle paths with their activation level, for one env.

        Reproduces what ``SNUHumanoidEnv.render`` sends to the USD renderer -- each muscle is a polyline through its
        waypoints, transformed into world space by the link each waypoint is attached to, coloured by
        activation / strength (which equals the policy's action, since the env sets
        ``muscle_activation = action * muscle_strengths``). We draw it directly rather than via USD: the installed
        ``usd-core`` is authoring-only (no UsdImagingGL / usdrecord), so a USD stage could be written but not
        rasterised here.
        """
        off = np.zeros(3) if offset is None else offset
        lo, hi = env * self.links_per_env, (env + 1) * self.links_per_env
        out = []
        n = len(muscle_start) - 1
        for mi in range(n):
            a0, a1 = int(muscle_start[mi]), int(muscle_start[mi + 1])
            if a1 - a0 < 2:
                continue
            pts = []
            for w in range(a0, a1):
                link = int(muscle_links[w])
                if link < lo or link >= hi:
                    break
                bp, bq = body_X_sc[link, :3], body_X_sc[link, 3:]
                pts.append(bp + _quat_rotate(bq, muscle_points[w]) + off)
            if len(pts) >= 2:
                a = float(activation[mi]) / max(float(strengths[mi]), 1e-9)
                out.append((np.array(pts), a))
        return out

    def segments(self, body_X_sc, env=0, offset=None, boxes=None):
        """World-space capsule segments ``[(p0, p1, radius), ...]`` for one env.

        Boxes are appended to ``boxes`` as (centre, quat, half extents) when a list is given; otherwise they are drawn
        as a segment along their local x axis (the original approximation, kept for the 2D renderer).
        """
        off = np.zeros(3) if offset is None else offset
        out = []
        for s in self.keep_env[env]:
            b = self.shape_body[s]
            bp, bq = body_X_sc[b, :3], body_X_sc[b, 3:]
            sp, sq = self.xform[s, :3], self.xform[s, 3:]
            # world transform of the shape frame
            wp = bp + _quat_rotate(bq, sp) + off
            wq = _quat_mul(bq, sq)

            gt, gs = self.geo_type[s], self.geo_scale[s]
            if gt == GEO_CAPSULE:
                # USD capsules are +Z; dflex rotates them +90 deg about Y to get
                # the physics convention, so the capsule axis is local +X.
                half = np.array([gs[1], 0.0, 0.0])
                p0 = wp + _quat_rotate(wq, -half)
                p1 = wp + _quat_rotate(wq, half)
                out.append((p0, p1, float(gs[0])))
            elif gt == GEO_SPHERE:
                out.append((wp, wp, float(gs[0])))
            elif gt == GEO_BOX:
                if boxes is not None:
                    boxes.append((wp, wq, np.array(gs[:3], dtype=float)))
                else:
                    half = np.array([gs[0], 0.0, 0.0])
                    out.append((wp + _quat_rotate(wq, -half), wp + _quat_rotate(wq, half), float(gs[1])))
        return out


# -------------------------------------------------------------- environment ----


def _prepare_dflex():
    """dflex predates NumPy 2.0, which removed these aliases outright; restore them before dflex is imported rather
    than patching the third-party tree. dflex's env modules use legacy absolute imports (``from utils import
    load_utils``, ``from envs.dflex_env import ...``), so its package directory has to be on sys.path."""
    import sys

    for _old, _new in (("Inf", "inf"), ("NAN", "nan"), ("float_", "float64"), ("bool8", "bool_")):
        if not hasattr(np, _old) and hasattr(np, _new):
            setattr(np, _old, getattr(np, _new))

    import dflex

    root = os.path.dirname(dflex.__file__)
    if root not in sys.path:
        sys.path.insert(0, root)


def env_config(env_name, num_envs, device="cpu", seed=0, run_cfg=None):
    """The evaluation env of the protocol (``Agent._protocol_get_env``), with ``num_envs`` bodies.

    From a run's resolved config when given (method-specific changes undone: ``early_termination`` removed), else
    the task's standard settings. ``stochastic_init`` is on as in training and evaluation: every DFlex task sets it,
    and the expert demonstrations were collected from randomised initial states.
    """
    from omegaconf import OmegaConf

    if run_cfg is not None:
        cfg = OmegaConf.create(OmegaConf.to_container(run_cfg, resolve=True))
        OmegaConf.set_struct(cfg, False)
        env = cfg.task.env
        for k in ("early_termination", "+early_termination"):
            if k in env:
                del env[k]
    else:
        cfg = OmegaConf.create({"task": {"name": "DFlex", "suite": "dflex",
                                         "env": {"env_name": env_name, "no_env_offset": True}}, "seed": 0})
        env = cfg.task.env
    env.numEnvs = int(num_envs)
    env.no_grad = True
    env.render = False
    env.stochastic_init = True
    cfg.sim_device = device
    cfg.seed = int(seed)
    return cfg


def make_env(env_name, num_envs, device="cpu", seed=0, run_cfg=None):
    """DFlex env built by mineral's own builder (``mineral.envs.dflex.make_envs``)."""
    _prepare_dflex()
    from mineral.envs.dflex import make_envs

    cfg = env_config(env_name, num_envs, device, seed, run_cfg)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed % (2**32))
    return make_envs(cfg)


def lateral_offsets(env, n_bodies, spacing):
    """Per-env world offset (n, 3) that puts the bodies side by side along z, centred on z = 0.

    Envs built with an env offset (``no_env_offset: false``) already sit ``env_dist`` apart; that offset is removed
    first so ``spacing`` alone sets the gap.
    """
    off = np.zeros((n_bodies, 3))
    sp = getattr(env, "start_pos", None)
    base_z = np.zeros(n_bodies)
    if torch.is_tensor(sp) and sp.ndim == 2 and sp.shape[1] == 3:
        base_z = sp[:n_bodies, 2].detach().cpu().numpy()
    elif getattr(env, "env_dist", 0.0):  # cart-pole: env i is built at z = i * env_dist
        base_z = np.arange(n_bodies) * float(env.env_dist)
    off[:, 2] = (np.arange(n_bodies) - 0.5 * (n_bodies - 1)) * spacing - base_z
    return off


def _emit(shapes, env, style, n_bodies, offsets, bones=None):
    """One Frame for the first ``n_bodies`` envs."""
    bx = env.state.body_X_sc.detach().cpu().numpy()
    m = env.model
    parent = m.joint_parent.detach().cpu().numpy() if style in ("skeleton", "muscles") else None
    segs, boxes, muscles, bone_pl = [], [], None, None
    if style == "muscles" or bones is not None:
        muscles = [] if style == "muscles" else None
    if style == "muscles":
        ms = (m.muscle_start.detach().cpu().numpy(), m.muscle_links.detach().cpu().numpy(),
              m.muscle_points.detach().cpu().numpy(), m.muscle_activation.detach().cpu().numpy(),
              env.muscle_strengths.detach().cpu().numpy())
    if bones is not None:
        from . import snu_bones

        bone_pl = []
    roots = np.zeros((n_bodies, 3))
    for e in range(n_bodies):
        off = offsets[e]
        roots[e] = bx[e * shapes.links_per_env, :3] + off
        if bones is not None:
            bone_pl += [(e, name, (np.asarray(p) + off).tolist(), q)
                        for name, p, q in snu_bones.bone_pose(bones, bx, link_offset=e * shapes.links_per_env)]
            if style == "muscles":
                muscles += shapes.muscle_polylines(bx, *ms, env=e, offset=off)
            continue
        if style == "muscles":
            muscles += shapes.muscle_polylines(bx, *ms, env=e, offset=off)
            segs += shapes.skeleton_segments(bx, parent, env=e, offset=off)
        elif style == "skeleton":
            segs += shapes.skeleton_segments(bx, parent, env=e, offset=off)
        else:
            segs += shapes.segments(bx, env=e, offset=off, boxes=boxes)
    return Frame(segs, boxes, muscles, bone_pl, roots)


# ------------------------------------------------------------ demonstrations ----

# joint_q slice <- observation slice, per env. Taken from each env's own set_state_act / observation_from_state in
# dflex; only positions are needed for kinematics, so the velocity rows of those methods are deliberately omitted.
#   (joint_q destination slice, observation source slice)
JOINT_Q_FROM_OBS = {
    # hopper.py   obs = [joint_q[1:], joint_qd]      joint_q[1:6] = obs[0:5]
    "hopper": [((1, 6), (0, 5))],
    # cheetah.py  obs = [joint_q[1:], joint_qd]      joint_q[1:9] = obs[0:8]
    "cheetah": [((1, 9), (0, 8))],
    # ant.py      joint_q[1] = obs[0]; [3:7] = obs[1:5]; [7:] = obs[11:19]
    "ant": [((1, 2), (0, 1)), ((3, 7), (1, 5)), ((7, None), (11, 19))],
    # humanoid.py joint_q[1:2] = obs[0:1]; [3:7] = obs[1:5]; [7:] = obs[11:32]
    "humanoid": [((1, 2), (0, 1)), ((3, 7), (1, 5)), ((7, None), (11, 32))],
    # snu_humanoid.py observation_from_state: [7:] -> obs[11:33]
    "snu_humanoid": [((1, 2), (0, 1)), ((3, 7), (1, 5)), ((7, None), (11, 33))],
    # cartpole_swing_up.py  obs = [x, xdot, sin(th), cos(th), th_dot]; joint_q = [x, theta]. theta is recovered as
    # atan2(obs[2], obs[3]) and is handled specially in set_joint_q_from_obs.
    "cartpoleswingup": [((0, 1), (0, 1))],
}

# Root translation that the observation leaves out, and the observation entries holding its velocity:
#   {joint_q index: obs index of its time derivative}. Planar models observe joint_qd in full, so the forward
# velocity is joint_qd[0]; the 3D models observe the world-frame velocity of the torso origin (obs[5:8], converted
# from the twist in calculateObservations), whose x and z components move joint_q[0] and joint_q[2].
ROOT_VEL_FROM_OBS = {
    "hopper": {0: 5},
    "cheetah": {0: 8},
    "ant": {0: 5, 2: 7},
    "humanoid": {0: 5, 2: 7},
    "snu_humanoid": {0: 5, 2: 7},
    "cartpoleswingup": {},
}

# joint_q slice of the root quaternion (free-joint models)
ROOT_QUAT = {"ant": (3, 7), "humanoid": (3, 7), "snu_humanoid": (3, 7)}

DT = 1.0 / 60.0  # every DFlex env steps at 60 Hz (self.dt); the demonstrations hold one observation per step


def integrate_root(obs, env_name, dt=DT):
    """(n, T, obs) observations -> {joint_q index: (n, T) root coordinate}, trapezoidal integration from 0."""
    out = {}
    for qi, oi in ROOT_VEL_FROM_OBS[env_name].items():
        v = obs[..., oi].double()
        x = torch.zeros_like(v)
        x[:, 1:] = torch.cumsum(0.5 * (v[:, 1:] + v[:, :-1]) * dt, dim=1)
        out[qi] = x.to(obs.dtype)
    return out


def set_joint_q_from_obs(env, obs, env_name, root=None):
    """Write the position part of the simulator state from an observation.

    The whole state is zeroed first. Only some joint_q entries are determined by the observation (horizontal
    translation is not), so leaving the rest from the previous step lets the integrator's own divergence accumulate
    across frames -- on Ant that reached NaN and the panel rendered empty. Zeroing makes each frame depend only on its
    own observation (and on ``root``, the integrated root translation, when given).
    """
    jq = env.state.joint_q.view(env.num_envs, -1)
    jqd = env.state.joint_qd.view(env.num_envs, -1)
    jq.zero_()
    jqd.zero_()
    if env_name == "cartpoleswingup":
        # obs stores the pole angle as (sin, cos), so invert it rather than copying a slice.
        jq[:, 0] = obs[:, 0]
        jq[:, 1] = torch.atan2(obs[:, 2], obs[:, 3])
        return
    for (d0, d1), (s0, s1) in JOINT_Q_FROM_OBS[env_name]:
        tgt_w = jq[:, slice(d0, d1)].shape[1]
        val = obs[:, slice(s0, s1)]
        n = min(tgt_w, val.shape[1])
        jq[:, d0 : d0 + n] = val[:, :n]
    if env_name in ROOT_QUAT:
        # The root orientation is observed as a quaternion. FK with a non-unit quaternion scales the whole body
        # (quat_rotate multiplies by |q|^2), which noisy demonstrations would otherwise show as a growing or
        # shrinking body; normalise it as the simulator's own integration keeps it (a no-op on clean data).
        q0, q1 = ROOT_QUAT[env_name]
        q = jq[:, q0:q1]
        jq[:, q0:q1] = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    for qi, x in (root or {}).items():
        jq[:, qi] = x


def load_demos(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    obs = d["obs"]["obs"] if isinstance(d["obs"], dict) else d["obs"]
    lengths = d["lengths"] if "lengths" in d else torch.full((obs.shape[0],), obs.shape[1])
    return obs.float(), d.get("act"), lengths


def frames_from_demo(env, env_name, demos_path, n_steps, traj=0, device="cpu", style="capsule",
                     n_bodies=1, spacing=2.0, stride=1, bones=None, move_root=True, root_demos=None):
    """Kinematic replay of demonstration trajectories ``traj .. traj + n_bodies - 1`` (one per body).

    ``root_demos``: take the integrated root translation from these demonstrations instead (the clean file a noisy
    copy was made from: the translation is not observed, so the noise added to the observations should not move the
    body over the ground; integrating noisy velocities would add a random walk that is not in the data).
    """
    obs, acts, lengths = load_demos(demos_path)
    trajs = list(range(traj, traj + n_bodies))
    if trajs[-1] >= obs.shape[0]:
        raise ValueError(f"{demos_path} holds {obs.shape[0]} trajectories; asked for {trajs}")
    n = min([n_steps] + [int(lengths[i]) for i in trajs])
    o = obs[trajs, :n].to(device)
    a = None if acts is None else acts[trajs, :n].float().to(device)
    root = {}
    if move_root:
        ro = o if root_demos is None else load_demos(root_demos)[0][trajs, :n].to(device)
        root = integrate_root(ro, env_name)
    shapes = ShapeSet(env.model, env.num_envs)
    offsets = lateral_offsets(env, n_bodies, spacing)

    env.reset()
    zero_act = torch.zeros(env.num_envs, env.num_actions, device=device)
    out = []

    def pad(x):  # n_bodies rows -> num_envs rows (extra envs repeat the last body and are not drawn)
        return torch.cat([x, x[-1:].expand(env.num_envs - x.shape[0], *x.shape[1:])]) if x.shape[0] < env.num_envs else x

    with torch.no_grad():
        for t in range(n):
            set_joint_q_from_obs(env, pad(o[:, t]), env_name, {k: pad(v[:, t]) for k, v in root.items()})
            # Muscle colour is activation/strength, and the env sets muscle_activation = action * strengths -- so
            # the recorded expert action gives the demo panel faithful activations too.
            act = zero_act if a is None else pad(a[:, t])
            # FK runs on state_in.joint_q before integration, so after this step body_X_sc is exactly the FK of the
            # pose we just wrote.
            env.step(act)
            if t % stride == 0:
                out.append(_emit(shapes, env, style, n_bodies, offsets, bones))
    info = {"trajectories": trajs, "steps": n, "demo_return": None}
    d = torch.load(demos_path, map_location="cpu", weights_only=False)
    if "rew" in d:
        info["demo_return"] = [float(d["rew"][i, : int(lengths[i])].sum()) for i in trajs]
    return out, shapes, info


# ---------------------------------------------------------------- policies ----


class _Shell:
    """Stands in for ``self`` when calling an agent's own ``protocol_act``/``get_actions`` on a loaded network."""


def _rms(obs_space, net_cfg, rms_config):
    import re

    import torch.nn as nn

    from mineral.common import normalizers

    if not net_cfg.get("normalize_input", False):
        return None
    keys = re.compile(net_cfg.get("obs_rms_keys", ""))
    rms = {k: (normalizers.RunningMeanStd(v, **rms_config) if re.match(keys, k) else normalizers.Identity())
           for k, v in obs_space.items()}
    return nn.ModuleDict(rms)


def load_policy(logdir, env, device="cpu", ckpt_name="final.pth"):
    """Rebuild a run's policy and return ``act(obs) -> actions`` (deterministic) plus provenance.

    Networks are constructed exactly as each agent family's ``__init__`` does, from the run's resolved config, the
    checkpoint's state dicts are loaded, and the action is computed by the agent class's own ``protocol_act``
    (the method the evaluation protocol calls): FOCUS / ILD / SHAC (diffrl Actor), LWAIL / DDPG, OPOLO / DAC / PWIL /
    SAC, GAIfO / GAIL / MAAD / PPO (ActorCritic) and BC / BCO (ClonedPolicy).
    """
    from omegaconf import OmegaConf

    from mineral import agents, nets
    from mineral.agents.ddpg.ddpg import DDPG
    from mineral.agents.diffrl.shac import SHAC
    from mineral.agents.il.bc import BC, ClonedPolicy
    from mineral.agents.ppo.ppo import PPO
    from mineral.agents.sac.sac import SAC

    logdir = Path(logdir)
    cfg = OmegaConf.load(logdir / "resolved_config.yaml")
    ckpt = logdir / "ckpt" / ckpt_name
    sd = torch.load(ckpt, map_location=device, weights_only=False)
    Cls = getattr(agents, cfg.agent.algo)
    net = OmegaConf.to_container(cfg.agent.network, resolve=True)
    obs_space = {"obs": (env.num_obs,)}
    act_dim = env.num_actions
    a = _Shell()
    a.network_config = OmegaConf.create(net)
    a.normalize_input = bool(net.get("normalize_input", False))
    a.device = device
    if net.get("encoder") is not None:
        raise NotImplementedError(f"{logdir}: encoder={net['encoder']}; only state-input runs are supported")
    lam = nets.Lambda(lambda x: x["obs"])

    if issubclass(Cls, SHAC):
        from mineral.agents.diffrl import models

        a.tanh_clamp = bool(net.get("tanh_clamp", False))
        if a.tanh_clamp:  # legacy
            rms_config = {"eps": 1e-5, "correction": 0, "initial_count": 1e-4, "dtype": torch.float32}
        else:
            rms_config = {"eps": 1e-5, "initial_count": 1, "dtype": torch.float64}
        a.obs_rms = _rms(obs_space, net, rms_config)
        a.actor_encoder = lam
        a.actor_detach_z = bool(cfg.agent.get("shac", {}).get("actor_detach_z", False))
        a.actor = getattr(models, net["actor"])(env.num_obs, act_dim, **(net.get("actor_kwargs") or {}))
        family, mods = "shac", {"actor": a.actor}
    elif issubclass(Cls, DDPG):
        from mineral.agents.ddpg import models

        a.obs_rms = _rms(obs_space, net, {"eps": 1e-4, "with_clamp": True, "initial_count": "eps"})
        a.actor = getattr(models, net["actor"])(env.num_obs, act_dim, **(net.get("actor_kwargs") or {}))
        a.ddpg_config = cfg.agent.ddpg
        family, mods = "ddpg", {"actor": a.actor}
    elif issubclass(Cls, SAC):
        from mineral.agents.ddpg import models  # SAC builds its actor from the DDPG models module

        a.obs_rms = _rms(obs_space, net, {"eps": 1e-4, "with_clamp": True, "initial_count": "eps"})
        a.encoder = lam
        a.actor = getattr(models, net["actor"])(env.num_obs, act_dim, **(net.get("actor_kwargs") or {}))
        family, mods = "sac", {"actor": a.actor}
    elif issubclass(Cls, PPO):
        from mineral.agents.ppo import models

        a.obs_rms = _rms(obs_space, net, {"eps": 1e-5, "with_clamp": True, "initial_count": 1, "dtype": torch.float64})
        a.normalize_value = bool(net.get("normalize_value", False))
        Model = getattr(models, net.get("actor_critic", "ActorCritic"))
        a.model = Model(obs_space, act_dim, encoder=None, encoder_kwargs=None, **(net.get("actor_critic_kwargs") or {}))
        family, mods = "ppo", {"model": a.model}
    elif issubclass(Cls, BC):
        import re

        a.obs_keys = sorted(k for k in obs_space if re.match(cfg.agent.bc.get("obs_keys", "^obs$"), k))
        p = sd["policy"]
        a.policy = ClonedPolicy(env.num_obs, act_dim, p["mean"], p["std"], net.get("units", [256, 256]))
        family, mods = "bc", {"policy": a.policy}
    else:
        raise NotImplementedError(f"{cfg.agent.algo}: no protocol_act builder for this agent family")

    for k, m in mods.items():
        m.load_state_dict(sd[k])
        m.to(device).eval()
    if getattr(a, "obs_rms", None) is not None:
        a.obs_rms.load_state_dict(sd["obs_rms"])
        a.obs_rms.to(device)

    def act(obs):
        with torch.no_grad():
            out = Cls.protocol_act(a, {"obs": obs}, sample=False)
        return torch.as_tensor(out, device=device).clamp(-1.0, 1.0)  # as Agent.protocol_evaluate

    # get_actions / model_act / vec are looked up on the class, so bind them to the shell
    for name in ("get_actions", "model_act", "vec"):
        if hasattr(Cls, name):
            setattr(a, name, getattr(Cls, name).__get__(a))
    info = {"algo": str(cfg.agent.algo), "family": family, "checkpoint": str(ckpt),
            "commit": str(cfg.get("git_commit", "")), "seed": int(cfg.seed), "run_cfg": cfg}
    return act, info


def frames_from_policy(env, logdir, n_steps, device="cpu", style="capsule", n_bodies=1, spacing=2.0,
                       stride=1, bones=None, act=None, info=None):
    """Roll out a trained policy (deterministic ``protocol_act``) in ``env``; the first ``n_bodies`` envs are drawn.

    Returns (frames, shapes, info) with the per-env returns and resets of the rollout in ``info``.
    """
    if act is None:
        act, info = load_policy(logdir, env, device)
    shapes = ShapeSet(env.model, env.num_envs)
    offsets = lateral_offsets(env, n_bodies, spacing)
    obs = env.reset()
    ret = torch.zeros(env.num_envs)
    dones = torch.zeros(env.num_envs, dtype=torch.long)
    out = []
    with torch.no_grad():
        for t in range(n_steps):
            obs, rew, done, _ = env.step(act(obs))
            ret += rew.detach().cpu().float().view(-1)
            dones += done.detach().cpu().long().view(-1)
            if not torch.isfinite(obs).all():
                print(f"WARNING: non-finite observation at step {t}")
            if t % stride == 0:
                out.append(_emit(shapes, env, style, n_bodies, offsets, bones))
    info = dict(info or {})
    info.update(returns=ret.tolist(), resets=dones.tolist(), steps=n_steps)
    return out, shapes, info


# ---------------------------------------------------------------- drawing ----


def render_video(frame_sets, labels, out_path, fps=30, track=True, dpi=100):
    """Flat 2D side view (matplotlib). frame_sets: list of per-source lists of frames."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import imageio.v2 as imageio
    import matplotlib.pyplot as plt

    n_src = len(frame_sets)
    n = min(len(f) for f in frame_sets)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)

    colors = ["#2B6CB0", "#479A5F", "#A0522D"]

    # One shared frame for every panel and timestep, so the two motions are
    # drawn at the same scale and a size difference on screen is a real one.
    all_y, all_r = [], []
    for fs in frame_sets:
        for fr in fs[:n]:
            for s0, s1, r in fr[0]:
                all_y += [s0[1], s1[1]]
                all_r.append(r)
    pad = (max(all_r) if all_r else 0.05) * 2.0
    y_hi = (max(all_y) + pad) if all_y else 2.0

    # Half-width from the real horizontal extent about the tracked centre, not a
    # guess from height: a wide low model (Ant) otherwise has its legs clipped.
    half_x = 0.0
    for fs in frame_sets:
        for fr in fs[:n]:
            segs, muscles = fr
            xs = [p[0] for s0, s1, _ in segs for p in (s0, s1)]
            if muscles:
                xs += [float(v) for pl, _ in muscles for v in pl[:, 0]]
            if not xs:
                continue
            cx_f = float(np.mean([p[0] for s0, s1, _ in segs for p in (s0, s1)])) if segs else 0.0
            half_x = max(half_x, max(abs(x - cx_f) for x in xs))
    half_w = max(0.6, half_x + pad)

    writer = imageio.get_writer(out_path, fps=fps, macro_block_size=1)
    try:
        for t in range(n):
            fig, axes = plt.subplots(1, n_src, figsize=(4.4 * n_src, 4.4), dpi=dpi, squeeze=False)
            for k in range(n_src):
                ax = axes[0][k]
                segs, muscles = frame_sets[k][t]
                xs = [p[0] for s in segs for p in (s[0], s[1])]
                cx = float(np.mean(xs)) if track and xs else 0.0
                # Draw each capsule as its true 2D silhouette in data
                # coordinates -- a quad between the endpoints plus a circular
                # cap at each end. Line width in points would not scale with
                # the axes, which turns thick-limbed models into blobs.
                base = np.array(matplotlib.colors.to_rgb(colors[k % len(colors)]))
                zs = [0.5 * (s0[2] + s1[2]) for s0, s1, _ in segs] or [0.0]
                z_lo, z_hi = min(zs), max(zs)
                order = np.argsort(zs)  # far limbs first
                for rank, si in enumerate(order):
                    p0, p1, r = segs[si]
                    # shade by depth so overlapping limbs stay readable
                    f = 0.0 if z_hi - z_lo < 1e-6 else (zs[si] - z_lo) / (z_hi - z_lo)
                    col = tuple(base + (1.0 - base) * (0.45 * (1.0 - f)))
                    a0 = np.array([p0[0] - cx, p0[1]])
                    a1 = np.array([p1[0] - cx, p1[1]])
                    d = a1 - a0
                    ln = float(np.hypot(*d))
                    edge = tuple(base * 0.55)
                    # Outline every capsule: on models with thick torsos (the
                    # SNU Humanoid especially) flat fills merge into a blob and
                    # the limbs become invisible.
                    if ln > 1e-9:
                        nrm = np.array([-d[1], d[0]]) / ln * r
                        quad = np.array([a0 + nrm, a1 + nrm, a1 - nrm, a0 - nrm])
                        ax.add_patch(plt.Polygon(quad, closed=True, facecolor=col,
                                                 edgecolor="none", alpha=0.85,
                                                 zorder=2 + rank))
                    for cpt in (a0, a1):
                        ax.add_patch(plt.Circle(cpt, r, facecolor=col, edgecolor="none",
                                                alpha=0.85, zorder=2 + rank))
                    # stroke the silhouette on top of the fills
                    if ln > 1e-9:
                        ang = math.degrees(math.atan2(d[1], d[0]))
                        for cpt, th1, th2 in ((a0, ang + 90, ang + 270), (a1, ang - 90, ang + 90)):
                            ax.add_patch(matplotlib.patches.Arc(
                                cpt, 2 * r, 2 * r, theta1=th1, theta2=th2,
                                edgecolor=edge, lw=0.9, zorder=2 + rank + 0.5))
                        for sgn in (1, -1):
                            off = np.array([-d[1], d[0]]) / ln * r * sgn
                            ax.plot([a0[0] + off[0], a1[0] + off[0]],
                                    [a0[1] + off[1], a1[1] + off[1]],
                                    color=edge, lw=0.9, zorder=2 + rank + 0.5)
                    else:
                        ax.add_patch(plt.Circle(cpt, r, facecolor="none",
                                                edgecolor=edge, lw=0.9, zorder=2 + rank + 0.5))
                if muscles:
                    # One polyline per muscle, coloured by activation. Low
                    # activation stays pale so the active ones stand out --
                    # the point of the figure is which muscles are firing.
                    mz = [float(np.mean(pl[:, 2])) for pl, _ in muscles] or [0.0]
                    z_lo_m, z_hi_m = min(mz), max(mz)
                    for mi, (pl, a) in enumerate(muscles):
                        # activation / strength is the raw action in [-1, 1];
                        # dflex's own renderer feeds it straight to a colour
                        # channel, so clipping at 0 matches it. Only ~16 % of
                        # expert activations exceed 0.9 and ~56 % sit below 0.1,
                        # so the inactive end has to be genuinely pale or the
                        # figure reads as uniformly red.
                        a = float(np.clip(a, 0.0, 1.0))
                        depth = 0.0 if z_hi_m - z_lo_m < 1e-6 else (mz[mi] - z_lo_m) / (z_hi_m - z_lo_m)
                        lo_c = np.array([0.86, 0.86, 0.89])   # inactive: light grey
                        hi_c = np.array([0.79, 0.00, 0.10])   # fully active: crimson
                        col = lo_c + (hi_c - lo_c) * a
                        col = tuple(col + (1.0 - col) * 0.35 * (1.0 - depth))
                        ax.plot(pl[:, 0] - cx, pl[:, 1], color=col,
                                lw=0.5 + 2.2 * a, alpha=0.16 + 0.78 * a,
                                solid_capstyle="round", zorder=40 + int(20 * a))
                ax.fill_between([-half_w, half_w], -0.2, 0.0, color="#E8E8E8", zorder=0)
                ax.axhline(0.0, color="#9A9A9A", lw=1.2, zorder=1)
                ax.set_xlim(-half_w, half_w)
                ax.set_ylim(-0.2, y_hi)
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                ax.set_title(labels[k], fontsize=11)
            if any(fs[t][1] for fs in frame_sets):
                fig.text(0.01, 0.015, "muscle activation: low → high",
                         fontsize=7, color="#8A8A8A", ha="left")
            fig.text(0.99, 0.015, f"t = {t}", fontsize=8, color="#666666", ha="right")
            fig.tight_layout(rect=(0, 0.03, 1, 1))
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[..., :3]
            writer.append_data(buf)
            plt.close(fig)
    finally:
        writer.close()
    print(f"wrote {out_path}  ({n} frames, {n_src} panel(s))")


# ------------------------------------------------------------------- main ----


def main():
    ap = argparse.ArgumentParser(description="2D (matplotlib) rollout video; see render3d for the shaded 3D view.")
    ap.add_argument("--env", required=True, choices=TASKS)
    ap.add_argument("--source", choices=["demo", "policy"], default="demo")
    ap.add_argument("--side-by-side", action="store_true", help="render demo and policy in one video")
    ap.add_argument("--demos", default=None)
    ap.add_argument("--logdir", default=None, help="run results folder (resolved_config.yaml, ckpt/final.pth)")
    ap.add_argument("--traj", type=int, default=0)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--label", default=None)
    ap.add_argument("--style", choices=["auto", "capsule", "skeleton", "muscles"], default="auto",
                    help="auto: capsules, muscles for SNU Humanoid, link skeleton for Humanoid")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    style = args.style
    if style == "auto":
        style = {"snu_humanoid": "muscles", "humanoid": "skeleton"}.get(args.env, "capsule")
    sets, labels = [], []

    if args.side_by_side or args.source == "demo":
        if not args.demos:
            raise SystemExit("--demos is required for the demo source")
        env = make_env(args.env, 1, args.device)
        f, _, _ = frames_from_demo(env, args.env, args.demos, args.frames, args.traj, args.device, style=style)
        sets.append(f)
        labels.append("Expert demonstration")
        del env

    if args.side_by_side or args.source == "policy":
        if not args.logdir:
            raise SystemExit("--logdir is required for the policy source")
        from omegaconf import OmegaConf

        run_cfg = OmegaConf.load(Path(args.logdir) / "resolved_config.yaml")
        env = make_env(args.env, 1, args.device, seed=int(run_cfg.seed) + 12345, run_cfg=run_cfg)
        f, _, info = frames_from_policy(env, args.logdir, args.frames, args.device, style=style)
        sets.append(f)
        labels.append(args.label or info["algo"])
        del env

    render_video(sets, labels, args.out, fps=args.fps)


if __name__ == "__main__":
    main()
