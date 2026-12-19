"""The DiffNeuSim walking task on the release's three Millard bodies (Joao, 18 Dec: results on the 290-, 356- and
416-muscle bodies).

The release's walking settings (walk_x016p1_s4) are written for the armless M290C-SRC body. Three of its inputs are per
body, and the release ships them for some bodies only:
  - the walking reward's joint addresses (task_walk_reward._DOF_MAPS, keyed by nq): nq 26 (M290) and 40 (M356) are
    there; M416C-SRC (nq 80) is added here, read off the body file the way the shipped entries are (the method
    reproduces the release's nq 26 and 40 entries exactly: scripts/focus/dns_mirror_maps.py --check);
  - the sagittal mirror maps (data/mirror/<body>.npz), used by the release's walking trainer (DN_MIRROR_SYM) and its
    reset-time left/right swap: shipped for M290C-SRC and for G356-SRC (the Geyer twin of M356C-SRC, same joints and
    muscles); M356C-SRC and M416C-SRC maps are built by rule (names right <-> left, rotation axes reflected) by
    scripts/focus/dns_mirror_maps.py, which reproduces both shipped maps exactly, and gated on the simulator
    (mirror(step(s, a)) == step(mirror(s), mirror(a)), mode=gate of dns_walk.py);
  - the muscle masses of the metabolic term: M290 takes its Geyer twin's masses with Wang's leg-volume factors
    (TASKWALK_MILLARD_MASS_DNMODEL, TASKWALK_WANG_MASS_FILE, both built for the armless body). The arm bodies take their
    own Geyer twins (G356-SRC, G416), whose 290 shared muscles have exactly the armless twin's masses, and the same 80 leg
    factors (bodies/wang_mass_volume_<twin>.json: the release's file with its model name changed): the legs and trunk
    weigh what they weigh on M290, the arms add their own muscles.
The engine build the release registers for M356C-SRC (a944653edd64) was derived from its Geyer twin G356-SRC, and env14's
foot-contact setup (E0_ENV14_GROUND14 / KINLATCH, on in walking, which the release never ran on this body) refuses a law
whose source file is not the env's body. The two bodies' kinematics (every body's name, joint, axis, position, orientation
and mass) are identical (checked by dns_mirror_maps.py), and the engine already runs M356C-SRC on this law; apply() lets
that one pairing through (the check stays for every other body and law).
The trainer runs its eager loop (impl.eager, no captured window and no reset pool): the captured window reads the reset
clip, which the keyframe start does not have; the release gates the two loops bitwise.
The start state is the body's standing keyframe (D16_TW_RESET=keyframe) on all three bodies: the release's three walking
starts (pose3_scone) are stored in the armless body's coordinates.

apply() installs the table entry and the mirror maps' folder; it is idempotent and changes nothing for a body the
release already covers. resolve() turns '@mineral/...' setting values into paths in this checkout.
"""

import importlib.abc
import importlib.util
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
HERE = REPO / "mineral" / "cfgs" / "diffneusim" / "bodies"

# body -> (dnmodel, build tag, Geyer twin for the masses); from the release's diffneusim/models/BODIES.toml
BODIES = {
    "M290C-SRC": ("fullbody_contact_spinecoupled_armless_ball_lspine_millard_stickspin_wrapvia_mtp60k25_trunkfix_toepair_n1_src",
                  "8989b60e4486_mmfloor_rampsb3l_n6t12",
                  "fullbody_contact_spinecoupled_armless_ball_lspine_osimeq_stickspin_wrapvia_mtp60k25_trunkfix_calf2_pe_toepair_flsrc_axfixlegs01"),
    "M356C-SRC": ("fullbody_contact_spinecoupled_fusedhand_ball_lspine_girdle_millard_stickspin_wrapvia_mtp60k25_trunkfix_toepair_n1_src",
                  "a944653edd64_mmfloor_rampsb3l_n6t12",
                  "fullbody_contact_spinecoupled_fusedhand_ball_lspine_girdle_osimeq_stickspin_wrapvia_mtp60k25_trunkfix_calf2_pe_toepair_flsrc_n1"),
    "M416C-SRC": ("fullbody_contact_spinecoupled_ball_lspine_girdle_millard_stickspin_wrapvia_mtp60k25_trunkfix_toepair_n1_src",
                  "a1e8b196b2cd_mmfloor_rampsb3l_n6t12",
                  "fullbody_contact_spinecoupled_ball_lspine_girdle_osimeq_stickspin_wrapvia_mtp60k25_trunkfix_calf2_pe_toepair_flsrc_n1"),
}

# M416C-SRC's walking-reward addresses, read off the body file (hip_flexion_r/l: ball at q 64 / 72, knee_angle_r/l at
# 68 / 76; lumbar5 flex_extension at 7 and the head body 24 as on every full body; the legs are M290's, knee_sign +1)
DOF_MAP_416 = dict(name="ball_girdle_hands", lumbar_flex=7, hip_r=64, knee_r=68, hip_l=72, knee_l=76, head_body=24,
                   knee_sign=+1.0)

_DONE = {}


def mirror_dir():
    """A folder laid out as the release's LEARN_ROOT/data/mirror, holding its shipped maps (links) and ours."""
    if "mirror" in _DONE:
        return _DONE["mirror"]
    import tempfile

    from diffneusim_experiments._paths import LEARN_ROOT

    root = pathlib.Path(tempfile.mkdtemp(prefix="dn_mirror_"))
    d = root / "data" / "mirror"
    d.mkdir(parents=True)
    for p in (LEARN_ROOT / "data" / "mirror").glob("*.npz"):
        (d / p.name).symlink_to(p)
    for p in (HERE / "mirror").glob("*.npz"):
        assert not (d / p.name).exists(), f"{p.name}: the release ships this map; ours would shadow it"
        (d / p.name).symlink_to(p)
    _DONE["mirror"] = root
    return root


def _patch_reward(mod):
    if 80 not in mod._DOF_MAPS:
        mod._DOF_MAPS[80] = dict(DOF_MAP_416)
    if 80 not in mod._FULLBODY_NQ:
        mod._FULLBODY_NQ = tuple(mod._FULLBODY_NQ) + (80,)


def _patch_mirror(mod):
    mod.LEARN_ROOT = mirror_dir()


def _patch_env14(mod):
    """env14.Env14's law-source check, passed for M356C-SRC on its registered build's law (made from G356-SRC) only."""
    if getattr(mod.Env14.__init__, "_bodies_patch", False):
        return
    orig = mod.Env14.__init__
    m356, twin = BODIES["M356C-SRC"][0] + ".dnmodel", BODIES["M356C-SRC"][2] + ".dnmodel"

    def init(self, env, *a, **k):
        import json

        from diffneusim.engine import d16_body

        model = getattr(env, "model", None)
        if model is not None and pathlib.Path(model).name == m356:
            assert json.load(open(d16_body.LAW))["source"]["dnmodel"] == twin, d16_body.LAW
            assert d16_body.TAG.startswith(BODIES["M356C-SRC"][1].split("_")[0]), d16_body.TAG
            env.model = str(pathlib.Path(model).with_name(twin))  # read only by the law-source check in __init__
            try:
                return orig(self, env, *a, **k)
            finally:
                env.model = model
        return orig(self, env, *a, **k)

    init._bodies_patch = True
    mod.Env14.__init__ = init


_PATCHERS = {"diffneusim_experiments.rl.task_walk_reward": _patch_reward,
             "diffneusim_experiments.rl.mirror_symmetry": _patch_mirror,
             "diffneusim_experiments.env.env14": _patch_env14}


class _Hook(importlib.abc.MetaPathFinder):
    """Patches each module of _PATCHERS right after it is first imported, wherever the release imports it: apply() imports
    nothing of the release itself, so its settings (read by some modules at import) and its one-run-per-process order hold."""

    _busy = set()

    def find_spec(self, name, path, target=None):
        if name not in _PATCHERS or name in self._busy:
            return None
        self._busy.add(name)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self._busy.discard(name)
        if spec is None or spec.loader is None:
            return None
        orig = spec.loader.exec_module

        def exec_module(module):
            orig(module)
            _PATCHERS[name](module)

        spec.loader.exec_module = exec_module
        return spec


def apply():
    """Install the per-body patches: now on the modules already imported, at import on the others. Idempotent."""
    for name, patch in _PATCHERS.items():
        if name in sys.modules:
            patch(sys.modules[name])
    if not any(isinstance(h, _Hook) for h in sys.meta_path):
        sys.meta_path.insert(0, _Hook())


def resolve(settings):
    """'@mineral/<path>' values -> absolute paths in this checkout (in place); returns the dict. A start-pose list
    (TASKWALK_INIT_REF) of '@mineral/' clips is rewritten once to a list of absolute paths (a temporary file)."""
    for k, v in list(settings.items()):
        if isinstance(v, str) and v.startswith("@mineral/"):
            p = REPO / v[len("@mineral/"):]
            assert p.exists(), f"{k}={v}: {p} does not exist"
            settings[k] = str(p)
            if k == "TASKWALK_INIT_REF":
                settings[k] = str(resolved_list(p))
    return settings


def resolved_list(p):
    """The clip list p with its '@mineral/' lines made absolute (cached per process)."""
    key = ("list", str(p))
    if key not in _DONE:
        import tempfile

        lines = [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
        out = []
        for ln in lines:
            assert ln.startswith("@mineral/"), f"{p}: {ln} (only '@mineral/' clips)"
            c = REPO / ln[len("@mineral/"):]
            assert c.exists(), c
            out.append(str(c))
        f = pathlib.Path(tempfile.mkdtemp(prefix="dn_pose3_")) / p.name
        f.write_text("\n".join(out) + "\n")
        _DONE[key] = f
    return _DONE[key]


def pose_set(list_path):
    """train_tw14.POSE_SETS's form for our list (list path, md5, {clip path: md5}): the trainer's pinned pose-set check
    then holds for it as for the release's, on the files as they are."""
    import hashlib

    lst = pathlib.Path(list_path)
    clips = [ln.strip() for ln in lst.read_text().splitlines() if ln.strip()]
    md5 = lambda f: hashlib.md5(pathlib.Path(f).read_bytes()).hexdigest()  # noqa: E731
    return (str(lst), md5(lst), {c: md5(c) for c in clips})
