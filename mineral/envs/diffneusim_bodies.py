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

import pathlib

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


def apply():
    from diffneusim_experiments.rl import mirror_symmetry, task_walk_reward

    if 80 not in task_walk_reward._DOF_MAPS:
        task_walk_reward._DOF_MAPS[80] = dict(DOF_MAP_416)
    if 80 not in task_walk_reward._FULLBODY_NQ:
        task_walk_reward._FULLBODY_NQ = tuple(task_walk_reward._FULLBODY_NQ) + (80,)
    mirror_symmetry.LEARN_ROOT = mirror_dir()
    _allow_m356_law()


def _allow_m356_law():
    """env14.Env14's law-source check, passed for M356C-SRC on its registered build's law (made from G356-SRC) only."""
    from diffneusim_experiments.env import env14

    if getattr(env14.Env14.__init__, "_bodies_patch", False):
        return
    orig = env14.Env14.__init__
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
    env14.Env14.__init__ = init


def resolve(settings):
    """'@mineral/<path>' values -> absolute paths in this checkout (in place); returns the dict."""
    for k, v in list(settings.items()):
        if isinstance(v, str) and v.startswith("@mineral/"):
            p = REPO / v[len("@mineral/"):]
            assert p.exists(), f"{k}={v}: {p} does not exist"
            settings[k] = str(p)
    return settings
