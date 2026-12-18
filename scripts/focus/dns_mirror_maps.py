"""Per-body inputs of the walking task on the arm bodies (see mineral/envs/diffneusim_bodies.py), from the release's body
files only. CPU, no simulator.

usage (from the focus-dns checkout):  CUDA_VISIBLE_DEVICES= uv run --locked python scripts/focus/dns_mirror_maps.py

1. Sagittal mirror maps by rule: a coordinate of a joint named *_r / *_l (and *_rN / *_lN) maps to its partner's, with sign
   +1 when the partner's rotation axis is the reflected axis (-x, -y, +z in the joint frame convention of these bodies),
   -1 when it is the opposite; a ball joint's quaternion takes (+, -, -, +) and its angular velocity (-, -, +); the root
   and the lumbar5 hinges (q 0-9, v 0-8: the same on every full body) are copied from the release's M290C-SRC map.
   Muscles: *_r <-> *_l, and arm muscles X (right) <-> X_left. The rule is first checked to reproduce the release's
   shipped maps exactly (M290C-SRC and G356-SRC: qperm, qsign, vperm, vsign, mperm); it refuses to write otherwise.
   Writes mineral/cfgs/diffneusim/bodies/mirror/<M356C-SRC and M416C-SRC model stem>.npz (G356-SRC and M356C-SRC have the
   same joints and muscles in the same order, checked).
2. The walking reward's joint addresses (hip_flexion, knee_angle) per body, checked against the release's _DOF_MAPS for
   nq 26 and 40 and printed for nq 80 (diffneusim_bodies.DOF_MAP_416 must equal it).
3. Wang leg-volume factor files for the arm bodies' Geyer twins: the release's file (built for the armless twin) with its
   model name changed, after checking that every muscle it names has the same mass (F_max / 0.25 MPa x 1059.7 x l_opt)
   in the twin as in the armless twin.
"""

import json
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from mineral.envs.diffneusim_bodies import BODIES, DOF_MAP_416, HERE  # noqa: E402


def partner(n):
    if re.search(r"_r\d*$", n):
        return re.sub(r"_r(\d*)$", r"_l\1", n)
    if re.search(r"_l\d*$", n):
        return re.sub(r"_l(\d*)$", r"_r\1", n)
    return None


def build(body, ref):
    from diffneusim.model import body_info, read_model

    jm = read_model(body_info(body)["model"])
    J = [x for x in jm["bodies"] if x["joint"] in ("revolute", "ball") and x["qadr"] >= 0]
    byq = {}
    for x in J:
        byq.setdefault(x["qadr"], []).append(x)
    nq = max(x["qadr"] + (4 if x["joint"] == "ball" else 1) for x in J)
    nv = max(x["vadr"] + (3 if x["joint"] == "ball" else 1) for x in J)
    qp, qs, vp, vs = np.arange(nq), np.ones(nq), np.arange(nv), np.ones(nv)
    qp[:10], qs[:10], vp[:9], vs[:9] = ref["qperm"][:10], ref["qsign"][:10], ref["vperm"][:9], ref["vsign"][:9]
    name2 = {(x.get("joint_name") or x["name"]): x for x in J}
    for q, xs in byq.items():
        if q < 10:
            continue
        side = [x for x in xs if partner(x.get("joint_name") or "") in name2]  # the independent coordinate (followers share q)
        assert side, (body, q, [x.get("joint_name") for x in xs])
        x = side[0]
        y = name2[partner(x["joint_name"])]
        if x["joint"] == "ball":
            qp[q:q + 4], qs[q:q + 4] = np.arange(y["qadr"], y["qadr"] + 4), [1, -1, -1, 1]
            vp[x["vadr"]:x["vadr"] + 3], vs[x["vadr"]:x["vadr"] + 3] = np.arange(y["vadr"], y["vadr"] + 3), [-1, -1, 1]
        else:
            a, c = np.array(x["axis"]), np.array(y["axis"])
            s = 1.0 if np.allclose(c, a * [-1, -1, 1], atol=1e-6) else -1.0 if np.allclose(c, a * [1, 1, -1], atol=1e-6) else np.nan
            assert np.isfinite(s), (body, x["joint_name"], a, c)
            qp[q], qs[q], vp[x["vadr"]], vs[x["vadr"]] = y["qadr"], s, y["vadr"], s
    mn = [m["name"] for m in jm["muscles"]]
    idx = {n: i for i, n in enumerate(mn)}

    def mpart(n):  # legs / trunk: *_r <-> *_l; arms: X (right) <-> X_left
        if n.endswith("_left"):
            return n[:-5]
        if n + "_left" in idx:
            return n + "_left"
        return partner(n)

    mp = np.array([idx[mpart(n)] if mpart(n) in idx else i for i, n in enumerate(mn)])
    assert all(mp[i] != i for i in range(len(mn))), [n for i, n in enumerate(mn) if mp[i] == i]
    m = dict(qperm=qp, qsign=qs, vperm=vp, vsign=vs, mperm=mp)
    for k in ("qperm", "vperm", "mperm"):
        assert sorted(m[k]) == list(range(len(m[k]))) and np.array_equal(m[k][m[k]], np.arange(len(m[k]))), (body, k)
    addr = {n: x["qadr"] for n, x in name2.items() if n in ("hip_flexion_r", "knee_angle_r", "hip_flexion_l", "knee_angle_l")}
    return m, jm, addr


def main():
    import hashlib

    from diffneusim.model import body_info, read_model
    from diffneusim_experiments._paths import LEARN_ROOT
    from diffneusim_experiments.rl.task_walk_reward import _DOF_MAPS

    shipped = LEARN_ROOT / "data" / "mirror"
    ref = np.load(shipped / f"{BODIES['M290C-SRC'][0]}.npz")
    for body, stem in (("M290C-SRC", BODIES["M290C-SRC"][0]), ("G356-SRC", BODIES["M356C-SRC"][2])):
        m, _, _ = build(body, ref)
        r = np.load(shipped / f"{stem}.npz")
        bad = [k for k in m if m[k].shape != r[k].shape or not np.array_equal(m[k], r[k])]
        assert not bad, f"the rule does not reproduce the release's {body} map: {bad}"
        print(f"rule reproduces the release's {body} map (q {len(m['qperm'])}, v {len(m['vperm'])}, muscles {len(m['mperm'])})")
    lay = lambda b: ([(x["name"], x["joint"], x["qadr"], x["vadr"]) for x in read_model(body_info(b)["model"])["bodies"]],  # noqa: E731
                     [x["name"] for x in read_model(body_info(b)["model"])["muscles"]])
    assert lay("G356-SRC") == lay("M356C-SRC"), "G356-SRC and M356C-SRC differ in joints or muscles"
    kin = lambda b: [(x["name"], x["joint"], np.round(np.asarray(x.get("axis") or 0, float), 12).tolist(),  # noqa: E731
                      np.round(np.asarray(x.get("pos") or 0, float), 12).tolist(), np.round(np.asarray(x.get("quat") or 0, float), 12).tolist(),
                      round(float(x.get("mass", 0.0)), 12)) for x in read_model(body_info(b)["model"])["bodies"]]
    assert kin("G356-SRC") == kin("M356C-SRC"), "G356-SRC and M356C-SRC differ in kinematics or body masses"
    print("G356-SRC and M356C-SRC: same joints, muscles, kinematics and body masses (the M356C build's law is from G356-SRC)")
    out = HERE / "mirror"
    out.mkdir(parents=True, exist_ok=True)
    for body in ("M290C-SRC", "M356C-SRC", "M416C-SRC"):
        m, jm, addr = build(body, ref)
        nq = len(m["qperm"])
        want = dict(hip_r=addr["hip_flexion_r"], knee_r=addr["knee_angle_r"], hip_l=addr["hip_flexion_l"], knee_l=addr["knee_angle_l"])
        table = _DOF_MAPS.get(nq) or DOF_MAP_416
        got = {k: table[k] for k in want}
        assert got == want, (body, got, want)
        print(f"{body}: nq {nq}, walking-reward addresses {want} = {'the release' if nq in _DOF_MAPS else 'DOF_MAP_416'}")
        if body == "M290C-SRC":
            continue
        f = body_info(body)["model"]
        sha = hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
        np.savez(out / f"{pathlib.Path(f).stem}.npz", model=pathlib.Path(f).name, nq=nq, nv=len(m["vperm"]), model_sha256=sha,
                 rule="scripts/focus/dns_mirror_maps.py (names right <-> left, reflected axes)", **m)
        print(f"  wrote {out / (pathlib.Path(f).stem + '.npz')}")
    # 3. Wang factors on the arm bodies' twins
    wf = LEARN_ROOT / "data" / "muscle_fit" / "wang_mass_volume_14t_axfixlegs01.json"
    W = json.load(open(wf))
    from diffneusim._paths import ROOT

    def masses(stem):
        jm = json.loads(re.sub(r"^\s*//.*$", "", (ROOT / "models" / f"{stem}.dnmodel").read_text(), flags=re.M))
        return {x["name"]: float(x["gainprm"][0]) / 0.25e6 * 1059.7 * float(x["gainprm"][1]) for x in jm["muscles"]}

    base = masses(W["model"])
    assert W["model"] == BODIES["M290C-SRC"][2], W["model"]
    for body in ("M356C-SRC", "M416C-SRC"):
        twin = BODIES[body][2]
        mt = masses(twin)
        d = max(abs(mt[n] - base[n]) / base[n] for n in base)
        assert d == 0.0, f"{twin}: shared muscle masses differ from the armless twin's (max relative {d})"
        rec = dict(W, model=twin, derived_from=f"{wf.name} (the release's, built for {W['model']}); model name changed only: "
                   f"the {len(base)} shared muscles have the same masses in {twin} (checked)")
        p = HERE / f"wang_mass_volume_{twin}.json"
        p.write_text(json.dumps(rec, indent=1))
        print(f"{body}: Wang factors for {twin} ({len(W['factors'])} leg muscles; extra muscles "
              f"{len(mt) - len(base)}, {sum(v for n, v in mt.items() if n not in base):.2f} kg) -> {p}")


if __name__ == "__main__":
    main()
