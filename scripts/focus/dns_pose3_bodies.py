"""The release's three walking starts (pose3_scone: SCONE's gait start, its mirror, the standing keyframe; 1-frame clips in the
armless M290C body's coordinates) for the arm bodies M356C-SRC and M416C-SRC (Joao, 18-19 Dec, three bodies). CPU only.

usage (from the focus-dns checkout):  CUDA_VISIBLE_DEVICES= uv run --locked python scripts/focus/dns_pose3_bodies.py

Why: from the body's standing keyframe alone, the release's walking trainer stands still (M290C, seed 4, 18 Dec: full-length
episodes at speed 0.00, return -160 vs the release expert's 9,089), so the arm bodies need the release's starts.
How: every body the armless model owns (root, lumbar, legs: same 156-body skeleton, same names) takes its coordinates and
velocities from the release's clip, by body, as the release's own adapt_reference copies a clip between bodies; the arm and
hand coordinates the armless model welds take the arm body's standing keyframe (zero, as in its _qk.txt) with zero velocity.
Checks: (1) the mapping on M290C itself reproduces the release's clips exactly; (2) the new clips have the body's own width, which
the release's loader uses as is (no adaptation); (3) every armless coordinate of the new clip equals the release clip's.
Writes mineral/cfgs/diffneusim/bodies/pose3/pose3_scone_<part>_<m356|m416>.npz and pose3_scone_<m356|m416>.txt (the list,
'@mineral/' paths, resolved at run time by mineral/envs/diffneusim_bodies.resolve).
"""

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "mineral/cfgs/diffneusim/bodies/pose3"
PARTS = ("gait", "mirror", "stand")


def owned(jm):
    from diffneusim_experiments.rl.imitation import _owned_dof_layout

    lay, nq, nv = _owned_dof_layout(jm)
    return {jm["bodies"][i]["name"]: (qa, va, wq, wv) for (i, qa, va, wq, wv) in lay}, nq, nv


def convert(src_jm, dst_jm, dst_qk, q, qd):
    so, snq, snv = owned(src_jm)
    do, dnq, dnv = owned(dst_jm)
    assert q.shape == (snq,) and qd.shape == (snv,), (q.shape, qd.shape, snq, snv)
    assert dst_qk.shape == (dnq,), (dst_qk.shape, dnq)
    oq, oqd = dst_qk.astype(np.float64).copy(), np.zeros(dnv)
    for name, (qa, va, wq, wv) in do.items():
        if name in so:
            sqa, sva, swq, swv = so[name]
            assert (wq, wv) == (swq, swv), (name, (wq, wv), (swq, swv))
            oq[qa:qa + wq], oqd[va:va + wv] = q[sqa:sqa + swq], qd[sva:sva + swv]
    missing = sorted(set(so) - set(do))
    assert not missing, f"bodies the armless model owns and the arm body does not: {missing}"
    return oq, oqd


def main():
    from diffneusim.model import body_info, read_model
    from diffneusim_experiments._paths import LEARN_ROOT

    P = LEARN_ROOT / "data/reference/pose3"
    src_jm = read_model(body_info("M290C-SRC")["model"])
    OUT.mkdir(parents=True, exist_ok=True)
    for body, tag in (("M290C-SRC", None), ("M356C-SRC", "m356"), ("M416C-SRC", "m416")):
        mp = body_info(body)["model"]
        jm = read_model(mp)
        qk = np.loadtxt(mp.with_name(mp.stem + "_qk.txt"))
        lst = []
        for part in PARTS:
            z = np.load(P / f"pose3_scone_{part}.npz", allow_pickle=True)
            q, qd = convert(src_jm, jm, qk, z["q"][0].astype(np.float64), z["qd"][0].astype(np.float64))
            if tag is None:  # check (1): the mapping is the identity on the release's own body
                assert np.array_equal(q, z["q"][0]) and np.array_equal(qd, z["qd"][0]), part
                continue
            # check (3): every coordinate the armless body owns, unchanged
            so, _, _ = owned(src_jm)
            do, _, _ = owned(jm)
            for name, (sqa, sva, wq, wv) in so.items():
                qa, va, _, _ = do[name]
                assert np.array_equal(q[qa:qa + wq], z["q"][0][sqa:sqa + wq]) and np.array_equal(qd[va:va + wv], z["qd"][0][sva:sva + wv]), name
            # check (2): the clip has the body's own width, so the release's loader (ImitationTask) uses it as is (it
            # adapts only a clip of another width, imitation.py)
            _, nq, nv = owned(jm)
            assert (len(q), len(qd)) == (nq, nv), (body, part, len(q), len(qd), nq, nv)
            meta = {k: z[k] for k in z.files if k not in ("q", "qd", "model", "source")}
            f = OUT / f"pose3_scone_{part}_{tag}.npz"
            np.savez(f, q=q[None], qd=qd[None], model=np.array(mp.name), **meta,
                     source=np.array(f"the release's pose3_scone_{part}.npz (armless M290C coordinates) mapped by body onto {body}; "
                                     f"arm and hand coordinates from {mp.stem}_qk.txt (zero), their velocities zero "
                                     "(scripts/focus/dns_pose3_bodies.py)"))
            lst.append(f"@mineral/{f.relative_to(ROOT)}")
            print(f"{body} {part}: q {q.shape} qd {qd.shape}, arm / hand coordinates set from the keyframe: "
                  f"{len(q) - len(z['q'][0])} -> {f.name}")
        if tag:
            (OUT / f"pose3_scone_{tag}.txt").write_text("\n".join(lst) + "\n")
    print("checks passed: identity on M290C, armless coordinates unchanged, clips at the body's own width")


if __name__ == "__main__":
    main()
