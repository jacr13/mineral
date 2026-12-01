"""Render a replayed DiffNeuSim policy (dns_replay.py's *_rollout.npz) to mp4, with the clip as a red ghost.

    python scripts/focus/dns_render.py ROLLOUT.npz CLIP.npz OUT.mp4 [--dnmodel FILE] [--caption TEXT] [-- to_mp4 args]

The ghost is the clip's own states (it is stored at the control rate): the state after control step t is drawn
against the clip's frame t+1, as the reward scores it. The video shows the AMASS-derived reference: it stays on
local machines (never committed, uploaded or shared). Needs moderngl and an OpenGL context: the local image
mineral:dns-render (Mesa llvmpipe, CPU), see ~/data/diffneusim_docker/render.
"""

import argparse
import pathlib
import sys
import tempfile

import numpy as np

DNMODEL = "fullbody_contact_spinecoupled_fusedhand_ball_lspine_girdle_millard_stickspin_wrapvia_mtp60k25_trunkfix_toepair_n1_src.dnmodel"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rollout")
    ap.add_argument("clip")
    ap.add_argument("out")
    ap.add_argument("--dnmodel", default=DNMODEL, help="body file under diffneusim/models (the training task's)")
    ap.add_argument("--caption", action="append", default=[])
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    a, to_mp4_args = ap.parse_args(argv[:cut]), argv[cut + 1 :]  # after "--": diffneusim.viz.to_mp4's options

    import moderngl

    _ctx = moderngl.create_standalone_context
    moderngl.create_standalone_context = lambda *x, **k: _ctx(*x, **{"backend": "egl", **k})  # headless

    from diffneusim._paths import ROOT
    from diffneusim.viz import to_mp4
    from diffneusim.viz.rl_env_render import render_npz_to_dnrec

    with np.load(a.rollout) as z:
        data = {k: z[k] for k in z.files if not k.startswith("term_")}
    with np.load(a.clip) as z:
        Q = np.asarray(z["q"], np.float64)
    T = len(data["q"])
    assert data["q"].shape[1] == Q.shape[1], (data["q"].shape, Q.shape)
    ghost = Q[1 : T + 1]
    if len(ghost) < T:  # (a rollout can't outlast the clip; kept for safety)
        ghost = np.concatenate([ghost, np.repeat(ghost[-1:], T - len(ghost), 0)])
    with tempfile.TemporaryDirectory() as tmp:
        rec = pathlib.Path(tmp) / "rollout.dnrec"
        info = render_npz_to_dnrec("fullbody", data, rec, ghost_ref_q=ghost, caption=a.caption or None,
                                   dnmodel_path=ROOT / "models" / a.dnmodel)
        print(f"[dns_render] {T} frames, {info}", flush=True)
        sys.argv = ["to_mp4", str(rec), a.out, *to_mp4_args]
        to_mp4.main()
    print(f"[dns_render] wrote {a.out} (local only: shows the AMASS-derived reference)", flush=True)


if __name__ == "__main__":
    main()
