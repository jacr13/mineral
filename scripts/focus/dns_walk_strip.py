"""Frames of the DiffNeuSim walking task for the paper (writer R47 (2) addition, 15 Dec): a strip over one stride, a
still and a short clip of one rollout, muscles coloured by activation. No reference, no ghost (the walking task has no
motion capture in it).

    python scripts/focus/dns_walk_strip.py ROLLOUT OUT_DIR [--episode I] [--period S] [--t0 S] [--n 8]
                                           [--camera yaw,pitch,dist] [--w 1280 --h 720] [--source TEXT]

ROLLOUT is either a replay file (dns_walk_replay.py's <ckpt>_rollout[_median].npz: q, qd, lce, activation, dt) or
the expert's walk_rollouts.npz (dns_walk.py mode=rollout; det_q / det_qd / det_lce / det_act, episode --episode).
The stride: the gait period (dns_walk.ac_period on the joint coordinates, unless --period) and n frames evenly over
one period from t0 (default: the first frame at or after the episode's middle). Writes OUT_DIR/clip.mp4 (the whole
episode, camera following the body), OUT_DIR/frame_<k>.png (the strip), OUT_DIR/still.png (frame 0 of the strip) and
OUT_DIR/provenance.json. Needs moderngl with EGL and ffmpeg: run it in the local image mineral:dns-render (CPU).
"""

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
DNMODEL = "fullbody_contact_spinecoupled_armless_ball_lspine_millard_stickspin_wrapvia_mtp60k25_trunkfix_toepair_n1_src.dnmodel"
DT = 0.01


def load(path, episode):
    with np.load(path) as z:
        if "det_q" in z.files:  # the expert's rollouts: [T + 1, n, .] per mode; states 0 .. alive - 1 are the episode's
            assert "det_act" in z.files, "expert rollouts without activations: rerun dns_walk.py mode=rollout"
            k = int(z["det_alive"][episode])
            return {"q": z["det_q"][:k, episode], "qd": z["det_qd"][:k, episode], "lce": z["det_lce"][:k, episode],
                    "activation": z["det_act"][:k, episode], "dt": np.float32(DT)}
        data = {k: z[k] for k in ("q", "qd", "lce", "activation", "dt") if k in z.files}
        if "episode" in z.files:  # the replay's own episode index (e.g. the episode of median distance)
            data["_episode"] = int(z["episode"])
    assert "activation" in data, "rollout without activations: rerun dns_walk_replay.py (records them since R47)"
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rollout")
    ap.add_argument("out")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--period", type=float, default=None)
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--n", type=int, default=8)
    # side (sagittal) view of a body walking along world x: yaw pi/2 rad, nearly level (diffneusim.viz.camera presets)
    ap.add_argument("--camera", default="1.5708,0.06,1.2", help="yaw,pitch,dist (radians, x scene radius; to_mp4)")
    ap.add_argument("--w", type=int, default=540)
    ap.add_argument("--h", type=int, default=900)
    ap.add_argument("--dnmodel", default=DNMODEL)
    ap.add_argument("--source", default="", help="provenance: run ids, checkpoint, arm, seed")
    ap.add_argument("--segment", type=float, default=None,
                    help="render only the stride plus this margin (s) on each side (faster; clip.mp4 is then that segment)")
    ap.add_argument("--dist-scale", type=float, default=None, help="camera distance factor (diffneusim.viz.to_mp4)")
    ap.add_argument("--paper", action="store_true",
                    help="the release's figure look for a white page (diffneusim option DN_RENDER_LOOK=paper: no studio gradient, "
                         "shading for white paper, the ground fading to white) on a white background (RenderOptions.background)")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    data = load(a.rollout, a.episode)
    episode = data.pop("_episode", a.episode)
    T = len(data["q"])
    dt = float(data.get("dt", DT))
    if a.period is None:
        from dns_walk import ac_period
        a.period = float(ac_period(data["q"][T // 4:, 7:]))
        assert np.isfinite(a.period), "no gait period found; pass --period"
    t0 = a.t0 if a.t0 is not None else (T // 2) * dt
    times = [t0 + k * a.period / a.n for k in range(a.n)]
    assert times[-1] < (T - 1) * dt, f"the stride ends after the episode ({times[-1]:.2f} s, {T} steps)"

    first = 0
    if a.segment is not None:  # render the stride window only; frame k of the strip keeps its time in the episode
        first = max(0, int(round((t0 - a.segment) / dt)))
        last = min(T, int(round((times[-1] + a.period / a.n + a.segment) / dt)) + 1)
        data = {k: (v[first:last] if getattr(v, "ndim", 0) and len(v) == T else v) for k, v in data.items()}

    if a.paper:  # must be set before the renderer is imported (diffneusim.options: an import-time option)
        import diffneusim.options

        diffneusim.options.set(DN_RENDER_LOOK="paper")
    import moderngl

    _ctx = moderngl.create_standalone_context
    moderngl.create_standalone_context = lambda *x, **k: _ctx(*x, **{"backend": "egl", **k})  # headless
    from diffneusim._paths import ROOT
    from diffneusim.viz import renderer, to_mp4

    if a.paper:  # the clear colour shows in the paper look; to_mp4 has no flag for it
        import functools

        renderer.RenderOptions = functools.partial(renderer.RenderOptions, background=(1.0, 1.0, 1.0, 1.0))
    from diffneusim.viz.rl_env_render import render_npz_to_dnrec

    clip = out / "clip.mp4"
    with tempfile.TemporaryDirectory() as tmp:
        rec = pathlib.Path(tmp) / "rollout.dnrec"
        info = render_npz_to_dnrec("fullbody", data, rec, dnmodel_path=ROOT / "models" / a.dnmodel)
        args = ["to_mp4", str(rec), str(clip), "--follow", "--no-hud", "--muscles", "auto", "--w", str(a.w), "--h", str(a.h)]
        if a.camera:
            args += ["--camera", a.camera]
        if a.dist_scale:
            args += ["--dist-scale", str(a.dist_scale)]
        sys.argv = args
        to_mp4.main()
    fps = round(1.0 / dt)
    for k, t in enumerate(times):  # the frame of step round(t / dt) (the clip plays one frame per control step)
        frame = int(round(t / dt)) - first
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(clip), "-vf", f"select=eq(n\\,{frame})",
                        "-vframes", "1", str(out / f"frame_{k}.png")], check=True)
    (out / "still.png").write_bytes((out / "frame_0.png").read_bytes())
    prov = dict(rollout=str(a.rollout), episode=episode, source=a.source, steps=T, dt=dt, fps=fps,
                period_s=a.period, t0_s=t0, frame_times_s=times, camera=a.camera or "scene preset", dist_scale=a.dist_scale, follow=True,
                segment_first_step=first,
                size=[a.w, a.h], dnmodel=a.dnmodel, render_info=str(info),
                look="paper (diffneusim option DN_RENDER_LOOK=paper), background white (1, 1, 1)" if a.paper else "studio (default)",
                note="DiffNeuSim walking task (no motion capture, no reference ghost)")
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"[dns_walk_strip] {a.n} frames over {a.period:.2f} s from {t0:.2f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
