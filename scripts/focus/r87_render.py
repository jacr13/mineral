"""Writer R87: matched quadrotor frames and side-by-side clips of recorded R77 final flights (no training, no rollouts).

usage: python scripts/focus/r87_render.py [--out ../plotter/videos/drone] [--dpi 160]

Input: results/data/r77/<arm>_s<seed>_final.npz (r75_eval.py's per-episode records of the 128 paired starts / goals,
env seed 74000 + seed): obs [128, 301, 18] = position relative to the goal (3), rotation matrix row-major (9), linear
velocity (3), angular velocity (3), world frame with y up; goal [128, 3]; dist [128, 300] (after each step); success.
Pairs (post hoc, illustrative): seed 400 start 27 and seed 500 start 72, W1 (FOCUS, 18-d) vs W1d (FOCUS, 19-d); each
start is argmin |d_init - median(d_init)| (ties: lowest index), recomputed and asserted here.
Checks: the two runs of a pair share the start state and goal exactly; |position - goal| reproduces the stored
distances (step t of dist = state t + 1).
Geometry (DroneSim): two crossbars of half-length L = 0.2 m along the body x and z axes, four rotor discs of diameter
0.2286 m at (+-L, 0, 0) and (0, 0, +-L) with normals along the body y axis; the recorded rotation and translation are
applied unchanged, physical scale. Drawn with matplotlib's 3-D projection (z up in the plot): world (x, y, z) -> plot
(x, -z, y), a proper rotation, so the y-up world appears upright. The target sphere has radius 0.10 m (the success
radius); the centre of mass is marked with a black cross and its distance to the goal is printed, so a rotor
overlapping the sphere cannot be mistaken for success. One fixed oblique camera (elevation 22 deg, azimuth -58 deg),
common limits and equal scale within a pair, neutral background, thin travelled path.
Outputs per pair: <tag>.mp4 (silent, 60 fps, 300 steps = 5 s, side by side), lossless PNGs at steps 0, 30, 60, 120,
240, 300 (side by side and each panel alone), <tag>.json (run IDs, seed, start, raw distances, success, camera).
"""
import argparse, json, os, subprocess, tempfile

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

FOCUS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
R77 = os.path.join(FOCUS, 'results/data/r77')
L, ROTOR_R, TARGET_R, FPS = 0.2, 0.2286 / 2, 0.10, 60
STEPS = (0, 30, 60, 120, 240, 300)
ELEV, AZIM = 22.0, -58.0
RUN_IDS = {('W1', 400): '719fa0f0109a5d10a1ff7202a7446c26', ('W1d', 400): 'd07278e7419e59d293a79bf410f8d73c',
           ('W1', 500): 'a0cb3401627a5aa7b7daa3cb7591bd76', ('W1d', 500): '766f1990ce035756a1cd399f9ce9745b'}
LABEL = {'W1': 'FOCUS (W = 1), 18-d observation', 'W1d': 'FOCUS (W = 1), 19-d observation (+ distance)'}
PAIRS = [(400, 27), (500, 72)]


def to_plot(p):  # world (x, y up, z) -> plot (x, -z, y)
    p = np.asarray(p)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)


def load(arm, seed, idx):
    z = np.load(os.path.join(R77, f'{arm}_s{seed}_final.npz'))
    d = z['d_init']
    sel = int(np.argmin(np.abs(d - np.median(d))))
    assert sel == idx, (arm, seed, sel, idx)
    obs, goal = z['obs'][idx, :, :18].astype(np.float64), z['goal'][idx].astype(np.float64)  # 19-d runs: + distance
    pos = obs[:, 0:3] + goal
    R = obs[:, 3:12].reshape(-1, 3, 3)
    dist_rec = np.linalg.norm(obs[1:, 0:3], axis=-1)
    err = float(np.abs(dist_rec - z['dist'][idx]).max())
    assert err < 1e-4, (arm, seed, err)
    return dict(arm=arm, seed=seed, idx=idx, obs=obs, goal=goal, pos=pos, R=R, dist=z['dist'][idx].astype(float),
                d_init=float(z['d_init'][idx]), d_final=float(z['d_final'][idx]), success=bool(z['success'][idx]),
                reached=bool(z['reached'][idx]), t_first=float(z['t_first'][idx]), dist_check=err)


def disc(center, normal, u, r, n=40):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = np.cross(normal, u)
    return center[None] + r * (np.cos(a)[:, None] * u[None] + np.sin(a)[:, None] * v[None])


def sphere(c, r, n=24):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n), np.linspace(0, np.pi, n))
    return c[0] + r * np.cos(u) * np.sin(v), c[1] + r * np.sin(u) * np.sin(v), c[2] + r * np.cos(v)


def draw(ax, run, t, lim):
    ax.cla()
    ax.set_facecolor('#f4f4f2')
    ax.view_init(elev=ELEV, azim=AZIM)
    (x0, x1), (y0, y1), (z0, z1) = lim
    ax.set_xlim(x0, x1), ax.set_ylim(y0, y1), ax.set_zlim(z0, z1)
    ax.set_box_aspect((x1 - x0, y1 - y0, z1 - z0))
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((0.96, 0.96, 0.95, 1.0))
        a._axinfo['grid']['color'] = (0.85, 0.85, 0.85, 1.0)
    ax.set_xlabel('x (m)', fontsize=8), ax.set_ylabel('-z (m)', fontsize=8), ax.set_zlabel('y, up (m)', fontsize=8)
    ax.tick_params(labelsize=7)
    g = to_plot(run['goal'])
    sx, sy, sz = sphere(g, TARGET_R)
    ax.plot_surface(sx, sy, sz, color='#3a923a', alpha=0.25, linewidth=0, shade=False)
    ax.scatter(*g, color='#2a6f2a', s=10, depthshade=False)
    path = to_plot(run['pos'][:t + 1])
    ax.plot(path[:, 0], path[:, 1], path[:, 2], color='#4a6fa5', lw=0.9, alpha=0.9)
    p, R = run['pos'][t], run['R'][t]
    ex, ey, ez = R[:, 0], R[:, 1], R[:, 2]  # body axes in the world (columns of the rotation matrix)
    for axis in (ex, ez):
        seg = to_plot(np.stack([p - L * axis, p + L * axis]))
        ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color='#333333', lw=2.2)
    polys = [to_plot(disc(p + s * L * axis, ey, ez if axis is ex else ex, ROTOR_R)) for axis in (ex, ez) for s in (1, -1)]
    ax.add_collection3d(Poly3DCollection(polys, facecolor='#c0504d', edgecolor='#7a2f2d', alpha=0.45, linewidths=0.5))
    c = to_plot(p)
    ax.scatter(*c, marker='x', color='k', s=36, linewidths=1.6, depthshade=False)
    d = float(np.linalg.norm(run['obs'][t, 0:3]))
    ax.set_title(f"{LABEL[run['arm']]}\nseed {run['seed']}, start {run['idx']}   t = {t / FPS:.2f} s (step {t})   "
                 f"centre-goal {d:.3f} m\nepisode success (final 60 steps within 0.10 m): {run['success']}",
                 fontsize=8.5)


def limits(runs, pad=0.35):
    pts = np.concatenate([to_plot(r['pos']) for r in runs] + [to_plot(r['goal'])[None] for r in runs])
    lo, hi = pts.min(0) - pad, pts.max(0) + pad
    return list(zip(lo, hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(FOCUS, 'plotter/videos/drone'))
    ap.add_argument('--dpi', type=int, default=160)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for seed, idx in PAIRS:
        runs = [load('W1', seed, idx), load('W1d', seed, idx)]
        assert np.array_equal(runs[0]['obs'][0], runs[1]['obs'][0]) and np.array_equal(runs[0]['goal'], runs[1]['goal'])
        lim = limits(runs)
        tag = f'r87_s{seed}_start{idx}_W1_vs_W1d'
        fig = plt.figure(figsize=(12, 6.6), dpi=a.dpi)
        axs = [fig.add_subplot(1, 2, k + 1, projection='3d') for k in range(2)]
        fig.subplots_adjust(left=0.0, right=0.98, top=0.9, bottom=0.06, wspace=0.02)
        with tempfile.TemporaryDirectory() as tmp:
            for t in range(301):
                for ax, r in zip(axs, runs):
                    draw(ax, r, t, lim)
                fig.savefig(os.path.join(tmp, f'f{t:04d}.png'), dpi=a.dpi)
                if t in STEPS:
                    fig.savefig(os.path.join(a.out, f'{tag}_step{t:03d}.png'), dpi=a.dpi)
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', os.path.join(tmp, 'f%04d.png'),
                            '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', '-an',
                            os.path.join(a.out, f'{tag}.mp4')], check=True)
        plt.close(fig)
        for r in runs:  # each panel alone at the six steps
            f1 = plt.figure(figsize=(6.5, 6.6), dpi=a.dpi)
            ax = f1.add_subplot(1, 1, 1, projection='3d')
            for t in STEPS:
                draw(ax, r, t, lim)
                f1.savefig(os.path.join(a.out, f'{tag}_{r["arm"]}_step{t:03d}.png'), dpi=a.dpi)
            plt.close(f1)
        meta = dict(request='writer R87', seed=seed, start_index=idx, selection='argmin |d_init - median(d_init)|, ties lowest index',
                    env_seed=74000 + seed, camera=dict(elevation_deg=ELEV, azimuth_deg=AZIM, plot_axes='(x, -z, y) of the y-up world',
                                                       limits_m=[[float(v) for v in l] for l in lim], equal_scale=True),
                    target_sphere_radius_m=TARGET_R, steps=list(STEPS), fps=FPS, runs=[])
        for r in runs:
            meta['runs'].append(dict(arm=r['arm'], label=LABEL[r['arm']], run_id=RUN_IDS[(r['arm'], seed)],
                                     npz=f'results/data/r77/{r["arm"]}_s{seed}_final.npz', start=r['pos'][0].tolist(),
                                     goal=r['goal'].tolist(), d_init=r['d_init'], d_final=r['d_final'], success=r['success'],
                                     reached=r['reached'], t_first=r['t_first'], dist_check_max_abs_err=r['dist_check'],
                                     dist_at_steps={str(t): (float(np.linalg.norm(r['obs'][t, 0:3]))) for t in STEPS}))
        json.dump(meta, open(os.path.join(a.out, f'{tag}.json'), 'w'), indent=1)
        print(tag, [(r['arm'], r['success'], round(r['d_final'], 4)) for r in runs], flush=True)


if __name__ == '__main__':
    main()
