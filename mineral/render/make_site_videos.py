"""Website videos for FOCUS: experts, FOCUS variants and baselines, clean and under demonstration noise.

Every clip shows ONE method (the website assembles them), as a single body and as several bodies side by side
(parallel envs of the policy, or several demonstration trajectories). Layout, indexable by a noise slider::

    <out>/<task>/<method>/noise<sigma>_<single|multi>[_<style>].mp4      (style: SNU Humanoid only)
    <out>/<task>/<method>/noise<sigma>_<single|multi>[_<style>].json     (provenance of that clip)
    <out>/index.json   task -> method -> sigma -> {files, run_id, seed, commit, return}
    <out>/README.md

sigma is the demonstration-noise level of the run's arm (``<arm>__n<sigma>``; 0 = clean demonstrations); for
``expert`` it is the noise added to the replayed demonstrations themselves (``scripts/focus/make_noisy_demos.py``,
fixed seed, i.e. the very files the noisy runs trained on). Policies are always rolled out in the noise-free env.

Run selection (best seed): per (task, arm) of batch p3main, the run with the highest deterministic evaluation return
(``return_raw`` in ``results/data/snapshot_p3main.tsv``, the mean of ``scores.json: eval_scores/episode_rewards``
over 128 episodes) among runs that reached their budget (all runs when none did: BC/BCO use fewer steps by design);
a seed launched twice counts with its latest launch. Checkpoint: ``ckpt/final.pth``.

The runs' files must be in the cluster supervisor's results folder (``<results>/<run_id>/results/``:
``resolved_config.yaml`` and ``ckpt/final.pth``). ``--list`` prints the selection and the runs still missing there;
fetch those with the supervisor's ``download_run(run_id, paths=[...])``.

Usage (repository root)::

    python -m mineral.render.make_site_videos --list
    python -m mineral.render.make_site_videos --tasks hopper ant --sigmas 0            # clean clips
    python -m mineral.render.make_site_videos --tasks hopper                            # + the noise sweep
    python -m mineral.render.make_site_videos --index                                   # index.json + README.md
    python -m mineral.render.make_site_videos --picks <out>/_picks_r36.tsv              # median / lowest seeds

Other seeds (``--picks``, R36): a TSV (task, method, pick, seed, run_id, score) names further runs per (task, method)
at sigma = 0, e.g. the median and the lowest seed; each gets the ``multi`` clip(s) only, with the settings of the
best-seed clip, named ``noise0_multi[_<style>]_<pick>.mp4``, and goes to ``index.json`` under
``<task>.<method>."0".picks.<pick>`` (the best-seed entry is left as it is).
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

HOME = Path.home()
DEFAULT_OUT = HOME / "Desktop/ilfo_simlab/focus/plotter/videos"
DEFAULT_RESULTS = HOME / "docker/cluster-supervisor/results"
DEFAULT_DATA = HOME / "Desktop/ilfo_simlab/focus/results/data"
REPO = Path(__file__).resolve().parents[2]

DEMOS = {
    "hopper": "experts/demos/DFlex_hopper_demos128_return4812_len1000.pt",
    "ant": "experts/demos/DFlex_ant_demos128_return9318_len1000.pt",
    "humanoid": "experts/demos/DFlex_humanoid_demos128_return8116_len984.pt",
    "snu_humanoid": "experts/demos/DFlex_snu_demos128_return6246_len929.pt",
    "cheetah": "experts/demos/DFlex_cheetah_demos128_return8078_len1000.pt",
    "cartpoleswingup": "experts/demos/DFlex_cartpoleswingup_demos128_return-286_len240.pt",
}

# method key -> arm in p3main (the noisy arms append __n<sigma>)
FOCUS_ARMS = {"focus": "f_fix_ot__anneal", "focus_dtw": "f_fix_dtw__anneal", "focus_noalign": "f_fix_noalign__anneal"}
BASELINE_ARMS = {"lwail": "bl_lwail", "opolo": "bl_opolo", "ild": "bl_ild_tuned", "gaifo": "bl_gaifo_tuned",
                 "bco": "bl_bco"}
# The single-state default of paper_focused (R66): its runs are in p11window (Hopper, Ant, Humanoid, SNU) and p19bench
# (HalfCheetah, CartPole); rendered from a picks TSV only (--picks ... --picks_batches p11window,p19bench), pick "best"
# under the main clip name noise0_multi[_<style>].mp4, the others with their _<pick> suffix
DEFAULT_ARMS = {"focus_w1": "f_fix_win1__anneal"}
ARMS = {**FOCUS_ARMS, **BASELINE_ARMS, **DEFAULT_ARMS}
LABELS = {"expert": "Expert", "focus": "FOCUS (OT)", "focus_dtw": "FOCUS (soft-DTW)",
          "focus_noalign": "FOCUS (no alignment)", "lwail": "LWAIL", "opolo": "OPOLO", "ild": "ILD",
          "gaifo": "GAIfO", "bco": "BCO", "focus_w1": "FOCUS (single states)", "focus_d": "FOCUS-D"}

# Best state-only baseline per task (highest table mean); rendered clean.
BEST_BASELINE = {"hopper": "lwail", "ant": "lwail", "humanoid": "ild", "snu_humanoid": "ild", "cheetah": "gaifo",
                 "cartpoleswingup": "bco"}

FOCUS_SIGMAS = {"hopper": ["0.1", "0.3", "0.6", "1", "2", "4", "8", "16"],
                "ant": ["0.1", "0.3", "0.6", "1", "2", "4", "8", "16"],
                "humanoid": ["0.1", "0.3", "0.6", "1", "2", "4"],
                "snu_humanoid": ["0.3", "0.6", "1", "2", "4"]}
BASELINE_SIGMAS = {"hopper": ["0.1", "0.3", "0.6", "1", "2", "4"], "ant": ["0.1", "0.3", "0.6", "1", "2", "4"],
                   "humanoid": ["0.1", "0.3", "0.6", "1", "2", "4"],
                   "snu_humanoid": ["0.3", "0.6", "1", "2", "4"]}
NOISE_BASELINES = ["lwail", "opolo", "ild"]

TASK_ORDER = ["hopper", "ant", "humanoid", "snu_humanoid", "cheetah", "cartpoleswingup"]
SNU_STYLES = ["skeleton", "muscles"]


def plan(tasks):
    """[(task, method, sigma)] in rendering order: clean clips of every task first, then each task's noise sweep."""
    jobs = []
    for t in tasks:  # clean: expert, FOCUS variants, best baseline (+ the noise-sweep baselines, clean)
        methods = ["expert", *FOCUS_ARMS, BEST_BASELINE[t]]
        if t in BASELINE_SIGMAS:
            methods += [m for m in NOISE_BASELINES if m not in methods]
        jobs += [(t, m, "0") for m in methods]
    for t in tasks:
        for s in sorted(set(FOCUS_SIGMAS.get(t, [])) | set(BASELINE_SIGMAS.get(t, [])), key=float):
            jobs.append((t, "expert", s))
            if s in FOCUS_SIGMAS.get(t, []):
                jobs += [(t, m, s) for m in FOCUS_ARMS]
            if s in BASELINE_SIGMAS.get(t, []):
                jobs += [(t, m, s) for m in NOISE_BASELINES]
    return jobs


def arm_of(method, sigma):
    arm = ARMS[method]
    return arm if sigma == "0" else f"{arm}__n{sigma}"


def load_selection(data_dir, batch="p3main"):
    """{(task, arm): row} -- best seed by deterministic eval return (see module docstring)."""
    data_dir = Path(data_dir)
    enq = {}
    with open(data_dir / "manifest.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            enq[r["run_id"]] = r.get("enqueued_utc", "")
    groups = {}
    with open(data_dir / f"snapshot_{batch}.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["batch"] == batch:
                groups.setdefault((r["task"], r["arm"]), []).append(r)
    sel = {}
    for key, rows in groups.items():
        latest = {}
        for r in rows:  # one run per seed: the latest launch
            s = r["seed"]
            if s not in latest or enq.get(r["run_id"], "") > enq.get(latest[s]["run_id"], ""):
                latest[s] = r
        rows = list(latest.values())
        pool = [r for r in rows if r["reached"] == "1"] or rows
        best = max(pool, key=lambda r: float(r["return_raw"]))
        best = dict(best, n_seeds=len(rows), n_reached=sum(r["reached"] == "1" for r in rows))
        sel[key] = best
    return sel


def clip_name(sigma, multi, style=None):
    return f"noise{sigma}_{'multi' if multi else 'single'}" + (f"_{style}" if style else "")


def noisy_demos(task, sigma, out_dir):
    """Path of the demonstrations at noise sigma (regenerated with make_noisy_demos.py when missing)."""
    src = REPO / DEMOS[task]
    if sigma == "0":
        return src
    d = Path(out_dir) / "_noisy_demos"
    dst = d / f"{src.stem}_noise{float(sigma):g}.pt"
    if not dst.exists():
        import importlib.util

        spec = importlib.util.spec_from_file_location("_mnd", REPO / "scripts/focus/make_noisy_demos.py")
        mnd = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mnd)
        d.mkdir(parents=True, exist_ok=True)
        mnd.noisy(str(src), float(sigma), str(d))
    return dst


def clip_settings(task):
    if task == "cartpoleswingup":  # the whole 240-step episode, every step at 30 fps (0.5x real time)
        return {"steps": 240, "stride": 1, "fps": 30}
    return {"steps": 600, "stride": 2, "fps": 30}  # 10 s of simulation, real time


def load_picks(path):
    """[{task, method, pick, seed, run_id, score}] from a picks TSV (see module docstring)."""
    with open(path) as f:
        return [dict(r) for r in csv.DictReader(f, delimiter="\t")]


def load_runs(data_dir, batch="p3main"):
    """{run_id: snapshot row} of the batch (or of several, comma-separated)."""
    out = {}
    for b in batch.split(","):
        with open(Path(data_dir) / f"snapshot_{b}.tsv") as f:
            out.update({r["run_id"]: r for r in csv.DictReader(f, delimiter="\t") if r["batch"] == b})
    return out


def render_pick(p, args, sel, runs):
    """The multi clip(s) of one extra seed (median, lowest, ...) of a (task, method) at sigma = 0."""
    from . import render3d

    task, method, pick, sigma = p["task"], p["method"], p["pick"], "0"
    arm = arm_of(method, sigma)
    row = runs.get(p["run_id"])
    if row is None or row["task"] != task or row["arm"] != arm or row["seed"] != p["seed"]:
        raise ValueError(f"run {p['run_id']} is not {task} {arm} seed {p['seed']} in the snapshot")
    styles = SNU_STYLES if task == "snu_humanoid" else [None]
    out_dir = Path(args.out) / task / method
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {"task": task, "method": method, "sigma": sigma, "label": LABELS[method], "source": "policy",
           "pick": pick, "score": float(p["score"]), "arm": arm, "run_id": row["run_id"], "seed": int(row["seed"]),
           "commit": row["commit"], "eval_return": float(row["return_raw"]),
           "eval_return_norm": float(row["return_norm"]), "eval_episodes": int(row["episodes"]),
           "checkpoint": "ckpt/final.pth"}
    main_clip = pick == "best" and method in DEFAULT_ARMS  # R66: the best seed is the method's main clip
    if main_clip:
        rec = {k: v for k, v in rec.items() if k != "pick"}
        rec["n_seeds"] = int(p.get("n_seeds", 10))
    best = None if main_clip else sel.get((task, arm))
    if best is not None and best["run_id"] == row["run_id"]:  # the best seed's clip already exists: point to it
        for style in styles:
            name = clip_name(sigma, True, style)
            src = json.loads((out_dir / f"{name}.json").read_text())
            out = dict(rec, file=src["file"], multi=True, same_as="best", rollout=src["rollout"])
            if style:
                out["style"] = style
            (out_dir / f"{name}_{pick}.json").write_text(json.dumps(out, indent=1, default=str))
            print(f"{task}/{method}/{name}_{pick}: the best seed, points to {src['file']}")
        return rec
    logdir = Path(args.results) / row["run_id"] / "results"
    if not (logdir / "ckpt/final.pth").exists() or not (logdir / "resolved_config.yaml").exists():
        print(f"MISSING {task}/{method}/{pick}: run {row['run_id']} not downloaded")
        return None
    cs = clip_settings(task)
    for style in styles:
        name = clip_name(sigma, True, style) + ("" if main_clip else f"_{pick}")
        mp4, meta = out_dir / f"{name}.mp4", out_dir / f"{name}.json"
        if mp4.exists() and meta.exists() and not args.force:
            continue
        t0 = time.time()
        info = render3d.render_clip(task, str(mp4), logdir=str(logdir), label=method, n_bodies=args.bodies,
                                    spacing=args.spacing, style=style, steps=cs["steps"], stride=cs["stride"],
                                    fps=cs["fps"], size=tuple(args.size))
        info = {k: v for k, v in info.items() if k not in ("run_cfg",)}
        out = dict(rec, file=f"{task}/{method}/{name}.mp4", multi=True, rollout=info,
                   wall_seconds=round(time.time() - t0, 1))
        if style:
            out["style"] = style
        meta.write_text(json.dumps(out, indent=1, default=str))
        print(f"[{time.strftime('%H:%M:%S')}] {out['file']}  {out['wall_seconds']:.0f}s  "
              f"returns={[round(x) for x in info['returns']]}  resets={info.get('resets')}", flush=True)
    return rec


def render_sweep(p, args, runs):
    """R68 noise slider: the multi clip(s) of one pick (task, method, sigma, batch, arm, seed, run_id, score) of the
    fixed-corruption sweep, named sweep_noise<sigma>_multi[_<style>].mp4, provenance in the .json next to it (not in
    index.json: build_sweep_index writes sweep_index.json)."""
    from . import render3d

    task, method, sigma = p["task"], p["method"], p["sigma"]
    row = runs.get(p["run_id"])
    if row is None or row["task"] != task or row["arm"] != p["arm"] or row["seed"] != p["seed"]:
        raise ValueError(f"run {p['run_id']} is not {task} {p['arm']} seed {p['seed']} in snapshot_{p['batch']}")
    logdir = Path(args.results) / row["run_id"] / "results"
    if not (logdir / "ckpt/final.pth").exists() or not (logdir / "resolved_config.yaml").exists():
        print(f"MISSING {task}/{method}/sweep{sigma}: run {row['run_id']} not downloaded")
        return None
    out_dir = Path(args.out) / task / method
    out_dir.mkdir(parents=True, exist_ok=True)
    cs = clip_settings(task)
    rec = {"task": task, "method": method, "sigma": sigma, "label": LABELS[method], "source": "policy", "sweep": True,
           "pick": p.get("pick", "median"), "rule": p.get("rule", ""), "batch": p["batch"], "arm": p["arm"],
           "run_id": row["run_id"], "seed": int(row["seed"]), "commit": row["commit"], "score": float(row["return_norm"]),
           "eval_return": float(row["return_raw"]), "eval_return_norm": float(row["return_norm"]),
           "eval_episodes": int(row["episodes"]), "checkpoint": "ckpt/final.pth"}
    for style in (SNU_STYLES if task == "snu_humanoid" else [None]):
        name = f"sweep_noise{sigma}_multi" + (f"_{style}" if style else "")
        mp4, meta = out_dir / f"{name}.mp4", out_dir / f"{name}.json"
        if mp4.exists() and meta.exists() and not args.force:
            continue
        t0 = time.time()
        info = render3d.render_clip(task, str(mp4), logdir=str(logdir), label=method, n_bodies=args.bodies,
                                    spacing=args.spacing, style=style, steps=cs["steps"], stride=cs["stride"],
                                    fps=cs["fps"], size=tuple(args.size))
        info = {k: v for k, v in info.items() if k not in ("run_cfg",)}
        out = dict(rec, file=f"{task}/{method}/{name}.mp4", multi=True, rollout=info, wall_seconds=round(time.time() - t0, 1))
        if style:
            out["style"] = style
        meta.write_text(json.dumps(out, indent=1, default=str))
        print(f"[{time.strftime('%H:%M:%S')}] {out['file']}  {out['wall_seconds']:.0f}s  "
              f"returns={[round(x) for x in info['returns']]}  resets={info.get('resets')}", flush=True)
    return rec


def build_sweep_index(out):
    """sweep_index.json: task -> method -> sigma -> files + provenance of the R68 sweep clips."""
    out = Path(out)
    idx = {}
    for meta in sorted(out.glob("*/*/sweep_noise*.json")):
        m = json.loads(meta.read_text())
        e = idx.setdefault(m["task"], {}).setdefault(m["method"], {}).setdefault(m["sigma"], {"files": {}})
        e["files"]["multi" + (f"_{m['style']}" if m.get("style") else "")] = m["file"]
        for k in ("label", "pick", "rule", "batch", "arm", "run_id", "seed", "commit", "score", "eval_return", "eval_episodes"):
            e[k] = m[k]
        e.setdefault("clip_returns", {})["multi" + (f"_{m['style']}" if m.get("style") else "")] = [
            round(x, 1) for x in m["rollout"].get("returns", [])]
    doc = {"_about": {"what": "R68 noise slider: median of five seeds (100-500) per method, task and sigma of the "
                               "fixed-corruption sweep (one corrupted demonstration set per task and sigma, seed 0)",
                      "generated": time.strftime("%Y-%m-%d %H:%M")}}
    for t in TASK_ORDER:
        if t in idx:
            doc[t] = {m: dict(sorted(v.items(), key=lambda kv: float(kv[0]))) for m, v in idx[t].items()}
    (out / "sweep_index.json").write_text(json.dumps(doc, indent=1))
    print(f"wrote {out / 'sweep_index.json'}")


def render_job(task, method, sigma, args, sel):
    from . import render3d

    styles = SNU_STYLES if task == "snu_humanoid" else [None]
    rec = {"task": task, "method": method, "sigma": sigma, "label": LABELS[method]}
    if method == "expert":
        demos = noisy_demos(task, sigma, args.out)
        rec.update(source="demo", demos=os.path.relpath(demos, args.out) if sigma != "0" else DEMOS[task])
        logdir = None
    else:
        arm = arm_of(method, sigma)
        row = sel.get((task, arm))
        if row is None:
            print(f"SKIP {task}/{method}/noise{sigma}: arm {arm} not in the snapshot")
            return None
        logdir = Path(args.results) / row["run_id"] / "results"
        if not (logdir / "ckpt/final.pth").exists() or not (logdir / "resolved_config.yaml").exists():
            print(f"MISSING {task}/{method}/noise{sigma}: run {row['run_id']} not downloaded")
            return None
        demos = None
        rec.update(source="policy", arm=arm, run_id=row["run_id"], seed=int(row["seed"]), commit=row["commit"],
                   eval_return=float(row["return_raw"]), eval_return_norm=float(row["return_norm"]),
                   eval_episodes=int(row["episodes"]), n_seeds=row["n_seeds"], checkpoint="ckpt/final.pth")
    cs = clip_settings(task)
    out_dir = Path(args.out) / task / method
    out_dir.mkdir(parents=True, exist_ok=True)
    for multi in (False, True):
        for style in styles:
            name = clip_name(sigma, multi, style)
            mp4 = out_dir / f"{name}.mp4"
            meta = out_dir / f"{name}.json"
            if mp4.exists() and meta.exists() and not args.force:
                continue
            t0 = time.time()
            info = render3d.render_clip(task, str(mp4), demos=str(demos) if demos else None,
                                        logdir=str(logdir) if logdir else None, label=method,
                                        n_bodies=args.bodies if multi else 1, spacing=args.spacing, style=style,
                                        steps=cs["steps"], stride=cs["stride"], fps=cs["fps"],
                                        size=tuple(args.size),
                                        root_demos=str(REPO / DEMOS[task]) if demos and sigma != "0" else None)
            info = {k: v for k, v in info.items() if k not in ("run_cfg",)}
            out = dict(rec, file=f"{task}/{method}/{name}.mp4", multi=multi, rollout=info,
                       wall_seconds=round(time.time() - t0, 1))
            if style:
                out["style"] = style
            meta.write_text(json.dumps(out, indent=1, default=str))
            r = info.get("returns") or info.get("demo_return")
            print(f"[{time.strftime('%H:%M:%S')}] {out['file']}  {out['wall_seconds']:.0f}s  "
                  f"returns={[round(x) for x in r] if r else None}  resets={info.get('resets')}", flush=True)
    return rec


def build_index(out):
    out = Path(out)
    idx = {}
    for meta in sorted(out.glob("*/*/noise*.json")):
        m = json.loads(meta.read_text())
        e = idx.setdefault(m["task"], {}).setdefault(m["method"], {}).setdefault(m["sigma"], {"files": {}})
        key = ("multi" if m["multi"] else "single") + (f"_{m['style']}" if m.get("style") else "")
        if m.get("pick"):  # another seed (median, lowest): its own entry, the best-seed fields stay as they are
            pk = e.setdefault("picks", {}).setdefault(m["pick"], {"files": {}})
            pk["files"][key] = m["file"]
            for k in ("score", "run_id", "seed", "commit", "arm", "checkpoint", "eval_return", "eval_return_norm",
                      "eval_episodes", "same_as"):
                if k in m:
                    pk[k] = m[k]
            pk.setdefault("clip_returns", {})[key] = [round(x, 1) for x in m["rollout"].get("returns", [])]
            pk.setdefault("clip_resets", {})[key] = m["rollout"].get("resets")
            continue
        e["files"][key] = m["file"]
        for k in ("label", "source", "arm", "run_id", "seed", "commit", "checkpoint", "eval_return",
                  "eval_return_norm", "eval_episodes", "n_seeds", "demos"):
            if k in m:
                e[k] = m[k]
        r = m["rollout"]
        if m["source"] == "demo":
            e.setdefault("demo_trajectories", {})[key] = r.get("trajectories")
            e.setdefault("demo_returns", {})[key] = [round(x, 1) for x in (r.get("demo_return") or [])]
        else:
            e.setdefault("clip_returns", {})[key] = [round(x, 1) for x in r.get("returns", [])]
            e.setdefault("clip_resets", {})[key] = r.get("resets")
        e["frames"], e["fps"], e["stride"] = r.get("frames"), r.get("fps"), r.get("stride")
    doc = {"_about": {
        "layout": "task -> method -> sigma -> files (+ provenance)",
        "sigma": "demonstration-noise level (0 = clean); expert: noise on the replayed demonstrations",
        "eval_return": "deterministic evaluation return of the run (mean over 128 episodes, snapshot_p3main.tsv)",
        "clip_returns": "return of each rendered body over the clip's steps only (not a full episode)",
        "picks": "sigma 0 only: other seeds of the method (median, lowest; R36), multi clips with their own "
                 "run_id, seed, score (the paper's normalised return of the run) and eval_return; the entry's own "
                 "fields are the best seed's",
        "best_baseline": BEST_BASELINE,
        "generated": time.strftime("%Y-%m-%d %H:%M"),
    }}
    for t in TASK_ORDER:
        if t in idx:
            doc[t] = {m: dict(sorted(v.items(), key=lambda kv: float(kv[0]))) for m, v in idx[t].items()}
    (out / "index.json").write_text(json.dumps(doc, indent=1))
    write_readme(out, doc)
    print(f"wrote {out / 'index.json'} and README.md")


def write_readme(out, doc):
    lines = [
        "# FOCUS website videos",
        "",
        "Shaded 3D renders (three.js r160 in headless Chromium, `mineral/render/` in the FOCUS code repository,",
        "branch `focus-wip`). One method per clip; `single` = one body, `multi` = 4 bodies 2 m apart (4 parallel envs of",
        "the policy, or demonstration trajectories 0-3). Locomotion: 600 simulation steps (60 Hz) rendered every 2nd",
        "step at 30 fps = 10 s real time. Cart-pole: the whole 240-step episode, every step at 30 fps (0.5x speed).",
        "SNU Humanoid: `skeleton` = the model's bone meshes, `muscles` = bones + the 152 muscles coloured by activation",
        "(blue relaxed -> red fully activated; activation = action, as the simulator applies it).",
        "",
        "Layout: `<task>/<method>/noise<sigma>_<single|multi>[_<style>].mp4`; each clip has a `.json` with its",
        "provenance. `index.json` is the machine-readable index (task -> method -> sigma -> files, run_id, seed, return).",
        "",
        "* **Expert**: kinematic replay of the demonstrations (`experts/demos/DFlex_*.pt`; noise sigma > 0: the noisy",
        "  copies from `scripts/focus/make_noisy_demos.py`, seed 0, identical to the files the noisy runs used; kept in",
        "  `_noisy_demos/`). The pose is the exact forward kinematics of each observation; the root translation, which",
        "  the observation does not contain, is integrated from the observed root velocity (checked against true",
        "  rollouts: < 4 cm error over 10 s).",
        "  The root translation of a noisy copy is integrated from the clean file it was made from (the translation",
        "  is not observed, so observation noise should not move the body over the ground); the root quaternion is",
        "  normalised before forward kinematics (noise makes it non-unit, which would scale the body). The noise is",
        "  on observations only, so the SNU muscle colours (from the stored actions) are those of the clean expert.",
        "  The return listed for a demonstration is the episode return stored in the file (the noisy copies keep the",
        "  clean rewards).",
        "* **Policies**: `ckpt/final.pth` of the best seed (highest deterministic eval return in",
        "  `results/data/snapshot_p3main.tsv`, i.e. mean of `scores.json: eval_scores/episode_rewards`, among runs that",
        "  reached the budget; seeds launched twice: latest launch), rolled out deterministically with the agent's own",
        "  `protocol_act` in the protocol's evaluation env (noise-free, stochastic_init, seed = run seed + 12345).",
        "  Policies trained on noisy demonstrations are evaluated in the same clean env. `clip_returns` in",
        "  `index.json` is each rendered body's return over the clip's steps only (600; cart-pole 240); `clip_resets` counts falls",
        "  (early termination resets the body to its start, which is visible in the clip).",
        "",
        "Regenerate (from the FOCUS code repository root, run files downloaded to the supervisor results folder):",
        "",
        "```",
        "python -m mineral.render.make_site_videos --list        # selection + runs still to download",
        "python -m mineral.render.make_site_videos               # all clips (existing ones are skipped; --force)",
        "python -m mineral.render.make_site_videos --index       # this README + index.json",
        "python -m mineral.render.make_site_videos --picks _picks_r36.tsv   # median / lowest seeds (R36)",
        "```",
        "",
    ]
    for t in TASK_ORDER:
        if t not in doc:
            continue
        lines += [f"## {t}", "", "| method | sigma | run_id | seed | commit | eval return | files |",
                  "|---|---|---|---|---|---|---|"]
        for m, bys in doc[t].items():
            for s, e in bys.items():
                files = ", ".join(f"`{os.path.basename(f)}`" for f in e["files"].values())
                if e.get("source") == "demo":
                    lines.append(f"| {LABELS.get(m, m)} | {s} | demo `{os.path.basename(e.get('demos', ''))}` | "
                                 f"traj {e.get('demo_trajectories', {}).get('single', [0])[0]} (multi 0-3) | | "
                                 f"{e.get('demo_returns', {}).get('single', [''])[0]} | {files} |")
                else:
                    best = " (best baseline)" if BEST_BASELINE.get(t) == m else ""
                    lines.append(f"| {LABELS.get(m, m)}{best} | {s} | `{e.get('run_id')}` | {e.get('seed')} | "
                                 f"{e.get('commit')} | {e.get('eval_return'):.1f} | {files} |")
        lines.append("")
    lines += [
        "## Median and lowest seed (R36)",
        "",
        "Besides the best seed, the median and the lowest seed of every policy entry at sigma = 0, as named in",
        "`_picks_r36.tsv` (website `tools/select_seeds.py`: score = the paper's normalised return from `return_raw`",
        "in `snapshot_p3main.tsv`, same pool as the best seed; lowest = lowest score; median = the seed closest to",
        "the median of the ten, ties: the lower). Only the `multi` clip, with exactly the settings of the best-seed",
        "clip (4 bodies, protocol eval env, seed = run seed + 12345, deterministic actions); file",
        "`noise0_multi[_<style>]_<pick>.mp4` next to it, `index.json`: `<task>.<method>[\"0\"].picks.<pick>` (files,",
        "run_id, seed, score, eval return, clip returns / resets).",
        "",
    ]
    for t in TASK_ORDER:
        rows = [(m, pk, e["picks"][pk]) for m, bys in doc.get(t, {}).items() for e in [bys.get("0", {})]
                for pk in ("median", "lowest") if pk in e.get("picks", {})]
        if not rows:
            continue
        lines += [f"### {t}", "", "| method | pick | run_id | seed | commit | score | eval return | files |",
                  "|---|---|---|---|---|---|---|---|"]
        for m, pk, e in rows:
            files = ", ".join(f"`{os.path.basename(f)}`" for f in e["files"].values())
            lines.append(f"| {LABELS.get(m, m)} | {pk} | `{e.get('run_id')}` | {e.get('seed')} | {e.get('commit')} | "
                         f"{e.get('score'):.3f} | {e.get('eval_return'):.1f} | {files} |")
        lines.append("")
    (Path(out) / "README.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--results", default=str(DEFAULT_RESULTS), help="supervisor results folder (<run_id>/results)")
    ap.add_argument("--data", default=str(DEFAULT_DATA), help="FOCUS results/data (manifest, snapshot)")
    ap.add_argument("--tasks", nargs="*", default=TASK_ORDER)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--sigmas", nargs="*", default=None)
    ap.add_argument("--bodies", type=int, default=4)
    ap.add_argument("--spacing", type=float, default=2.0)
    ap.add_argument("--size", type=int, nargs=2, default=[640, 360])
    ap.add_argument("--force", action="store_true", help="re-render existing clips")
    ap.add_argument("--list", action="store_true", help="print the selected runs and the ones missing locally")
    ap.add_argument("--index", action="store_true", help="only (re)write index.json and README.md")
    ap.add_argument("--picks", default=None, help="TSV of other seeds to render (task, method, pick, seed, run_id, "
                    "score): multi clips at sigma 0 named noise0_multi[_<style>]_<pick>")
    ap.add_argument("--picks_batches", default="p3main", help="snapshot batch(es) of the picked runs, comma-separated "
                    "(R66: p11window,p19bench for focus_w1)")
    ap.add_argument("--sweep", default=None, help="R68: TSV of sweep picks (task, method, sigma, batch, arm, seed, run_id, "
                    "score, commit); renders sweep_noise<sigma>_multi clips and writes sweep_index.json")
    args = ap.parse_args()

    if args.sweep:
        picks = [p for p in load_picks(args.sweep) if p["task"] in args.tasks]
        runs = load_runs(args.data, ",".join(sorted({p["batch"] for p in picks})))
        os.chdir(REPO)
        failed = []
        for p in picks:
            try:
                render_sweep(p, args, runs)
            except Exception as e:
                import traceback

                traceback.print_exc()
                failed.append(f"{p['task']}/{p['method']}/sweep{p['sigma']} {p['run_id']}: {type(e).__name__}: {e}")
                print(f"FAILED {failed[-1]}", flush=True)
        build_sweep_index(args.out)
        if failed:
            print("failed clips:\n  " + "\n  ".join(failed))
        return

    if args.index:
        build_index(args.out)
        return
    sel = load_selection(args.data)
    if args.picks:
        runs = load_runs(args.data, args.picks_batches)
        picks = [p for p in load_picks(args.picks)
                 if p["task"] in args.tasks and (args.methods is None or p["method"] in args.methods)]
        if args.list:
            for p in picks:
                have = (Path(args.results) / p["run_id"] / "results/ckpt/final.pth").exists()
                print(f"{p['task']:16s} {p['method']:14s} {p['pick']:7s} {p['run_id']}  seed {p['seed']:>4s}  "
                      f"score {p['score']:>6s}  {'ok' if have else 'MISSING'}")
            return
        os.chdir(REPO)
        failed = []
        for p in picks:
            try:
                render_pick(p, args, sel, runs)
            except Exception as e:  # report and go on
                import traceback

                traceback.print_exc()
                failed.append(f"{p['task']}/{p['method']}/{p['pick']} {p['run_id']}: {type(e).__name__}: {e}")
                print(f"FAILED {failed[-1]}", flush=True)
        build_index(args.out)
        if failed:
            print("failed clips:\n  " + "\n  ".join(failed))
        return
    jobs = [j for j in plan(args.tasks)
            if (args.methods is None or j[1] in args.methods) and (args.sigmas is None or j[2] in args.sigmas)]
    if args.list:
        missing = []
        for t, m, s in jobs:
            if m == "expert":
                continue
            row = sel.get((t, arm_of(m, s)))
            if row is None:
                print(f"{t:16s} {m:14s} {s:>4s}  NOT IN SNAPSHOT")
                continue
            have = (Path(args.results) / row["run_id"] / "results/ckpt/final.pth").exists()
            print(f"{t:16s} {m:14s} {s:>4s}  {row['run_id']}  seed {row['seed']:>4s}  {row['commit']}  "
                  f"{float(row['return_raw']):9.1f}  seeds {row['n_seeds']}  {'ok' if have else 'MISSING'}")
            if not have:
                missing.append(row["run_id"])
        print(f"{len(missing)} runs missing locally:", " ".join(sorted(set(missing))))
        return
    os.chdir(REPO)
    failed = []
    for t, m, s in jobs:
        try:
            render_job(t, m, s, args, sel)
        except Exception as e:  # report and go on: one broken run must not stop the batch
            import traceback

            traceback.print_exc()
            failed.append(f"{t}/{m}/noise{s}: {type(e).__name__}: {e}")
            print(f"FAILED {failed[-1]}", flush=True)
    build_index(args.out)
    if failed:
        print("failed clips:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    sys.exit(main())
