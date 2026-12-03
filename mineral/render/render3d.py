"""Shaded 3D rendering of dflex rollouts, headless, via three.js in Chromium.

The matplotlib path in ``render_rollout.py`` draws flat 2D capsule silhouettes. That is legible but does not look like
a physics viewer: no ground plane, no shadow, no lighting, so limbs read as cut-out shapes rather than solids.

This renders the same geometry with a real renderer. Chromium is driven headless with SwiftShader (no GPU needed),
three.js builds capsule meshes from the segments ``ShapeSet`` produces, and a directional light with shadow mapping
casts onto a checkered ground -- the look of the SHAC project page and of MuJoCo's default viewer. The SNU Humanoid
can be drawn with its anatomical bone meshes (``snu_bones``) and its 152 muscles.

Frames are captured as sprite sheets rather than one screenshot per frame: Chromium costs ~1.5 s to start, so 300
individual invocations would take minutes per clip, while a few sheets of 30-40 frames take seconds.

Needs: chromium-browser (or chromium) on PATH, and mineral/render/viewer/three.module.js (three.js r160).
Snap-packaged Chromium cannot read files under /tmp, so the generated pages are written next to the output.

Example (repository root)::

    python -m mineral.render.render3d --env ant --logdir <run>/results --bodies 4 --out ant_focus_multi.mp4
    python -m mineral.render.render3d --env snu_humanoid --demos experts/demos/DFlex_snu_....pt \\
        --style muscles --out snu_expert_muscles.mp4
"""

import base64
import json
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
THREE = os.path.join(HERE, "viewer", "three.module.js")

# One colour per panel, and enough of them that a 4-panel comparison never reuses the expert's colour for a learner
# -- which otherwise reads as "this policy is the demonstration". The expert is warm, every learner is cool, so the
# reference reads as the reference at a glance. Blue is deliberately NOT the expert: in the muscle view blue means a
# relaxed muscle, and reusing it for the demonstration body collides with that legend.
PALETTE = {
    "expert": "0xc98a3c",
    "learner": "0x3f7fbf",
    "third": "0x4a9e6a",
    "fourth": "0x8a6fb0",
    "fifth": "0x3f9fa8",
}

# Colour is a property of the METHOD, not of the panel position, so a method has the same colour in every clip.
METHOD_COLOURS = {
    "expert": "0xc98a3c",          # amber -- the reference, warm against cool learners
    "focus": "0x3f7fbf",           # blue   -- FOCUS (OT alignment, the main arm)
    "focus-dtw": "0x8a6fb0",       # purple -- FOCUS with soft-DTW alignment
    "focus-noalign": "0x4a9e6a",   # green  -- FOCUS without alignment
    "baseline": "0x7a8794",        # slate  -- state-only baselines
}


def method_key(label):
    """Label as written on a panel -> canonical method key, or None."""
    s = str(label).lower().replace("_", "-")
    if "expert" in s or "demo" in s:
        return "expert"
    if "focus" in s:
        if "dtw" in s:
            return "focus-dtw"
        if "noalign" in s or "no-align" in s or "no align" in s:
            return "focus-noalign"
        return "focus"
    if s.startswith("bl") or any(b in s for b in ("lwail", "ild", "gaifo", "bco", "opolo", "gail", "pwil", "dac")):
        return "baseline"
    return None


def colour_for(label, index=0):
    """three.js hex for a panel; falls back to the positional palette."""
    k = method_key(label)
    if k in METHOD_COLOURS:
        return METHOD_COLOURS[k]
    return list(PALETTE.values())[index % len(PALETTE)]


def rgb_for(label, index=0):
    v = int(colour_for(label, index), 16)
    return ((v >> 16) & 255, (v >> 8) & 255, v & 255)


LABEL_STRIP = 30


def _label_font(size=14):
    from PIL import ImageFont

    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                 "/usr/share/fonts/TTF/DejaVuSans.ttf"):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _draw_labels(canvas, row, labels, strip=LABEL_STRIP):
    """Per-panel name, preceded by a small square in the method's colour (the bone meshes are all ivory, and in the
    muscle view blue and red are already spoken for by activation)."""
    from PIL import ImageDraw

    d = ImageDraw.Draw(canvas)
    font = _label_font()
    truetype = hasattr(font, "path")
    x = 0
    for k, (im, lab) in enumerate(zip(row, labels)):
        top = (strip - 12) // 2
        d.rounded_rectangle([x + 12, top, x + 24, top + 12], radius=3, fill=rgb_for(lab, k))
        if truetype:
            d.text((x + 32, strip // 2), str(lab), fill=(40, 44, 52), font=font, anchor="lm")
        else:
            d.text((x + 32, top), str(lab), fill=(40, 44, 52), font=font)
        x += im.width


def _chromium():
    for b in ("chromium-browser", "chromium", "google-chrome"):
        p = shutil.which(b)
        if p:
            return p
    raise RuntimeError("no chromium on PATH; cannot render in 3D")


# ------------------------------------------------------------------ scene ----

# Per-environment camera. Distance and look-height are set from each model's own size: Ant is wide and low, the
# Humanoid is tall, and a single camera either clips the Ant's legs or leaves the Hopper tiny in frame.
#   dist, height: camera distance from / height above the tracked point; yaw: angle about +y from the +z axis
#   (0 = side view, pi/2 = from the front); look: height of the point looked at; fov: vertical field of view.
#   track: follow the bodies (False: fixed camera, the cart-pole); multi: overrides for several bodies in a row,
#   with dist_per_body added per body beyond the first.
CAMERAS = {
    "hopper":          {"dist": 3.6, "height": 1.30, "yaw": 0.50, "look": 0.80},
    "ant":             {"dist": 4.2, "height": 1.35, "yaw": 0.70, "look": 0.45},
    "humanoid":        {"dist": 4.4, "height": 1.30, "yaw": 0.55, "look": 0.75},
    "snu_humanoid":    {"dist": 2.9, "height": 1.05, "yaw": 0.62, "look": 0.60},
    "cheetah":         {"dist": 3.6, "height": 1.00, "yaw": 0.35, "look": 0.45},
    "cartpoleswingup": {"dist": 4.6, "height": 1.70, "yaw": 0.00, "look": 1.35, "track": False},
}
MULTI = {
    "hopper":          {"dist": 3.4, "height": 2.2, "yaw": 0.85, "look": 0.55, "dist_per_body": 1.55},
    "ant":             {"dist": 4.0, "height": 2.8, "yaw": 1.20, "look": 0.30, "dist_per_body": 1.55},
    "humanoid":        {"dist": 4.0, "height": 2.6, "yaw": 1.20, "look": 0.75, "dist_per_body": 1.55},
    "snu_humanoid":    {"dist": 3.2, "height": 2.2, "yaw": 1.20, "look": 0.55, "dist_per_body": 1.55},
    "cheetah":         {"dist": 3.6, "height": 2.2, "yaw": 0.80, "look": 0.35, "dist_per_body": 1.55},
    "cartpoleswingup": {"dist": 6.0, "height": 3.2, "yaw": 0.55, "look": 0.90, "dist_per_body": 1.55,
                        "track": False},
}

# Scene extras per task. The cart-pole is mounted 2.5 m up with no ground in dflex; it is lowered (y_shift) so the
# hanging pole clears a ground that still anchors the view, and its rail (a box in the URDF without a collision shape)
# is drawn with two posts.
SCENE = {
    "cartpoleswingup": {"y_shift": -1.25, "rail": {"half": 4.0, "y": 2.5, "r": 0.025}},
}

# SNU Humanoid: the dflex model's collision geometry is 11 boxes, which render as a blob; its own bone meshes are the
# readable view. "skeleton" draws those bones, "muscles" adds the 152 muscles coloured by activation.
DEFAULT_STYLE = {
    "snu_humanoid": "skeleton",
    "hopper": "capsule",
    "ant": "capsule",
    "humanoid": "capsule",
    "cheetah": "capsule",
    "cartpoleswingup": "capsule",
}


def camera_for(env_name, n_bodies, spacing=2.0):
    if n_bodies <= 1:
        cam = dict(CAMERAS[env_name])
    else:
        cam = dict(MULTI[env_name])
        cam["dist"] = cam["dist"] + cam.pop("dist_per_body") * (n_bodies - 1) * spacing / 2.0
    cam.setdefault("track", True)
    cam.setdefault("fov", 32)
    return cam


def _r(x, nd=4):
    return round(float(x), nd)


def frame_payload(frame, n_bodies=1, y_shift=0.0):
    """One Frame -> JSON-ready dict; also the camera target (centre of the bodies)."""
    sh = np.array([0.0, y_shift, 0.0])
    # JSON has no NaN: one non-finite value would blank a whole sprite sheet, so non-finite parts are dropped
    ok = lambda *xs: all(np.all(np.isfinite(np.asarray(x, dtype=float))) for x in xs)
    caps = [[_r(p0[0]), _r(p0[1] + y_shift), _r(p0[2]), _r(p1[0]), _r(p1[1] + y_shift), _r(p1[2]), _r(r)]
            for p0, p1, r in frame.segs if ok(p0, p1, r)]
    boxes = [[*(_r(v) for v in (c + sh)), *(_r(v, 5) for v in q), *(_r(v) for v in h)]
             for c, q, h in frame.boxes if ok(c, q, h)]
    lines = []
    for pl, act in frame.muscles or []:
        if ok(pl, act):
            lines.append([[[_r(x), _r(y + y_shift), _r(z)] for x, y, z in pl], _r(act, 3)])
    bones = [[int(b), name, [_r(v) for v in p], [_r(v, 5) for v in q]]
             for b, name, p, q in (frame.bones or []) if ok(p, q)]
    if n_bodies > 1 or not caps:
        # several bodies: the middle of the row; a bone view: the pelvis (a mean over bone origins drifts toward
        # whichever limb is extended, so the figure slides around the frame)
        r = frame.roots[np.isfinite(frame.roots).all(1)]
        c = r.mean(0) if len(r) else np.zeros(3)
        centre = [_r(c[0]), _r(c[2])]
    else:
        # Track the body in BOTH x and z. Tracking x alone and looking at z=0 means a policy that drifts sideways
        # walks away from the camera, and clips of different methods end up at different apparent scales.
        pts = np.array([[c[0], c[2]] for c in caps] + [[c[3], c[5]] for c in caps]).reshape(-1, 2)
        centre = [_r(pts[:, 0].mean()), _r(pts[:, 1].mean())] if len(pts) else [0.0, 0.0]
    return {"caps": caps, "boxes": boxes, "lines": lines, "bones": bones, "c": centre}


def _smooth_centres(payload, window):
    """Moving average of the camera target, so the camera does not shake with the gait (a hopping body's capsule
    centroid moves back and forth every stride)."""
    if window <= 1 or len(payload) < 2:
        return
    c = np.array([p["c"] for p in payload], dtype=float)
    k = np.ones(window) / window
    pad = window // 2
    cp = np.pad(c, ((pad, window - 1 - pad), (0, 0)), mode="edge")
    sm = np.stack([np.convolve(cp[:, i], k, mode="valid") for i in range(2)], 1)
    for p, v in zip(payload, sm):
        p["c"] = [_r(v[0]), _r(v[1])]


def _page(payload, cw, ch, cols, rows, colour, cam, geo=None, scene=None):
    """Self-contained HTML. The data is inlined because fetch() is blocked on file:// and we would otherwise need a
    web server just to read our own JSON."""
    data = base64.b64encode(json.dumps({"frames": payload, "geo": geo or {}}).encode()).decode()
    return f"""<!doctype html><html><head><meta charset="utf-8"></head>
<body style="margin:0;background:#ffffff">
<canvas id="c" width="{cols * cw}" height="{rows * ch}"></canvas>
<script id="payload" type="application/octet-stream">{data}</script>
<script type="module">
import * as THREE from './three.module.js';

const D = JSON.parse(atob(document.getElementById('payload').textContent));
const FR = D.frames;
const CW = {cw}, CH = {ch}, COLS = {cols}, ROWS = {rows};
const CAM = {json.dumps(cam)};
const SCENE = {json.dumps(scene or {})};

function b64(s, T) {{
  const bin = atob(s), buf = new ArrayBuffer(bin.length), u8 = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new T(buf);
}}

const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({{canvas, antialias: true}});
renderer.setSize(COLS * CW, ROWS * CH, false);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.setScissorTest(true);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf2f5f8);

// Checkered ground: the single strongest cue that this is a physics viewer, and it gives the eye a fixed reference
// so forward motion is visible.
const tex = (() => {{
  const s = 256, cv = document.createElement('canvas');
  cv.width = cv.height = s;
  const g = cv.getContext('2d');
  g.fillStyle = '#e9edf2'; g.fillRect(0, 0, s, s);
  g.fillStyle = '#dde3ea';
  g.fillRect(0, 0, s / 2, s / 2); g.fillRect(s / 2, s / 2, s / 2, s / 2);
  const t = new THREE.CanvasTexture(cv);
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(60, 60);
  t.anisotropy = 4;
  return t;
}})();
const ground = new THREE.Mesh(
  new THREE.PlaneGeometry(240, 240),
  new THREE.MeshStandardMaterial({{map: tex, roughness: 0.98, metalness: 0.0}}));
ground.rotation.x = -Math.PI / 2;
ground.position.y = 0;
ground.receiveShadow = true;
scene.add(ground);
// The plane is finite, so a fast policy runs off it. Keep it centred under the camera target and slide the texture
// back by the same amount, so the checkers stay anchored in world space and forward motion is still visible.
const TILE = 240 / 60;

const key = new THREE.DirectionalLight(0xffffff, 2.3);
key.position.set(4, 8, 5);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
key.shadow.camera.near = 0.5; key.shadow.camera.far = 40;
const S = 3.2 + (CAM.shadow_extra || 0);
key.shadow.camera.left = -S; key.shadow.camera.right = S;
key.shadow.camera.top = S; key.shadow.camera.bottom = -S;
key.shadow.bias = -0.0015;
scene.add(key);
scene.add(key.target);
scene.add(new THREE.AmbientLight(0xffffff, 0.45));
scene.add(new THREE.HemisphereLight(0xcfe0ff, 0x586070, 0.55));

const body = new THREE.MeshStandardMaterial({{color: {colour}, roughness: 0.42, metalness: 0.04}});
const joint = new THREE.MeshStandardMaterial({{color: 0xf0f3f7, roughness: 0.35, metalness: 0.05}});
// Bone-like material: warm off-white, matte. This is what reads as a skeleton rather than a toy.
const boneMat = new THREE.MeshStandardMaterial({{color: 0xeae3d2, roughness: 0.68, metalness: 0.0}});
const railMat = new THREE.MeshStandardMaterial({{color: 0x8f98a3, roughness: 0.5, metalness: 0.3}});

const camera = new THREE.PerspectiveCamera(CAM.fov, CW / CH, 0.05, 160);
const group = new THREE.Group();
scene.add(group);

// static scene extras: the cart-pole rail and its posts
if (SCENE.rail) {{
  const R = SCENE.rail, y = R.y + (SCENE.y_shift || 0);
  for (const z of (SCENE.rail_z || [0])) {{
    const rail = new THREE.Mesh(new THREE.CylinderGeometry(R.r, R.r, 2 * R.half, 12), railMat);
    rail.rotation.z = Math.PI / 2; rail.position.set(0, y, z); rail.castShadow = true; scene.add(rail);
    for (const x of [-R.half, R.half]) {{
      const post = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, y, 10), railMat);
      post.position.set(x, y / 2, z); post.castShadow = true; scene.add(post);
    }}
  }}
}}

// bone meshes, shared geometry; one mesh per (body, bone) is created on first use
const boneGeo = {{}};
for (const [name, g] of Object.entries(D.geo)) {{
  const bg = new THREE.BufferGeometry();
  bg.setAttribute('position', new THREE.BufferAttribute(b64(g.v, Float32Array), 3));
  bg.setIndex(new THREE.BufferAttribute(b64(g.f, Uint32Array), 1));
  bg.computeVertexNormals();
  boneGeo[name] = bg;
}}
const boneObj = {{}};
function boneMesh(b, name) {{
  const k = b + ':' + name;
  if (!boneObj[k]) {{
    if (!boneGeo[name]) return null;
    const m = new THREE.Mesh(boneGeo[name], boneMat);
    m.castShadow = true; scene.add(m); boneObj[k] = m;
  }}
  return boneObj[k];
}}

function clear(g) {{
  while (g.children.length) {{
    const c = g.children.pop();
    if (c.geometry) c.geometry.dispose();
    if (c.material && c.material !== body && c.material !== joint) c.material.dispose();
  }}
}}

function capsule(p0, p1, r, mat) {{
  const a = new THREE.Vector3(p0[0], p0[1], p0[2]);
  const b = new THREE.Vector3(p1[0], p1[1], p1[2]);
  const d = new THREE.Vector3().subVectors(b, a);
  const len = d.length();
  let m;
  if (len < 1e-6) {{
    m = new THREE.Mesh(new THREE.SphereGeometry(r, 20, 14), mat);
  }} else {{
    m = new THREE.Mesh(new THREE.CapsuleGeometry(r, len, 10, 18), mat);
    // CapsuleGeometry runs along +Y; rotate that onto the segment direction.
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize());
  }}
  m.position.copy(a).add(b).multiplyScalar(0.5);
  m.castShadow = true;
  return m;
}}

// Muscle colour runs blue (relaxed) to red (fully activated); activation is the action divided by the muscle's
// strength, which is exactly what the simulator applies. Two stops: an HSL sweep would pass through cyan, green and
// yellow and read as a rainbow rather than "relaxed vs contracted".
const REST = new THREE.Color(0x2f6fb8), FIRED = new THREE.Color(0xd4322f);
function muscleColour(a) {{ return REST.clone().lerp(FIRED, Math.min(1, Math.max(0, a))); }}

function build(fr) {{
  clear(group);
  for (const c of fr.caps) {{
    group.add(capsule([c[0], c[1], c[2]], [c[3], c[4], c[5]], c[6], body));
    if (CAM.style === "skeleton" && !fr.bones.length) {{
      // Ball joints at the bone ends read as an articulated figure rather than a set of disconnected sticks.
      for (const p of [[c[0], c[1], c[2]], [c[3], c[4], c[5]]]) {{
        const j = new THREE.Mesh(new THREE.SphereGeometry(c[6] * 1.75, 16, 12), joint);
        j.position.set(p[0], p[1], p[2]); j.castShadow = true;
        group.add(j);
      }}
    }}
  }}
  for (const b of fr.boxes) {{
    const m = new THREE.Mesh(new THREE.BoxGeometry(2 * b[7], 2 * b[8], 2 * b[9]), body);
    m.position.set(b[0], b[1], b[2]); m.quaternion.set(b[3], b[4], b[5], b[6]);
    m.castShadow = true; group.add(m);
  }}
  for (const [pts, act] of fr.lines) {{
    if (pts.length < 2) continue;
    const curve = new THREE.CatmullRomCurve3(pts.map(p => new THREE.Vector3(p[0], p[1], p[2])));
    const col = muscleColour(act);
    const m = new THREE.Mesh(
      new THREE.TubeGeometry(curve, Math.max(6, pts.length * 3), 0.0055, 5, false),
      new THREE.MeshStandardMaterial({{color: col, roughness: 0.45, emissive: col,
                                      emissiveIntensity: 0.10 + 0.25 * Math.min(1, Math.max(0, act))}}));
    group.add(m);
  }}
  for (const o of Object.values(boneObj)) o.visible = false;
  for (const [b, name, p, q] of fr.bones) {{
    const o = boneMesh(b, name);
    if (!o) continue;
    o.visible = true;
    o.position.set(p[0], p[1], p[2]);
    o.quaternion.set(q[0], q[1], q[2], q[3]);
  }}
}}

function place(fr) {{
  const cx = CAM.track ? fr.c[0] : 0, cz = CAM.track ? fr.c[1] : 0;
  const d = CAM.dist, h = CAM.height;
  camera.position.set(cx + d * Math.sin(CAM.yaw), h, cz + d * Math.cos(CAM.yaw));
  camera.lookAt(cx, CAM.look, cz);
  ground.position.set(cx, 0, cz);
  tex.offset.set(cx / TILE, -cz / TILE);
  key.position.set(cx + 4, 8, cz + 5);
  key.target.position.set(cx, 0, cz);
  key.target.updateMatrixWorld();
}}

for (let i = 0; i < FR.length; i++) {{
  const col = i % COLS, row = Math.floor(i / COLS);
  const x = col * CW, y = (ROWS - 1 - row) * CH;   // WebGL origin is bottom-left
  build(FR[i]); place(FR[i]);
  renderer.setViewport(x, y, CW, CH);
  renderer.setScissor(x, y, CW, CH);
  renderer.render(scene, camera);
}}
document.title = "done";
</script></body></html>
"""


def _shoot(chrome, page, png, width, height, timeout=300, retries=2):
    """Screenshot one sheet. Headless SwiftShader Chromium occasionally hangs on a page it renders fine on a second
    try, so a sheet that is not done within ``timeout`` seconds is killed (with its whole process group: Chromium's
    zygote and GPU processes outlive the browser process otherwise) and tried again."""
    import signal

    cmd = [chrome, "--headless=new", "--no-sandbox", "--disable-gpu",
           "--enable-unsafe-swiftshader", "--allow-file-access-from-files",
           "--hide-scrollbars", "--virtual-time-budget=600000",
           f"--screenshot={png}", f"--window-size={width},{height}",
           f"file://{page}"]
    for attempt in range(retries + 1):
        if os.path.exists(png):
            os.remove(png)
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            print(f"chromium timed out on {os.path.basename(page)} (attempt {attempt + 1})", flush=True)
            continue
        if os.path.exists(png):
            return png
    raise RuntimeError(f"chromium produced no screenshot for {page}")


def _shoot_many(jobs, workers=None):
    """Rasterize sheets concurrently.

    Chromium here is software-rasterizing (no GPU in headless), so a sheet is pure CPU. Each sheet is an independent
    process writing its own PNG, so they parallelize directly.
    """
    from concurrent.futures import ThreadPoolExecutor

    if workers is None:
        # SwiftShader is itself multithreaded, so more processes than this oversubscribe the cores: each sheet then
        # takes long enough to trip its own timeout, and total throughput barely improves.
        workers = int(os.environ.get("RENDER3D_WORKERS", max(1, min(3, (os.cpu_count() or 4) // 4))))
    if workers == 1 or len(jobs) == 1:
        for j in jobs:
            _shoot(*j)
        return
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda j: _shoot(*j), jobs))


def bone_geometry(bones):
    """snu_bones.load_bones(...) -> {name: {v, f}} base64 buffers for the page."""
    geo = {}
    for name, b in (bones or {}).items():
        geo[name] = {"v": base64.b64encode(b["verts"].astype(np.float32).tobytes()).decode(),
                     "f": base64.b64encode(b["faces"].astype(np.uint32).tobytes()).decode()}
    return geo


def render_sheets(payload, out_dir, colour, cam, size=(640, 360), per_sheet=30, geo=None, scene=None,
                  timeout=300):
    """Render payload frames to sprite-sheet PNGs; returns [(png, cols, rows, n)]."""
    cw, ch = size
    os.makedirs(out_dir, exist_ok=True)
    # three.module.js must sit beside the page: file:// module imports are resolved relative to the document.
    shutil.copy(THREE, os.path.join(out_dir, "three.module.js"))
    chrome = _chromium()
    sheets, jobs = [], []
    for start in range(0, len(payload), per_sheet):
        chunk = payload[start:start + per_sheet]
        cols = int(math.ceil(math.sqrt(len(chunk) * ch / cw)))
        rows = int(math.ceil(len(chunk) / cols))
        page = os.path.join(out_dir, f"sheet_{start:05d}.html")
        png = os.path.join(out_dir, f"sheet_{start:05d}.png")
        with open(page, "w") as f:
            f.write(_page(chunk, cw, ch, cols, rows, colour, cam, geo=geo, scene=scene))
        jobs.append((chrome, page, png, cols * cw, rows * ch, timeout))
        sheets.append((png, cols, rows, len(chunk)))
    _shoot_many(jobs)
    return sheets


def frames_from_sheets(sheets, size):
    """Slice sprite sheets back into individual frames, in order."""
    from PIL import Image

    cw, ch = size
    out = []
    for png, cols, rows, n in sheets:
        im = Image.open(png).convert("RGB")
        for i in range(n):
            c, r = i % cols, i // cols
            out.append(im.crop((c * cw, r * ch, (c + 1) * cw, (r + 1) * ch)))
    return out


class FFmpegWriter:
    """Raw RGB frames piped to the system ffmpeg (H.264, yuv420p, web-friendly ``+faststart``).

    imageio's ffmpeg plugin is not a dependency of this project, so the ffmpeg binary is called directly.
    """

    def __init__(self, path, fps, crf=20):
        self.path, self.fps, self.crf, self.proc = path, fps, crf, None

    def append_data(self, im):
        im = np.ascontiguousarray(np.asarray(im, dtype=np.uint8)[..., :3])
        if self.proc is None:
            h, w = im.shape[:2]
            ff = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
            self.proc = subprocess.Popen(
                [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                 "-r", str(self.fps), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(self.crf),
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.path],
                stdin=subprocess.PIPE)
        self.proc.stdin.write(im.tobytes())

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed writing {self.path}")


def render_video(frame_sets, labels, out_path, env_name, n_bodies=1, spacing=2.0, style="capsule",
                 size=(640, 360), fps=30, cam=None, bones=None, show_labels=True, smooth=9):
    """Shaded 3D video, one panel per frame set (one set: a single-method clip). Returns the output path."""
    from PIL import Image

    cam = dict(cam or camera_for(env_name, n_bodies, spacing))
    cam["style"] = style
    if n_bodies > 1:
        cam["shadow_extra"] = 0.5 * (n_bodies - 1) * spacing
    scene = dict(SCENE.get(env_name, {}))
    if "rail" in scene:
        scene["rail_z"] = [float(v) for v in (np.arange(n_bodies) - 0.5 * (n_bodies - 1)) * spacing]
    geo = bone_geometry(bones)
    n = min(len(f) for f in frame_sets)
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    work = tempfile.mkdtemp(prefix="r3d_", dir=out_dir)
    try:
        panels = []
        for k, fs in enumerate(frame_sets):
            payload = [frame_payload(f, n_bodies, scene.get("y_shift", 0.0)) for f in fs[:n]]
            _smooth_centres(payload, smooth)
            sheets = render_sheets(payload, os.path.join(work, f"p{k}"), colour_for(labels[k], k), cam,
                                   size=size, geo=geo, scene=scene)
            panels.append(frames_from_sheets(sheets, size))
        strip = LABEL_STRIP if show_labels else 0
        writer = FFmpegWriter(out_path, fps)
        try:
            for t in range(n):
                row = [p[t] for p in panels]
                w = sum(im.width for im in row)
                canvas = Image.new("RGB", (w, row[0].height + strip), "white")
                x = 0
                for im in row:
                    canvas.paste(im, (x, strip))
                    x += im.width
                if show_labels:
                    _draw_labels(canvas, row, labels)
                writer.append_data(np.asarray(canvas))
        finally:
            writer.close()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return out_path


def render_clip(env_name, out_path, demos=None, logdir=None, label=None, n_bodies=1, spacing=2.0, style=None,
                steps=600, stride=2, fps=30, size=(640, 360), traj=0, device="cpu", show_labels=False,
                root_demos=None):
    """Roll out (demo or policy) and render one single-method clip. Returns the rollout info dict."""
    import time

    from omegaconf import OmegaConf

    from . import render_rollout as rr

    style = style or DEFAULT_STYLE.get(env_name, "capsule")
    use_bones = env_name == "snu_humanoid" and style in ("skeleton", "muscles")
    # the policy's env is the protocol's evaluation env (its seed: run seed + 12345); a demo replay only needs FK
    run_cfg = OmegaConf.load(os.path.join(logdir, "resolved_config.yaml")) if logdir else None
    seed = int(run_cfg.seed) + 12345 if run_cfg is not None else 0
    t0 = time.time()
    env = rr.make_env(env_name, n_bodies, device, seed=seed, run_cfg=run_cfg)
    bones = None
    if use_bones:
        from . import snu_bones

        bones = snu_bones.load_bones(env, device)
    if demos:
        frames, _, info = rr.frames_from_demo(env, env_name, demos, steps, traj, device, style=style,
                                              n_bodies=n_bodies, spacing=spacing, stride=stride, bones=bones,
                                              root_demos=root_demos)
        info["source"] = "demo"
        if root_demos:
            info["root_from"] = str(root_demos)
    else:
        frames, _, info = rr.frames_from_policy(env, logdir, steps, device, style=style, n_bodies=n_bodies,
                                                spacing=spacing, stride=stride, bones=bones)
        info.pop("run_cfg", None)
        info["source"] = "policy"
        info["returns"] = info["returns"][:n_bodies]
        info["resets"] = info["resets"][:n_bodies]
    t1 = time.time()
    render_video([frames], [label or ("expert" if demos else "policy")], out_path, env_name, n_bodies=n_bodies,
                 spacing=spacing, style=style, size=size, fps=fps, bones=bones, show_labels=show_labels)
    info.update(rollout_seconds=round(t1 - t0, 1), render_seconds=round(time.time() - t1, 1), frames=len(frames),
                fps=fps, stride=stride, style=style, bodies=n_bodies, spacing=spacing)
    return info


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, choices=sorted(CAMERAS))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--demos", help="demonstration file (kinematic replay)")
    src.add_argument("--logdir", help="run results folder: resolved_config.yaml and ckpt/final.pth")
    ap.add_argument("--label", default=None, help="method name; sets the body colour (and the label, with --labels)")
    ap.add_argument("--labels", action="store_true", help="draw the label strip above the clip")
    ap.add_argument("--bodies", type=int, default=1, help="bodies side by side (parallel envs / demo trajectories)")
    ap.add_argument("--spacing", type=float, default=2.0, help="lateral distance between bodies (m)")
    ap.add_argument("--traj", type=int, default=0, help="first demonstration trajectory")
    ap.add_argument("--root-demos", default=None,
                    help="demonstrations to integrate the root translation from (the clean file of a noisy copy)")
    ap.add_argument("--steps", type=int, default=600, help="simulation steps (60 Hz)")
    ap.add_argument("--stride", type=int, default=2, help="render every k-th step (2 at 30 fps = real time)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", default="640x360")
    ap.add_argument("--style", default=None, choices=["capsule", "skeleton", "muscles"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    w, h = (int(v) for v in args.size.lower().split("x"))
    info = render_clip(args.env, args.out, demos=args.demos, logdir=args.logdir, label=args.label,
                       n_bodies=args.bodies, spacing=args.spacing, style=args.style, steps=args.steps,
                       stride=args.stride, fps=args.fps, size=(w, h), traj=args.traj, device=args.device,
                       show_labels=args.labels, root_demos=args.root_demos)
    print(json.dumps({k: v for k, v in info.items() if k != "run_cfg"}, indent=1, default=str))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
