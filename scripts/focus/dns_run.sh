#!/usr/bin/env bash
# FOCUS on DiffNeuSim in candidj0/mineral:dns (torch 2.11.0+cu128; tested GPU: RTX 4090, sm_89).
#
#   scripts/focus/dns_run.sh [CLIPS_DIR] [hydra overrides...]
#
# Run from the repository root (mounted at /workspace). CLIPS_DIR holds the converted clips (default ~/data/diffneusim_clips);
# the demos are made from them once (experts/demos, git-ignored). Clips and demos derive from AMASS: local only, never shared.
# The engine's CUDA extensions compile on first use (about 10 min) into ~/data/mineral_dns_cache.
set -euo pipefail
CLIPS=${1:-$HOME/data/diffneusim_clips}
shift || true
CACHE=${DNS_CACHE:-$HOME/data/mineral_dns_cache}
IMAGE=${DNS_IMAGE:-candidj0/mineral:dns}
read -r -a EXTRA <<< "${DNS_DOCKER_ARGS:---gpus all}"   # e.g. a test on another GPU: "--device nvidia.com/gpu=all -e ..."
mkdir -p "$CACHE"
RUN=(docker run --rm "${EXTRA[@]}" --shm-size 8g -u "$(id -u):$(id -g)" -e PYTHONPATH=/workspace
     -e TORCH_EXTENSIONS_DIR=/cache/torch_extensions -e TRITON_CACHE_DIR=/cache/triton -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor
     -v "$CACHE:/cache" -v "$CLIPS:/clips:ro" -v "$(pwd):/workspace" -w /workspace "$IMAGE")
DEMOS=experts/demos/DiffNeuSim_kit8_demos1.pt
if [ ! -f "$DEMOS" ]; then
  "${RUN[@]}" python scripts/focus/dns_make_demos.py --refs /clips/KIT_8_WalkingStraightForwards09_poses.npz --out "$DEMOS"
fi
TASK=tasks/focus/dns/kit8_f_fix_ot__anneal.yaml
RUN_I=("${RUN[@]:0:2}" -i "${RUN[@]:2}")   # stdin for the script below
ARGS=$("${RUN_I[@]}" python - "$TASK" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1])); cfg.pop('sweep', None)
def fmt(v):
    if v is None: return 'null'
    if isinstance(v, bool): return 'true' if v else 'false'
    if isinstance(v, (list, tuple)): return '[' + ','.join(fmt(x) for x in v) + ']'
    return str(v)
out = []
def flat(p, v):
    if isinstance(v, dict):
        for k, x in v.items(): flat(f'{p}.{k}', x)
    else: out.append(f'{p}={fmt(v)}')
for k, v in cfg.items():
    if isinstance(v, dict) and 'name' in v:
        out.append(f"{k}={v['name']}")
        for kk, vv in v.items():
            if kk != 'name': flat(f'{k}.{kk}', vv)
    else: flat(k, v)
out = [('+' + o.replace('.+', '.')) if '.+' in o.split('=')[0] else o for o in out]
print(' '.join(f"'{o}'" for o in out if not o.startswith('logdir=')))
assert out, "no overrides"
PY
)
ARGS=$(printf '%s\n' "$ARGS" | tail -n 1)   # the CUDA image's entrypoint prints its banner on stdout first
LOGDIR="workdir/focus-dns-kit8-f_fix_ot__anneal/$(date +%Y%m%d-%H%M%S)"
eval "$(printf '%q ' "${RUN[@]}") python -m mineral.scripts.run $ARGS $(printf '%q ' "logdir=$LOGDIR" "$@")"
