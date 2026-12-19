#!/usr/bin/env bash
# Enqueue the replays make_bodies_replays.py prepared (names on stdin or as arguments); appends to results/data/bodies_replays.tsv.
# The demonstration folder must be mounted explicitly (--mcp_input): --attach_input drops the spawner's default mount.
set -euo pipefail
cd "$(dirname "$0")/../.."
C=$(git rev-parse HEAD)
if [ $# -eq 0 ]; then mapfile -t names; else names=("$@"); fi
for n in "${names[@]}"; do
  [ -n "$n" ] || continue
  id=$(uv run --locked python spawner.py --task_name focus --env_files dns/bodies/replay/$n.yaml --entry 'python scripts/focus/dns_walk_replay.py' \
    --deployment slurm --docker --docker_image '$HOME/docker/mineral_dns.sif' --gpu_constraint 'COMPUTE_TYPE_TURING|COMPUTE_TYPE_AMPERE' \
    --gpu_memory 20 --supervisor_dir "$HOME/docker/cluster-supervisor/data" --no-deploy_now --enqueue --priority 96 --runtime 2h \
    --git_commit "$C" --git_branch focus-dns --mcp_input experts/demos \
    --attach_input "replay_in=$HOME/Desktop/ilfo_simlab/shared/attach/bodies_replay_in/$n" 2>&1 | grep -oE "Enqueued run [0-9a-f]+" | awk '{print $3}' || true)
  printf '%s\t%s\t\n' "$n" "$id" | tee -a ../results/data/bodies_replays.tsv
done
