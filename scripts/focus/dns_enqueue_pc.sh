#!/usr/bin/env bash
# Enqueue FOCUS on DiffNeuSim on the pc pilot host (RTX 4090) through the cluster supervisor.
#
#   scripts/focus/dns_enqueue_pc.sh SEED [spawner args...]     e.g. scripts/focus/dns_enqueue_pc.sh 10 --set agent.shac.max_epochs=20
#
# The clip and the demos are read from the pc's shared inputs folder, mounted read-only, never shipped with a run:
#   $MCP_RUNS_DIR/inputs/diffneusim_clips/KIT_8_WalkingStraightForwards09_poses.npz  -> /workspace/diffneusim_clips
#   $MCP_RUNS_DIR/inputs/experts/demos/DiffNeuSim_kit8_demos1.pt                    -> /workspace/experts/demos
# They derive from AMASS (MuscleMimic's retargets): local machines only, never in the repository, an image or an upload.
# The commit must be pushed to origin/focus-dns. Prints the run ID.
set -euo pipefail
seed=$1; shift
cd "$(dirname "$0")/../.."
uv run --locked python spawner.py --task_name focus --env_files dns/kit8_f_fix_ot__anneal.yaml \
  --deployment slurm --docker --container docker --docker_image candidj0/mineral:dns --docker_args '--shm-size 8g' \
  --cluster pc --supervisor_dir /home/joao/docker/cluster-supervisor/data --no-deploy_now --enqueue --priority 40 \
  --git_commit HEAD --git_branch focus-dns --runtime 12h --packable --gpu_share 0.3 --gpu_mem_gb 8 \
  --expected_seconds 4200 --resumable --mcp_input diffneusim_clips --mcp_input experts/demos \
  --set task.env.refs=diffneusim_clips/KIT_8_WalkingStraightForwards09_poses.npz --set seed="$seed" "$@" 2>&1 \
  | grep -E "^Enqueued run|rror"
