"""Replays of the three-body imitation runs (as R47's: scripts/focus/dns_walk_replay.py, 64 deterministic and 64 sampled
episodes of the final policy from the task's starts; distance, speed, gait period, full episodes, task return).

    python scripts/focus/make_bodies_replays.py      # for every finished run of results/data/bodies_runs.tsv without one

Per run: copies its resolved_config.yaml and ckpt/final.pth (the supervisor's local copy) to
shared/attach/bodies_replay_in/<name>/ (attached to the replay job as replay_in, policy only), writes
tasks/focus/dns/bodies/replay/<name>.yaml and prints the names ready to enqueue (one per line).
"""

import csv
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[2]
FOCUS = ROOT.parent
DATA = FOCUS / "results/data"
RESULTS = pathlib.Path.home() / "docker/cluster-supervisor/results"
SUP = pathlib.Path.home() / "docker/cluster-supervisor/data"
ATTACH = FOCUS.parent / "shared/attach/bodies_replay_in"
OUT = ROOT / "tasks/focus/dns/bodies/replay"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ready = []
    for r in csv.DictReader(open(DATA / "bodies_runs.tsv"), delimiter="\t"):
        name, rid = r["name"], r["train_run"]
        if (OUT / f"{name}.yaml").exists() or not (SUP / "completed" / f"{rid}.json").exists():
            continue
        src = RESULTS / rid / "results"
        if not (src / "ckpt/final.pth").exists() or not (src / "resolved_config.yaml").exists():
            print(f"# {name} ({rid[:8]}): completed but final.pth / resolved_config.yaml not local")
            continue
        dst = ATTACH / name
        (dst / "ckpt").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "resolved_config.yaml", dst / "resolved_config.yaml")
        shutil.copy2(src / "ckpt/final.pth", dst / "ckpt/final.pth")
        (OUT / f"{name}.yaml").write_text(
            f"# Three-body replay of run {rid[:8]} ({name}): its final policy, 64 deterministic and 64 sampled episodes from the "
            "task's starts\n# (scripts/focus/dns_walk_replay.py, as R47). The run's resolved_config.yaml and ckpt/final.pth are "
            "attached as replay_in (policy only).\nrun_dir: replay_in\nckpts: [ckpt/final.pth]\nepisodes: 64\n")
        ready.append(name)
    print("\n".join(ready))


if __name__ == "__main__":
    main()
