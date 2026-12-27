"""Launch one batch of the design and write its manifest rows (the run list is never edited by hand).

usage (from the FOCUS checkout):
  python scripts/focus/launch.py <batch> [--dry-run] [--priority 50] [--runtime 12h] [--gpu_type TYPE]
  python scripts/focus/launch.py <batch> --register-from-index <run_index.tsv>   (batch launched by enqueue.sh)

1. Generates tasks/focus/<batch>/<task>_<arm>.yaml from make_task_files.py and refuses to continue if they differ
   from the committed files (the task files of a launched batch are in git).
2. Refuses a dirty tree for code (mineral/), so the commit stored with each run is the code that ran.
3. Enqueues one run per (task, arm, seed) through spawner.py --enqueue and appends a row to
   focus/results/data/manifest.tsv: batch task arm seed run_id commit task_file budget enqueued_utc.
   A (batch, task, arm, seed) already in the manifest is never enqueued again (a seed counts once); relaunching one
   needs --relaunch "<reason>", which is recorded in the row.
"""

import argparse
import datetime
import os
import re
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_task_files as mtf  # noqa: E402

FOCUS = os.path.abspath(os.path.join(HERE, '../../..'))  # .../focus
MANIFEST = os.path.join(FOCUS, 'results/data/manifest.tsv')
RUN_INDEX = os.path.join(FOCUS, 'agent/run_index.tsv')
COLS = ['batch', 'task', 'arm', 'seed', 'run_id', 'commit', 'task_file', 'budget', 'enqueued_utc', 'note']
IMAGE = '$HOME/docker/mineral_uv.sif'  # the submitting user's home on the cluster (no fixed home in job files)
SUPERVISOR = '/home/joao/docker/cluster-supervisor/data'
PC_IMAGE = 'candidj0/mineral:warp13'  # pilot host pc (Docker, no Slurm); used only for R74 drone tests (Joao, 25 Dec)


def git(*args):
    return subprocess.run(['git', *args], capture_output=True, text=True, check=True).stdout.strip()


def read_manifest():
    if not os.path.exists(MANIFEST):
        return []
    with open(MANIFEST) as f:
        lines = f.read().splitlines()
    return [dict(zip(COLS, line.split('\t'))) for line in lines[1:] if line]


def append_manifest(row):
    new = not os.path.exists(MANIFEST)
    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    with open(MANIFEST, 'a') as f:
        if new:
            f.write('\t'.join(COLS) + '\n')
        f.write('\t'.join(str(row.get(c, '')) for c in COLS) + '\n')


def cells(batch):
    design = yaml.safe_load(open(os.path.join(HERE, 'design.yaml')))[batch]
    seeds = yaml.safe_load(open(os.path.join(HERE, 'seeds.yaml')))[design['seeds']]
    seeds = seeds[: int(design.get('n_seeds', len(seeds)))]
    skip = design.get('skip', {}) or {}
    for task in design['tasks']:
        for arm in design['arms']:
            if arm in skip.get(task, []):
                continue
            for seed in seeds:
                yield task, arm, seed


# Supervisor pilots (measured 25-26 Nov: FOCUS Hopper 4 per V100 at 2.4x throughput, Humanoid gains nothing):
# task -> (gpu_share, expected hours when sharing a GPU, GPU memory GB). Humanoid / SNU Humanoid fill a GPU alone.
PACK = {'cartpoleswingup': (0.3, 1.0, 1.5), 'hopper': (0.3, 2.5, 1.5), 'cheetah': (0.5, 2.5, 1.5), 'ant': (0.5, 3.0, 1.5),
        # Warp Drone (R74, pc RTX 4090): 65 k steps in 30 s alone, 0.3 GB peak, so 4 M steps ~0.5 h alone; 2 h bound packed
        'drone': (0.3, 2.0, 3.0),
        # R75 / R76 at 10 M steps: R74's 4 M took 0.78 h with four packed on the 4090, so ~2 h; 4 h bound (FOCUS-D unmeasured)
        'drone10m': (0.3, 4.0, 3.0)}
# Time-matched baselines (<baseline>__tm, R25) on Humanoid / SNU: no backpropagation through the simulator, so they are
# packed two per GPU; their runs are long (up to ~7 h training alone), so launch them --resumable (Joao 2026-11-28).
PACK_TM = {'humanoid': (0.5, 8.0, 3.0), 'snu_humanoid': (0.5, 8.0, 3.0)}
# probe of packed step rates (p8probe, ~1 M steps): task -> (gpu_share, hours, GB)
PACK_PROBE = (0.5, 1.0, 3.0)
# FOCUS arms (f_*) on these tasks: expected hours when packed, from the measured member times of the finished packed
# FOCUS runs (30 Nov 2026: Hopper median 1.46 h, max 2.15 h, n=469; Ant 1.49 / 2.08, n=427; HalfCheetah 1.35 / 1.38).
# Since 30 Nov (supervisor 05f2446) Baobab's fit_factor is 1.0: a non-resumable run is assigned only if this plus
# ~20 min fits the pilot's time left, so the value must itself be an upper bound (2.3 h > the longest measured 2.15 h).
# Resumable runs skip the check. Baselines keep PACK (LWAIL Ant 3 h).
# CartPole (3 Dec 2026): main arm / DTW / survival train 0.32-0.41 h alone (n=30); 1 h covers packing slowdown.
PACK_FOCUS_HOURS = {'hopper': 2.3, 'ant': 2.3, 'cheetah': 2.3, 'cartpoleswingup': 1.0}
# Humanoid / SNU baselines that do not backpropagate through the simulator (off-policy, small networks) pack two per
# GPU (Joao 2026-12-01); hours when sharing a GPU, from their standalone wall time on Baobab (LWAIL 4.7 h, OPOLO 1.9 h,
# DAC ~2 h) with room for sharing; upper bounds, since non-resumable runs get no extra margin (fit_factor 1.0). ILD and DiffMimic differentiate through the simulator and stay ordinary jobs.
# Measured 1 Dec (curve cache, packed time-matched runs vs standalone): sharing a GPU slows OPOLO / PWIL / MAAD x1.5-1.6
# (throughput x1.3 per GPU) and DAC x1.9 (x1.05: no gain, so DAC is not packed). OPOLO packed: 2.1-2.4 h -> 3 h.
# LWAIL: no packed data yet (probe batch p8probe); 9 h until measured.
PACK_HUMANOID_BASELINES = {'bl_lwail': (0.5, 9.0, 3.0), 'bl_opolo': (0.5, 3.0, 3.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('batch')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--priority', type=int, default=50)
    ap.add_argument('--runtime', default='12h')
    ap.add_argument('--gpu_type', default=None)
    ap.add_argument('--cluster', default=None, help='supervisor cluster (bamboo, yggdrasil, pc); default baobab')
    ap.add_argument('--partition', default=None, help='Slurm partition(s) (spawner --partition); default: by runtime')
    ap.add_argument('--gpu_constraint', default='COMPUTE_TYPE_TURING|COMPUTE_TYPE_AMPERE',
                    help='Slurm --constraint; Bamboo: COMPUTE_TYPE_AMPERE (RTX 3090, A100), Yggdrasil: '
                    'COMPUTE_TYPE_TURING (Titan RTX)')
    ap.add_argument('--memory', default=None, help='host memory in GB per job (spawner default 8)')
    ap.add_argument('--memory_arm', action='append', default=[], metavar='ARM=GB',
                    help='host memory for one arm, e.g. bl_oops_it1000=32 (OOPS was OOM-killed at 8 GB)')
    ap.add_argument('--relaunch', default=None, help='reason; allows enqueuing cells already in the manifest')
    ap.add_argument('--register-from-index', default=None)
    ap.add_argument('--only', nargs='*', default=None, metavar='TASK:ARM:SEED', help='enqueue only these cells')
    ap.add_argument('--commit', default=None, help='code commit (default HEAD); relaunches keep the batch commit')
    ap.add_argument('--git_branch', default='focus-wip', help='branch holding the commit (the cluster checks it out)')
    ap.add_argument('--attach_input', action='append', default=[], metavar='DEST=LOCAL_DIR',
                    help='input shipped with each run (spawner --attach_input), e.g. demos not on the cluster')
    ap.add_argument('--pack', action='store_true',
                    help='mark the runs of tasks in PACK packable (supervisor pilots: several runs on one GPU); '
                    'others stay ordinary jobs')
    ap.add_argument('--pack_spec', default=None,
                    help='SHARE,HOURS,GB: mark every run of this launch packable with this spec (overrides PACK; e.g. the pc pilot)')
    ap.add_argument('--image', default=IMAGE, help='cluster Apptainer image (e.g. $HOME/docker/mineral_cu128.sif with branch focus-adv-cu128)')
    ap.add_argument('--resumable', action='store_true',
                    help='supervisor continues a stopped run from ckpt/resume.pth (needs code from 328d7b8 on)')
    args = ap.parse_args()

    todo = list(cells(args.batch))
    if args.only:
        want = {tuple(x.split(':')) for x in args.only}
        todo = [c for c in todo if (c[0], c[1], str(c[2])) in want]
    done = {(r['batch'], r['task'], r['arm'], r['seed']) for r in read_manifest()}

    if args.register_from_index:
        # rows of a batch launched with agent/enqueue.sh: "focus <batch> <task> <arm> seed=N run_id commit"
        want = {(t, a, str(s)) for t, a, s in todo}
        n = 0
        for line in open(args.register_from_index):
            m = re.match(rf'^focus {re.escape(args.batch)} (\S+) (\S+) seed=(\d+) (\S+) (\S+)$', line.strip())
            if not m or (m[1], m[2], m[3]) not in want or (args.batch, m[1], m[2], m[3]) in done:
                continue
            append_manifest(dict(batch=args.batch, task=m[1], arm=m[2], seed=m[3], run_id=m[4], commit=m[5],
                                 task_file=f'tasks/focus/{args.batch}/{m[1]}_{m[2]}.yaml',
                                 budget=mtf.TASKS[m[1]][1], enqueued_utc='', note='registered from run_index'))
            n += 1
        print(f'registered {n} runs of {args.batch}')
        return

    os.chdir(os.path.abspath(os.path.join(HERE, '../..')))  # this checkout (code, code-adv, ...)
    if git('status', '--porcelain', 'mineral') and not args.dry_run and not args.commit:
        sys.exit('uncommitted changes in mineral/: commit them first (the stored commit must be the code that ran)')
    # generate task files and check they are committed
    arms = sorted({a for _, a, _ in todo})
    subprocess.run([sys.executable, os.path.join(HERE, 'make_task_files.py'), args.batch, *arms,
                    '--tasks', *sorted({t for t, _, _ in todo})], check=True)
    if git('status', '--porcelain', f'tasks/focus/{args.batch}') and not args.dry_run:
        sys.exit(f'generated task files of {args.batch} differ from git: commit tasks/focus/{args.batch} first')
    commit = git('rev-parse', args.commit or 'HEAD')

    n = 0
    for task, arm, seed in todo:
        key = (args.batch, task, arm, str(seed))
        if key in done and not args.relaunch:
            continue
        env_file = f'{args.batch}/{task}_{arm}.yaml'
        cmd = ['uv', 'run', '--locked', 'python', 'spawner.py', '--task_name', 'focus', '--env_files', env_file,
               '--deployment', 'slurm', '--docker', *(['--container', 'docker', '--docker_image', PC_IMAGE] if args.cluster == 'pc' else ['--docker_image', args.image]),
               '--gpu_constraint', args.gpu_constraint, '--supervisor_dir', SUPERVISOR,
               '--no-deploy_now', '--priority', str(args.priority), '--runtime', args.runtime,
               '--git_commit', commit, '--git_branch', args.git_branch, '--set', f'seed={seed}']
        if args.gpu_type:
            cmd += ['--gpu_type', args.gpu_type]
        if args.cluster:
            cmd += ['--cluster', args.cluster]
        if args.partition:
            cmd += ['--partition', args.partition]
        for a in args.attach_input:
            cmd += ['--attach_input', a]
        spec = PACK_TM.get(task) if arm.endswith('__tm') and task in PACK_TM else PACK.get(task)
        if args.batch == 'p8probe':
            spec = PACK_PROBE
        elif task in ('humanoid', 'snu_humanoid') and not arm.endswith('__tm') and arm.split('__')[0] in PACK_HUMANOID_BASELINES:
            spec = PACK_HUMANOID_BASELINES[arm.split('__')[0]]
        if args.pack_spec:
            share, hours, mem_gb = (float(x) for x in args.pack_spec.split(','))
            cmd += ['--packable', '--gpu_share', str(share), '--gpu_mem_gb', str(mem_gb),
                    '--expected_seconds', str(int(hours * 3600))]
        elif args.pack and spec:
            if task in PACK_TM and arm.endswith('__tm') and not args.resumable:
                raise SystemExit(f'{task}:{arm}: long packed runs need --resumable')
            share, hours, mem_gb = spec
            if arm.startswith('f_') and task in PACK_FOCUS_HOURS and not arm.endswith('__tm'):
                hours = PACK_FOCUS_HOURS[task]
            cmd += ['--packable', '--gpu_share', str(share), '--gpu_mem_gb', str(mem_gb),
                    '--expected_seconds', str(int(hours * 3600))]
        if args.resumable:
            cmd += ['--resumable']
        mem = dict(x.split('=') for x in args.memory_arm).get(arm, args.memory)
        if mem:
            cmd += ['--memory', str(mem)]
        if args.dry_run:
            print('DRY', ' '.join(cmd))
            n += 1
            continue
        out = subprocess.run(cmd + ['--enqueue'], capture_output=True, text=True)
        m = re.search(r'^Enqueued run (\S+?):', out.stdout + out.stderr, re.M)
        if not m:
            sys.exit(f'enqueue failed for {key}:\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}')
        row = dict(batch=args.batch, task=task, arm=arm, seed=seed, run_id=m[1], commit=commit[:7], task_file=env_file,
                   budget=mtf.budget_of(args.batch, task, arm), enqueued_utc=datetime.datetime.utcnow().isoformat(timespec='seconds'),
                   note=f'relaunch: {args.relaunch}' if key in done else '')
        append_manifest(row)
        with open(RUN_INDEX, 'a') as f:
            f.write(f'focus {args.batch} {task} {arm} seed={seed} {m[1]} {commit[:7]}\n')
        print(args.batch, task, arm, seed, m[1])
        n += 1
    print(f'{n} runs {"listed" if args.dry_run else "enqueued"} for {args.batch}')


if __name__ == '__main__':
    main()
