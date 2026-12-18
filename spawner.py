import argparse
import json
import os
import random
import re
import shlex
import subprocess
from copy import deepcopy
from datetime import datetime, timedelta
from itertools import product
from pathlib import Path

import yaml

from mineral.common.cluster_jobs import (
    attached_inputs,
    bootstrap,
    cluster_inputs,
    managed_source,
    mcp_inputs,
    run_identity,
    shell_path,
    source_revision,
    write_export,
)

ENV_BUNDLES = {
    "new_dflex": ["cheetah", "anymal"],
    "dflex": ["ant", "hopper", "humanoid", "snu_humanoid"],
    "rewarped": ["ant_run", "fluid_move", "hand_flip", "hand_reorient", "rolling_flat", "soft_jumper"],
    "rewarped_1": ["ant_run", "soft_jumper", "hand_reorient"],
    "rewarped_2": ["fluid_move", "hand_flip", "rolling_flat"],
}
ENV_BUNDLES["all"] = ENV_BUNDLES["dflex"] + ENV_BUNDLES["rewarped"]

CALIBERS = [
    {
        "time": "0-00:10:00",
        "partition": {"cpu": "debug-cpu", "gpu": "shared-gpu"},
    },
    {
        "time": "0-12:00:00",
        # Joao 2026-12-15: the group's private GPU partitions too (faster priority); packed runs keep the pilots' partition
        "partition": {"cpu": "shared-cpu", "gpu": "shared-gpu,private-cui-gpu,private-kalousis-gpu"},
    },
    {
        "time": "4-00:00:00",
        "partition": {
            "cpu": "public-cpu,private-cui-cpu",
            "gpu": "private-cui-gpu,private-kalousis-gpu",
        },
    },
    {
        "time": "7-00:00:00",
        "partition": {
            "cpu": "public-longrun-cpu,private-cui-cpu",
            "gpu": "private-cui-gpu,private-kalousis-gpu",
        },
    },
]
SBATCH_GPU = "#SBATCH --gres=gpu:{gpu_type}1{extra_gpu_params}"
SBATCH_GPU_MEMORY = ",VramPerGpu:{gpu_memory}G"
SBATCH_CONSTRAINT = "#SBATCH --constraint={gpu_constraint}"
BAOBAB_EXCLUDE = "#SBATCH --exclude=gpu019,gpu047,gpu051"  # gpu019: a CUDA launch failure and a 10 h hang on 17-18 Dec (Joao: exclude)

_SHELL_QUOTE_CHARS = {"|", "&", ";", ">", "<"}

APPTAINER_CMD = """-n {num_workers} apptainer run {cuda} --containall -B $HOME/tmp_asset_dir:/opt/venv/lib/python3.12/site-packages/rewarped/assets/warp_mpm_sga -B {path2code}:/workspace -B $HOME/scratch:/scratch {apptainer_image} \\
    bash -c "cd /workspace; \\
    {command}"
"""

SBATCH_FILE_CONTENT = """#!/usr/bin/env bash

#SBATCH --job-name={name}
#SBATCH --partition={partition}
#SBATCH --ntasks={num_workers}
#SBATCH --time={duration}
#SBATCH --mem={memory}000
{exclude_line}
#SBATCH --output=./out/run_%j.out
#SBATCH --error=./out/run_e%j.out
{extra_params}

{modules}

# Explicitly set UID and GID inside the container for non-root user
export APPTAINERENV_UID=1000
export APPTAINERENV_GID=1000

# Forward all SLURM_* environment variables into the Apptainer container
for v in $(env | awk -F= '/^SLURM_/ {{print $1}}'); do
  export APPTAINERENV_$v="${{!v}}"
done

{launcher}{command}
"""


DOCKER_CMD = """docker run \\
    -v $(pwd):/workspace \\
    {docker_image} bash -c {command}
"""

LOCAL_SCRIPT_CONTENT = """#!/usr/bin/env bash

# job name: {name}

{command}
"""


def boolean_flag(parser, name, default=False, help=None):
    """Add a boolean flag to argparse parser.

    Args:
        parser (argparse.Parser): Parser to add the flag to
        name (str): Name of the flag
          --<name> will enable the flag, while --no-<name> will disable it
        default (bool or None): Default value of the flag
        help (str): Help string for the flag
    """
    dest = name.replace("-", "_")
    parser.add_argument(
        "--" + name,
        action="store_true",
        default=default,
        dest=dest,
        help=help,
    )
    parser.add_argument("--no-" + name, action="store_false", dest=dest)


def _quote(value_str: str, deployment: str) -> str:
    if deployment == "local":
        return f'"{value_str}"'
    escaped = value_str.replace("\\", "\\\\").replace('"', '\\"')
    return f'\\"{escaped}\\"'


def _format_scalar(value, deployment):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return format(value, "g")
    if value is None:
        return "null"
    value_str = str(value)
    if not value_str:
        return _quote("", deployment)
    if any(char in _SHELL_QUOTE_CHARS for char in value_str):
        return _quote(value_str, deployment)
    if "$(" in value_str:
        return _quote(value_str, deployment)
    if any(char.isspace() for char in value_str):
        return _quote(value_str, deployment)
    return value_str


def _format_list(values, deployment):
    formatted = []
    for item in values:
        if isinstance(item, list):
            formatted.append(_format_list(item, deployment))
        elif isinstance(item, dict):
            raise ValueError("Nested dictionaries inside lists are not supported.")
        else:
            formatted.append(_format_scalar(item, deployment))
    return f"[{','.join(formatted)}]"


def _flatten_value(prefix, value, deployment):
    if isinstance(value, dict):
        overrides = []
        for key, sub_value in value.items():
            overrides.extend(_flatten_value(f"{prefix}.{key}", sub_value, deployment))
        return overrides
    if isinstance(value, list):
        return [f"{prefix}={_format_list(value, deployment)}"]
    return [f"{prefix}={_format_scalar(value, deployment)}"]


def _build_overrides(config, deployment, indent="\t\t"):
    overrides = []
    for key, value in config.items():
        if isinstance(value, dict) and "name" in value:
            overrides.append(f"{key}={_format_scalar(value['name'], deployment)}")
            nested = {k: v for k, v in value.items() if k != "name"}
            for nested_key, nested_value in nested.items():
                overrides.extend(
                    _flatten_value(f"{key}.{nested_key}", nested_value, deployment),
                )
        else:
            overrides.extend(_flatten_value(key, value, deployment))

    # check if we have any + to propagate and add indentation to each override for formatting
    overrides = [
        f"{indent}+{override.replace('.+', '.')}" if ".+" in override.split("=")[0] else f"{indent}{override}"
        for override in overrides
    ]
    return overrides


_DURATION_RE = re.compile(r"(\d+)([smhd])")


def _format_d_hms(td: timedelta) -> str:
    total_seconds = int(td.total_seconds())
    if total_seconds < 0:
        raise ValueError("Runtime must be non-negative.")

    days, rem = divmod(total_seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{days}-{hours:02d}:{minutes:02d}:{seconds:02d}"


def _parse_runtime(runtime: str):
    runtime = runtime.strip().lower()
    if not runtime:
        raise ValueError("Runtime value cannot be empty.")

    # Clock format: HH:MM:SS or D-HH:MM:SS
    if ":" in runtime:
        if "-" in runtime:
            days_part, hms = runtime.split("-", 1)
            days = int(days_part)
        else:
            days = 0
            hms = runtime

        parts = hms.split(":")
        if len(parts) != 3:
            raise ValueError(f"Invalid clock format: {runtime}")

        hours, minutes, seconds = map(int, parts)
        td = timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)
        return td, _format_d_hms(td)

    # Composite suffix format: e.g. 2h30m, 1d2h, 15m10s
    matches = _DURATION_RE.findall(runtime)
    if not matches:
        raise ValueError(f"Invalid runtime format: {runtime}")

    # Enforce full consumption to reject inputs like "2h30" (trailing number w/out unit)
    consumed = "".join(f"{n}{u}" for n, u in matches)
    if consumed != runtime:
        raise ValueError(f"Invalid runtime format: {runtime}")

    days = hours = minutes = seconds = 0
    for amount_str, suffix in matches:
        amount = int(amount_str)
        if suffix == "d":
            days += amount
        elif suffix == "h":
            hours += amount
        elif suffix == "m":
            minutes += amount
        elif suffix == "s":
            seconds += amount
        else:
            raise ValueError(f"Invalid runtime format: {runtime}")

    td = timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)
    return td, _format_d_hms(td)



def _quote_image(image):
    """Shell-quote a container image path; a leading $HOME/ or ~/ stays the submitting user's home (expanded on the
    cluster), so job files carry no user's home directory."""
    for pre in ('$HOME/', '~/'):
        if image.startswith(pre):
            rest = image[len(pre):]
            if not re.fullmatch(r'[A-Za-z0-9_./-]+', rest):
                raise ValueError(f'unsupported characters in image path {image!r}')
            return f'"$HOME/{rest}"'
    return shlex.quote(image)

def _select_partition(runtime_td, device):
    """Selects the appropriate partition based on the requested runtime and device type."""
    time_diff = [_parse_runtime(rule["time"])[0] - runtime_td for rule in CALIBERS]

    # Filter for positive values and get their indices
    positive_indices = [i for i, td in enumerate(time_diff) if td >= timedelta(seconds=0)]
    try:
        idx = min(positive_indices, key=lambda i: time_diff[i])
        partition = CALIBERS[idx]["partition"][device]
    except ValueError as err:
        raise ValueError(f"Requested runtime {runtime_td} exceeds maximum allowed limit.") from err
    return partition


def _set_nested_value(config, path, value):
    cursor = config
    for key in path[:-1]:
        if key not in cursor or not isinstance(cursor[key], dict):
            cursor[key] = {}
        cursor = cursor[key]
    cursor[path[-1]] = value


def _parse_cli_overrides(raw_overrides):
    overrides = []
    for raw in raw_overrides or []:
        if "=" not in raw:
            raise ValueError(f"Override '{raw}' must be in the form key=value.")
        key, value = raw.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Override '{raw}' has an empty key.")
        parsed_value = yaml.safe_load(value)
        overrides.append((key, parsed_value))
    return overrides


def _generate_sweep_configs(base_config, sweep_spec, mode, max_variants):
    keys = list(sweep_spec.keys())
    options = []
    for key in keys:
        values = sweep_spec[key]
        if not isinstance(values, list):
            values = [values]
            # raise ValueError(
            #     f"Sweep entry '{key}' must be a list, got '{type(values).__name__}'.",
            # )
        options.append(values)

    combinations = list(product(*options))
    if not combinations:
        return []

    if mode == "random":
        random.shuffle(combinations)

    limit = None
    # sweep_max == 0 means "no limit" so only apply the cap when positive.
    if max_variants is not None and max_variants > 0:
        limit = min(max_variants, len(combinations))

    if limit is not None:
        combinations = combinations[:limit]

    variants = []
    for combination in combinations:
        config_variant = deepcopy(base_config)
        for key, value in zip(keys, combination, strict=False):
            _set_nested_value(config_variant, key.split("."), value)
        variants.append(config_variant)
    return variants


def _command_from_overrides(overrides, entry="python -m mineral.scripts.run"):
    if not overrides:
        return f"uv run --locked {entry}"
    lines = [f"uv run --locked {entry} \\"]
    for index, override in enumerate(overrides):
        suffix = " \\" if index < len(overrides) - 1 else ""
        lines.append(f"{override}{suffix}")
    return "\n".join(lines)


def _apply_base_algo_override(config, base_algo):
    if not base_algo:
        return
    agent_cfg = config.get("agent")
    if not isinstance(agent_cfg, dict):
        return
    agent_name = agent_cfg.get("name")
    if not isinstance(agent_name, str):
        return
    normalized = base_algo.upper()
    if not normalized:
        return
    for token in ("SHAC2", "SHAC", "SAPO"):
        agent_name = re.sub(token, base_algo, agent_name, flags=re.IGNORECASE)
    agent_cfg["name"] = agent_name


def _write_local_script(script_path, name, command, args):
    if args.docker:
        if args.docker_image is None:
            raise ValueError("Docker image must be specified when using Docker.")
        command = DOCKER_CMD.format(
            docker_image=args.docker_image,
            command=shlex.quote(command),
        )

    script_path.write_text(LOCAL_SCRIPT_CONTENT.format(name=name, command=command))
    script_path.chmod(0o755)


def _write_slurm_script(script_path, name, command, args):
    runtime_td, duration = _parse_runtime(args.runtime)
    partition = args.partition or _select_partition(runtime_td, args.device)
    if not args.partition and getattr(args, 'packable', False) and args.device == 'gpu':
        partition = 'shared-gpu'  # a packed run must ask for the pilots' partition, else it runs alone
    num_workers = 1
    memory = args.memory

    modules = ""
    run_info = getattr(args, '_supervisor_run', None)
    if run_info:
        modules = bootstrap(
            args.cluster_repo, run_info['git_commit'], run_info['run_id'], run_info['inputs'], args.docker, args.docker_image
        )
    if args.docker:
        if args.docker_image is None:
            raise ValueError("Docker image must be specified when using Apptainer.")
        if run_info and getattr(args, 'container', 'apptainer') == 'docker':
            # pilot host (a PC without Slurm, e.g. WSL2 + Docker): plain bash, docker run; the image must exist there
            vols = ['-v "$RUN_ROOT/source:/workspace"', '-v "$RUN_ROOT/results:/results"']
            vols += ['-v ' + shell_path(host, f':/workspace/{relative}:ro') for relative, host in run_info['inputs'].items()]
            vols += ['-v "$WARP_CACHE_ROOT:/cache/warp"']  # persistent kernel cache, set up by bootstrap()
            # torch's JIT extensions, Triton and Inductor caches: one folder per image on the host, shared by its runs
            # (these caches lock and write atomically themselves); made here so docker does not create it as root
            torch_cache = '"${MCP_RUNS_DIR:?}/cache/torch/' + (re.sub(r'[^A-Za-z0-9_.-]', '_', args.docker_image) or 'image') + '"'
            vols += ['-v ' + torch_cache[:-1] + ':/cache/torch"']
            vols += ['-e TORCH_EXTENSIONS_DIR=/cache/torch/extensions', '-e TRITON_CACHE_DIR=/cache/torch/triton',
                     '-e TORCHINDUCTOR_CACHE_DIR=/cache/torch/inductor']
            command = (
                'mkdir -p ' + torch_cache + ' && docker run ' + ('--gpus all ' if args.device == 'gpu' else '')
                + '-u "$(id -u):$(id -g)" -e CLUSTER_RUN_ID -e MINERAL_GIT_COMMIT -e WARP_CACHE_PATH=/cache/warp '
                + '-e MINERAL_RUN_RESULTS=/results -w /workspace ' + ' '.join(vols) + ' '
                + (args.docker_args + ' ' if getattr(args, 'docker_args', None) else '') + _quote_image(args.docker_image)
                + ' bash -c ' + shlex.quote('cd /workspace && ' + command)
            )
        elif run_info:
            binds = ['-B "$RUN_ROOT/source:/workspace"', '-B "$RUN_ROOT/results:/results"']
            binds += ['-B ' + shell_path(host, f':/workspace/{relative}:ro') for relative, host in run_info['inputs'].items()]
            binds += ['-B "$WARP_CACHE_ROOT:/cache/warp"']  # persistent kernel cache, set up by bootstrap()
            command = (
                '-n 1 apptainer exec ' + ('--nv ' if args.device == 'gpu' else '')
                + '--containall ' + ' '.join(binds) + ' ' + _quote_image(args.docker_image)
                + ' bash -c ' + shlex.quote('cd /workspace && ' + command)
            )
        else:
            command = APPTAINER_CMD.format(
                num_workers=num_workers,
                cuda="--nv" if args.device == "gpu" else "",
                apptainer_image=_quote_image(args.docker_image),
                path2code=shlex.quote(getattr(args, 'cluster_repo', None) or os.getcwd()),
                command=command,
            )
    elif run_info:
        command = 'bash -c ' + shlex.quote(command)

    extra_gpu_params = ""
    if args.gpu_memory is not None:
        extra_gpu_params += SBATCH_GPU_MEMORY.format(gpu_memory=args.gpu_memory)

    gpu_type = f"{args.gpu_type}:" if getattr(args, "gpu_type", None) else ""
    extra_params = SBATCH_GPU.format(gpu_type=gpu_type, extra_gpu_params=extra_gpu_params) if args.device == "gpu" else ""
    if args.gpu_constraint:
        extra_params += "\n" + SBATCH_CONSTRAINT.format(gpu_constraint=args.gpu_constraint)

    # Node exclusions are Baobab node names; another cluster would reject them (unknown node).
    cluster = getattr(args, 'cluster', None)
    exclude_line = (BAOBAB_EXCLUDE if cluster in (None, 'baobab')
                    else f'# no node exclusions on {cluster}')
    script_content = SBATCH_FILE_CONTENT.format(
        exclude_line=exclude_line,
        name=name,
        partition=partition,
        num_workers=num_workers,
        duration=duration,
        memory=memory,
        extra_params=extra_params,
        modules=modules,
        launcher='' if getattr(args, 'container', 'apptainer') == 'docker' else 'srun ',
        command=command,
    )
    # SLURM opens stdout/stderr before executing the script.
    if not run_info:
        Path("out").mkdir(parents=True, exist_ok=True)
    script_path.write_text(script_content)
    script_path.chmod(0o755)


def run(args):
    supervisor_dir = getattr(args, 'supervisor_dir', None)
    if getattr(args, 'enqueue', False) and not supervisor_dir:
        raise ValueError('--enqueue requires --supervisor_dir')
    if supervisor_dir:
        if args.deployment != 'slurm' or args.deploy_now:
            raise ValueError('Supervisor exports require --deployment slurm --no-deploy_now')
        if args.cluster_repo is not None and (
            not args.cluster_repo.startswith('/') or any(c in args.cluster_repo for c in '\n\r,:')
        ):
            raise ValueError('--cluster_repo must be an absolute cluster repository path (no commas or colons)')
        if not 0 <= args.priority <= 100:
            raise ValueError('--priority must be between 0 and 100')
        if args.uv_update:
            raise ValueError('Supervisor exports require locked dependencies; omit --uv_update')
        commit, dirty = source_revision(args.git_commit)
        inputs = cluster_inputs(args.cluster_input)
        # Default: demos from <root>/inputs/experts/demos on the cluster (the root reaches jobs as MCP_RUNS_DIR)
        managed = mcp_inputs(args.mcp_input or ([] if args.cluster_input or args.attach_input else ['experts/demos']))
        if set(managed) & set(inputs):
            raise ValueError('An input path is given both with --cluster_input and --mcp_input')
        inputs.update(managed)
        attached, attachments = attached_inputs(args.attach_input)
        if set(attached) & set(inputs):
            raise ValueError('An input path is given twice (--attach_input and --cluster_input / --mcp_input)')
        inputs.update(attached)
        # Without --cluster_repo the supervisor clones <repo>_<branch> under its cluster root.
        git_source = None if args.cluster_repo else managed_source(
            commit, args.git_remote, args.git_branch, require_pushed=args.enqueue
        )
        if dirty:
            print(f'NOTE: source is pinned to {commit}; uncommitted code changes are NOT included. Task overrides are saved separately.')
    base_tasks_root = Path("tasks").resolve()

    if args.task_name:
        task_path = Path(args.task_name)
        if task_path.exists():
            task_path = task_path.resolve()
        else:
            candidate = base_tasks_root / task_path
            if candidate.exists():
                task_path = candidate.resolve()
            else:
                raise FileNotFoundError(f"Task entry '{args.task_name}' not found (checked '{task_path}' and '{candidate}').")
    else:
        task_path = base_tasks_root

    if not task_path.exists():
        raise FileNotFoundError(f"No task definitions in '{task_path}'.")

    if task_path.is_dir():
        configs = [path.resolve() for path in sorted(task_path.rglob("*.yaml"))]
        if not configs:
            raise ValueError(f"No YAML task files found under '{task_path}'.")
    elif task_path.is_file():
        if task_path.suffix.lower() not in {".yaml", ".yml"}:
            raise ValueError(f"Task file '{task_path}' must be a YAML file.")
        configs = [task_path.resolve()]
    else:
        raise ValueError(f"Unsupported task entry type: '{task_path}'.")

    if args.env_files:

        def _norm_str(p):
            return str(p).lstrip("./")

        allowed_paths = {Path(p) for p in args.env_files}
        allowed_names = {p.name for p in allowed_paths if len(p.parts) == 1}  # bare names only
        allowed_strs = {_norm_str(p) for p in allowed_paths}
        filtered_configs = []
        for cfg in configs:
            rel = None
            try:
                rel = cfg.relative_to(base_tasks_root)
            except ValueError:
                rel = cfg
            rel_str = _norm_str(rel)
            # a bare file name selects only files directly in the task folder; files in subfolders (e.g. a frozen
            # variant set in tasks/<method>/icml/) need their path relative to the task folder, so one name never
            # launches two task files
            try:
                rel_task = _norm_str(cfg.relative_to(task_path.resolve())) if task_path.is_dir() else cfg.name
            except ValueError:
                rel_task = None
            by_name = cfg.name in allowed_names and (not task_path.is_dir() or cfg.parent == task_path.resolve())
            if by_name or rel_task in allowed_strs or _norm_str(cfg) in allowed_strs or rel_str in allowed_strs:
                filtered_configs.append(cfg)
        configs = filtered_configs
        if not configs:
            raise ValueError("No configs matched the provided --env_files filter.")

    spawn_root = Path(supervisor_dir) / "generated" if supervisor_dir else Path("spawn")
    spawn_root.mkdir(parents=True, exist_ok=True)

    created_scripts = []

    for id_config, config_path in enumerate(configs, start=1):
        try:
            rel_path = config_path.relative_to(base_tasks_root)
        except ValueError:
            rel_path = Path(config_path.name)
        job_subdir = spawn_root / rel_path.parent
        job_subdir.mkdir(parents=True, exist_ok=True)

        with config_path.open("r", encoding="utf-8") as file:
            task_config = yaml.safe_load(file) or {}

        sweep_spec = task_config.pop("sweep", None)
        spawner_spec = task_config.pop("spawner", None)
        skip_task = False
        if isinstance(spawner_spec, dict):
            skip_task = bool(spawner_spec.get("skip", False))
            spawner_overrides = {}
            if "args" in spawner_spec:
                if not isinstance(spawner_spec["args"], dict):
                    raise ValueError(f"'spawner.args' entry in '{config_path}' must be a mapping.")
                spawner_overrides.update(spawner_spec["args"])
            for key, value in spawner_spec.items():
                if key not in {"skip", "args"}:
                    spawner_overrides[key] = value
        elif isinstance(spawner_spec, bool):
            skip_task = spawner_spec
            spawner_overrides = {}
        elif spawner_spec is not None:
            raise ValueError(f"'spawner' entry in '{config_path}' must be a mapping or boolean.")
        else:
            spawner_overrides = {}

        if skip_task:
            print(f"Skipping task config: {config_path} (spawner.skip is true)")
            continue

        base_name = rel_path.with_suffix("").name

        effective_args = deepcopy(args)
        for key, value in spawner_overrides.items():
            if not hasattr(effective_args, key):
                raise ValueError(
                    f"'spawner' override '{key}' in '{config_path}' does not match any CLI argument.",
                )
            # An explicit CLI runtime takes precedence over the task's default.
            if key == "runtime" and args.runtime is not None:
                continue
            setattr(effective_args, key, value)
        if supervisor_dir:
            for key in ('deployment', 'deploy_now', 'supervisor_dir', 'enqueue', 'cluster_repo', 'git_commit', 'git_remote', 'git_branch', 'cluster_input', 'mcp_input', 'attach_input', 'priority', 'uv_update', 'cluster', 'container'):
                if getattr(effective_args, key) != getattr(args, key):
                    raise ValueError(f'Supervisor option {key} must be supplied on the command line, not overridden by the task')
        if effective_args.runtime is None:
            effective_args.runtime = "12h"

        overrides = list(effective_args.overrides)
        if effective_args.resumable:  # write the resume checkpoint and exit 75 when the job clock stops the run
            overrides += ['agent.+resume_ckpt=true', 'resume_exit_code=75']
        cli_overrides = _parse_cli_overrides(overrides)

        if effective_args.sweep:
            if not sweep_spec:
                continue  # Skip configs without sweep definitions when sweep mode is requested
            sweep_variants = _generate_sweep_configs(
                task_config,
                sweep_spec,
                effective_args.sweep_mode,
                effective_args.sweep_max,
            )
            variant_entries = [
                (f"{base_name}_sweep{index:03d}", variant_config) for index, variant_config in enumerate(sweep_variants)
            ]
            if not variant_entries:
                continue
        else:
            variant_entries = [(base_name, deepcopy(task_config))]

        for sweep_index, (variant_name, variant_config) in enumerate(variant_entries, start=1):
            timestamp_base = datetime.now().strftime("%Y%m%d_%H%M%S")
            timestamp_component = ""
            duplicate_component = ""

            if effective_args.timestamp:
                timestamp_component = f"_{timestamp_base}"
                script_basename = f"{variant_name}{timestamp_component}"
                script_path = job_subdir / f"{script_basename}.sh"
                counter = 1
                while script_path.exists():
                    duplicate_component = f"_{counter:02d}"
                    script_basename = f"{variant_name}{timestamp_component}{duplicate_component}"
                    script_path = job_subdir / f"{script_basename}.sh"
                    counter += 1
            else:
                script_basename = variant_name
                script_path = job_subdir / f"{script_basename}.sh"
                counter = 1
                while script_path.exists():
                    duplicate_component = f"_{counter:02d}"
                    script_basename = f"{variant_name}{duplicate_component}"
                    script_path = job_subdir / f"{script_basename}.sh"
                    counter += 1
                timestamp_component = f"_{timestamp_base}"

            job_name = script_basename

            if effective_args.sweep and effective_args.sweep_logdir:
                base_logdir = variant_config.get("logdir")
                experiment_name = None
                if isinstance(base_logdir, str):
                    stripped = base_logdir.strip('"')
                    if stripped.startswith("workdir/"):
                        parts = stripped.split("/")
                        if len(parts) > 1 and parts[1]:
                            experiment_name = parts[1]
                if not experiment_name:
                    experiment_name = variant_name

                logdir_suffix = timestamp_component or f"_{timestamp_base}"
                if duplicate_component:
                    logdir_suffix = f"{logdir_suffix}{duplicate_component}"
                experiment_with_time = f"{experiment_name}{logdir_suffix}"
                variant_config["logdir"] = f"workdir/{experiment_with_time}/sweep_{sweep_index}"

            effective_config = deepcopy(variant_config)
            for key, value in cli_overrides:
                _set_nested_value(effective_config, key.split("."), value)
            if effective_args.runtime and "max_runtime" not in effective_config:
                effective_config["max_runtime"] = effective_args.runtime
            _apply_base_algo_override(effective_config, effective_args.base_algo)

            if supervisor_dir:
                submission_name, run_id = run_identity()
                effective_args._supervisor_run = dict(git_commit=commit, run_id=run_id, inputs=inputs)
                # Training artifacts are separate from out/, which is only Slurm stdout/stderr.
                effective_config['logdir'] = '/results' if effective_args.docker else '${oc.env:MINERAL_RUN_RESULTS}'
            if supervisor_dir:
                overrides = [shlex.quote(value) for value in _build_overrides(effective_config, 'local', indent='')]
            else:
                overrides = _build_overrides(effective_config, args.deployment)
            command = _command_from_overrides(overrides, effective_args.entry)

            if effective_args.uv_update:
                command = f"uv sync --upgrade && {command}"

            print(f"[{id_config}/{len(configs)}-{sweep_index}/{len(variant_entries)}] Created task script: {script_path}")
            if effective_args.deployment == "slurm":
                _write_slurm_script(script_path, job_name, command, effective_args)
                if effective_args.deploy_now:
                    subprocess.run(["sbatch", str(script_path)], check=True)
            else:
                _write_local_script(script_path, job_name, command, effective_args)
                if effective_args.deploy_now:
                    subprocess.run(["bash", str(script_path)], check=True)

            if supervisor_dir:
                metadata = dict(
                    project='mineral', git_commit=commit, source_worktree_dirty=dirty,
                    cluster_repo=effective_args.cluster_repo, git=git_source, cluster_inputs=inputs,
                    container_image=effective_args.docker_image if effective_args.docker else None,
                    priority=effective_args.priority, seed=effective_config.get('seed'),
                    task_file=str(config_path), training_outputs='results/', slurm_logs='out/',
                )
                if effective_args.cluster:
                    metadata['cluster'] = effective_args.cluster
                if effective_args.packable:
                    metadata['packable'] = True
                    for key in ('gpu_share', 'gpu_mem_gb'):
                        if getattr(effective_args, key) is not None:
                            metadata[key] = getattr(effective_args, key)
                    if effective_args.expected_seconds is not None:
                        metadata['expected_seconds'] = json.loads(str(effective_args.expected_seconds))
                if effective_args.resumable:
                    metadata['resumable'] = True
                exported = write_export(supervisor_dir, submission_name, run_id, script_path.read_text(),
                                        effective_config, metadata, enqueue=args.enqueue, attachments=attachments)
                print(f'{"Enqueued" if args.enqueue else "Preview"} run {run_id}: {exported}')
            created_scripts.append(script_path)
            if effective_args.cleanup:
                script_path.unlink()

    return len(created_scripts)


if __name__ == "__main__":
    # Parse the arguments
    parser = argparse.ArgumentParser(description="Job Spawner")
    parser.add_argument("--task_name", type=str, default=None)
    parser.add_argument(
        "--env_files",
        nargs="+",
        default=None,
        help="Only spawn the listed env/task files (filenames or paths).",
    )
    parser.add_argument(
        "--env_bundle",
        type=str,
        choices=list(ENV_BUNDLES.keys()),
        default="all",
        help="Env bundle to use for spawning.",
    )

    parser.add_argument(
        "--deployment",
        type=str,
        choices=["local", "slurm"],
        default="local",
        help="deployment backend",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "gpu"],
        default="gpu",
        help="Which device?",
    )
    parser.add_argument(
        "--runtime",
        type=str,
        default=None,
        help="override task runtime (otherwise spawner.runtime or 12h); use d-hh:mm:ss or e.g. 30m, 2h, 1d",
    )
    parser.add_argument(
        "--partition",
        type=str,
        default=None,
        help="override slurm partition (e.g., private-kalousis-gpu)",
    )
    parser.add_argument("--memory", type=str, default="8", help="specify the cpu memory in gb")
    parser.add_argument("--gpu_memory", type=str, default=None, help="specify the gpu memory in gb")
    parser.add_argument("--gpu_type", type=str, default=None, help="Slurm GRES GPU type, e.g. nvidia_geforce_rtx_3090 (same GPU for timing runs)")
    parser.add_argument(
        "--gpu_constraint",
        type=str,
        default=None,
        help="SLURM --constraint feature expression restricting GPU node type, "
        "e.g. 'COMPUTE_TYPE_TURING|COMPUTE_TYPE_AMPERE' to avoid older Pascal-class "
        "GPUs (Tesla P100, Titan X)",
    )
    parser.add_argument('--supervisor_dir', help='Supervisor data directory; export inert previews unless --enqueue is set')
    parser.add_argument('--cluster_repo', help='Absolute repository path on the cluster; omit to let the supervisor '
                        'clone <repo>_<branch> under its cluster root (default $HOME/mcp_runs)')
    parser.add_argument('--git_remote', help='Remote the supervisor clones (default: URL of origin)')
    parser.add_argument('--git_branch', help='Branch of the per-branch cluster checkout (default: current branch)')
    parser.add_argument('--git_commit', default='HEAD', help='Local Git revision to pin for supervisor exports')
    parser.add_argument('--cluster_input', action='append', default=[], help='Read-only input mapping: relative/path=/absolute/cluster/path')
    parser.add_argument('--mcp_input', action='append', default=[], help='Read-only input from the supervisor root on the '
                        'cluster: relative/path -> $MCP_RUNS_DIR/inputs/relative/path. Default without any input '
                        'option: experts/demos')
    parser.add_argument('--attach_input', action='append', default=[], help='Read-only input shipped with the run: '
                        'relative/path=local/path is copied into the export and bound at /workspace/relative/path')
    parser.add_argument('--cluster', default=None, help='Supervisor cluster for the run (e.g. bamboo, yggdrasil); '
                        'default: the supervisor\'s default cluster (baobab)')
    parser.add_argument('--priority', type=int, default=40, help='Supervisor submission priority, 0–100')
    # supervisor pilots (several runs on one GPU) and resumable runs: written to the run's metadata
    boolean_flag(parser, 'packable', default=False, help='the run may share a GPU in a supervisor pilot')
    parser.add_argument('--gpu_share', type=float, default=None,
                        help='fraction of a GPU the run keeps busy alone (pilots pack runs while shares add up)')
    parser.add_argument('--gpu_mem_gb', type=float, default=None, help='GPU memory the run needs, GB (pilots)')
    parser.add_argument('--expected_seconds', default=None,
                        help='expected run time: seconds, or JSON {"GPU name": seconds, "default": seconds} (pilots)')
    boolean_flag(parser, 'resumable', default=False,
                 help='the supervisor continues the run from ckpt/resume.pth after a time limit, a node failure or a '
                 'stop by its job clock (exit code 75); needs agent.resume_ckpt (set by --resumable via resume_exit_code)')
    boolean_flag(parser, 'enqueue', default=False, help='Publish supervisor exports to incoming instead of inert previews')
    boolean_flag(parser, "deploy_now", default=False, help="deploy immediately?")
    boolean_flag(parser, "sweep", default=False, help="hp search?")
    boolean_flag(parser, "cleanup", default=False, help="remove script files after deployment")
    boolean_flag(parser, "uv_update", default=False, help="update dependencies with uv before deployment?")
    boolean_flag(parser, "timestamp", default=True, help="append timestamp (YYYYMMDD_HHMMSS) to generated script filenames")
    boolean_flag(parser, "sweep_logdir", default=True, help="override logdir per sweep with timestamped subdirectories")
    parser.add_argument(
        "--sweep_max",
        type=int,
        default=5,
        help="Upper bound on generated sweep variants; set to 0 for no cap.",
    )
    parser.add_argument(
        "--sweep_mode",
        type=str,
        default="grid",
        choices=["grid", "random"],
        help="Variant selection strategy: full grid or random sampling (before sweep_max).",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="key=value",
        help=(
            "Override config values (can be repeated). "
            "Use dot paths, e.g. --set wandb.mode=offline --set agent.focus.max_epochs=6000."
        ),
    )
    boolean_flag(parser, "docker", default=False, help="use docker?")
    parser.add_argument(
        "--container",
        choices=["apptainer", "docker"],
        default="apptainer",
        help="supervisor runs with --docker: apptainer exec under srun (Slurm clusters) or docker run in plain bash "
        "(pilot hosts such as the pc; --docker_image is then a Docker image name that must exist on that machine)",
    )
    parser.add_argument(
        "--entry",
        type=str,
        default="python -m mineral.scripts.run",
        help="the program the job runs with the task's key=value overrides (default: mineral's run script), e.g. "
        "'python scripts/focus/dns_replay.py'",
    )
    parser.add_argument(
        "--docker_args",
        type=str,
        default=None,
        help="--container docker: extra docker run arguments, written unquoted into the job (shell variables such as "
        "$MCP_RUNS_DIR expand on the host), e.g. '--shm-size 8g -v \"$MCP_RUNS_DIR/cache/x:/cache/x\"'",
    )
    parser.add_argument(
        "--docker_image",
        type=str,
        default=None,
        help="Name of docker image or path to image (cluster)",
    )
    parser.add_argument(
        "--base_algo",
        type=str,
        default=None,
        help="Base algorithm override",
    )

    # args not used yet:
    parser.add_argument("--demo_dir", type=str, default=None)
    parser.add_argument("--num_demos", "--list", nargs="+", type=str, default=None)

    args = parser.parse_args()

    if not args.env_files:
        args.env_files = []
        for env_name in ENV_BUNDLES[args.env_bundle]:
            sim = ""
            if env_name in ENV_BUNDLES["dflex"]:
                sim = "dflex"
            elif env_name in ENV_BUNDLES["rewarped"]:
                sim = "rewarped"
            else:
                raise ValueError(f"Env '{env_name}' not found in any known sim.")

            assert sim != "", f"Simulation for env '{env_name}' could not be determined."
            args.env_files.append(f"{sim}_{env_name}.yaml")

    # Create (and optionally deploy) the jobs
    total_spawned = run(args)
    print(f"Total spawned experiments: {total_spawned}")
