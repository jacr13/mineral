"""Generate TUTOR task files (no task file is edited by hand).

Base: the frozen MENTOR configuration of the task (tasks/mentor/icml/dflex_<task>.yaml), agent TUTOR/DFlex, with
Stage I by Levenberg-Marquardt and forward differences (scripts/tutor/overrides.py: GF_STAGE1), the shared evaluation
protocol (dedicated env, 128 episodes, an evaluation at every round end), every setting in the body (the sweep block
holds the seeds only). An arm is a named set of changes under agent.mentor (ARMS).

Writes tasks/tutor/gf/<batch>/<task>_<arm>_s<seed>.yaml, one file per seed (the spawner runs a file's seed, it does
not expand a sweep block).
usage: python scripts/tutor/make_task_files.py <batch> <task>:<arm>:<seed,seed,...> [...]
"""

import copy
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, '../..'))
sys.path.insert(0, HERE)
from overrides import GF_STAGE1  # noqa: E402

OUT = 'tasks/tutor/gf'
LM = {'teacher.kind': 'lmplan', 'teacher.lm_jacobian': 'broyden', 'teacher.iters': 20}
ARMS = {
    'ref': {},  # MENTOR's gradient teacher (reference row; Stage I without gradients as every arm)
    'lmbr20': LM,
    'lmmodel_every': {'teacher.kind': 'lmmodel', 'teacher.lm_model_jac': 'every', 'teacher.iters': 10},
    'lmmodel_every20': {'teacher.kind': 'lmmodel', 'teacher.lm_model_jac': 'every', 'teacher.iters': 20},
    'lmmodel_br': {'teacher.kind': 'lmmodel', 'teacher.lm_model_jac': 'broyden', 'teacher.iters': 20},
    # 3x more fitting of the forward model per round and per labelled batch (no extra simulator steps)
    'lmmodel_every_fit3x': {'teacher.kind': 'lmmodel', 'teacher.lm_model_jac': 'every', 'teacher.iters': 10,
                            'teacher.hit_round_steps': 6000, 'teacher.hit_batch_steps': 150},
    'lmmodel_every20_fit3x': {'teacher.kind': 'lmmodel', 'teacher.lm_model_jac': 'every', 'teacher.iters': 20,
                              'teacher.hit_round_steps': 6000, 'teacher.hit_batch_steps': 150},
    # LM-Broyden on a low-rank plan: 4 cosine time functions x actions (or x 10 Stage I action PCs)
    'lmlr4': {'teacher.kind': 'lmlr', 'teacher.lm_jacobian': 'broyden', 'teacher.iters': 20, 'teacher.lr_time': 4},
    'lmlr4_pca10': {'teacher.kind': 'lmlr', 'teacher.lm_jacobian': 'broyden', 'teacher.iters': 20, 'teacher.lr_time': 4,
                    'teacher.lr_act': 10},
    # lmmodel with 3x model fitting and the secant (Sobolev) loss on the LM pairs
    'lmmodel_every20_fit3x_sob': {'teacher.kind': 'lmmodel', 'teacher.lm_model_jac': 'every', 'teacher.iters': 20,
                                  'teacher.hit_round_steps': 6000, 'teacher.hit_batch_steps': 150, 'teacher.lm_sobolev': 1.0},
    'lmmodel_every_fit3x_sob': {'teacher.kind': 'lmmodel', 'teacher.lm_model_jac': 'every', 'teacher.iters': 10,
                                'teacher.hit_round_steps': 6000, 'teacher.hit_batch_steps': 150, 'teacher.lm_sobolev': 1.0},
    # REQUESTS R10, no teacher: demonstrations plus kept rewinds (augment and the gate calibration off: no teacher
    # labels anywhere). One shot: one round, the reference run's simulator total spent on rewinds; rounds: the
    # task's rounds, one rewind per labelled state, seeded near the visited states. Cloning only = rounds 0.
    'rw_oneshot': {'teacher.kind': 'rewind', 'teacher.rw_mode': 'oneshot', 'teacher.rw_budget': 18000000, 'rounds': 1,
                   'augment.replay_batches': 0, 'augment.perturb_batches': 0, 'gate.auto_noise': 0.0},
    'rw_rounds': {'teacher.kind': 'rewind', 'teacher.rw_mode': 'rounds', 'augment.replay_batches': 0,
                  'augment.perturb_batches': 0, 'gate.auto_noise': 0.0},
    'clone': {'rounds': 0},
    # no labels at learner states: GRPO-style policy gradient from resets (mentor_pg.py), 24 rounds; no augment, no
    # gate calibration (both would call a teacher)
    **{f'pg_{k}': {'teacher.kind': 'pg', 'rounds': 24, 'augment.replay_batches': 0, 'augment.perturb_batches': 0,
                   'gate.auto_noise': 0.0, **v}
       for k, v in {'lr1e4_e1_bc1': {'teacher.pg_lr': 1e-4, 'teacher.pg_epochs': 1, 'teacher.pg_bc': 1.0},
                    'lr1e4_e1_bc10': {'teacher.pg_lr': 1e-4, 'teacher.pg_epochs': 1, 'teacher.pg_bc': 10.0},
                    'lr3e4_e2_bc3': {'teacher.pg_lr': 3e-4, 'teacher.pg_epochs': 2, 'teacher.pg_bc': 3.0},
                    'lr1e4_e1_bc1_s01': {'teacher.pg_lr': 1e-4, 'teacher.pg_epochs': 1, 'teacher.pg_bc': 1.0,
                                         'teacher.pg_sigma': 0.1},
                    # second sweep (stronger updates, more rounds)
                    'lr1e3_e4_bc3': {'teacher.pg_lr': 1e-3, 'teacher.pg_epochs': 4, 'teacher.pg_bc': 3.0},
                    'lr3e4_e4_bc3_r60': {'teacher.pg_lr': 3e-4, 'teacher.pg_epochs': 4, 'teacher.pg_bc': 3.0, 'rounds': 60},
                    'lr3e4_e2_bc3_r60_g32': {'teacher.pg_lr': 3e-4, 'teacher.pg_epochs': 2, 'teacher.pg_bc': 3.0,
                                             'rounds': 60, 'teacher.pg_group': 32},
                    'lr3e4_e2_bc1_r60': {'teacher.pg_lr': 3e-4, 'teacher.pg_epochs': 2, 'teacher.pg_bc': 1.0, 'rounds': 60},
                    # third sweep (around the best second-sweep arm: lr 3e-4, 2 epochs, bc 3, group 32)
                    **{f'lr3e4_e2_{n}': {'teacher.pg_lr': 3e-4, 'teacher.pg_epochs': 2, 'teacher.pg_bc': 3.0, 'rounds': 60,
                                         'teacher.pg_group': 32, **o}
                       for n, o in {'bc3_r120_g32': {'rounds': 120}, 'bc3_r60_g64': {'teacher.pg_group': 64},
                                    'bc10_r60_g32': {'teacher.pg_bc': 10.0},
                                    'bc3_r60_g32_s01': {'teacher.pg_sigma': 0.1}}.items()},
                    # fourth sweep: the third sweep's 120-round Ant run collapsed at round 45 (one update); safeguards
                    **{f'safe_{n}': {'teacher.pg_lr': 3e-4, 'teacher.pg_epochs': 2, 'teacher.pg_bc': 3.0, 'rounds': 120,
                                     'teacher.pg_group': 32, 'teacher.pg_grad_clip': 1.0, 'teacher.pg_rollback': 1.5, **o}
                       for n, o in {'kl05': {'teacher.pg_target_kl': 0.05}, 'kl02': {'teacher.pg_target_kl': 0.02},
                                    'rb': {}, 'kl05_e4': {'teacher.pg_target_kl': 0.05, 'teacher.pg_epochs': 4}}.items()},
                    }.items()},
    'hsfwd': {'teacher.kind': 'hindsight', 'teacher.hs_form': 'forward', 'teacher.sample_n': 64,
              'teacher.sample_noise': 0.1},
}


def _set(d, dotted, value):
    keys = dotted.split('.')
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def task_file(batch, task, arm, seeds):
    base = yaml.safe_load(open(os.path.join(CODE, f'tasks/mentor/icml/dflex_{task}.yaml')))
    mentor = copy.deepcopy(base['agent']['mentor'])
    for k, v in {**GF_STAGE1.get(task, GF_STAGE1['default']), **ARMS[arm]}.items():
        _set(mentor, k, v)
    return dict(
        task=dict(name='DFlex', env=dict(env_name=task)),
        agent=dict(name='TUTOR/DFlex', ckpt_every=-1, protocol_eval=True, eval_every_steps=1, mentor=mentor),
        logdir=f'workdir/tutor-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)',
        wandb=dict(mode='offline'),
        run='train_eval',
        seed=seeds[0],
        spawner=dict(runtime='12h'),
    )


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    batch, cells = sys.argv[1], sys.argv[2:]
    out = os.path.join(CODE, OUT, batch)
    os.makedirs(out, exist_ok=True)
    for cell in cells:
        task, arm, seeds = cell.split(':')
        for seed in [int(s) for s in seeds.split(',')]:
            body = task_file(batch, task, arm, [seed])
            hdr = (f'# Generated by scripts/tutor/make_task_files.py ({batch}, arm {arm}, seed {seed}); do not edit.\n'
                   f'# Base: tasks/mentor/icml/dflex_{task}.yaml; Stage I without gradients; changes: {ARMS[arm] or "none"}\n')
            path = os.path.join(out, f'{task}_{arm}_s{seed}.yaml')
            with open(path, 'w') as f:
                f.write(hdr + yaml.safe_dump(body, sort_keys=False, default_flow_style=None))
            print(path)


if __name__ == '__main__':
    main()
