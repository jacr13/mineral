"""Generate MENTOR task files of the rerun from one design (no task file is edited by hand).

The base of every task is the configuration frozen on 16 Nov (tasks/mentor/icml/dflex_<task>.yaml, D1; HalfCheetah
and CartPole Swing-Up start from Hopper's, see BASE_OF). An arm is the base plus named changes; arms compose with
'-' (``cheap-k16`` = the cheap budget with teacher horizon 16), applied left to right. Every file gets the shared
evaluation protocol (dedicated env, 128 episodes, an evaluation at every round end) and its settings in the body,
never in the sweep block (``--set seed`` replaces the sweep block).

Writes tasks/mentor/icml2/<batch>/<task>_<arm>.yaml in the MENTOR checkout.

usage: python scripts/mentor/make_task_files.py <batch> <arm> [arm ...] [--tasks task ...]   (from the checkout)
"""

import copy
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, '../..'))
sys.path.insert(0, os.path.join(HERE, '..', 'tutor'))
from overrides import GF_STAGE1  # noqa: E402
OUT = 'tasks/mentor/icml2'

# task -> (demonstration file, budget). The budget column of the manifest: 0 = the run's rounds (budget.json says
# whether every round ran); arms with a step cap (capNM) get the cap. The FOCUS budgets (10 M / 15 M; CartPole 4 M)
# are the budget-matched rows.
TASKS = {
    'hopper': ('DFlex_hopper_demos128_return4812_len1000.pt', 0),
    'ant': ('DFlex_ant_demos128_return9318_len1000.pt', 0),
    'humanoid': ('DFlex_humanoid_demos128_return8116_len984.pt', 0),
    'snu_humanoid': ('DFlex_snu_demos128_return6246_len929.pt', 0),
    # not in the cluster's input folder: launch with --attach_input experts/demos=<dir holding this file>
    'cheetah': ('DFlex_cheetah_demos128_return8078_len1000.pt', 0),
    'cartpoleswingup': ('DFlex_cartpoleswingup_demos128_return-286_len240.pt', 0),
    # 1 Jan M14.1: the Warp quadrotor (relative 18-d state), base tasks/mentor/drone.yaml (not a DFlex task)
    'drone': ('Warp_Drone_demos128_return251_len300.pt', 0),
}
FOCUS_BUDGET = {'hopper': 10_000_000, 'ant': 10_000_000, 'humanoid': 15_000_000, 'snu_humanoid': 15_000_000,
                'cheetah': 10_000_000, 'cartpoleswingup': 4_000_000}

# frozen task file of each task (16 Nov); new tasks start from Hopper's (same body layout, calibrated gate, K 8)
BASE_OF = {'hopper': 'hopper', 'ant': 'ant', 'humanoid': 'humanoid', 'snu_humanoid': 'snu_humanoid',
           'cheetah': 'hopper', 'cartpoleswingup': 'hopper', 'drone': 'drone'}

NO_GATE = {'gate.tau': 1e9, 'gate.quantile': 0, 'gate.auto_noise': 0.0}
# Hopper's calibrated gate (tau = 10 x median teacher cost on noisy 0.2 replays); the calibration sets quantile 0
CAL_GATE = {'gate.tau': 1e9, 'gate.quantile': 0, 'gate.auto_noise': 0.2, 'gate.auto_factor': 10}

# The cheaper budget of X6 (17 Nov, confirmed on 6 old seeds): curriculum selection, 3 teacher batches per round,
# adaptive stop of the teacher's Adam, fewer replay batches; SNU without adaptive stop and with 24 rounds.
_CHEAP = {'teacher.select': 'curriculum', 'teacher.batches_per_round': 3}
CHEAP = {
    'hopper': {**_CHEAP, 'teacher.adaptive_tol': 0.05, 'augment.replay_batches': 1},
    'ant': {**_CHEAP, 'teacher.adaptive_tol': 0.05, 'augment.replay_batches': 1},
    'humanoid': {**_CHEAP, 'teacher.adaptive_tol': 0.02, 'augment.replay_batches': 2},
    'snu_humanoid': {**_CHEAP, 'augment.replay_batches': 2, 'rounds': 24},
    'cheetah': {**_CHEAP, 'teacher.adaptive_tol': 0.05, 'augment.replay_batches': 1},
    'cartpoleswingup': {**_CHEAP, 'teacher.adaptive_tol': 0.05, 'augment.replay_batches': 1},
}

# the base action penalty of the rejoin teacher per task (DFlex default 0.05; SNU's frozen file sets 0.005)
BASE_LAM = {'hopper': 0.05, 'ant': 0.05, 'humanoid': 0.05, 'snu_humanoid': 0.005, 'cheetah': 0.05, 'cartpoleswingup': 0.05}

# gate thresholds of the tracking arms where the reported gate is a fixed tau (running-only cost / today's cost,
# median on one batch at rounds 1 and 3, seed 10: results/running_cost)
TRACK_GATE = {'ant': {'gate.tau': 45.0}}

# arm part -> {dotted key under agent.mentor: value}, or a function of the task returning that dict
PARTS = {
    'frozen': {},
    'cheap': lambda task: CHEAP[task],
    'clone': {'rounds': 0},  # Stage I + cloning only
    'nogate': NO_GATE,
    'gatecal': CAL_GATE,
    'r12': {'rounds': 12},
    'r24': {'rounds': 24},
    'r36': {'rounds': 36},
    # early stop of the rejoin plan (Joao, 1 Dec): back within 2 demo steps of any demo state / of 3 consecutive states
    'esstate': {'teacher.early_stop': 'state'},
    'esseg': {'teacher.early_stop': 'segment'},
    'est05': {'teacher.early_stop_tau': 0.5},
    'est1': {'teacher.early_stop_tau': 1.0},
    'eswin': {'teacher.early_stop': 'window'},
    'esmin2': {'teacher.early_stop_min': 2},
    'esmin3': {'teacher.early_stop_min': 3},
    'esmin4': {'teacher.early_stop_min': 4},
    # automatic horizon (Joao, 6 Dec): the teacher picks K among candidates at round 1 by its end-of-plan miss; the
    # configured horizon (12) is only the gate calibration's starting point
    'ak': {'teacher.auto_horizon.candidates': [8, 12, 16], 'teacher.horizon': 12},
    'akw': {'teacher.auto_horizon.candidates': [4, 8, 12, 16, 24], 'teacher.horizon': 12},
    'akt05': {'teacher.auto_horizon.tol': 0.05},
    'ake3': {'teacher.auto_horizon.every': 3},
    # per-state horizon (Joao, 7 Dec): K16, then 12, then 8 for the states whose plan does not get back within tau
    'ps': {'teacher.per_state.candidates': [8, 12, 16], 'teacher.horizon': 16},
    'pst05': {'teacher.per_state.tau': 0.5},
    'pst2': {'teacher.per_state.tau': 2.0},
    # round-level horizon from the per-state test (Joao, 14 Dec: keep per-state's scores at fixed-K cost): every 3
    # rounds, the longest K in 8/12/16 for which >= half of one batch ends within 0.5 demo steps of its target
    'aks': {'teacher.auto_horizon.candidates': [8, 12, 16], 'teacher.auto_horizon.mode': 'share',
            'teacher.auto_horizon.tau': 0.5, 'teacher.auto_horizon.q': 0.5, 'teacher.auto_horizon.every': 3,
            'teacher.horizon': 12},
    'b5': {'teacher.batches_per_round': 5},
    # Factorial F1 (REQUESTS run sheet of 18 Dec). rponly: no labels on the policy's visited states, replay batches
    # raised so that the labels per round equal those of cheap (3 visited + 1 or 2 replay -> 4 or 5 replay)
    'rponly': lambda task: {'teacher.batches_per_round': 0,
                            'augment.replay_batches': CHEAP[task]['augment.replay_batches'] + 3},
    # track: cost on every state of the plan only (running cost, weight 1, no last-state term); scale checked against
    # today's cost on one batch per task (results/running_cost)
    # (Ant's fixed gate tau 30 scaled by the measured cost ratio 1.5, rounds 1 and 3: tau 45 keeps the same share)
    'track': lambda task: {'teacher.running_weight': 1.0, 'teacher.last_weight': 0.0,
                           **TRACK_GATE.get(task, {})},
    # AUDIT (reads the expert's actions): the first fit uses the stored expert actions; the mentor keeps the inverted ones
    'truelabels': {'invert.audit_true_actions': 'labels'},
    # D4 (20 Dec): SNU, the low-rank solver with more muscle directions (4 temporal modes kept); lraall = all 152
    'lra20': {'teacher.lr_act': 20},
    'lra40': {'teacher.lr_act': 40},
    'lraall': {'teacher.lr_act': 0},
    # X2 (25 Dec): noisy demonstrations, the shared files (../shared/attach/noisy_demos/<task>_<sigma>/, SNU 0.1
    # reproduced in mentor/inputs/noisy_demos/), attached at experts/demos by the launch (--attach_input)
    **{f'nz{tag}': (lambda sig: (lambda task: {'demos.path': 'experts/demos/' + TASKS[task][0].replace(
        '.pt', f'_noise{sig}.pt')}))(sig) for tag, sig in (('01', '0.1'), ('03', '0.3'), ('06', '0.6'), ('1', '1'))},
    # X1 second draw (25 Dec): 8 episodes drawn from 8..127 (seed 1, nested by order; mentor/inputs/demo_draw1/<task>/,
    # results/scripts/make_demo_draw.py), attached at experts/demos by the launch; n_trajs = N takes the first N
    'draw1': lambda task: {'demos.path': 'experts/demos/' + TASKS[task][0].replace('.pt', '_draw1.pt')},
    # 29 Dec M10.2: SNU expert R88 seed 7001 (independently trained; first eight full-length episodes, pool indices
    # 29-36; ../shared/demos/r88/), copied to mentor/inputs/r88_s7001/ and attached at experts/demos by the launch.
    # Normalised by its own 128-episode pool mean (6419.15) in the export, not by the original expert's
    'r88': lambda task: {'demos.path': 'experts/demos/DFlex_snu_r88s7001_full8_return6951_len1000.pt'},
    # 29 Dec M10.3 (diagnostic): paired fits on one saved m9tune history (final.pth + round files), attached per run
    # at inputs/history by the launch (--attach_input inputs/history=<mentor>/inputs/m10_3/<task>_<arm>_<seed>);
    # paired1 = one round only (cluster smoke test)
    'paired': {'save_rounds': False, 'paired.history': 'inputs/history'},
    'paired1': {'paired.max_rounds': 1},
    # 29 Dec M11.2: one-step correction with the same reset access, candidates, K-step window selection, reference,
    # anchor, penalty, optimiser budget and fit as the matched rejoining control; only the first step is planned
    'onestep': {'teacher.plan_horizon': 1},
    # with the default phase offsets (-2 .. 6) a one-step target can be the demonstration state at or behind the learner's
    # (offset -1 = the window start itself), so the cheapest label is to stay; ph0 = the next demonstrated state only
    'ph0': {'teacher.phase_offsets': [0]},
    # 29 Dec M11.3 (cloning audit, privileged-action control): one factor at a time against FOCUS bl_bc's recipe
    # (40 000 updates at a fixed learning rate 1e-3, final policy): fitconst = no cosine decay (lr_min = init_lr),
    # fit40k = 40 000 initial-fit updates
    'fitconst': {'fit.lr_min': 1e-3},
    'fit40k': {'fit.init_steps': 40000},
    # 30 Dec M12.4-M12.6: 48 rounds with checkpoints at rounds 24 and 36 (and final); more supervision per round
    # (6 learner + 4 replay batches instead of 3 + 2, 24 rounds)
    'r48': {'rounds': 48},
    'ck2436': {'ckpt_rounds': [24, 36]},
    'b6r4': {'teacher.batches_per_round': 6, 'augment.replay_batches': 4},
    # 31 Dec M12.7 (more rounds, chosen by M12.6): enough rounds to cover the Figure 4 FOCUS time caps (SNU 3.8166 h,
    # Humanoid 4.0314 h on one RTX 3090; cap rounds projected ~93 / ~70 from the 48-round pilots), with full checkpoints
    # in a window around the projected cap round
    'r98': {'rounds': 98},
    'r75': {'rounds': 75},
    'cks': {'ckpt_rounds': list(range(86, 99)), 'ckpt_policy_only': True},
    'ckh': {'ckpt_rounds': list(range(64, 76)), 'ckpt_policy_only': True},
    # 1 Jan M13.1: rejoining on Ant at K 16: more teacher iterations, half the action penalty, no gate
    'it40': {'teacher.iters': 40},
    'lam05x': lambda task: {'teacher.action_reg': 0.5 * BASE_LAM[task]},
    'nogate': {'gate.tau': 1000000000, 'gate.quantile': 0},
    # 2 Jan M14.5: drone, reset every training env once after the first correction fit (before round 2's collection)
    'rst2': {'rollout.reset_at_rounds': [2]},
    'is25': {'fit.init_share': 0.25},
    # 28 Dec M9: the shared tracking screen for every objective (teacher.screen_cost track); the hybrid objective
    # (running 0.5, last 0.5; the action penalty added once); tracking's action penalty at 0.25x / 4x the task's base
    # (Humanoid 0.05, SNU 0.005: the frozen values)
    'scrtrack': {'teacher.screen_cost': 'track'},
    'hyb': {'teacher.running_weight': 0.5, 'teacher.last_weight': 0.5},
    'lam025x': lambda task: {'teacher.action_reg': 0.25 * BASE_LAM[task]},
    'lam4x': lambda task: {'teacher.action_reg': 4.0 * BASE_LAM[task]},
    # 27 Dec P1 (DIAGNOSTIC, privileged): where noise enters. Inputs from mentor/inputs/noise_iso/<task>/ (attached at
    # experts/demos): first8 = the first 8 clean episodes, nz01 file = the shared sigma 0.1 file. first8 sets the
    # downstream demonstrations (reference selection, targets, resets, replay) to the clean file; st1first8 / st1nz01 set
    # the Stage I input (demos.stage1_path) to the clean / noisy file.
    'first8': lambda task: {'demos.path': 'experts/demos/' + TASKS[task][0].replace('.pt', '_first8.pt')},
    'st1first8': lambda task: {'demos.stage1_path': 'experts/demos/' + TASKS[task][0].replace('.pt', '_first8.pt')},
    'st1nz01': lambda task: {'demos.stage1_path': 'experts/demos/' + TASKS[task][0].replace('.pt', '_noise0.1.pt')},
    # S2 (25 Dec): the iLQR corrective teacher (ILQRTeacher: FD Jacobians along the student's own K-step rollout,
    # demo-tracking cost on every step, trust region around the anchored student actions, line search; label = its first
    # corrected action). Defaults kept and recorded: ilqr_r 1, ilqr_qf 1, ilqr_iters 1, ilqr_jacobian fd,
    # ilqr_alphas [1, 0.5, 0.25]. Ant's fixed tau 30 is for rejoin costs: use gatecal (tau = 10 x median teacher cost on
    # noisy calibration replays, set before training)
    'ilqr': {'teacher.kind': 'ilqr', 'teacher.ilqr_stage': 1.0},
    # D3 (20 Dec): save the policy and the labels of every round (files only)
    'saverounds': {'save_rounds': True},
    # V5 (results review of 18 Dec): equal work per label, 20 plan iterations, no adaptive stop
    'fix20': {'teacher.adaptive_tol': 0.0, 'teacher.iters': 20},
    # Step 4 of the run sheet (block G, without simulator gradients). s1fd: Stage I by forward differences, the
    # tested gradient-free Stage I of the TUTOR work (scripts/tutor/overrides.py: LM-fd, Humanoid and SNU fd then
    # Broyden); the mentor unchanged (4b)
    's1fd': lambda task: dict(GF_STAGE1.get(task, GF_STAGE1['default'])),
    # gf: Stage I as s1fd and the TUTOR agent (mentor.py unchanged; teacher.kind picks the gradient-free teacher); the
    # adaptive stop of the plan is off, the solver's own iteration count (20) replaces it, as on tutor-wip (4c)
    'gf': lambda task: {**GF_STAGE1.get(task, GF_STAGE1['default']), '_agent': 'TUTOR/DFlex',
                        'teacher.adaptive_tol': 0.0, 'teacher.iters': 20},
    # Levenberg-Marquardt on the plan, forward-difference Jacobian once then Broyden updates
    'lmplan': {'teacher.kind': 'lmplan', 'teacher.lm_jacobian': 'broyden'},
    # the same on a low-rank plan (4 cosines over the K steps x actions); SNU Humanoid on the 10 leading Stage I action
    # components (lr_act), as the lmlr4_pca10 arm of tutor-wip
    'lmlr': lambda task: {'teacher.kind': 'lmlr', 'teacher.lm_jacobian': 'broyden', 'teacher.lr_time': 4,
                          **({'teacher.lr_act': 10} if task == 'snu_humanoid' else {})},
}
for k in (4, 8, 12, 16, 24):
    PARTS[f'k{k}'] = {'teacher.horizon': k}
for n in (1, 2, 4, 8, 16):
    PARTS[f'd{n}'] = {'demos.n_trajs': n}
for m in (4, 10, 15):
    PARTS[f'cap{m}M'] = {'max_sim_steps': m * 1_000_000}


def changes(task, arm):
    out = {}
    for part in arm.split('-'):
        if part not in PARTS:
            raise ValueError(f'{arm}: unknown part {part!r} (known: {sorted(PARTS)})')
        c = PARTS[part]
        out.update(c(task) if callable(c) else c)
    return out


def budget_of(batch, task, arm):
    return int(changes(task, arm).get('max_sim_steps', TASKS[task][1]))


def _set(d, dotted, value):
    keys = dotted.split('.')
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def task_file(batch, task, arm):
    src = os.path.join(CODE, 'tasks/mentor', 'drone.yaml') if task == 'drone' else \
        os.path.join(CODE, 'tasks/mentor/icml', f'dflex_{BASE_OF[task]}.yaml')
    base = yaml.safe_load(open(src))
    agent = copy.deepcopy(base['agent'])
    mentor = agent['mentor']
    mentor['demos'] = dict(path='experts/demos/' + TASKS[task][0], n_trajs=8)
    ch = changes(task, arm)
    name = ch.pop('_agent', agent['name'])
    for k, v in ch.items():
        _set(mentor, k, v)
    agent = dict(
        name=name,
        ckpt_every=-1,  # no periodic checkpoints: final.pth (and MENTOR's best-so-far) only
        protocol_eval=True,  # shared evaluation of every method (Agent.protocol_*), on a dedicated env
        eval_every_steps=1,  # MENTOR evaluates at every round end (its policy only changes there) and at step 0
        mentor=mentor,
    )
    return dict(
        task=base['task'] if task == 'drone' else dict(name='DFlex', env=dict(env_name=task)),
        agent=agent,
        logdir=f'workdir/mentor-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)',
        wandb=dict(mode='offline'),
        run='train_eval',
        seed=10,
        sweep=dict(seed=[10, 20, 30]),
        spawner=dict(runtime='12h'),
    )


def main():
    argv = sys.argv[1:]
    tasks = list(TASKS)
    if '--tasks' in argv:
        i = argv.index('--tasks')
        argv, tasks = argv[:i], argv[i + 1:]
    if len(argv) < 2:
        sys.exit(__doc__)
    batch, arms = argv[0], argv[1:]
    out = os.path.join(OUT, batch)
    os.makedirs(out, exist_ok=True)
    for task in tasks:
        for arm in arms:
            body = task_file(batch, task, arm)
            base_note = ('tasks/mentor/drone.yaml' if task == 'drone'
                         else f'tasks/mentor/icml/dflex_{BASE_OF[task]}.yaml (frozen 16 Nov)')
            hdr = (f'# Generated by scripts/mentor/make_task_files.py ({batch}, arm {arm}); do not edit.\n'
                   f'# Base: {base_note}; changes: '
                   f'{changes(task, arm) or "none"}\n'
                   f'# Settings are in the body, not in the sweep block (--set seed replaces the sweep block).\n')
            with open(os.path.join(out, f'{task}_{arm}.yaml'), 'w') as f:
                f.write(hdr + yaml.safe_dump(body, sort_keys=False, default_flow_style=None))
    print(f'{len(tasks) * len(arms)} task files in {out}')


if __name__ == '__main__':
    main()
