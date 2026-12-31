"""Generate FOCUS task files from one design (no task file is edited by hand).

Every arm is the clean default plus at most one changed setting, except the reference arm, which is the paper's
FOCUS-OT-Cos configuration as it ran. Writes tasks/focus/<batch>/<task>_<arm>.yaml in the FOCUS checkout.

usage: python make_task_files.py <batch> [arm ...]   (run from the FOCUS checkout)
"""

import copy
import os
import re
import sys

import yaml

TASKS = {
    'hopper': ('DFlex_hopper_demos128_return4812_len1000.pt', 10_000_000),
    'ant': ('DFlex_ant_demos128_return9318_len1000.pt', 10_000_000),
    'humanoid': ('DFlex_humanoid_demos128_return8116_len984.pt', 15_000_000),
    'snu_humanoid': ('DFlex_snu_demos128_return6246_len929.pt', 15_000_000),
    # added 2026-11-22 (Joao: the other SHAC-paper tasks); expert: SAPO seed 5020 (tasks/focus/experts), not on the
    # cluster's input folder: launch its cells with --attach_input experts/demos=<dir holding this file>
    'cheetah': ('DFlex_cheetah_demos128_return8078_len1000.pt', 10_000_000),
    # added 2026-11-23 (Joao): 4 M steps as the SAPO config; 240-step episodes; scored random-referenced (table.py)
    'cartpoleswingup': ('DFlex_cartpoleswingup_demos128_return-286_len240.pt', 4_000_000),
}
# Phase 5 ordering task (Rewarped soft Jumper, gradsim): kept apart from TASKS so DFlex batches never include it.
# Network, encoder keys, env count and critic settings as in the earlier FOCUS Jumper runs
# (tasks/focus/rewarped_soft_jumper.yaml); the objective is the clean FOCUS config like every DFlex task.
REWARPED_TASKS = {
    'jumper': ('Rewarped_Jumper_demos64_return2046_len300.pt', 6_200_000),
}
# writer R74, Joao 2026-12-25: the Warp quadrotor single-target reach-and-hold task (mineral/envs/drone.py, task suite drone),
# exploratory pilot; kept apart from TASKS so DFlex batches never include it. 18-d relative observation (position - target,
# rotation matrix, linear and angular velocity), the same for the policy and the matcher; 300-step episodes, 64 worlds,
# simulator gradients (no_grad False); demonstrations: the first eight episodes of the SHAC expert's 128 (same frame).
DRONE_TASKS = {
    'drone': ('Warp_Drone_demos128_return251_len300.pt', 4_000_000),
    # writer R75 / R76: the same task at 10 M steps (linear schedule over the 10 M), with kept snapshots (DRONE_SNAPSHOTS)
    'drone10m': ('Warp_Drone_demos128_return251_len300.pt', 10_000_000),
}
DRONE_SNAPSHOTS = [500_000, 1_000_000, 1_500_000, 2_000_000, 3_000_000, 4_000_000]  # R75: ckpt/snap_<k>k.pth, plus final
JUMPER_AGENT = dict(
    network=dict(encoder_kwargs=dict(mlp_keys='com_q|com_qd|actions'),
                 actor_kwargs=dict(mlp_kwargs=dict(units=[512, 256])),
                 critic_kwargs=dict(mlp_kwargs=dict(units=[256, 256]))),
    shac=dict(critic_optim_kwargs=dict(lr=5e-4), target_critic_alpha=0.995),
)

# Ordering test (Phase 5, option b, Joao 2026-11-22): the imitation cost on positions only (dflex/envs/<task>.py
# observation layouts). Without velocities, a gait and the same gait played backwards visit the same postures, so the
# order of the states is the only cue for the direction of motion. Actor and critic still see the full observation.
POSITION_DIMS = {
    'hopper': [0, 1, 2, 3, 4],  # joint_q[1:]: height, pitch, 3 joints (5:11 = joint_qd)
    'cheetah': [0, 1, 2, 3, 4, 5, 6, 7],  # joint_q[1:]: height, pitch, 6 joints (8:17 = joint_qd)
    'ant': [0, 1, 2, 3, 4] + list(range(11, 19)) + [27, 28],  # height, rotation, 8 joints, up, heading
    # writer R43 (1), fixed 10 Dec before any run: height, rotation quaternion, the 21 joint angles, up, heading (no
    # velocities, no previous action); dflex/envs/humanoid.py obs = [height, quat 1:5, lin vel 5:8, ang vel 8:11,
    # joint_q 11:32, joint_qd 32:53, up 53, heading 54, actions 55:76]
    'humanoid': [0, 1, 2, 3, 4] + list(range(11, 32)) + [53, 54],
    # writer R52 (Joao 2026-12-18: "do it also for ant and snu"), fixed before any run by the rule of Humanoid above:
    # dflex/envs/snu_humanoid.py obs (MTU actuations, 53) = [height 0, quat 1:5, lin vel 5:8, ang vel 8:11,
    # joint_q 11:33, joint_qd 33:51, up 51, heading 52]: height, rotation, the 22 joint angles, up, heading
    'snu_humanoid': [0, 1, 2, 3, 4] + list(range(11, 33)) + [51, 52],
}
# writer R43 (1) "a subset of the body", fixed 10 Dec before any run: the root (position / orientation / velocity) and
# the end effectors' joints (angle and velocity). Hopper: obs = joint_q[1:] (height, pitch, thigh, leg, foot) + joint_qd
# (x vel, z vel, pitch vel, thigh, leg, foot): root 0, 1, 5, 6, 7 and foot 4, 10. Humanoid (humanoid.xml joint order:
# abdomen z/y/x, right hip x/z/y, right knee, right ankle y/x, left hip x/z/y, left knee, left ankle y/x, right shoulder
# 1/2, right elbow, left shoulder 1/2, left elbow; the model has no wrists, the elbows are the nearest): root 0..10, up
# 53, heading 54; ankles q 18, 19, 24, 25 / qd 39, 40, 45, 46; elbows q 28, 31 / qd 49, 52.
SUBSET_DIMS = {
    'hopper': [0, 1, 4, 5, 6, 7, 10],
    'humanoid': list(range(0, 11)) + [18, 19, 24, 25, 28, 31] + [39, 40, 45, 46, 49, 52] + [53, 54],
}

# The clean default: one setting per line, the same for every task and every variant.
DEFAULT = dict(
    imitation_loss_type='ot',  # alignment: ot | index (no alignment) | softdtw | softdtw_subseq
    input_type='state',  # matched item: the state (DFlex states hold velocities)
    loss_mlp_features_dim=None,  # no feature map: normalised states
    loss_ot_cost_type='cosine',  # ground cost
    loss_cost_units='expected',  # per-step cost = expected ground cost of the step's match; window score = mean
    loss_best_of_k_k=8,
    loss_best_of_k_relative=True,  # softmin on scores relative to the K candidates
    loss_best_of_k_tau=0.1,
    loss_ot_eps=0.1,
    loss_ot_iters=60,
    loss_ot_detach_plan=True,  # fixed coupling
    loss_ot_marginal_rho=None,
    loss_ot_marginal_side='both',
    critic_reward_mapping='log_exp',
    critic_reward_minus_cost=True,  # reward = phi(c) - c, for every mapping
    critic_reward_shapping=True,
    critic_disabled=False,
    critic_reward_normalize=False,
    loss_use_huber_speedup=False,
    loss_use_detached_prev_obs=False,
    actor_grad_estimator='pathwise',
)

# The paper's FOCUS-OT-Cos as it ran (audit/v2/runs.jsonl): legacy units, absolute softmin tau 0.5, state pairs on
# Ant. critic_reward_minus_cost null applies -c to log_exp, as in those runs.
REFERENCE = dict(DEFAULT, loss_cost_units='legacy', loss_best_of_k_relative=False, loss_best_of_k_tau=0.5,
                 critic_reward_minus_cost=None)

ARMS = {
    'ref_otcos': {},  # REFERENCE, see below
    'default': {},
    'cost_l2': dict(loss_ot_cost_type='l2'),
    'noalign': dict(imitation_loss_type='index'),
    'dtw': dict(imitation_loss_type='softdtw'),
    'dtw_subseq': dict(imitation_loss_type='softdtw_subseq'),
    'k1': dict(loss_best_of_k_k=1),
    'noalign_k1': dict(imitation_loss_type='index', loss_best_of_k_k=1),
    'feat64': dict(loss_mlp_features_dim=64),
    'statepairs': dict(input_type='state_state'),
    'no_minus_c': dict(critic_reward_minus_cost=False),
    'map_exp': dict(critic_reward_mapping='exp'),
    'legacy_units': dict(loss_cost_units='legacy'),
    'abs_softmin': dict(loss_best_of_k_relative=False, loss_best_of_k_tau=0.5),
    'through_sinkhorn': dict(loss_ot_detach_plan=False),
    'score_function': dict(actor_grad_estimator='score_function'),
}
# second screening round: the default without the -c term (reward never negative), and the L2 ablation of it
ARMS['no_minus_c_cost_l2'] = dict(critic_reward_minus_cost=False, loss_ot_cost_type='l2')
# third round: the two other changes of the clean default, each against the default without -c
ARMS['no_minus_c_legacy_units'] = dict(critic_reward_minus_cost=False, loss_cost_units='legacy')
ARMS['no_minus_c_abs_softmin'] = dict(critic_reward_minus_cost=False, loss_best_of_k_relative=False,
                                      loss_best_of_k_tau=0.5)
for rho in (0.03, 0.1, 0.3, 1.0, 3.0):
    ARMS[f'uot_both_rho{rho:g}'] = dict(loss_ot_marginal_rho=rho, loss_ot_marginal_side='both')
    ARMS[f'uot_expert_rho{rho:g}'] = dict(loss_ot_marginal_rho=rho, loss_ot_marginal_side='expert')

# The method fixed after Phase 0 (Joao, 2026-11-20): the clean default without the -c term. Arms 'f_*' are this
# default plus at most one changed setting; '_n_trajs' sets the number of demonstrations.
FINAL = dict(DEFAULT, critic_reward_minus_cost=False)
F_ARMS = {
    'f_default': {},
    'f_statepairs': dict(input_type='state_state'),
    'f_demos1': dict(_n_trajs=1),
    'f_demos2': dict(_n_trajs=2),
    'f_demos4': dict(_n_trajs=4),
    'f_noalign': dict(imitation_loss_type='index'),
    'f_dtw': dict(imitation_loss_type='softdtw'),
    'f_dtw_subseq': dict(imitation_loss_type='softdtw_subseq'),
    'f_k1': dict(loss_best_of_k_k=1),
    'f_noalign_k1': dict(imitation_loss_type='index', loss_best_of_k_k=1),
    'f_cost_l2': dict(loss_ot_cost_type='l2'),
    'f_feat64': dict(loss_mlp_features_dim=64),
    'f_minus_c': dict(critic_reward_minus_cost=True),
    'f_through_sinkhorn': dict(loss_ot_detach_plan=False),
    'f_score_function': dict(actor_grad_estimator='score_function'),
    # SAPO entropy terms: legacy (default, every earlier run) = no actor entropy, alpha fixed, constant +0.5 in the
    # critic targets; none = no entropy and no bonus; sapo = SAPO's maximum-entropy objective
    'f_ent_none': dict(backbone_entropy='none'),
    'f_ent_sapo': dict(backbone_entropy='sapo'),
    # SHAC-style backbone (Gaussian policy, ELU, single critic + target, Adam, no entropy), critic targets fixed (91a1a9d)
    'f_shac': dict(_agent='FOCUS/DFlexAntSHAC'),
}
# p0screen8 as it ran: these 'fn_' names do not start with 'f_', so task_file() gave them the DEFAULT base, i.e. WITH
# the -c reward term, while their control f_ent_none has none (found 2026-11-21: round 8 confounded). Kept unchanged
# so the files match the runs; the corrected screen is p0screen8b (f_n_uot_* below).
FN_ON_DEFAULT_AS_RAN = set()
for rho in (0.1, 0.3, 1.0):
    FN_ON_DEFAULT_AS_RAN.add(f'fn_uot_expert_rho{rho:g}')
    F_ARMS[f'fn_uot_expert_rho{rho:g}'] = dict(backbone_entropy='none', loss_ot_marginal_rho=rho,
                                               loss_ot_marginal_side='expert')
# corrected round 8 (p0screen8b): expert-side UOT on the clean FINAL config with the no-entropy backbone
for rho in (0.1, 0.3, 1.0):
    F_ARMS[f'f_n_uot_rho{rho:g}'] = dict(backbone_entropy='none', loss_ot_marginal_rho=rho,
                                         loss_ot_marginal_side='expert')
# Phase 3 FOCUS variants (p3main): clean FINAL config, no-entropy backbone (round 7); UOT added once p0screen8b fixes rho
F_ARMS['f_main_ot'] = dict(backbone_entropy='none')
F_ARMS['f_main_dtw'] = dict(backbone_entropy='none', imitation_loss_type='softdtw')
F_ARMS['f_main_noalign'] = dict(backbone_entropy='none', imitation_loss_type='index')
# Phase 4 ablations (in p3main, control f_main_ot): one setting changed against f_main_ot each
_N = dict(backbone_entropy='none')
F_ARMS.update({
    # 1. gradient path
    'f_ab_through_sinkhorn': dict(_N, loss_ot_detach_plan=False),
    'f_ab_score_function': dict(_N, actor_grad_estimator='score_function'),
    # 2. alignment objective at the default cost (soft-DTW and no alignment are f_main_dtw / f_main_noalign)
    'f_ab_dtw_subseq': dict(_N, imitation_loss_type='softdtw_subseq'),
    # 3. best-of-K (K = 8 is the control)
    'f_ab_k1': dict(_N, loss_best_of_k_k=1),
    'f_ab_k2': dict(_N, loss_best_of_k_k=2),
    'f_ab_k4': dict(_N, loss_best_of_k_k=4),
    'f_ab_k16': dict(_N, loss_best_of_k_k=16),
    'f_ab_noalign_k1': dict(_N, imitation_loss_type='index', loss_best_of_k_k=1),
    # 5. reward transform and critic; backbone
    'f_ab_minus_c': dict(_N, critic_reward_minus_cost=True),
    'f_ab_rew_neg': dict(_N, critic_reward_mapping='neg'),
    'f_ab_rew_exp': dict(_N, critic_reward_mapping='exp'),
    'f_ab_critic_off': dict(_N, critic_disabled=True),
    'f_ab_shac': dict(_N, _agent='FOCUS/DFlexAntSHAC'),
    'f_ab_ent_sapo': dict(backbone_entropy='sapo'),
    # demonstrations, matched item, cost, feature map (phase-0 defaults kept, the alternatives as one-setting arms)
    'f_ab_demos1': dict(_N, _n_trajs=1),
    'f_ab_demos2': dict(_N, _n_trajs=2),
    'f_ab_demos4': dict(_N, _n_trajs=4),
    'f_ab_demos16': dict(_N, _n_trajs=16),  # few-demonstration study (R16, Joao 2026-11-25)
    'f_ab_statepairs': dict(_N, input_type='state_state'),
    'f_ab_cost_l2': dict(_N, loss_ot_cost_type='l2'),
    'f_ab_feat64': dict(_N, loss_mlp_features_dim=64),
})
for rho in (0.3, 1.0, 3.0, 10.0, 100.0):
    F_ARMS[f'f_ab_uot_rho{rho:g}'] = dict(_N, loss_ot_marginal_rho=rho, loss_ot_marginal_side='expert')
# 1b. score-function arm with its tuned actor learning rate (p4sftune: 2e-4 best of 2e-3 ... 2e-5, 2026-11-22)
F_ARMS['f_ab_score_function_lr2e-4'] = dict(_N, actor_grad_estimator='score_function',
                                            _shac=dict(actor_optim_kwargs=dict(lr=2e-4, betas=[0.7, 0.95])))
# best-of-K selection (Joao, 2026-11-23): hard min (tau -> 0, k_eff ~ 1) and plain average (tau large, k_eff ~ K)
# against the relative softmin tau = 0.1 of f_main_ot
# actor bootstrap fixed (writer request R19, 2026-11-25): FOCUS-OT with the value after the last action, zero after a
# fall; every other FOCUS arm ran with actor_bootstrap 'as_run'. Paired check against f_main_ot on the six tasks.
F_ARMS['f_fix_ot'] = dict(_N, actor_bootstrap='next_state')
# DTW / no alignment with the fixed bootstrap (Joao, 2026-11-28: main FOCUS arm = fixed bootstrap + annealed
# schedule, so the alignment comparison is rerun with it as f_fix_dtw__anneal / f_fix_noalign__anneal)
F_ARMS['f_fix_dtw'] = dict(_N, imitation_loss_type='softdtw', actor_bootstrap='next_state')
# Noise fix candidate (Joao 2026-11-29, small test on tuning seeds): a larger Sinkhorn epsilon, which in the gradient
# smoke test (scripts/focus/noise_grad_smoke.py) removes OT's pull away from the expert under large demonstration noise.
for _eps in (0.3, 1):
    F_ARMS[f'f_fix_eps{_eps:g}'] = dict(_N, actor_bootstrap='next_state', loss_ot_eps=float(_eps))
F_ARMS['f_fix_noalign'] = dict(_N, imitation_loss_type='index', actor_bootstrap='next_state')
# few-demonstration study with the main arm (Joao, 2026-11-28: redo it with the new formulation), run as
# f_fix_demos<N>__anneal
for _n in (1, 2, 4, 16):
    F_ARMS[f'f_fix_demos{_n}'] = dict(_N, actor_bootstrap='next_state', _n_trajs=_n)
# Core ablations rerun on the main arm (Joao, 2026-11-29): f_fix_ab_<x>__anneal = f_ab_<x> with the fixed actor
# bootstrap; with __anneal, the control is f_fix_ot__anneal (Table 2 on the main arm)
for _ab in ('k1', 'noalign_k1', 'minus_c', 'critic_off', 'shac', 'cost_l2', 'statepairs', 'through_sinkhorn'):
    F_ARMS[f'f_fix_ab_{_ab}'] = dict(F_ARMS[f'f_ab_{_ab}'], actor_bootstrap='next_state')
F_ARMS['f_ab_kmin'] = dict(_N, loss_best_of_k_tau=0.001)
F_ARMS['f_ab_kmean'] = dict(_N, loss_best_of_k_tau=100.0)
# Sinkhorn entropy and iterations (Joao, 2026-11-25), FOCUS-OT is eps 0.1 / 60 iterations. Measured on demo windows
# (cosine cost, T = 32): eps 0.1 / 60 it. is converged (row-marginal error 2e-2 Hopper, 1e-6 Humanoid); eps 0.03 / 60 it.
# is not (0.19 / 0.03), so eps 0.03 is also run at 200 iterations, whose one-setting control is f_ab_iters200.
for _eps in (0.03, 0.3, 1.0):
    F_ARMS[f'f_ab_eps{_eps:g}'] = dict(_N, loss_ot_eps=_eps)
for _it in (20, 200):
    F_ARMS[f'f_ab_iters{_it}'] = dict(_N, loss_ot_iters=_it)
F_ARMS['f_ab_eps0.03_iters200'] = dict(_N, loss_ot_eps=0.03, loss_ot_iters=200)
# The other 23 ablations on the main arm too (Joao, 2026-11-30: same variant everywhere; 5 seeds, batch p7ablate)
FIX_AB_REST = ('k2', 'k4', 'k16', 'kmin', 'kmean', 'uot_rho0.3', 'uot_rho1', 'uot_rho3', 'uot_rho10', 'uot_rho100',
               'eps0.03', 'eps0.3', 'eps1', 'iters20', 'iters200', 'eps0.03_iters200', 'rew_neg', 'rew_exp',
               'score_function', 'score_function_lr2e-4', 'dtw_subseq', 'ent_sapo', 'feat64')
for _ab in FIX_AB_REST:
    F_ARMS[f'f_fix_ab_{_ab}'] = dict(F_ARMS[f'f_ab_{_ab}'], actor_bootstrap='next_state')
# Expert-review controls on the main arm (R32, Joao 2026-11-30: items 1 and 3).
# (1) survival: the same actor-critic on a constant reward r_t = 1 (the demonstrations do not enter the reward; the
#     actor loss is the return alone)
# (critic_reward_constant is not set: the config schema does not know the key; the code's default is 1.0)
F_ARMS['f_fix_ab_alive'] = dict(_N, actor_bootstrap='next_state', critic_reward_mapping='constant')
# (3) ILD's pooled two-sided nearest-neighbour cost per step in place of segments + coupling (chamfer_loss.
#     ChamferPooledPerStep); unscaled: on demonstration windows its per-step median is 1.1-2x the cosine OT cost's
F_ARMS['f_fix_ab_cost_chamfer'] = dict(_N, actor_bootstrap='next_state', imitation_loss_type='chamfer_pooled')
# L2 ground cost + exp reward mapping together (Joao 2026-12-03): the loss defaults of the DiffNeuSim arm (R34); if it
# matches cosine + log_exp on DFlex, one set of defaults holds everywhere and only the time-anchored OT differs there
F_ARMS['f_fix_ab_l2_exp'] = dict(_N, actor_bootstrap='next_state', loss_ot_cost_type='l2', critic_reward_mapping='exp')
# and its alignment variants with the same two changes (Joao 2026-12-03: main table and alignment rows on L2 + exp)
F_ARMS['f_fix_dtw_l2_exp'] = dict(F_ARMS['f_fix_dtw'], loss_ot_cost_type='l2', critic_reward_mapping='exp')
F_ARMS['f_fix_noalign_l2_exp'] = dict(F_ARMS['f_fix_noalign'], loss_ot_cost_type='l2', critic_reward_mapping='exp')
# the imitation cost normalised with the demonstrations' fixed mean / std instead of the agent's running obs_rms (Joao
# 2026-12-04): under obs_rms the L2 cost barely charges Humanoid walking 1 m/s slower, and L2 + exp walks 11 %
# slower than the main arm; cosine + log_exp with the same normaliser checks the main arm
F_ARMS['f_fix_ab_l2_exp_dnorm'] = dict(F_ARMS['f_fix_ab_l2_exp'], loss_norm='demos', loss_norm_std_floor=1.0)
F_ARMS['f_fix_ab_dnorm'] = dict(_N, actor_bootstrap='next_state', loss_norm='demos', loss_norm_std_floor=1.0)
# First-order adversarial baseline (writer R36 (1), from the novelty review): the main arm's backbone and loop with the
# transport reward replaced by a transition discriminator D(s, s') (states only), reward -log(1 - D) differentiated
# through DFlex (focus.py, imitation_loss_type adversarial). The discriminator settings are written out in the task
# file; the transport keys of FINAL stay in the file and are unused. Run as f_fix_adv[_<setting>]__anneal (the main
# arm's schedule); tuning batch p8advtune, final row p8adv (clean and __n2).
ADV = dict(adv_disc_units=[128, 128], adv_disc_lr=3e-4, adv_disc_updates=5, adv_disc_batch=1024, adv_gp_type='interp',
           adv_gp_weight=1.0, adv_reward='gail', adv_reward_clip=10.0)
F_ARMS['f_fix_adv'] = dict(_N, actor_bootstrap='next_state', imitation_loss_type='adversarial', **ADV)
# discriminator settings of the tuning sweep (one change each against f_fix_adv): the GAIfO baseline's other penalty
# weight (its tuned value on the humanoids), AMP's zero-centred penalty on expert inputs, one D step per epoch
F_ARMS['f_fix_adv_gp10'] = dict(F_ARMS['f_fix_adv'], adv_gp_weight=10.0)
F_ARMS['f_fix_adv_amp'] = dict(F_ARMS['f_fix_adv'], adv_gp_type='expert', adv_gp_weight=10.0)
F_ARMS['f_fix_adv_upd1'] = dict(F_ARMS['f_fix_adv'], adv_disc_updates=1)
# the chosen setting (tuning sweep p8advtune, 4 Dec: penalty weight 10 is the only one stable on both humanoids) with one
# demonstration, as the main arm's f_fix_demos1 (Joao 2026-12-04)
F_ARMS['f_fix_adv_gp10_demos1'] = dict(F_ARMS['f_fix_adv_gp10'], _n_trajs=1)
# Hardened discriminators (writer R38 (1), confirmed by Joao 2026-12-06), each against the adopted gp10 setting; only D
# changes, the policy update stays on-policy. sn: spectral normalisation of D's linear layers, no LayerNorm and, as in
# SN-GAN, no gradient penalty; replay: AMP's buffer of past agent transitions (10^5) for half of D's negatives; lrlin:
# D's learning rate on the actor's linear schedule; hard: the three together. Selected on the tuning seeds (p8advhard:
# fewest runs below 0.5 over Humanoid and SNU Humanoid x seeds 10/20/30, ties by the mean) before any reported seed.
F_ARMS['f_fix_adv_sn'] = dict(F_ARMS['f_fix_adv_gp10'], adv_disc_spectral_norm=True, adv_gp_weight=0.0)
F_ARMS['f_fix_adv_replay'] = dict(F_ARMS['f_fix_adv_gp10'], adv_replay_size=100000)
F_ARMS['f_fix_adv_lrlin'] = dict(F_ARMS['f_fix_adv_gp10'], adv_disc_lr_schedule='linear')
F_ARMS['f_fix_adv_hard'] = dict(F_ARMS['f_fix_adv_gp10'], adv_disc_spectral_norm=True, adv_gp_weight=0.0,
                                adv_replay_size=100000, adv_disc_lr_schedule='linear')
# selected on the tuning seeds (p8advhard, 7 Dec: 0 of 6 runs below 0.5, best mean) -> R38 (2), with one demonstration
F_ARMS['f_fix_adv_sn_demos1'] = dict(F_ARMS['f_fix_adv_sn'], _n_trajs=1)
# writer R48 (1), confirmed by Joao 2026-12-15: the discriminator's missing points of the few-demonstration figure
for _n in (2, 4, 16):
    F_ARMS[f'f_fix_adv_sn_demos{_n}'] = dict(F_ARMS['f_fix_adv_sn'], _n_trajs=_n)
# writer R48 (2): the two other alignments with one demonstration (paired against f_fix_demos1__anneal)
F_ARMS['f_fix_dtw_demos1'] = dict(F_ARMS['f_fix_dtw'], _n_trajs=1)
# writer R49 (A), confirmed by Joao 2026-12-17: the nearest-state reward with an unsaturated map, the learner of
# f_fix_ot unchanged. a1: the control's pooled two-sided cost / its running mean x a constant set on the first rollout
# (median transport cost / median normalised cost); a2: cosine distance to the nearest pooled expert state, no coverage;
# a3: the two-sided cosine set distance on the usual K expert segments (no alignment, no plan)
F_ARMS['f_fix_r49_a1'] = dict(F_ARMS['f_fix_ot'], imitation_loss_type='chamfer_pooled_scaled')
F_ARMS['f_fix_r49_a2'] = dict(F_ARMS['f_fix_ot'], imitation_loss_type='nearest_cosine')
F_ARMS['f_fix_r49_a3'] = dict(F_ARMS['f_fix_ot'], imitation_loss_type='segment_chamfer_cosine')
# writer R49 (C): the transport reward on sub-windows of W states inside the unchanged 32-step rollout
for _w in (1, 4, 16):
    F_ARMS[f'f_fix_win{_w}'] = dict(F_ARMS['f_fix_ot'], loss_sub_window=_w)
F_ARMS['f_fix_noalign_demos1'] = dict(F_ARMS['f_fix_noalign'], _n_trajs=1)
# writer R50, confirmed by Joao 2026-12-17 ("yes go ahead"); from the independent review of 17 Dec.
# (1) stationary-relative transport cost: + ||mean unit direction|| of each candidate segment, after the coupling
F_ARMS['f_fix_r50_off'] = dict(F_ARMS['f_fix_ot'], loss_ot_segment_offset=True)
# (2) the score-function arm of the paper with every step credited the full window return (not the return-to-go)
F_ARMS['f_fix_r50_sfwin_lr2e-4'] = dict(F_ARMS['f_fix_ab_score_function_lr2e-4'], score_function_return='window')
# (3) one demonstration cut to its first 64 / 128 / 256 steps (the left end of the demonstrations axis)
for _l in (64, 128, 256):
    F_ARMS[f'f_fix_r50_len{_l}'] = dict(F_ARMS['f_fix_demos1'], _max_len=_l)
# writer R54: a2 (nearest of all pooled states) on demonstrations without their first / last 50 steps (matched in data;
# the first 8 SNU demonstrations all run the full 1000 steps, so 'last 50' = the first 950)
F_ARMS['f_fix_r49_a2_trim50start'] = dict(F_ARMS['f_fix_r49_a2'], _trim_start=50)
F_ARMS['f_fix_r49_a2_trim50end'] = dict(F_ARMS['f_fix_r49_a2'], _max_len=950)
# writer R93: one random draw (K = 1, W = 1, the R80 one-draw arm) on the banks without the first / last 50 frames
# writer R51 (K), confirmed by Joao 2026-12-18: the W = 1 arm of R49 (C) with K = 1 / 4 expert segments (K = 8 is f_fix_win1)
for _k in (1, 4, 64, 512):  # 64 / 512: writer R59 (2), the candidate count between 8 and the full bank
    F_ARMS[f'f_fix_win1_k{_k}'] = dict(F_ARMS['f_fix_win1'], loss_best_of_k_k=_k)
# writer R40 (3): the same three rewards with the reward state-gradient diagnostic logged every 25 epochs (logging only)
F_ARMS['f_fix_diag_ot'] = dict(F_ARMS['f_fix_ot'], diag_reward_grad_every=25)
F_ARMS['f_fix_diag_gp10'] = dict(F_ARMS['f_fix_adv_gp10'], diag_reward_grad_every=25)
F_ARMS['f_fix_diag_sn'] = dict(F_ARMS['f_fix_adv_sn'], diag_reward_grad_every=25)
# writer R41 (1), confirmed by Joao 2026-12-08: the regulariser and LayerNorm separated. gp10 without LayerNorm (must), and
# spectral norm with LayerNorm kept (LayerNorm divides by the activations' std and has a learned gain, so D is no longer
# 1-Lipschitz by construction; run as the other corner of the 2 x 2)
F_ARMS['f_fix_adv_gp10_noln'] = dict(F_ARMS['f_fix_adv_gp10'], adv_disc_layernorm=False)
F_ARMS['f_fix_adv_sn_ln'] = dict(F_ARMS['f_fix_adv_sn'], adv_disc_layernorm=True)
# Joao 2026-12-09: the learned reward of the paper becomes gp10 without LayerNorm (R41 (1): no collapse on the humanoids;
# keeps the standing and most of the no-termination robustness that spectral norm loses); its one-demonstration arm
F_ARMS['f_fix_adv_gp10_noln_demos1'] = dict(F_ARMS['f_fix_adv_gp10_noln'], _n_trajs=1)
# Joao 2026-12-10: the ablations of the learned reward (as R41 (2) on the spectral-norm arm) on the gradient-penalty arm
F_ARMS['f_fix_adv_gp10_noln_ab_score_function'] = dict(F_ARMS['f_fix_adv_gp10_noln'], actor_grad_estimator='score_function')
F_ARMS['f_fix_adv_gp10_noln_ab_score_function_lr2e-4'] = dict(
    F_ARMS['f_fix_adv_gp10_noln'], actor_grad_estimator='score_function',
    _shac=dict(actor_optim_kwargs=dict(lr=2e-4, betas=[0.7, 0.95])))
F_ARMS['f_fix_adv_gp10_noln_ab_critic_off'] = dict(F_ARMS['f_fix_adv_gp10_noln'], critic_disabled=True)
# writer R43 (1), Joao 2026-12-10: incomplete states; the reward (cost / discriminator input) sees positions only or a
# subset of the body, the policy and critic see everything
for _b in ('f_fix_ot', 'f_fix_adv_sn', 'f_fix_adv_gp10_noln'):
    F_ARMS[f'{_b}_pos'] = dict(F_ARMS[_b], _positions=True)
    F_ARMS[f'{_b}_sub'] = dict(F_ARMS[_b], _subset=True)
# writer R42 (2), Joao 2026-12-10: the combination, reward = transport (as f_fix_ot) + discriminator (as its own arm);
# combn: each divided by its running mean first (the two scales differ by ~2x on Humanoid, ~3.6x on SNU Humanoid)
for _d, _base in (('gp10', 'f_fix_adv_gp10_noln'), ('sn', 'f_fix_adv_sn')):
    F_ARMS[f'f_fix_comb_{_d}'] = dict(F_ARMS[_base], adv_add_transport=True)
    F_ARMS[f'f_fix_combn_{_d}'] = dict(F_ARMS[_base], adv_add_transport=True, adv_combine_norm='running_mean')
# writer R44, Joao 2026-12-11: the normalised T + SN sum across the map, as its parents' rows (one demonstration; reward
# on positions only: both terms see POSITION_DIMS)
F_ARMS['f_fix_combn_sn_demos1'] = dict(F_ARMS['f_fix_combn_sn'], _n_trajs=1)
F_ARMS['f_fix_combn_sn_pos'] = dict(F_ARMS['f_fix_combn_sn'], _positions=True)
# writer R98 (Joao 2026-12-30): the spectral-normalised discriminator on the outcome of each transition only, D(s'),
# with the full observation and with the pose features (the per-task pose mask of the _pos arms); everything else as
# the transition arms f_fix_adv_sn / f_fix_adv_sn_pos
F_ARMS['f_fix_adv_sn_out'] = dict(F_ARMS['f_fix_adv_sn'], adv_disc_input='outcome')
F_ARMS['f_fix_adv_sn_pos_out'] = dict(F_ARMS['f_fix_adv_sn_pos'], adv_disc_input='outcome')
# writer R52, confirmed by Joao 2026-12-18: (2) the reward on positions only (as f_fix_ot_pos) on sub-windows of W = 1 / 2 / 4
# states; (1) the W = 1 arm with one demonstration (and with sigma-2 demonstrations: f_fix_win1__anneal__n2)
for _w in (1, 2, 4):
    F_ARMS[f'f_fix_pos_win{_w}'] = dict(F_ARMS['f_fix_ot_pos'], loss_sub_window=_w)
F_ARMS['f_fix_win1_demos1'] = dict(F_ARMS['f_fix_win1'], _n_trajs=1)
# writer R70, Joao 2026-12-22: the rest of the default's demonstration sweep (the first N clean episodes, as f_fix_demos<N> /
# f_fix_adv_sn_demos<N>; only n_trajs changes from f_fix_win1, K = 8 candidates kept for N < 8)
for _n in (2, 4, 16):
    F_ARMS[f'f_fix_win1_demos{_n}'] = dict(F_ARMS['f_fix_win1'], _n_trajs=_n)
# writer R55 (1), Joao 2026-12-19: candidate availability x selection at W = 1 (SNU); pairs: p11window f_fix_win1 (8 sampled,
# relative soft, tau 0.1) and p11nearest f_fix_r49_a2 (all states, hard nearest)
F_ARMS['f_fix_win1_hard'] = dict(F_ARMS['f_fix_win1'], loss_best_of_k_select='hard')  # 8 sampled, exact minimum
F_ARMS['f_fix_win1_all'] = dict(F_ARMS['f_fix_win1'], loss_best_of_k_candidates='all')  # every bank state once, soft
# writer R55 (2): ordered pose pairs (p14pos pose mask on both sides, one pair per learner transition, K = 8, relative soft)
F_ARMS['f_fix_pos_pair'] = dict(F_ARMS['f_fix_pos_win1'], loss_pair_order='chronological')
F_ARMS['f_fix_pos_pairrev'] = dict(F_ARMS['f_fix_pos_win1'], loss_pair_order='reversed_expert')
# writer R57, Joao 2026-12-19: the fixed reward on pose pairs made to see the motion (each the only change from f_fix_pos_pair)
F_ARMS['f_fix_pos_pair_sg'] = dict(F_ARMS['f_fix_pos_pair'], loss_pair_detach_prev=True)  # (a) [sg(z_t), z_t+1]
F_ARMS['f_fix_pos_pair_diff'] = dict(F_ARMS['f_fix_pos_pair'], loss_pair_features='pose_diff')  # (b) [z_t+1, dz / s]
# writer R58, Joao 2026-12-20: controls for the single-state reward (each the only change from f_fix_win1)
F_ARMS['f_fix_sf_win1_lr2e-4'] = dict(F_ARMS['f_fix_ab_score_function_lr2e-4'], loss_sub_window=1)  # (1) score function
F_ARMS['f_fix_win1_fixed'] = dict(F_ARMS['f_fix_win1'], loss_best_of_k_candidates='fixed')  # (2) 8 states per env, drawn once
F_ARMS['f_fix_win1_mean'] = dict(F_ARMS['f_fix_win1'], loss_best_of_k_candidates='all',
                                 loss_best_of_k_select='mean_reward')  # (3) exact mean of the K = 1 reward over the bank
# writer R71, Joao 2026-12-25: the mean of the K = 8 mapped rewards of the eight sampled candidates (drawn as for the soft rule)
F_ARMS['f_fix_win1_mean8'] = dict(F_ARMS['f_fix_win1'], loss_best_of_k_select='mean_reward')
# writer R72, Joao 2026-12-25: full-bank soft selection on SNU without the first / last 50 steps of each demonstration (as R54's
# a2 trims; both banks 8 x 950 states)
F_ARMS['f_fix_win1_all_trim50start'] = dict(F_ARMS['f_fix_win1_all'], _trim_start=50)
F_ARMS['f_fix_win1_k1_trim50start'] = dict(F_ARMS['f_fix_win1_k1'], _trim_start=50)  # writer R93
F_ARMS['f_fix_win1_k1_trim50end'] = dict(F_ARMS['f_fix_win1_k1'], _max_len=950)  # writer R93
F_ARMS['f_fix_win1_all_trim50end'] = dict(F_ARMS['f_fix_win1_all'], _max_len=950)
# writer R69 (5), Joao 2026-12-22: the whole-bank soft arm with the bounded map exp(-c) in place of
# -log(1 - exp(-c) + delta). The f_fix arms already have critic_reward_minus_cost False (reward = phi(c)); the backbone's
# reward shaper and scale are unchanged. (R69 (3)'s hard cell is p11nearest f_fix_r49_a2: on Ant's 8,000-state bank its
# per-step costs and gradients equal the minimum of BestOfK.all_costs exactly, so no new arm.)
F_ARMS['f_fix_win1_all_expmap'] = dict(F_ARMS['f_fix_win1_all'], critic_reward_mapping='exp')
# writer R45 (3), Joao 2026-12-11: is the LayerNorm finding a missing guard? gp10 with LayerNorm plus (a) D's inputs
# clamped to +-10 after normalisation, (b) non-finite D outputs -> zero reward, non-finite D updates skipped
F_ARMS['f_fix_adv_gp10_guardclip'] = dict(F_ARMS['f_fix_adv_gp10'], adv_guard_input_clip=10.0)
F_ARMS['f_fix_adv_gp10_guardnf'] = dict(F_ARMS['f_fix_adv_gp10'], adv_guard_nonfinite=True)
# writer R41 (2): ablations of the learned arm, as the fixed reward's p7ablate rows (one setting each against
# f_fix_adv_sn): score-function estimator (learner's lr, and the fixed reward's tuned 2e-4), no critic
F_ARMS['f_fix_adv_sn_ab_score_function'] = dict(F_ARMS['f_fix_adv_sn'], actor_grad_estimator='score_function')
F_ARMS['f_fix_adv_sn_ab_score_function_lr2e-4'] = dict(
    F_ARMS['f_fix_adv_sn'], actor_grad_estimator='score_function',
    _shac=dict(actor_optim_kwargs=dict(lr=2e-4, betas=[0.7, 0.95])))
F_ARMS['f_fix_adv_sn_ab_critic_off'] = dict(F_ARMS['f_fix_adv_sn'], critic_disabled=True)
# ordering test (p5order): positions-only matching; f_main_ot (all features) is the control
F_ARMS['f_pos_ot'] = dict(_N, _positions=True)
F_ARMS['f_pos_dtw'] = dict(_N, _positions=True, imitation_loss_type='softdtw')
F_ARMS['f_pos_noalign'] = dict(_N, _positions=True, imitation_loss_type='index')
F_ARMS['f_pos_k1'] = dict(_N, _positions=True, loss_best_of_k_k=1)
# 4. zeroth-order FOCUS (batch p4zo, control f_main_ot): the same objective and reward with PPO / SAC
F_ARMS['f_zo_ppo'] = dict(_N, _agent='FOCUS/DFlexAntPPO')
F_ARMS['f_zo_sac'] = dict(_N, _agent='FOCUS/DFlexAntSAC')
# light tuning of the score-function arm (batch p4sftune, tuning seeds): actor learning rate (default 2e-3)
for lr in (2e-3, 6e-4, 2e-4, 6e-5, 2e-5):
    F_ARMS[f'f_sf_lr{lr:g}'] = dict(_N, actor_grad_estimator='score_function',
                                    _shac=dict(actor_optim_kwargs=dict(lr=lr, betas=[0.7, 0.95])))
for rho in (0.03, 0.1, 0.3, 1.0, 3.0):
    F_ARMS[f'f_uot_expert_rho{rho:g}'] = dict(loss_ot_marginal_rho=rho, loss_ot_marginal_side='expert')
    F_ARMS[f'f_uot_both_rho{rho:g}'] = dict(loss_ot_marginal_rho=rho, loss_ot_marginal_side='both')
ARMS.update({k: v for k, v in F_ARMS.items()})

# Run-level settings, the same for every arm
EVAL_EVERY = 500_000
# Timing batch: a fraction of the budget on one GPU model; full-run times are extrapolated from it (REPORT)
BUDGET_SCALE = {'p3time': 0.05, 'p8probe': 1 / 15, 'p41time': 0.05}  # p8probe: ~1 M steps on the humanoids (packed step-rate probe)


def budget_of(batch, task, arm):
    if arm.endswith('__tm'):
        return tm_budget(task, arm[:-len('__tm')])
    b = OOPS_BUDGET if arm.startswith('bl_oops') else {**TASKS, **REWARPED_TASKS, **DRONE_TASKS}[task][1]
    return int(b * BUDGET_SCALE.get(batch, 1.0))


# Time-matched baselines (writer request R25; Joao 2026-11-28: runs on any GPU, time read afterwards from the RTX 3090
# timing batch p3time with each run's own time profile, scripts/focus/timing.py). Training hours at the budget on an
# RTX 3090 (timing.py, 28 Nov 2026), Hopper / Ant / Humanoid / SNU. A baseline's time-matched step budget is its budget
# x TM_MARGIN x FOCUS's hours / its own hours, rounded up to the 0.5 M evaluation grid, so its curve covers FOCUS's
# training time with a margin; no other setting changes (max_agent_steps is only a stop condition for these methods,
# REQUESTS R25 (4)).
# HalfCheetah / CartPole added 29 Nov (Joao: complete the six-panel time row), same timing table and reference.
TM_HOURS_3090 = {
    'f_main_ot': (1.21, 1.29, 4.17, 3.66, 1.14, 0.35),
    'bl_gaifo_tuned': (0.29, 0.32, 1.25, 1.16, 0.28, 0.09), 'bl_gail_tuned': (0.33, 0.32, 1.27, 1.10, 0.28, 0.09),
    'bl_maad_tuned': (0.94, 1.13, 2.16, 2.17, 0.93, 0.37), 'bl_dac': (0.43, 0.40, 1.38, 1.23, 0.36, 0.12),
    'bl_opolo': (0.44, 0.46, 1.46, 1.31, 0.43, 0.15), 'bl_pwil_tuned': (0.35, 0.36, 1.39, 1.16, 0.34, 0.12),
    'bl_ild_tuned': (0.70, 0.79, 3.39, 3.21, 0.66, 0.12), 'bl_diffmimic': (0.15, 0.20, 1.94, 1.62, 0.17, 0.03),
}
TM_TASKS = ('hopper', 'ant', 'humanoid', 'snu_humanoid', 'cheetah', 'cartpoleswingup')
TM_MARGIN = 1.3


def tm_budget(task, base):
    i = TM_TASKS.index(task)
    steps = TASKS[task][1] * TM_MARGIN * TM_HOURS_3090['f_main_ot'][i] / TM_HOURS_3090[base][i]
    return int(-(-steps // EVAL_EVERY) * EVAL_EVERY)


ZO_AGENTS = {'FOCUS/DFlexAntPPO': 'ppo', 'FOCUS/DFlexAntSAC': 'sac'}
FIRST_ORDER_ONLY = dict(actor_grad_estimator='pathwise', critic_disabled=False, backbone_entropy='none')


def task_file(batch, task, arm):
    demo, _ = {**TASKS, **REWARPED_TASKS, **DRONE_TASKS}[task]
    budget = budget_of(batch, task, arm)
    base = REFERENCE if arm == 'ref_otcos' else FINAL if arm.startswith('f_') else DEFAULT
    # every F_ARMS entry must get FINAL (the p0screen8 'fn_' arms are the one recorded exception, see above)
    if arm in F_ARMS and base is not FINAL and arm not in FN_ON_DEFAULT_AS_RAN:
        raise ValueError(f'{arm}: F_ARMS entry would not use the FINAL base; name it f_...')
    focus = copy.deepcopy(base)
    if arm == 'ref_otcos' and task == 'ant':
        focus['input_type'] = 'state_state'
    change = dict(ARMS[arm])
    n_trajs = change.pop('_n_trajs', 8)
    max_len = change.pop('_max_len', None)  # writer R50 (3): keep the first max_len steps of each demonstration
    trim_start = change.pop('_trim_start', None)  # writer R54: drop the first trim_start steps of each demonstration
    agent_name = change.pop('_agent', 'FOCUS/DFlexAntSAPO')
    shac_extra = change.pop('_shac', {})
    if change.pop('_positions', False):
        change['loss_feature_dims'] = POSITION_DIMS[task]
    if change.pop('_subset', False):
        change['loss_feature_dims'] = sorted(SUBSET_DIMS[task])
    focus.update(change)
    zo = ZO_AGENTS.get(agent_name)
    if zo:
        # zeroth-order FOCUS: same objective and reward (reward.build_focus_loss), PPO / SAC actor-critic. The
        # first-order-only settings must hold FOCUS's values here and are then dropped (not keys of these agents).
        for k, v in FIRST_ORDER_ONLY.items():
            if focus.pop(k, v) != v:
                raise ValueError(f'{arm}: {k} is a first-order setting and cannot change in a zeroth-order arm')
        if shac_extra:
            raise ValueError(f'{arm}: _shac settings do not apply to {agent_name}')
    focus = dict(demos=dict(path='experts/demos/' + demo, n_trajs=n_trajs, **({'max_len': max_len} if max_len else {}),
                            **({'trim_start': trim_start} if trim_start else {})),
                 **focus)
    agent = dict(
        name=agent_name,
        ckpt_every=-1,  # no periodic checkpoints: final.pth (= at budget) only
        **RESUME,
        protocol_eval=True,  # shared evaluation of every method (Agent.protocol_*), on a dedicated env
        eval_every_steps=EVAL_EVERY,
        save_eval_rollouts=False,
    )
    if zo:  # their own networks (actor 128-64-32, as FOCUS); save_eval_rollouts is a SHAC-family key
        agent.pop('save_eval_rollouts')
        agent.update({zo: dict(max_agent_steps=budget), 'focus': focus})
    else:  # key order as in every earlier task file
        agent['shac'] = dict(max_epochs=50000, max_agent_steps=budget, **shac_extra)
        agent['focus'] = focus
        agent['network'] = dict(actor_kwargs=dict(mlp_kwargs=dict(units=[128, 64, 32])),
                                critic_kwargs=dict(mlp_kwargs=dict(units=[64, 64])))
    if task in REWARPED_TASKS:
        if zo or agent_name != 'FOCUS/DFlexAntSAPO':
            raise ValueError(f'{arm}: only the default FOCUS agent is set up for {task}')
        agent['name'] = 'FOCUS/RewarpedJumperSAPO'
        agent['network'] = copy.deepcopy(JUMPER_AGENT['network'])
        agent['shac'].update(copy.deepcopy(JUMPER_AGENT['shac']))
        cfg = dict(task=dict(name='Rewarped', env=dict(env_name='Jumper', env_suite='gradsim')), agent=agent,
                   num_envs=32)
    elif task in DRONE_TASKS:
        if zo or agent_name != 'FOCUS/DFlexAntSAPO':
            raise ValueError(f'{arm}: only the default FOCUS agent is set up for {task}')
        cfg = dict(task=dict(name='Drone', env=dict(env_name='drone', no_grad=False, obs_frame='relative')), agent=agent)
        if task == 'drone10m':
            agent['snapshot_steps'] = list(DRONE_SNAPSHOTS)
    else:
        cfg = dict(task=dict(name='DFlex', env=dict(env_name=task)), agent=agent)
    return dict(
        **cfg,
        logdir=f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)',
        wandb=dict(mode='offline'),
        run='train_eval',
        seed=10,
        sweep=dict(seed=[10, 20, 30]),
        spawner=dict(runtime='12h'),
    )


# ---------------------------------------------------------------------------------------------------------------
# Baselines: the method's own task file (tasks/<method>/dflex_<task>.yaml) plus the rerun protocol. Arms are named
# bl_<method>[_<variant>]; a variant sets the one tuning knob of that method (the tuning rule of the shared protocol).
# ---------------------------------------------------------------------------------------------------------------
BASELINES = {
    # method: (source task folder, budget key under agent, {variant: {dotted key: value}}, reference row?)
    'gaifo': ('gaifo', 'ppo', {'gp1': {'agent.il.discriminator.grad_penalty': 1.0},
                               'gp10': {'agent.il.discriminator.grad_penalty': 10.0}}, False),
    'maad': ('maad', 'ppo', {'gp1': {'agent.il.discriminator.grad_penalty': 1.0},
                             'gp10': {'agent.il.discriminator.grad_penalty': 10.0}}, False),
    'gail': ('gail', 'ppo', {'gp1': {'agent.il.discriminator.grad_penalty': 1.0},
                             'gp10': {'agent.il.discriminator.grad_penalty': 10.0}}, True),
    'dac': ('dac', 'sac', {}, False),
    'opolo': ('opolo', 'sac', {}, False),
    'pwil': ('pwil', 'sac', {'b2': {'agent.pwil.beta': 2.0}, 'b5': {'agent.pwil.beta': 5.0}}, False),
    'lwail': ('lwail', 'ddpg', {}, False),
    'oops': ('oops', 'ddpg', {'it1000': {'agent.oops.sinkhorn_iters': 1000}}, False),
    # ILD as in its paper (whole episodes, truncated gradients); both rollouts of an iteration are counted
    'ild': ('ild/paper', 'shac', {
        # as in its paper: whole episodes, gradient truncated every 10 (or 32) steps; both rollouts counted
        'paper': {'agent.ild.mode': 'paper', 'agent.ild.count_all_sim_steps': True},
        'paper_t32': {'agent.ild.mode': 'paper', 'agent.ild.count_all_sim_steps': True, 'agent.ild.trunc_len': 32},
        # as published including its first stage (R31, Joao 2026-11-30): the policy is first cloned on the expert's
        # actions of the same 8 demonstrations (ILD Alg. 1; 1000 full-batch Adam iterations at ILD's learning rate, as
        # its code), then trained as 'paper'. A reference row with expert actions (like BC, GAIL), never under test.
        'bc': {'agent.ild.mode': 'paper', 'agent.ild.count_all_sim_steps': True, 'agent.ild.bootstrap': 'expert'},
        # the earlier window variant: SHAC-style 32-step windows (FOCUS's horizon), SAPO or SHAC base
        'win_sapo': {'_src': 'ild', 'agent.name': 'ILD/DFlexAntSAPO', 'agent.ild.mode': 'window'},
        'win_shac': {'_src': 'ild', 'agent.name': 'ILD/DFlexAntSHAC', 'agent.ild.mode': 'window'},
    }, False),
    'diffmimic': ('diffmimic', 'diffmimic', {}, False),
    'bco': ('bco', None, {}, False),
    'bc': ('bc', None, {}, True),
}


def _set_dotted(cfg, key, value):
    parts = key.split('.')
    d = cfg
    for k in parts[:-1]:
        d = d.setdefault(k, {})
    d[parts[-1]] = value


# OOPS cannot reach 10 / 15 M steps in 12 h (0.66 M steps/h): reported at this budget, marked with a dagger (Joao)
OOPS_BUDGET = 4_000_000


def baseline_task_file(batch, task, arm):
    _, rest = arm.split('_', 1)
    method, _, variant = rest.partition('_')
    if variant == 'tuned':  # the variant frozen per task from the tuning batch
        variant = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   'tuned_variants.yaml')))[method][task]
    src, fam, variants, _ = BASELINES[method]
    vset = dict(variants.get(variant, {})) if variant else {}
    src = vset.pop('_src', src)
    cfg = yaml.safe_load(open(os.path.join('tasks', src, f'dflex_{task}.yaml')))
    sweep = cfg.pop('sweep', {}) or {}
    for k, v in sweep.items():  # scalar sweep settings belong to the method: fold them into the body
        if k in ('seed', 'logdir'):
            continue
        if isinstance(v, list):
            if not variant or not any(k in vv for vv in [variants.get(variant, {})]):
                raise ValueError(f'{method}: sweep list {k}={v} needs an explicit variant')
            continue
        _set_dotted(cfg, k, v)
    if variant:
        for k, v in vset.items():
            _set_dotted(cfg, k, v)
    elif variants and method not in ('oops', 'ild'):
        raise ValueError(f'{method}: choose a variant from {list(variants)}')
    budget = budget_of(batch, task, arm)
    ag = cfg['agent']
    if fam is not None:
        ag.setdefault(fam, {})['max_agent_steps'] = budget
    ag['ckpt_every'] = -1
    ag.update(RESUME)
    ag['protocol_eval'] = True
    ag['eval_every_steps'] = EVAL_EVERY
    if method == 'ild':
        ag['save_eval_rollouts'] = False
    cfg['task']['env'].pop('numEnvs', None)  # 64, the task default, for every method
    cfg['logdir'] = f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)'
    cfg['wandb'] = dict(mode='offline')
    cfg['run'] = 'train_eval'
    cfg['seed'] = 10
    cfg['sweep'] = dict(seed=[10, 20, 30])
    cfg['spawner'] = dict(runtime='12h')
    return cfg


def _replace_demo_file(obj, demo, noisy):
    if isinstance(obj, dict):
        return {k: _replace_demo_file(v, demo, noisy) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_replace_demo_file(v, demo, noisy) for v in obj]
    if isinstance(obj, str) and obj.endswith(demo):
        return obj[: -len(demo)] + noisy
    return obj


def arm_task_file(batch, task, arm):
    """Task file of any arm name: suffixes compose from the right (e.g. f_fix_ot__anneal__n0.6 = the noisy copy of the
    annealed f_fix_ot)."""
    if re.search(r'__N[0-9]+$', arm):
        return nenv_task_file(batch, task, arm)
    if arm.endswith('__noterm'):
        return noterm_task_file(batch, task, arm)
    if arm.endswith('__ck10'):
        return ck10_task_file(batch, task, arm)
    if re.search(r'__skip[0-9.e+-]+$', arm) or re.search(r'__gclip([0-9.e+-]+|inf)$', arm):
        return stability_task_file(batch, task, arm)
    if re.search(r'__alr[0-9.e-]+$', arm):
        return alr_task_file(batch, task, arm)
    if re.search(r'__r88s700[12]$', arm):
        return r88_expert_task_file(batch, task, arm)
    if re.search(r'__tau[0-9.e-]+$', arm):
        return tau_task_file(batch, task, arm)
    if re.search(r'__T[0-9]+$', arm):
        return horizon_task_file(batch, task, arm)
    if arm.endswith('__dist'):
        return dist_task_file(batch, task, arm)
    if arm.endswith('__anneal'):
        return anneal_task_file(batch, task, arm)
    if re.search(r'__n[0-9.]+lp$', arm):
        return derived_task_file(batch, task, arm, re.search(r'__n([0-9.]+)lp$', arm), lambda m: f'_noise{float(m.group(1)):g}_lp')
    # writer R42 (3): structured corruption of the demonstrations (scripts/focus/make_derived_demos.py offset / corr /
    # drop, seed 0): __off<scale> constant per-episode shift, __corr<sigma> AR(1) noise (tau 10), __drop<pct> dropped frames
    for pat, tag in ((r'__off([0-9.]+)$', lambda m: f'_offset{float(m.group(1)):g}'),
                     (r'__corr([0-9.]+)$', lambda m: f'_corr{float(m.group(1)):g}'),
                     (r'__drop([0-9]+)$', lambda m: f'_drop{int(m.group(1))}')):
        if re.search(pat, arm):
            return derived_task_file(batch, task, arm, re.search(pat, arm), tag)
    if re.search(r'__st[0-9]+$', arm):
        return derived_task_file(batch, task, arm, re.search(r'__st([0-9]+)$', arm), lambda m: f'_stand{int(m.group(1))}')
    if re.search(r'__dn[0-9.]+$', arm):
        return drawn_noise_task_file(batch, task, arm)
    if re.search(r'__n[0-9.]+$', arm):
        return noisy_task_file(batch, task, arm)
    if re.search(r'__d[0-9]+$', arm):
        return demos_task_file(batch, task, arm)
    if arm.endswith('__tm'):
        return tm_task_file(batch, task, arm)
    if arm.startswith('sc_'):
        return scale_task_file(batch, task, arm)
    return baseline_task_file(batch, task, arm) if arm.startswith('bl_') else task_file(batch, task, arm)


# Writer R46 (1), Joao 2026-12-12: FOCUS (a SHAC-family __anneal arm) at N environments, <arm>__N<n>. Budget as R45 (1):
# probe = 10 min of training on an RTX 3090 (rate, GPU memory); runs = the steps an RTX 3090 reaches in T at that N
# (step budget, any GPU), the linear schedule annealed over exactly those epochs (N x 32 steps each); window 32 unchanged.
NENV_BUDGET = {'p9focusNprobe': ('seconds', 600), 'p9focusN': ('steps', 1.0)}
NENV_EVAL_EVERY = {'p9focusNprobe': {}, 'p9focusN': 'auto'}  # auto: ~20 evaluations per run, on a 0.5 M-step grid
# (task, base arm, N) -> steps / s of training on an RTX 3090 (p9focusNprobe, 12 Dec, 10 min alone). Out of memory on the
# 24 GB card at N 4096: every arm but Ant GP (10.6 GB); Humanoid / SNU at N 1024 use 14-20 GB
NENV_RATE_3090 = {
    ('ant', 'f_fix_ot__anneal', 256): 7_800, ('ant', 'f_fix_ot__anneal', 1024): 27_100,
    ('ant', 'f_fix_adv_gp10_noln__anneal', 256): 7_600, ('ant', 'f_fix_adv_gp10_noln__anneal', 1024): 27_200,
    ('ant', 'f_fix_adv_gp10_noln__anneal', 4096): 94_400,
    ('humanoid', 'f_fix_ot__anneal', 256): 1_800, ('humanoid', 'f_fix_ot__anneal', 1024): 6_800,
    ('humanoid', 'f_fix_adv_gp10_noln__anneal', 256): 1_800, ('humanoid', 'f_fix_adv_gp10_noln__anneal', 1024): 6_700,
    ('snu_humanoid', 'f_fix_ot__anneal', 256): 2_200, ('snu_humanoid', 'f_fix_ot__anneal', 1024): 7_700,
    ('snu_humanoid', 'f_fix_adv_gp10_noln__anneal', 256): 2_100, ('snu_humanoid', 'f_fix_adv_gp10_noln__anneal', 1024): 7_500,
}


def nenv_task_file(batch, task, arm):
    base, n = re.fullmatch(r'(.+)__N([0-9]+)', arm).groups()
    n = int(n)
    if not base.endswith('__anneal'):
        raise ValueError(f'{arm}: __N<n> applies to an __anneal (SHAC-family) arm')
    body = arm_task_file(batch, task, base)
    shac = body['agent']['shac']
    body['task']['env'].pop('numEnvs', None)
    body['num_envs'] = n
    kind, x = NENV_BUDGET[batch]
    ag = body['agent']
    evc = NENV_EVAL_EVERY[batch]
    ag['eval_every_steps'] = ev = 0 if evc == 'auto' else int(evc.get(task, 0))
    H = int(shac.get('horizon_len', 32))
    if kind == 'seconds':
        shac['max_agent_steps'] = 100_000_000_000
        shac['max_epochs'] = -(-int(SCALE_T_HOURS[task] * 3600 * 200_000) // (n * H))  # schedule irrelevant here
        ag['+protocol_max_train_seconds'] = int(x)
    else:
        steps = NENV_RATE_3090[(task, base, n)] * SCALE_T_HOURS[task] * 3600 * x
        if evc == 'auto':
            ev = max(500_000, int(round(steps / 20 / 500_000)) * 500_000)
            ag['eval_every_steps'] = ev
        shac['max_agent_steps'] = int(-(-steps // ev) * ev)
        shac['max_epochs'] = -(-shac['max_agent_steps'] // (n * H))
    body['logdir'] = f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)'
    return body


def noterm_task_file(batch, task, arm):
    """<arm>__noterm: the arm trained without early termination (R32 (2), Joao 2026-11-30, option b): every training
    episode runs its full length (the key OOPS uses, +early_termination: false; the humanoids get the wrapper's
    fixed-horizon variant). Evaluation keeps the task's standard rule: the protocol rebuilds its environment with the
    standard settings and removes this key (agent._protocol_get_env), so scores stay comparable to the expert's
    reference return."""
    base = arm[: -len('__noterm')]
    body = arm_task_file(batch, task, base)
    env = body['task']['env']
    env.pop('early_termination', None)
    env['+early_termination'] = False
    body['logdir'] = f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)'
    return body


def ck10_task_file(batch, task, arm):
    """<arm>__ck10: the arm unchanged, with a checkpoint every tenth of its epochs (10 %, 20 %, ..., 100 %; the agent
    keeps the ten most recent, so all ten stay). For the restart gap at an early checkpoint (writer R30 (1), Joao
    2026-12-04); the reported runs kept only final.pth."""
    base = arm[: -len('__ck10')]
    body = arm_task_file(batch, task, base)
    shac = body['agent'].get('shac') or {}
    if 'max_epochs' not in shac:
        raise ValueError(f'{arm}: needs max_epochs (an __anneal arm)')
    body['agent']['ckpt_every'] = -(-int(shac['max_epochs']) // 10)
    body['logdir'] = f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)'
    return body


def anneal_task_file(batch, task, arm):
    """<arm>__anneal: a SHAC-family arm (FOCUS, ILD) whose linear learning-rate schedule spans the run (max_epochs =
    the epochs of the step budget, 64 envs x 32 steps each), so the rate reaches min_lr at the end. As run, max_epochs is
    50000 (a cap) and the rate ends at 85-96 % of its start (Joao's question on late collapses, 2026-11-26)."""
    base = arm[: -len('__anneal')]
    body = arm_task_file(batch, task, base)
    shac = body['agent'].get('shac')
    if not shac or 'max_epochs' not in shac:
        raise ValueError(f'{arm}: not a SHAC-family arm with max_epochs')
    per_epoch = 64 * int(shac.get('horizon_len', 32))
    shac['max_epochs'] = -(-int(shac['max_agent_steps']) // per_epoch)
    body['logdir'] = f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)'
    return body


def stability_task_file(batch, task, arm):
    """Writer R82 (Joao 2026-12-26), Warp Drone: <arm>__skip<x>: no optimiser step when the actor's gradient norm before
    clipping is non-finite or > x (focus.py actor_skip_norm); <arm>__gclip<c>: the gradient flowing back through each
    simulator step into the previous state rescaled per environment to norm <= c (grad_state_clip; inf = measure only)."""
    m = re.search(r'__skip([0-9.e+-]+)$', arm) or re.search(r'__gclip([0-9.e+-]+|inf)$', arm)
    body = arm_task_file(batch, task, arm[: m.start()])
    if task not in DRONE_TASKS:
        raise ValueError(f'{arm}: the stability options are set up for the Warp Drone only')
    if '__skip' in arm[m.start():]:
        body['agent']['shac']['+actor_skip_norm'] = float(m.group(1))
    else:
        body['agent']['focus']['+grad_state_clip'] = float(m.group(1))
    body['logdir'] = f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)'
    return body


def alr_task_file(batch, task, arm):
    """<arm>__alr<lr> (writer R78, Warp Drone): the arm with only the actor's initial learning rate changed
    (agent.shac.actor_optim_kwargs.lr; betas, the linear schedule to min_lr, critic / discriminator rates unchanged)."""
    m = re.search(r'__alr([0-9.e-]+)$', arm)
    body = arm_task_file(batch, task, arm[: m.start()])
    body['agent']['shac'].setdefault('actor_optim_kwargs', {})['lr'] = float(m.group(1))
    body['logdir'] = f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)'
    return body


R88_DEMOS = {'r88s7001': 'DFlex_snu_r88s7001_full8_return6951_len1000.pt',  # md5 a0424c9b
             'r88s7002': 'DFlex_snu_r88s7002_full8_return6856_len1000.pt'}  # md5 d09f755f


def r88_expert_task_file(batch, task, arm):
    """<arm>__r88s700<k> (writer R88): the arm with its demonstrations from an independently trained SNU expert (SAPO 10M,
    seed 7001 / 7002, final checkpoint): the first eight 1000-step episodes of its 128 deterministic evaluation episodes,
    in stored order (shared/demos/r88/*.json); trim_start / max_len cuts unchanged."""
    if task != 'snu_humanoid':
        raise ValueError(f'{arm}: R88 experts exist for snu_humanoid only')
    tag = re.search(r'__(r88s700[12])$', arm).group(1)
    body = arm_task_file(batch, task, arm[: -len(f'__{tag}')])
    body['agent']['focus']['demos']['path'] = 'experts/demos/' + R88_DEMOS[tag]
    assert int(body['agent']['focus']['demos']['n_trajs']) == 8, arm
    body['logdir'] = f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)'
    return body


def tau_task_file(batch, task, arm):
    """<arm>__tau<x> (writer R89): the arm with only the soft-selection temperature loss_best_of_k_tau changed (relative
    scaling, K, W, T, the transport's entropic regularisation loss_ot_eps and everything else unchanged)."""
    m = re.search(r'__tau([0-9.e-]+)$', arm)
    body = arm_task_file(batch, task, arm[: m.start()])
    assert 'loss_best_of_k_tau' in body['agent']['focus'], arm
    body['agent']['focus']['loss_best_of_k_tau'] = float(m.group(1))
    body['logdir'] = f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)'
    return body


def horizon_task_file(batch, task, arm):
    """<arm>__T<n> (writer R90): the differentiated rollout (agent.shac.horizon_len) set to n, at the same interaction
    budget: max_epochs = ceil(max_agent_steps / (num envs * n)), so the linear learning-rate schedule (epoch / max_epochs)
    covers the same fraction of interactions; the reward sub-window W, the critic and its minibatch count, the discount,
    bootstrap and termination unchanged (the batch per update and the number of updates change with n)."""
    import math
    n = int(re.search(r'__T([0-9]+)$', arm).group(1))
    body = arm_task_file(batch, task, arm[: -len(f'__T{n}')])
    sh = body['agent']['shac']
    W = body['agent']['focus'].get('loss_sub_window')
    assert W in (None, 1) or n % int(W) == 0, (arm, W)
    envs = int(body['task']['env'].get('numEnvs', 64))
    sh['horizon_len'] = n
    sh['max_epochs'] = int(math.ceil(float(sh['max_agent_steps']) / (envs * n)))
    body['logdir'] = f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)'
    return body


def dist_task_file(batch, task, arm):
    """<arm>__dist (writer R75 / R76, Warp Drone only): the 18-d relative observation plus the target distance, the
    Euclidean norm of the raw position - target in metres (19-d), for the policy, the critic and the matcher /
    discriminator alike: the env's obs_frame 'relative_dist' for learner states (terminal observations included) and
    append_norm [0, 3] for the demonstrations (obs and next_obs), both before the running normalisation."""
    if task not in DRONE_TASKS:
        raise ValueError(f'{arm}: __dist is defined for the Warp Drone only')
    body = arm_task_file(batch, task, arm[: -len('__dist')])
    if body['task']['env'].get('obs_frame') != 'relative':
        raise ValueError(f'{arm}: expected the relative frame')
    body['task']['env']['obs_frame'] = 'relative_dist'
    body['agent']['focus']['demos']['append_norm'] = [0, 3]
    body['logdir'] = f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)'
    return body


def derived_task_file(batch, task, arm, match, tag):
    """<arm>__n<sigma>lp: the noisy demonstrations low-pass filtered along time; <arm>__st<pct>: the clean ones with a
    standing part of pct % inserted at the start (scripts/focus/make_derived_demos.py; writer R36 (3) and (2b), Joao
    2026-12-04). The file sits in the shared inputs folder on the cluster (copied by Joao), like the noisy ones."""
    base = arm[: match.start()]
    body = arm_task_file(batch, task, base)
    demo = {**TASKS, **REWARPED_TASKS}[task][0]
    out = _replace_demo_file(body, demo, demo[:-3] + tag(match) + '.pt')
    if out == body:
        raise ValueError(f'{arm}: demonstration file {demo} not found in the task file')
    out['logdir'] = f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)'
    return out


def noisy_task_file(batch, task, arm):
    """<arm>__n<sigma>: the arm with its demonstrations replaced by the noisy copy (scripts/focus/make_noisy_demos.py:
    Gaussian noise of sigma x the per-dimension std on every observation, fixed seed, first 8 episodes). The file is
    shipped with the run (launch.py --attach_input experts/demos=shared/attach/noisy_demos/<task>_<sigma>)."""
    base, sigma = arm.rsplit('__n', 1)
    body = arm_task_file(batch, task, base)
    demo = {**TASKS, **REWARPED_TASKS}[task][0]
    noisy = demo[:-3] + f'_noise{float(sigma):g}.pt'
    out = _replace_demo_file(body, demo, noisy)
    if out == body:
        raise ValueError(f'{arm}: demonstration file {demo} not found in the task file')
    out['logdir'] = f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)'
    return out


# writer R63: one corruption draw per (task, training seed). Noise seed = base + index of the run seed in R63_SEEDS
# (Hopper 63001-63005, Ant 63006-63010, Humanoid 63011-63015, SNU 63016-63020); the K = 1 and K = 8 arms at sigma 2 get the
# same draw, and sigma 4 reuses the sigma-2 standard Gaussian draws at twice the amplitude.
R63_NOISE_BASE = {'hopper': 63001, 'ant': 63006, 'humanoid': 63011, 'snu_humanoid': 63016}
R63_SEEDS = [100, 200, 300, 400, 500]


def _set_drawn_noise(obj, demo, sigma, base):
    """Add the in-job corruption keys to every demonstration block that loads the clean file; returns the count."""
    count = 0
    if isinstance(obj, dict):
        if str(obj.get('path', '')).endswith(demo) and 'n_trajs' in obj:
            obj.update(noise_sigma=sigma, noise_seed_base=base, noise_seed_seeds=list(R63_SEEDS))
            count += 1
        for v in obj.values():
            count += _set_drawn_noise(v, demo, sigma, base)
    elif isinstance(obj, list):
        for v in obj:
            count += _set_drawn_noise(v, demo, sigma, base)
    return count


def drawn_noise_task_file(batch, task, arm):
    """<arm>__dn<sigma>: the arm on the clean 128-episode pool, corrupted in the job (mineral/common/demos.py corrupt_demos,
    the algorithm of make_noisy_demos.py) with the noise seed of the run's training seed (R63_NOISE_BASE; writer R63). No
    file is shipped: the job reads the clean pool from the shared inputs. Noise seed 0 reproduces the archived __n<sigma>
    files exactly (scripts/focus/r63_inputs.py)."""
    base, sigma = arm.rsplit('__dn', 1)
    body = arm_task_file(batch, task, base)
    demo = {**TASKS, **REWARPED_TASKS}[task][0]
    if _set_drawn_noise(body, demo, float(sigma), R63_NOISE_BASE[task]) == 0:
        raise ValueError(f'{arm}: demonstration file {demo} not found in the task file')
    body['logdir'] = f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)'
    return body


def _set_n_trajs(obj, n):
    """Set n_trajs in every demonstration block ({path: ..., n_trajs: ...}) of a task file; returns the count."""
    count = 0
    if isinstance(obj, dict):
        if 'n_trajs' in obj and str(obj.get('path', '')).endswith('.pt'):
            obj['n_trajs'] = n
            count += 1
        for v in obj.values():
            count += _set_n_trajs(v, n)
    elif isinstance(obj, list):
        for v in obj:
            count += _set_n_trajs(v, n)
    return count


def tm_task_file(batch, task, arm):
    """<baseline>__tm: the baseline with the time-matched step budget (tm_budget); everything else as the arm."""
    base = arm[:-len('__tm')]
    if base not in TM_HOURS_3090 or not base.startswith('bl_'):
        raise ValueError(f'{arm}: no RTX 3090 time for {base}')
    body = baseline_task_file(batch, task, base)
    fam = BASELINES[base[3:].split('_')[0]][1]
    body['agent'][fam]['max_agent_steps'] = budget_of(batch, task, arm)
    body['logdir'] = f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)'
    return body


def demos_task_file(batch, task, arm):
    """<arm>__d<N>: a baseline with N demonstrations instead of 8 (the first N episodes of the pool, as for the FOCUS
    arms f_ab_demos<N>); everything else as the arm (few-demonstration study, writer request R16, 2026-11-25)."""
    base, n = arm.split('__d')
    if not base.startswith('bl_'):
        raise ValueError(f'{arm}: FOCUS demonstration counts are the f_ab_demos<N> arms')
    body = baseline_task_file(batch, task, base)
    if _set_n_trajs(body, int(n)) == 0:
        raise ValueError(f'{arm}: no demonstration block in the task file')
    body['logdir'] = f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)'
    return body


# ---------------------------------------------------------------------------------------------------------------
# Writer R45 (1), Joao 2026-12-11: model-free control at scale. PPO with N parallel environments, trained for a
# training-time budget on an RTX 3090 (protocol_max_train_seconds; evaluation excluded), a multiple of FOCUS's time T
# (f_fix_ot__anneal's RTX 3090 hours at its budget, timematched.py). Arms sc_<reward>_<ppo>_n<N>:
#   reward gp: the discriminator of f_fix_adv_gp10_noln (D(s, s'), MLP 128-128 SiLU, no LayerNorm, BCE + WGAN-GP x 10,
#              Adam 3e-4, r = softplus(logit) clamped at 10, normalised states), trained each PPO iteration on that
#              iteration's rollout (GAIfO / AMP loop), batch 4096, with as many D samples per rollout transition as the
#              FOCUS arm (5 x 1024 per 64 x 32 transitions = 2.5);
#   reward ot: the transport reward of f_fix_ot__anneal (f_zo_ppo's reward keys, identical), detached, on the rollout's
#              horizon windows (FOCUSPPO);
#   ppo mpo:   mineral's PPO as for the 64-environment baselines (horizon 32, lr 5e-4 with the KL-adaptive schedule,
#              5 epochs), 4 minibatches per epoch;
#   ppo amp:   the PPO of adversarial motion priors (IsaacGymEnvs HumanoidAMPPPO: horizon 16, fixed lr 5e-5, 6 epochs,
#              2 minibatches per epoch (32768 at N = 4096), critic coefficient 5, bounds loss 10, gradient norm 1).
# Both rewards use the GAIfO baseline's policy and critic networks of the task (tasks/gaifo/dflex_<task>.yaml) and an
# environment without gradients (no_grad); everything else is the agent's default.
SCALE_T_HOURS = {'hopper': 1.04, 'ant': 1.21, 'humanoid': 4.03, 'snu_humanoid': 3.82}  # timematched.md, RTX 3090
# writer R79: the RTX 3090 training hours of the single-state default (f_fix_win1__anneal, N 64), T1 of
# timematched_default.md (scripts/focus/timematched_default.py)
SCALE_T1_HOURS = {'ant': 1.19, 'humanoid': 4.08, 'snu_humanoid': 3.65}
SCALE_BUDGET = {'p9scaleprobe': ('seconds', 600), 'p9scaletune': ('T', 1.0),
                # main batch (Joao 2026-12-12: step budget, any GPU): the steps an RTX 3090 reaches in T x this factor
                # (Ant and Humanoid T; SNU Humanoid 4 T, still rising at T in the tuning), read on the 3090 time axis
                'p9scale': ('steps', {'ant': 1.0, 'humanoid': 1.0, 'snu_humanoid': 4.0}),
                # writer R46 (2): the R45 (1) PPO arms at N 4096 under sigma 2 / no termination, T on a 3090 in steps
                'p9scalemap': ('steps', {'ant': 1.0, 'humanoid': 1.0}),
                # writer R79: the per-state reward arm sc_w1_mpo_n4096; RTX 3090 calibration (10 min, alone), then the
                # main batch: the 3090 steps of 1.05 x T1 (the default's reference training time, SCALE_T1_HOURS)
                'p32ppow1probe': ('seconds', 600),
                'p32ppow1': ('steps_T1', {'ant': 1.05, 'humanoid': 1.05, 'snu_humanoid': 1.05})}
# RTX 3090 training step rate (steps / s of training, evaluation excluded) per (task, reward, ppo, N): mean over the
# tuning runs (N 4096, p9scaletune, budget T) and the probe (N 1024, p9scaleprobe, 10 min), RTX 3090 alone
SCALE_RATE_3090 = {
    ('ant', 'gp', 'amp', 4096): 152_400, ('ant', 'gp', 'mpo', 4096): 146_900,
    ('ant', 'ot', 'amp', 4096): 214_900, ('ant', 'ot', 'mpo', 4096): 206_800, ('ant', 'ot', 'amp', 1024): 72_900,
    ('humanoid', 'gp', 'amp', 4096): 59_000, ('humanoid', 'gp', 'mpo', 4096): 61_600,
    ('humanoid', 'ot', 'amp', 4096): 64_600, ('humanoid', 'ot', 'mpo', 4096): 66_100, ('humanoid', 'ot', 'amp', 1024): 20_800,
    ('snu_humanoid', 'gp', 'amp', 4096): 54_600, ('snu_humanoid', 'gp', 'mpo', 4096): 56_500,
    ('snu_humanoid', 'ot', 'amp', 4096): 60_200, ('snu_humanoid', 'ot', 'mpo', 4096): 57_800,
    ('snu_humanoid', 'ot', 'amp', 1024): 23_300, ('snu_humanoid', 'ot', 'mpo', 1024): 23_600,
    # N 1024 probes relaunched 12 Dec (10 min each, RTX 3090 alone)
    ('ant', 'gp', 'amp', 1024): 59_800, ('ant', 'ot', 'mpo', 1024): 72_500, ('humanoid', 'gp', 'mpo', 1024): 20_300,
    ('humanoid', 'ot', 'mpo', 1024): 21_100, ('snu_humanoid', 'gp', 'amp', 1024): 22_800,
    # writer R79: the per-state reward arm, RTX 3090 alone, 10 min (p32ppow1probe, 26 Dec; the transport arm's Ant rate
    # reproduced there at 206,983 vs 206,800)
    ('ant', 'w1', 'mpo', 4096): 291_300, ('humanoid', 'w1', 'mpo', 4096): 73_700, ('snu_humanoid', 'w1', 'mpo', 4096): 67_400,
}
# batch -> {task: steps} (0: final evaluation only). From the probe's RTX 3090 step rates at N = 4096 (10 min): Ant
# ~215k steps/s, Humanoid ~60k, SNU Humanoid ~50k, i.e. ~40 evaluations within T (tuning) and ~50-75 within 4 T (main)
SCALE_EVAL_EVERY = {'p9scaletune': {'ant': 25_000_000, 'humanoid': 20_000_000, 'snu_humanoid': 20_000_000},
                    'p9scale': {'ant': 25_000_000, 'humanoid': 20_000_000, 'snu_humanoid': 50_000_000},
                    'p9scalemap': {'ant': 25_000_000, 'humanoid': 20_000_000}}
SCALE_PPO = {
    'mpo': dict(horizon_len=32, _mb_per_epoch=4, mini_epochs=5),
    'amp': dict(horizon_len=16, _mb_per_epoch=2, mini_epochs=6, optim_kwargs=dict(lr=5e-5, eps=1e-5),
                lr_schedule='fixed', critic_coef=5, bounds_loss_coef=10.0, max_grad_norm=1.0),
}


def scale_task_file(batch, task, arm):
    m = re.fullmatch(r'sc_(gp|ot|w1)_(mpo|amp)_n(\d+)', arm)
    if not m:
        raise ValueError(f'{arm}: expected sc_<gp|ot|w1>_<mpo|amp>_n<N>')
    rew, ppo_name, n = m.group(1), m.group(2), int(m.group(3))
    net = yaml.safe_load(open(os.path.join('tasks', 'gaifo', f'dflex_{task}.yaml')))['agent']['network']
    if rew in ('ot', 'w1'):  # FOCUSPPO's config has FOCUS's policy head (ELU, fixed sigma): take PPO's, as the gp arm has
        net['actor_critic_kwargs'].update(
            separate_value_mlp=True, fixed_sigma=False,
            actor_dist_kwargs=dict(dist_type='dreamerv3_normal', minstd=0.1, maxstd=1.0))
        net['actor_critic_kwargs']['mlp_kwargs'].update(norm_type='LayerNorm', act_type='SiLU')
    if rew == 'gp':
        body = baseline_task_file(batch, task, 'bl_gaifo_gp10')
        ag = body['agent']
        ag['il']['discriminator'] = dict(mlp_kwargs=dict(units=[128, 128], norm_type=None, act_type='SiLU'),
                                         lr=3e-4, grad_penalty=10.0, batch_size=4096)
        ag['il']['+reward_clip'] = 10.0
    else:
        body = task_file(batch, task, 'f_zo_ppo')
        ag = body['agent']
        ag.update(RESUME)
        body['task']['env']['no_grad'] = True
        if rew == 'w1':  # writer R79: the per-state default reward (f_fix_win1: loss_sub_window 1), detached, K = 8
            ag['focus']['loss_sub_window'] = 1
    ag['network'] = net
    ppo = {k: v for k, v in SCALE_PPO[ppo_name].items() if not k.startswith('_')}
    ppo['minibatch_size'] = n * ppo['horizon_len'] // SCALE_PPO[ppo_name]['_mb_per_epoch']
    ppo['max_agent_steps'] = 100_000_000_000  # the training-time budget ends the run
    ag['ppo'] = ppo
    if rew == 'gp':
        ag['il']['discriminator']['iters'] = -(-int(2.5 * n * ppo['horizon_len']) // 4096)
    kind, x = SCALE_BUDGET[batch]
    ag['eval_every_steps'] = ev = int(SCALE_EVAL_EVERY.get(batch, {}).get(task, 0))
    if kind == 'steps':  # a step budget (runs on any GPU): the RTX 3090 steps of x[task] T, up to the evaluation grid
        steps = SCALE_RATE_3090[(task, rew, ppo_name, n)] * SCALE_T_HOURS[task] * 3600 * x[task]
        ppo['max_agent_steps'] = int(-(-steps // ev) * ev)
    elif kind == 'steps_T1':  # writer R79: the RTX 3090 steps of x[task] T1; ~50 evaluations up to the budget
        steps = SCALE_RATE_3090[(task, rew, ppo_name, n)] * SCALE_T1_HOURS[task] * 3600 * x[task]
        ag['eval_every_steps'] = ev = max(1_000_000, int(round(steps / 50 / 1_000_000)) * 1_000_000)
        ppo['max_agent_steps'] = int(-(-steps // ev) * ev)
    else:
        ag['+protocol_max_train_seconds'] = int(x if kind == 'seconds' else x * SCALE_T_HOURS[task] * 3600)
    body['task']['env'].pop('numEnvs', None)
    body['num_envs'] = n
    body['logdir'] = f'workdir/focus-{batch}-{task}-{arm}/$(date +%Y%m%d-%H%M%S.%2N)'
    return body


# ckpt/resume.pth at the end of training (step budget or job clock), to extend a run or continue a stopped one exactly
# with resume_from=<file> (Joao, 2026-11-26). Results are unchanged by it (scripts/resume_check.py). '+': the key is not
# in the agent configs.
RESUME = {'+resume_ckpt': True}


# writer R84: kept snapshots for the early-checkpoint diagnostics (same training; ckpt/snap_<k>k.pth with its normaliser)
BATCH_SNAPSHOTS = {'p37snutrim': [1_000_000, 2_000_000, 4_000_000, 8_000_000], 'p40r88': [1_000_000, 2_000_000, 4_000_000, 8_000_000], 'p42drawtrim': [1_000_000, 2_000_000, 4_000_000, 8_000_000], 'p44drawtrimah': [1_000_000, 2_000_000, 4_000_000, 8_000_000], 'p47humtrimten': [1_000_000, 2_000_000, 4_000_000, 8_000_000]}


def main():
    argv = sys.argv[1:]
    tasks = list(TASKS)
    if '--tasks' in argv:
        i = argv.index('--tasks')
        argv, tasks = argv[:i], argv[i + 1:]
    batch, arms = argv[0], argv[1:] or list(ARMS)
    out = os.path.join('tasks/focus', batch)
    os.makedirs(out, exist_ok=True)
    for task in tasks:
        for arm in arms:
            path = os.path.join(out, f'{task}_{arm}.yaml')
            body = arm_task_file(batch, task, arm)
            if batch in BATCH_SNAPSHOTS:  # kept checkpoints only (Agent.snapshot_steps); training unchanged
                body['agent']['snapshot_steps'] = list(BATCH_SNAPSHOTS[batch])
            hdr = (f'# Generated by scripts/focus/make_task_files.py ({batch}, arm {arm}); do not edit.\n'
                   f'# Settings are in the body, not in the sweep block (--set seed replaces the sweep block).\n')
            with open(path, 'w') as f:
                f.write(hdr + yaml.safe_dump(body, sort_keys=False, default_flow_style=None))
    print(f'{len(tasks) * len(arms)} task files in {out}')


if __name__ == '__main__':
    main()
