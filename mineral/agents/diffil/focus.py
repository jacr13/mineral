import collections
import json
import os
from contextlib import nullcontext
from copy import deepcopy

import torch
import torch.nn as nn

from ...common.demos import get_demos
from ...nets.multi_encoder import MultiEncoder
from ..diffrl.shac import SHAC
from ..diffrl.utils import grad_norm, policy_kl
from ..il.common import adversarial_reward, discriminator_loss
from ..il.models import TransitionDiscriminator, gradient_penalty
from .reward import build_focus_loss
from .best_of_k import (
    BestOfK,
    ORCACriterion,
    OTSinkhornCriterion,
    SequenceCosineCriterion,
    SequenceRegressionCriterion,
    SoftDTWCriterion,
)


class FOCUS(SHAC):
    """FOCUS variant that reuses SHAC base functionality."""

    def __init__(self, full_cfg, **kwargs):
        super().__init__(full_cfg, **kwargs)
        self.focus_config = full_cfg.agent.get("focus", {})
        self.actor_value_return_type = self.focus_config.get("actor_value_return_type", "min")

        self.imitation_loss_type = self.focus_config.get("imitation_loss_type", "ot")
        self.input_type = self.focus_config.get("input_type", "state")

        self.critic_reward_shapping = self.focus_config.get("critic_reward_shapping", True)
        self.critic_disabled = self.focus_config.get("critic_disabled", False)
        self.critic_reward_mapping = self.focus_config.get("critic_reward_mapping", "log_exp")
        self.critic_reward_scale = self.focus_config.get("critic_reward_scale", 1.0)
        self.critic_reward_normalize = self.focus_config.get("critic_reward_normalize", False)

        demos_config = self.focus_config.get("demos", {})
        self.demos = get_demos(self.device, run_seed=full_cfg.get("seed", None), **demos_config)
        if "noise_info" in self.demos:  # writer R63: the corruption drawn in the job (source, seed, digest)
            os.makedirs(self.logdir, exist_ok=True)
            with open(os.path.join(self.logdir, "demos_noise.json"), "w") as f:
                json.dump(self.demos["noise_info"], f, indent=1)

        # Normaliser of the imitation cost's inputs (the agent's window and the demonstrations). "agent" (default, every
        # reported run): the agent's running obs_rms, the one the actor and critic use. A z-score weights a dimension
        # by 1 / var, and the dimensions with the smallest spread dominate an L2 cost (a mean over dimensions): on
        # Humanoid, a demonstration window made 1 m/s slower costs about 0 % more under L2 (about 1 % under cosine),
        # and the L2 + exp arm walks 11 % slower than the main arm (2026-12-04). "demos": the demonstrations' mean and
        # std, fixed for the run, each std floored at loss_norm_std_floor x the median std over dimensions; at 1.0 the
        # small-spread dimensions stop dominating (the same slowdown then costs about 4 % more under L2) and the cost
        # of early-training states stays at the level obs_rms gives (Humanoid: about 4.5 per step in the first epochs,
        # against 5-7 with obs_rms). The actor and critic keep obs_rms either way.
        self.loss_norm = self.focus_config.get("loss_norm", "agent")
        if self.loss_norm not in ("agent", "demos"):
            raise ValueError(f"Invalid loss_norm: {self.loss_norm}")
        self.loss_norm_stats = None
        if self.loss_norm == "demos" and self.input_type != "state":
            raise ValueError('loss_norm "demos" supports input_type "state" only')
        if self.loss_norm == "demos":
            floor = float(self.focus_config.get("loss_norm_std_floor", 1.0))
            self.loss_norm_stats = {}
            for k, v in self.demos["obs"].items():
                flat = v.reshape(-1, v.shape[-1]).float()
                mean, std = flat.mean(0), flat.std(0)
                self.loss_norm_stats[k] = (mean, std.clamp_min(floor * std.median()).clamp_min(1e-6))

        # Sinkhorn settings and the best-of-K softmin temperature are read from
        # the config here; the defaults are the values every reported run used
        # (they were previously hardcoded below, so loss_ot_eps/loss_ot_iters in
        # the configs were silently ignored on this path).
        self.loss_ot_eps = float(self.focus_config.get("loss_ot_eps", 0.1))
        self.loss_ot_iters = int(self.focus_config.get("loss_ot_iters", 60))
        self.loss_ot_huber_delta = float(self.focus_config.get("loss_ot_huber_delta", 1.0))
        self.loss_best_of_k_tau = float(self.focus_config.get("loss_best_of_k_tau", 0.5))
        # False differentiates through the Sinkhorn iterations instead of using
        # the fixed-coupling surrogate; True is what every reported run used.
        self.loss_ot_detach_plan = bool(self.focus_config.get("loss_ot_detach_plan", True))
        # null = balanced OT with uniform marginals (as published). A float
        # relaxes the marginals (unbalanced OT), which is the fix reviewer Q9cS
        # suggested for the fragmented plans in Figs. 3(c)/9(f)(h).
        _rho = self.focus_config.get("loss_ot_marginal_rho", None)
        self.loss_ot_marginal_rho = None if _rho in (None, "null", "none") else float(_rho)
        # "both" relaxes both marginals; "expert" relaxes only the expert side, so every agent step keeps its mass.
        self.loss_ot_marginal_side = self.focus_config.get("loss_ot_marginal_side", "both")
        # Units of the per-step cost (the input of the reward map) and of the window score (the input of the
        # best-of-K softmin). "legacy": as in the reported runs (OT / soft-DTW per-step costs carry a factor 1/T,
        # the L2 ground cost is summed over feature dimensions, the window score sums over steps). "expected":
        # every criterion reports the expected ground cost of each step's match, with the L2 cost averaged over
        # feature dimensions, and the window score is the mean over steps (index-wise matching is the special case
        # of the identity coupling).
        self.loss_cost_units = self.focus_config.get("loss_cost_units", "legacy")
        # Softmin over candidates on scores relative to their mean (scale-free temperature).
        self.loss_best_of_k_relative = bool(self.focus_config.get("loss_best_of_k_relative", False))
        # Reward = phi(c) - c. null: only for the mappings of the reported runs (neg, log_exp, 1_over_1_plus_loss,
        # not exp); true: for every mapping; false: for none.
        self.critic_reward_minus_cost = self.focus_config.get("critic_reward_minus_cost", None)
        # Entropy terms of the SAPO backbone. FOCUS overrides the actor update, so with a SAPO config:
        #   "legacy" (every earlier run): no entropy in the actor's return, the temperature never updated (alpha
        #       stays at init_alpha), while the critic targets go through SHAC's entropy path with the entropy
        #       buffer never filled (zeros) -> after the offset / scale of the SAPO config, a constant +0.5 bonus
        #       per step in the critic targets.
        #   "none": no entropy anywhere; critic targets are FOCUS's own (no constant bonus).
        #   "sapo": SAPO's maximum-entropy objective: alpha * entropy in the actor's discounted return, the same
        #       term in the critic targets, and the temperature learned towards the target entropy.
        self.backbone_entropy = self.focus_config.get("backbone_entropy", "legacy")
        if self.backbone_entropy not in ("legacy", "none", "sapo"):
            raise ValueError(f"Invalid backbone_entropy: {self.backbone_entropy}")
        if self.backbone_entropy == "sapo" and not (self.with_logprobs and self.with_autoent):
            raise ValueError('backbone_entropy "sapo" needs a SAPO config (with_logprobs, with_autoent)')
        # "pathwise"       : differentiate the return through the simulator -- FOCUS as published.
        # "score_function" : identical objective, reward, critic, architecture and
        #                    horizon, but the gradient is estimated with REINFORCE
        #                    and the critic as baseline instead of the dynamics
        #                    Jacobian. This isolates the simulator-derivative
        #                    contribution, which the ZO-FOCUS comparison cannot do
        #                    because it swaps the whole actor-critic for PPO/SAC.
        #                    Simply detaching observations is NOT an option: the
        #                    objective depends on the policy only through the
        #                    dynamics, so the actor would receive no gradient.
        # Feature dimensions the imitation cost is computed on (null = all). E.g. positions only, without
        # velocities: then the order of the states is the only cue for the direction of motion (ordering test).
        _dims = self.focus_config.get("loss_feature_dims", None)
        self.loss_feature_dims = None if _dims in (None, "null", "none") else [int(d) for d in _dims]
        self.actor_grad_estimator = self.focus_config.get("actor_grad_estimator", "pathwise")
        # Bootstrap of the actor's return (writer request R19, 2026-11-25). "next_state": the value of s_{i+1} after the
        # action of step i, zero after a fall and the critic's value of the terminal state at a time-out, for the min
        # and the average of the critics alike (as SHAC.compute_actor_loss). "as_run": the objective of the runs up to
        # commit 22e2055, which indexed the (H+1)-row value tensor with the H-row index, so it bootstrapped from the
        # value of s_i (the state before the last action), and never zeroed the average-critic value after a fall.
        self.actor_bootstrap = self.focus_config.get("actor_bootstrap", "next_state")
        if self.actor_bootstrap not in ("next_state", "as_run"):
            raise ValueError(f"Invalid actor_bootstrap: {self.actor_bootstrap}")
        self.score_function_return = str(self.focus_config.get("score_function_return", "to_go"))
        if self.score_function_return not in ("to_go", "window"):
            raise ValueError(f"score_function_return must be to_go or window, got {self.score_function_return}")
        if self.actor_grad_estimator not in ("pathwise", "score_function"):
            raise ValueError(f"Invalid actor_grad_estimator: {self.actor_grad_estimator}")
        # Ordered-alignment (soft-DTW) alternative to the Sinkhorn coupling.
        self.loss_dtw_gamma = float(self.focus_config.get("loss_dtw_gamma", 0.1))
        self.loss_dtw_normalize = self.focus_config.get("loss_dtw_normalize", "rows")
        # ORCA-style ordered coverage (reviewer Q9cS's named baseline).
        self.loss_orca_lam = float(self.focus_config.get("loss_orca_lam", 0.25))
        self.loss_orca_cost_mode = self.focus_config.get("loss_orca_cost_mode", "neg_log_r")
        self.loss_orca_normalize_p = bool(self.focus_config.get("loss_orca_normalize_p", False))
        self.loss_orca_normalize_cost = bool(self.focus_config.get("loss_orca_normalize_cost", True))
        self.loss_ot_cost_type = self.focus_config.get("loss_ot_cost_type", "l2")
        self.loss_use_huber_speedup = self.focus_config.get("loss_use_huber_speedup", True)
        self.loss_mlp_features_dim = self.focus_config.get("loss_mlp_features_dim", None)
        self.loss_use_detached_prev_obs = self.focus_config.get("loss_use_detached_prev_obs", True)
        self.loss_best_of_k_k = self.focus_config.get("loss_best_of_k_k", 8)
        self.save_plan_heatmaps = self.focus_config.get("save_plan_heatmaps", False)
        self.save_plan_heatmaps_every = int(self.focus_config.get("save_plan_heatmaps_every", 50_000))
        self.save_plan_heatmaps_num_samples = int(self.focus_config.get("save_plan_heatmaps_num_samples", 5))
        self._last_plan_heatmap_step = None
        self._plan_heatmap_plt = None
        self.plan_heatmap_dir = os.path.join(self.logdir, "ot_plan_heatmaps")
        if self.save_plan_heatmaps and (not self.multi_gpu or self.rank == 0):
            os.makedirs(self.plan_heatmap_dir, exist_ok=True)

        if self.imitation_loss_type == "index":
            # no alignment: step t of the agent window is matched to step t of the candidate segment, with the
            # configured ground cost (the same cost as the aligned variants)
            self.imitation_loss_type = "cosine" if self.loss_ot_cost_type == "cosine" else "l2"
        # writer R49 (C): the transport reward on sub-windows of W states inside the unchanged rollout (the T steps are
        # cut into T / W consecutive sub-windows, each matched to K expert segments of length W); None = W = T
        # Gradient stability options (writer R82, Joao 2026-12-26), both off by default:
        # - shac.actor_skip_norm: a true skip; when the actor's gradient norm before clipping is non-finite or above this,
        #   the optimiser step is not taken at all (weights and Adam moments unchanged; the > 1e6 rule below only zeroes the
        #   gradient, and AdamW still moves the weights by its momentum and weight decay)
        # - focus.grad_state_clip c: the full horizon is kept, and at every simulator step the gradient that flows back
        #   through that step's dynamics into the previous state (the env's state_grad_hook, on the drone's body_q and
        #   body_qd as they enter sim.step) is rescaled per environment to norm <= c (non-finite entries zeroed);
        #   inf = measure only. Logged: median / p99 of those norms and the clipped share.
        _sk = self.shac_config.get("actor_skip_norm", None)
        self.actor_skip_norm = None if _sk in (None, "null", "none") else float(_sk)
        _gc = self.focus_config.get("grad_state_clip", None)
        self.grad_state_clip = None if _gc in (None, "null", "none") else float(_gc)
        self._sg_norms, self._sg_clipped = [], []
        if self.grad_state_clip is not None:
            if not hasattr(self.env, "sim") or not hasattr(type(self.env), "step"):
                raise ValueError("grad_state_clip: the env must expose state_grad_hook (Warp drone)")
            self.env.state_grad_hook = self._clamp_state_grad
        _w = self.focus_config.get("loss_sub_window", None)
        self.loss_sub_window = None if _w in (None, "null", "none") or int(_w) == self.horizon_len else int(_w)
        if self.loss_sub_window is not None and self.horizon_len % self.loss_sub_window:
            raise ValueError(f"loss_sub_window {self.loss_sub_window} must divide the horizon {self.horizon_len}")
        # writer R55 (2): the reward on ordered pose pairs. Each learner transition (s_t, s_t+1) of the rollout (the
        # state the action is applied in and the state it leads to, before any reset: within-episode pairs only, as the
        # adversarial reward's transitions) is one query [z_t, z_t+1] (the matched feature dims of both, concatenated),
        # against K expert pairs [x_j, x_j+1] (obs, next_obs of the demonstrations) with the configured cost and soft
        # weighting; one reward per step. "chronological": both in time order; "reversed_expert": each sampled expert
        # pair reversed with probability 0.5 (BestOfK, its own random stream). Needs loss_sub_window 1.
        _po = self.focus_config.get("loss_pair_order", None)
        self.loss_pair_order = None if _po in (None, "null", "none") else str(_po)
        # writer R57: (a) loss_pair_detach_prev: the learner query is [sg(z_t), z_t+1] (the reward moves only the state the
        # action leads to); (b) loss_pair_features "pose_diff": query [z_t+1, (z_t+1 - z_t) / s] against expert
        # [x_j+1, (x_j+1 - x_j) / s], s = the per-dimension std of the expert's raw pose differences over its demonstrations
        # (fixed before training, floored at loss_pair_diff_floor). With the running normaliser (no clamp) a normalised
        # difference times sqrt(var + eps) is the raw difference, so the block is computed as (dz) * sqrt(var + eps) / s.
        self.loss_pair_detach_prev = bool(self.focus_config.get("loss_pair_detach_prev", False))
        self.loss_pair_features = str(self.focus_config.get("loss_pair_features", "pair") or "pair")
        assert self.loss_pair_features in ("pair", "pose_diff"), self.loss_pair_features
        if (self.loss_pair_detach_prev or self.loss_pair_features != "pair") and self.loss_pair_order is None:
            raise ValueError("loss_pair_detach_prev / loss_pair_features need loss_pair_order")
        if self.loss_pair_order is not None:
            assert self.loss_pair_order in ("chronological", "reversed_expert"), self.loss_pair_order
            assert self.loss_sub_window == 1, "loss_pair_order needs loss_sub_window 1 (one pair per transition)"
            assert self.input_type == "state" and self.imitation_loss_type == "ot", "pairs: input_type state, ot criterion"
        self._a1_transport = None
        if self.imitation_loss_type in ["ot", "l2", "cosine", "softdtw", "softdtw_subseq", "orca", "segment_chamfer_cosine"]:
            obs_dim = self.num_obs
            if self.network_config.get("encoder", None) is not None:
                obs_dim = self.encoder.out_dim
            if self.loss_feature_dims is not None:
                obs_dim = len(self.loss_feature_dims)
            # one builder for FOCUS and its zeroth-order variants (reward.build_focus_loss)
            cfg = dict(self.focus_config)
            cfg["imitation_loss_type"] = self.imitation_loss_type
            if cfg.get("loss_pair_reverse_seed", None) in (None, "null", "none"):  # R55 (2): its own stream, per run
                cfg["loss_pair_reverse_seed"] = int(self.full_cfg.get("seed", 0) or 0) + 7919
            if self.loss_pair_order is not None:
                obs_dim = 2 * obs_dim  # a query is a concatenated pair (pose_diff: pose and scaled difference)
                if self.loss_pair_features == "pose_diff":
                    assert self.loss_pair_order == "chronological", "pose_diff: chronological pairs only"
                    assert self.loss_norm_stats is None and self.network_config.get("encoder", None) is None, "pose_diff: raw obs features"
                    o, n = self.demos["obs"]["obs"], self.demos["next_obs"]["obs"]
                    assert bool((self.demos["done"][:, :-1] == 0).all()), "pose_diff: full-length demonstrations"
                    dims = self.loss_feature_dims if self.loss_feature_dims is not None else list(range(o.shape[-1]))
                    diff = (n - o)[..., dims].reshape(-1, len(dims)).float()
                    std = diff.std(dim=0, unbiased=False)
                    floor = float(self.focus_config.get("loss_pair_diff_floor", 1e-6))
                    self._pair_floored = [int(dims[i]) for i in torch.nonzero(std < floor).flatten().tolist()]
                    self._pair_diff_std = std.clamp_min(floor).to(self.device)
                    print(f"[R57] pose_diff: expert difference std over {diff.shape[0]} transitions, {len(dims)} dims, "
                          f"min {float(std.min()):.3g} max {float(std.max()):.3g}; floored at {floor:g}: dims {self._pair_floored}",
                          flush=True)
            self.loss_fn = build_focus_loss(cfg, self.loss_sub_window or self.horizon_len, obs_dim, self.device)
            if getattr(self.loss_fn, "candidates", "sample") == "fixed":  # writer R58 (2): one candidate set per environment
                assert self.loss_sub_window is not None, "candidates fixed: with loss_sub_window (one query per sub-window)"
                self.loss_fn.fixed_group = self.horizon_len // self.loss_sub_window
                self.loss_fn.fixed_seed = int(self.full_cfg.get("seed", 0) or 0) + 104729
            if getattr(self.loss_fn, "select", "soft") == "mean_reward":  # writer R58 (3)
                assert self.loss_fn.candidates in ("all", "sample") and self.loss_sub_window == 1 and self.loss_pair_order is None
                assert not self.critic_reward_normalize, "mean_reward: the reward map must be elementwise"
        elif self.imitation_loss_type == "nearest_cosine":  # writer R49 (a2)
            from .chamfer_loss import NearestCosinePooled

            self.loss_fn = NearestCosinePooled()
        elif self.imitation_loss_type == "chamfer_pooled_scaled":  # writer R49 (a1)
            from .chamfer_loss import ScaledChamferPooled

            self.loss_fn = ScaledChamferPooled(alpha=float(self.focus_config.get("loss_chamfer_alpha", 1.0)),
                                               momentum=float(self.focus_config.get("loss_chamfer_momentum", 0.99)))
            obs_dim = len(self.loss_feature_dims) if self.loss_feature_dims is not None else self.num_obs
            cfg = dict(self.focus_config)
            cfg["imitation_loss_type"] = "ot"  # the transport cost of the main arm, for the one-off calibration
            self._a1_transport = build_focus_loss(cfg, self.horizon_len, obs_dim, self.device)
        elif self.imitation_loss_type == "chamfer_pooled":  # ILD's pooled Chamfer cost per step (R32 (3))
            from .chamfer_loss import ChamferPooledPerStep

            self.loss_fn = ChamferPooledPerStep(
                alpha=float(self.focus_config.get("loss_chamfer_alpha", 1.0)),
                scale=float(self.focus_config.get("loss_chamfer_scale", 1.0)),
            )
        elif self.imitation_loss_type == "chamfer":
            from .chamfer_loss import ChamferImitationLoss

            self.loss_fn = ChamferImitationLoss()
        elif self.imitation_loss_type == "adversarial":
            self._init_adversarial()
            # writer R42 (2): the discriminator reward plus the transport reward (the config's transport keys, as the main
            # arm: imitation_loss_type adv_transport_loss_type, default "ot"); adv_combine_norm none | running_mean
            self.adv_add_transport = bool(self.focus_config.get("adv_add_transport", False))
            self.adv_combine_norm = self.focus_config.get("adv_combine_norm", "none")
            if self.adv_combine_norm not in ("none", "running_mean"):
                raise ValueError(f"Invalid adv_combine_norm: {self.adv_combine_norm}")
            self.adv_combine_momentum = float(self.focus_config.get("adv_combine_momentum", 0.99))
            self._adv_comb_ema = {}
            if self.adv_add_transport:
                obs_dim = self.num_obs
                if self.network_config.get("encoder", None) is not None:
                    obs_dim = self.encoder.out_dim
                if self.loss_feature_dims is not None:
                    obs_dim = len(self.loss_feature_dims)
                cfg = dict(self.focus_config)
                cfg["imitation_loss_type"] = self.focus_config.get("adv_transport_loss_type", "ot")
                self.loss_fn = build_focus_loss(cfg, self.horizon_len, obs_dim, self.device)
                print(f"FOCUS adversarial + transport ({cfg['imitation_loss_type']}), combine norm {self.adv_combine_norm}")
        else:
            raise NotImplementedError(self.imitation_loss_type)

    def _init_adversarial(self):
        """First-order adversarial baseline (writer R36 (1)): the main arm's backbone and training loop, with the transport
        reward replaced by a transition discriminator D(s, s') (GAIfO / AMP form, states only).

        Every epoch D is trained by binary cross-entropy on the demonstrations' transitions (obs, next_obs: the same
        n_trajs episodes FOCUS loads; no expert action or reward) against the epoch's agent transitions (detached),
        plus a gradient penalty, and then frozen; the reward of step t is r_t = -log(1 - D(s_t, s_{t+1})) (adv_reward
        "gail", clamped at adv_reward_clip), a function of the simulator states, so the actor's return is
        differentiated through D and the simulator like the transport cost. The critic gets the same rewards, detached
        (rew_buf). Inputs are normalised as FOCUS's transport inputs (the epoch's obs_rms snapshot, or loss_norm
        "demos"). As in the GAIfO baseline, D is trained on the rollout before it scores that rollout.
        """
        if self.input_type != "state":
            raise ValueError('imitation_loss_type "adversarial" takes input_type "state" (D already sees (s, s\'))')
        cfg = self.focus_config
        obs_dim = self.num_obs
        if self.network_config.get("encoder", None) is not None:
            obs_dim = self.encoder.out_dim
        if self.loss_feature_dims is not None:
            obs_dim = len(self.loss_feature_dims)
        units = [int(u) for u in cfg.get("adv_disc_units", [128, 128])]
        # Hardening (writer R38 (1), 6 Dec), each off by default:
        # - adv_disc_spectral_norm: spectral normalisation of every linear layer of D (Miyato et al. 2018). LayerNorm is
        #   dropped then (it is not 1-Lipschitz and would undo the bound); the gradient penalty stays as configured.
        # - adv_replay_size > 0: replay of past agent transitions for D only (AMP): half of each update's agent
        #   negatives come from a FIFO buffer of earlier rollouts' transitions (raw states, detached; normalised with the
        #   current statistics when used). The policy never sees the buffer; its update stays on-policy.
        # - adv_disc_lr_schedule "linear": D's learning rate follows the actor's linear schedule (same ratio to its start).
        self.adv_disc_sn = bool(cfg.get("adv_disc_spectral_norm", False))
        # adv_disc_layernorm (writer R41 (1)): LayerNorm after D's hidden layers, independent of spectral normalisation;
        # null keeps each setting's default (LayerNorm without spectral norm, none with it), true / false force it
        ln = cfg.get("adv_disc_layernorm", None)
        self.adv_disc_ln = (not self.adv_disc_sn) if ln is None else bool(ln)
        norm_type = "LayerNorm" if self.adv_disc_ln else None
        # the GAIfO baseline's discriminator (cfgs/agent/GAIfO/DFlex.yaml): MLP 128-128, LayerNorm, SiLU, on [s, s']
        # writer R98: adv_disc_input "transition" (default): D(s_t, s_{t+1}); "outcome": D(s_{t+1}) only, the post-action
        # state before any reset (the state the direct reward scores); the previous state is dropped from D's training
        # and from the actor's reward. Same MLP, only the input width changes (use_actions with action_dim 0 = one state).
        self.adv_disc_input = cfg.get("adv_disc_input", "transition")
        if self.adv_disc_input not in ("transition", "outcome"):
            raise ValueError(f"Invalid adv_disc_input: {self.adv_disc_input}")
        self.adv_disc = TransitionDiscriminator(
            {"obs": (obs_dim,)}, action_dim=0, use_actions=self.adv_disc_input == "outcome",
            mlp_kwargs={"units": units, "norm_type": norm_type, "act_type": "SiLU"},
        ).to(self.device)
        if self.adv_disc_sn:
            for name, mod in list(self.adv_disc.named_modules()):
                if isinstance(mod, nn.Linear):
                    nn.utils.parametrizations.spectral_norm(mod)
        self.adv_disc.requires_grad_(False)  # trainable only inside _adv_train_discriminator
        self.adv_disc_lr = float(cfg.get("adv_disc_lr", 3e-4))
        self.adv_disc_optim = torch.optim.Adam(self.adv_disc.parameters(), lr=self.adv_disc_lr)
        self.adv_disc_lr_schedule = cfg.get("adv_disc_lr_schedule", "constant")
        if self.adv_disc_lr_schedule not in ("constant", "linear"):
            raise ValueError(f"Invalid adv_disc_lr_schedule: {self.adv_disc_lr_schedule}")
        self.adv_replay_size = int(cfg.get("adv_replay_size", 0))
        self._adv_buf_prev, self._adv_buf_next = None, None  # {key: [size, D]} raw states, allocated on first use
        self._adv_buf_ptr = 0
        self._adv_buf_count = 0
        self.adv_disc_updates = int(cfg.get("adv_disc_updates", 5))
        self.adv_disc_batch = int(cfg.get("adv_disc_batch", 1024))
        # interp: WGAN-GP, (|grad D| - 1)^2 on random interpolates of expert and agent inputs (the penalty of the GAIfO /
        #   DAC baselines, whose weight they tune: 1 or 10); expert: AMP's zero-centred |grad D|^2 on expert inputs
        self.adv_gp_type = cfg.get("adv_gp_type", "interp")
        if self.adv_gp_type not in ("interp", "expert"):
            raise ValueError(f"Invalid adv_gp_type: {self.adv_gp_type}")
        self.adv_gp_weight = float(cfg.get("adv_gp_weight", 1.0))
        self.adv_reward = cfg.get("adv_reward", "gail")  # gail: -log(1 - D) >= 0; airl: logit (signed)
        if self.adv_reward not in ("gail", "airl"):
            raise ValueError(f"Invalid adv_reward: {self.adv_reward}")
        self.adv_reward_clip = float(cfg.get("adv_reward_clip", 10.0))
        # writer R45 (3), guards against exploding simulator states (both off by default):
        # - adv_guard_input_clip > 0: D's inputs (normalised features of s, s') clamped to +-clip, in training and scoring;
        # - adv_guard_nonfinite: a step whose D output is non-finite gets reward 0 (its input is replaced by a detached
        #   zero, so nothing non-finite enters the graph), and a D update whose loss or gradient is non-finite is skipped
        self.adv_guard_input_clip = float(cfg.get("adv_guard_input_clip", 0.0) or 0.0)
        self.adv_guard_nonfinite = bool(cfg.get("adv_guard_nonfinite", False))
        # expert transitions (s_t, s_{t+1}) of the demonstrations: steps up to and including each episode's first done,
        # finite rows only (observations only)
        obs, next_obs, done = self.demos["obs"], self.demos["next_obs"], self.demos["done"].bool()
        N, T = done.shape
        t = torch.arange(T, device=done.device)[None].expand(N, T)
        first_done = torch.where(done.any(1), done.float().argmax(1), torch.full((N,), T - 1, device=done.device))
        valid = t <= first_done[:, None]
        for v in list(obs.values()) + list(next_obs.values()):
            valid &= torch.isfinite(v.reshape(N, T, -1)).all(-1)
        n_idx, t_idx = valid.nonzero(as_tuple=True)
        self._adv_exp_obs = {k: v[n_idx, t_idx] for k, v in obs.items()}
        self._adv_exp_next = {k: v[n_idx, t_idx] for k, v in next_obs.items()}
        print(f"FOCUS adversarial: {n_idx.numel()} expert transitions from {N} demonstrations; D {units}, "
              f"gp {self.adv_gp_type} x {self.adv_gp_weight:g}, {self.adv_disc_updates} updates / epoch, "
              f"spectral norm {self.adv_disc_sn}, LayerNorm {self.adv_disc_ln}, replay {self.adv_replay_size}, D lr {self.adv_disc_lr_schedule}, "
              f"input {self.adv_disc_input}")

    def _clamp_state_grad(self, g):
        """Backward hook (writer R82): rescale the gradient into one simulator-state tensor [n, d] to per-env norm <= c."""
        n = g.norm(dim=-1, keepdim=True)
        self._sg_norms.append(n.detach().flatten())
        c = self.grad_state_clip
        bad = ~torch.isfinite(n)
        self._sg_clipped.append(((n > c) | bad).float().mean().detach())
        if c == float("inf") and not bool(bad.any()):
            return None
        scale = torch.clamp(c / n.clamp_min(1e-12), max=1.0)
        return torch.where(bad | ~torch.isfinite(g), torch.zeros_like(g), g * scale)

    def update_actor(self):
        results = collections.defaultdict(list)

        with torch.no_grad():
            self.action_buf.zero_()
            self.mus.zero_()
            self.sigmas.zero_()
            self.rew_buf.zero_()
            self.done_mask.zero_()
            self.next_values.zero_()
            self.avg_next_values.zero_()
            self.target_values.zero_()

        def actor_closure():
            self.actor_optim.zero_grad()

            self.timer.start("train/actor_closure/forward_sim")
            actor_loss, info = self.compute_actor_loss()
            self.timer.end("train/actor_closure/forward_sim")

            self.timer.start("train/actor_closure/backward_sim")
            actor_loss.backward()
            self.timer.end("train/actor_closure/backward_sim")

            with torch.no_grad():
                info["diag_actor_grad_nonfinite"] = sum(
                    (~torch.isfinite(q.grad)).sum() for q in self.actor.parameters() if q.grad is not None).float()
                info["diag_actor_loss_nonfinite"] = (~torch.isfinite(actor_loss.detach())).float()
                grad_norm_before_clip = grad_norm(self.actor.parameters())
                if self.shac_config.truncate_grads:
                    if self.shac_config.get("max_grad_value", None) is not None:
                        nn.utils.clip_grad_value_(self.actor.parameters(), self.shac_config.max_grad_value)
                    elif self.shac_config.max_grad_norm is not None:
                        nn.utils.clip_grad_norm_(self.actor.parameters(), self.shac_config.max_grad_norm)
                grad_norm_after_clip = grad_norm(self.actor.parameters())
                if self.shac_config.max_grad_norm is not None:  # writer R40 (3): share of updates the clip changed
                    info["diag_actor_clipped"] = (grad_norm_before_clip > self.shac_config.max_grad_norm).float()

                if torch.isnan(grad_norm_before_clip) or grad_norm_before_clip > 1e6:
                    print("NaN gradient - skipping update", grad_norm_before_clip)
                    self.actor_optim.zero_grad()

            stat_keys = (
                "Lk_min",
                "Lk_mean",
                "pseudo_reward_mean",
                "pseudo_reward_std",
                "imitation_loss",
                "returns_mean",
                "expert_return",
                "per_step_cost_mean",
                "per_step_cost_std",
                "reward_dead_frac",
                "k_eff",
                "early_mass",  # writer R55: matching weight on expert frames t < 50 (hard: share of selected matches)
                "pool_size",
                "row_mass_min",
                "row_mass_max",
                "row_mass_cv",
                "entropy",
                "diag_envs_nonfinite_obs",
                "diag_envs_exploding_obs",
                "diag_envs_nonfinite_cost",
                "diag_envs_nonfinite_cost_finite_obs",
                "diag_steps_nonfinite_reward",
                "diag_demo_feat_nonfinite",
                "diag_actor_grad_nonfinite",
                "diag_actor_loss_nonfinite",
                "diag_drds_mean",
                "diag_drds_p95",
                "diag_actor_clipped",
            )
            for key in stat_keys + tuple(k for k in info if k.startswith("adv_")):
                if key in info:
                    val = info[key]
                    if torch.is_tensor(val):
                        val = val.detach()
                    else:
                        val = torch.tensor(val)
                    results[key].append(val)

            results["actor_loss"].append(actor_loss.detach())
            results["grad_norm_before_clip/actor"].append(grad_norm_before_clip)
            results["grad_norm_after_clip/actor"].append(grad_norm_after_clip)
            return actor_loss

        if self.grad_state_clip is not None:
            self._sg_norms, self._sg_clipped = [], []
        if self.actor_skip_norm is None:
            self.actor_optim.step(actor_closure)
        else:  # writer R82: a true skip (see __init__)
            with torch.enable_grad():
                actor_closure()
            g = results["grad_norm_before_clip/actor"][-1]
            skip = (not bool(torch.isfinite(g))) or float(g) > self.actor_skip_norm
            results["actor_update_skipped"].append(torch.tensor(float(skip)))
            if skip:
                self.actor_optim.zero_grad()
            else:
                self.actor_optim.step()
        if self.grad_state_clip is not None and self._sg_norms:
            n = torch.cat(self._sg_norms)
            n = n[torch.isfinite(n)]
            if n.numel():
                results["diag_state_grad_median"].append(n.median().cpu())
                results["diag_state_grad_p99"].append(torch.quantile(n.float(), 0.99).cpu())
            results["diag_state_grad_clipped"].append(torch.stack(self._sg_clipped).mean().cpu())

        if self.backbone_entropy == "sapo":
            # temperature update, as SHAC.update_actor
            alpha = self.get_alpha(detach=False)
            if self.unscale_entropy_alpha and self.scale_by_target_entropy:
                alpha = alpha * abs(self.target_entropy)
            alpha_loss = (alpha * (self._entropy - self.target_entropy).detach()).mean()
            self.alpha_optim.zero_grad()
            alpha_loss.backward()
            if self.shac_config.max_grad_norm is not None:
                nn.utils.clip_grad_norm_(self.alpha_optim.param_groups[0]["params"], self.shac_config.max_grad_norm)
            self.alpha_optim.step()
            results["entropy_alpha_loss"].append(alpha_loss.detach())

        with torch.no_grad():
            obs = {k: v.view(-1, *v.shape[2:]) for k, v in self.obs_buf.items()}
            _, mu, sigma, _ = self.get_actions(obs, sample=False, dist=True)
            old_mu = self.mus.view(-1, self.num_actions)
            old_sigma = self.sigmas.view(-1, self.num_actions)

            kl_dist = policy_kl(mu.detach(), sigma.detach(), old_mu, old_sigma)
            results["mu"].append(mu)
            results["sigma"].append(sigma)
            kl_dist /= self.num_actions
            avg_kl = kl_dist.mean()
            results["avg_kl"].append(avg_kl)
            self.avg_kl = avg_kl

        return results

    def _demo_normalize(self, obs):
        """z-score {key: (..., D)} with the demonstrations' fixed mean and floored std (loss_norm "demos")."""
        return {k: (v - self.loss_norm_stats[k][0]) / self.loss_norm_stats[k][1] for k, v in obs.items()}

    def _encode_window(self, obs):
        """Encode a window of observations {key: (B, T, ...)} into features (B, T, Z).

        The default encoder (x['obs']) acts element-wise and is applied as is. A MultiEncoder (Rewarped tasks: point
        clouds, flattened MLP inputs) expects one frame per row, so the window is flattened to (B * T, ...), encoded,
        and its feature 'z' reshaped back.
        """
        if not isinstance(self.actor_encoder, MultiEncoder):
            return self.actor_encoder(obs)
        B, T = next(iter(obs.values())).shape[:2]
        out = self.actor_encoder({k: v.reshape(B * T, *v.shape[2:]) for k, v in obs.items()})
        z = out["z"] if isinstance(out, dict) else out
        return z.view(B, T, *z.shape[1:])

    def compute_actor_loss(self):
        # The score-function estimator never differentiates through the
        # simulator, so building the pathwise graph over the rollout is not just
        # wasted work -- nothing ever backprops through it, so it is not freed
        # by actor_loss.backward() and memory climbs every epoch until CUDA OOM
        # (observed at epoch ~82 on Hopper, ~10 on SNU Humanoid, whose actor is
        # larger). Roll out under no_grad in that mode; the gradient comes
        # solely from recomputing log pi(a|s) in _score_function_actor_loss.
        rollout_ctx = torch.no_grad() if self.actor_grad_estimator == "score_function" else nullcontext()
        with rollout_ctx:
            return self._compute_actor_loss_inner()

    def _compute_actor_loss_inner(self):
        with torch.no_grad():
            if self.obs_rms is not None:
                obs_rms = deepcopy(self.obs_rms)

        obs = self.env.initialize_trajectory()
        obs = self._convert_obs(obs)
        raw_obs = obs  # before obs_rms (loss_norm "demos")

        obs_window = {k: [] for k in obs.keys()}
        adversarial = self.imitation_loss_type == "adversarial"
        prev_window = {k: [] for k in obs.keys()}  # s_t of each transition (adversarial reward)
        if self.input_type == "state_state":
            obs_window = {k: [v] for k, v in obs.items()}

        next_values = torch.zeros((self.horizon_len + 1, self.num_envs), dtype=torch.float32, device=self.device)
        avg_next_values = torch.zeros_like(next_values)
        sapo = self.backbone_entropy == "sapo"
        step_entropy = []

        if self.obs_rms is not None:
            with torch.no_grad():
                for k, v in obs.items():
                    self.obs_rms[k].update(v)
            obs = {k: obs_rms[k].normalize(v) for k, v in obs.items()}

        for i in range(self.horizon_len):
            with torch.no_grad():
                for k, v in obs.items():
                    self.obs_buf[k][i] = v.clone()
            if adversarial or self.loss_pair_order is not None:  # the state the action is applied in (after a reset, the reset state)
                prev_obs = obs if self.loss_norm_stats is None else self._demo_normalize(raw_obs)
                for k, v in prev_obs.items():
                    prev_window[k].append(v)

            z = self.actor_encoder(obs)
            actions, mu, sigma, distr = self.get_actions(obs, z=z, sample=True, dist=True)
            if sapo:
                logprob = distr.log_prob(actions).sum(dim=-1)
                distr_ent = distr.entropy().sum(dim=-1)
                step_entropy.append(distr_ent if self.use_distr_ent else -1.0 * logprob)
                with torch.no_grad():
                    self.logprobs[i] = logprob.detach()
                    self.distr_ent[i] = distr_ent.detach()

            with torch.no_grad():
                self.action_buf[i] = actions.clone()
                self.mus[i, ...] = mu.clone()
                self.sigmas[i, ...] = sigma.clone()

            self.timer.start("train/compute_actor_loss/forward_sim")
            obs, rew, done, info = self.env.step(actions)
            self.timer.end("train/compute_actor_loss/forward_sim")

            real_obs = info.get("obs_before_reset", obs)
            real_obs = obs if real_obs is None else real_obs

            obs = self._convert_obs(obs)
            real_obs = self._convert_obs(real_obs)
            raw_real_obs = real_obs  # before obs_rms, for loss_norm "demos" (keeps the simulator's gradient)
            raw_obs = obs

            with torch.no_grad():
                raw_rew = rew.clone()

            with torch.no_grad():
                self.episode_rewards += raw_rew
                self.episode_discounted_rewards += self.episode_gamma * raw_rew
                self.episode_gamma *= self.gamma
                self.episode_lengths += 1

            if self.obs_rms is not None:
                with torch.no_grad():
                    for k, v in obs.items():
                        self.obs_rms[k].update(v)
                obs = {k: obs_rms[k].normalize(v) for k, v in obs.items()}
                real_obs = {k: obs_rms[k].normalize(v) for k, v in real_obs.items()}

            z_target = self.encoder_target(obs)
            if self.actor_loss_avgcritics:
                pred_val, avg_pred_val = self.critic_target(z_target, return_type="min_and_avg")
                pred_val = pred_val.squeeze(-1)
                avg_pred_val = avg_pred_val.squeeze(-1)
            else:
                pred_val = self.critic_target(z_target, return_type="min").squeeze(-1)
                avg_pred_val = pred_val
            next_values[i + 1] = pred_val
            avg_next_values[i + 1] = avg_pred_val

            window_obs = real_obs if self.loss_norm_stats is None else self._demo_normalize(raw_real_obs)
            for k, v in window_obs.items():
                obs_window[k].append(v)

            done_env_ids = done.nonzero(as_tuple=False).squeeze(-1)
            if len(done_env_ids) > 0:
                done_env_ids = done_env_ids.detach().cpu()
                terminal_obs = info.get("obs_before_reset", None)
                if terminal_obs is None:
                    terminal_obs = obs
                terminal_obs = self._convert_obs(terminal_obs)
                if self.obs_rms is not None:
                    terminal_obs = {k: obs_rms[k].normalize(v) for k, v in terminal_obs.items()}
                self.episode_rewards_tracker.update(self.episode_rewards[done_env_ids])
                self.episode_discounted_rewards_tracker.update(self.episode_discounted_rewards[done_env_ids])
                self.episode_lengths_tracker.update(self.episode_lengths[done_env_ids])
                self.num_episodes += len(done_env_ids)
                for done_env_id in done_env_ids:
                    self.episode_rewards_hist.append(self.episode_rewards[done_env_id].item())
                    self.episode_discounted_rewards_hist.append(self.episode_discounted_rewards[done_env_id].item())
                    self.episode_lengths_hist.append(self.episode_lengths[done_env_id].item())
                    real_obs_term = {k: v[done_env_id : done_env_id + 1] for k, v in terminal_obs.items()}
                    nan_obs = False
                    for obs_key, obs_val in real_obs_term.items():
                        if torch.isnan(obs_val).any() or torch.isinf(obs_val).any() or (torch.abs(obs_val) > 1e6).any():
                            nan_obs = True
                            break
                    if nan_obs or self.episode_lengths[done_env_id] < self.max_episode_length:
                        next_values[i + 1, done_env_id] = 0.0
                        if self.actor_bootstrap == "next_state":
                            avg_next_values[i + 1, done_env_id] = 0.0
                    else:
                        real_z_target = self.encoder_target(real_obs_term)
                        if self.actor_bootstrap == "next_state":
                            real_next_values, avg_real_next_values = self.critic_target(
                                real_z_target, return_type="min_and_avg"
                            )
                            next_values[i + 1, done_env_id] = real_next_values.squeeze(-1)
                            avg_next_values[i + 1, done_env_id] = (
                                avg_real_next_values.squeeze(-1) if self.actor_loss_avgcritics
                                else real_next_values.squeeze(-1)
                            )
                        else:
                            real_next_values = self.critic_target(real_z_target, return_type="min").squeeze(-1)
                            next_values[i + 1, done_env_id] = real_next_values
                    self.episode_rewards[done_env_id] = 0.0
                    self.episode_discounted_rewards[done_env_id] = 0.0
                    self.episode_lengths[done_env_id] = 0
                    self.episode_gamma[done_env_id] = 1.0

            if i < self.horizon_len - 1:
                self.done_mask[i] = done.to(dtype=torch.float32)
            else:
                self.done_mask[i] = torch.ones_like(done, dtype=torch.float32)
            # detach for buffers to avoid graph reuse in later critic updates
            self.next_values[i] = next_values[i + 1].detach()
            self.avg_next_values[i] = avg_next_values[i + 1].detach()

        obs_window = {k: torch.stack(v, dim=1) for k, v in obs_window.items()}
        if self.loss_pair_order is not None:
            self._pair_prev_window = {k: torch.stack(v, dim=1) for k, v in prev_window.items()}
        if adversarial:
            prev_window = {k: torch.stack(v, dim=1) for k, v in prev_window.items()}
            per_step_rewards, info = self._adversarial_rewards(
                prev_window, obs_window, obs_rms if self.obs_rms is not None else None
            )
            per_step_costs, exp_z = None, info.pop("_exp_features")
            if self.adv_add_transport:  # writer R42 (2): + the transport reward of the same window, as in its own arm
                r_t, _, _, _ = self._transport_rewards(obs_window, obs_rms)  # its info is not merged (D's is kept)
                per_step_rewards = self._combine_rewards(r_t, per_step_rewards, info)
        else:
            per_step_rewards, per_step_costs, info, exp_z = self._transport_rewards(obs_window, obs_rms)
        with torch.no_grad():  # diagnostics of non-finite epochs (logging only, nothing below changes training)
            obs_ok = torch.stack([torch.isfinite(v).reshape(v.shape[0], v.shape[1], -1).all(-1)
                                  for v in obs_window.values()]).all(0)  # [B,T]
            obs_big = torch.stack([(v.abs() > 1e6).reshape(v.shape[0], v.shape[1], -1).any(-1)
                                   for v in obs_window.values()]).any(0)
            # adversarial: the reward stands for the cost (non-finite reward = non-finite D output)
            cost_bad = ~torch.isfinite(per_step_costs if per_step_costs is not None else per_step_rewards)
            info["diag_envs_nonfinite_obs"] = (~obs_ok).any(1).float().sum()
            info["diag_envs_exploding_obs"] = (obs_big & obs_ok).any(1).float().sum()
            info["diag_envs_nonfinite_cost"] = cost_bad.any(1).float().sum()
            # non-finite cost although every state of the env's window is finite: the OT computation, not the simulator
            info["diag_envs_nonfinite_cost_finite_obs"] = (cost_bad.any(1) & obs_ok.all(1)).float().sum()
            info["diag_steps_nonfinite_reward"] = (~torch.isfinite(per_step_rewards)).float().sum()
            info["diag_demo_feat_nonfinite"] = (~torch.isfinite(exp_z)).float().sum()
        info["pseudo_reward_mean"] = per_step_rewards.detach().mean()
        info["pseudo_reward_std"] = per_step_rewards.detach().std(unbiased=False)
        # writer R40 (3): how steep the reward is in the state. Every diag_reward_grad_every epochs (0 = off): the
        # gradient of the window's total reward w.r.t. each state of the window (the normalised states both rewards
        # see), its norm per (env, step), mean and 95th percentile over the finite ones. Logging only: retain_graph
        # keeps the graph for the actor's backward, nothing feeds back into training.
        every = int(self.focus_config.get("diag_reward_grad_every", 0) or 0)
        if every > 0 and self.epoch % every == 0:
            states = [v for v in obs_window.values() if torch.is_tensor(v) and v.requires_grad]
            if states and per_step_rewards.requires_grad:
                grads = torch.autograd.grad(per_step_rewards.sum(), states, retain_graph=True, allow_unused=True)
                sq = None
                for g in grads:
                    if g is None:
                        continue
                    n2 = g.detach().reshape(g.shape[0], g.shape[1], -1).pow(2).sum(-1)
                    sq = n2 if sq is None else sq + n2
                if sq is not None:
                    gn = sq.sqrt()
                    gn = gn[torch.isfinite(gn)]
                    if gn.numel() > 0:
                        info["diag_drds_mean"] = gn.mean()
                        info["diag_drds_p95"] = torch.quantile(gn.float(), 0.95)
        if per_step_costs is not None:
            info["imitation_loss"] = info.pop("_loss").detach()
            info["per_step_cost_mean"] = per_step_costs.detach().mean()
            info["per_step_cost_std"] = per_step_costs.detach().std(unbiased=False)
            # share of steps where exp(-c) has underflowed to nothing (no learning signal from an exp-type map)
            info["reward_dead_frac"] = (per_step_costs.detach() > 13.8).float().mean()

        step_rewards = per_step_rewards.transpose(0, 1)  # [T,B]
        # step_cost = per_step_costs.transpose(0, 1)  # [T,B]

        with torch.no_grad():
            self.rew_buf.copy_(step_rewards.detach())
        # use live next_values for actor gradients; buffers stay detached for critic use
        next_vs_live = avg_next_values if self.actor_loss_avgcritics else next_values
        if self.actor_bootstrap == "next_state":
            # row i = value after the action of step i, the indexing of the H-row buffers (done_mask, next_values)
            next_vs_live = next_vs_live[1:]

        actor_rewards = step_rewards
        if sapo:
            # SAPO: alpha * (offset / scaled) entropy in the discounted return, as SHAC.compute_actor_loss does
            ent = torch.stack(step_entropy)  # [T, B], differentiable
            ent_t = ent
            if self.offset_by_target_entropy:
                ent_t = (ent_t + abs(self.target_entropy)) * 0.5
            if self.scale_by_target_entropy:
                ent_t = ent_t * (1.0 / abs(self.target_entropy))
            actor_rewards = step_rewards + self.get_alpha(scalar=True) * ent_t
            self._entropy = ent.detach().mean(dim=0)  # per env, as SHAC (sum over the horizon / horizon)
            info["entropy"] = ent.detach().mean()

        returns = self._compute_returns_from_rewards(
            step_rewards=actor_rewards,
            next_vs=next_vs_live,
        )
        info["returns_mean"] = returns.detach().mean()

        info["expert_return"] = self.demos["expert_return"]

        if self.actor_grad_estimator == "pathwise":
            actor_loss = -returns.mean()
        else:
            # Re-enable grad: the enclosing no_grad covers the rollout only.
            # obs_buf/action_buf are detached stores, so this builds a graph
            # spanning just the actor, which is what we want to differentiate.
            with torch.enable_grad():
                actor_loss = self._score_function_actor_loss(step_rewards, next_vs_live, info)

        self.agent_steps += self.horizon_len * self.num_envs
        return actor_loss, info

    def _score_function_actor_loss(self, step_rewards, next_vs, info):
        """REINFORCE estimate of the same objective, with the critic as baseline.

        The pathwise estimator differentiates the return through the simulator.
        Here the return is treated as a constant and the gradient comes from
        the log-probabilities of the actions that were actually taken:

            grad J  ~  E[ sum_t grad log pi(a_t|s_t) * (G_t - V(s_t)) ]

        with G_t the discounted return-to-go built from the *same* per-step OT
        rewards and bootstrapped by the *same* critic. Everything outside the
        estimator -- reward, critic, network, horizon, best-of-K -- is shared
        with the pathwise path, so a difference in outcome is attributable to
        the estimator.

        The critic baseline matters: plain REINFORCE would mostly demonstrate
        that an unbaselined score-function estimator is high-variance, which is
        not the question being asked.
        """
        rewards = step_rewards.detach()
        next_vs = next_vs.detach()

        # discounted return-to-go, stopping at episode boundaries exactly as
        # _compute_returns_from_rewards does
        H = self.horizon_len
        G = torch.zeros_like(rewards)
        running = next_vs[H - 1].clone()
        for i in reversed(range(H)):
            done = self.done_mask[i]
            boot = (1.0 - done) * running + done * next_vs[i]
            G[i] = rewards[i] + self.gamma * boot
            running = G[i]
        if self.score_function_return == "window":
            # writer R50 (2): every step gets the complete discounted return of its window (from the window's first
            # step, or from the first step after an episode boundary inside the window) plus the bootstrap, not its
            # return-to-go: the transport reward of a step depends on later states through the coupling and the
            # segment weights, so the return-to-go drops terms. Same critic baseline V(s_t).
            start = G[0].clone()
            for i in range(1, H):
                start = torch.where(self.done_mask[i - 1].bool(), G[i], start)
                G[i] = start

        with torch.no_grad():
            obs = {k: v.view(-1, *v.shape[2:]) for k, v in self.obs_buf.items()}
            z = self.encoder_target(obs)
            values = self.critic_target(z, return_type="min").squeeze(-1).view(H, self.num_envs)
        advantage = G - values
        advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-6)

        # Recompute log pi(a_t|s_t) for the stored actions, with grad to theta.
        #
        # The stored actions come from a SquashedNormal, so log_prob inverts the
        # tanh. mineral's TanhTransform._inverse calls atanh without clamping
        # (it relies on cache_size=1, which only helps when log_prob is called
        # on the very tensor rsample returned). Here the actions are clones fed
        # to a freshly built distribution, so the cache misses and any action
        # saturated to +-1 in float32 gives atanh = +-inf -> NaN gradients.
        # Clamping into the open interval is the standard remedy.
        eps = 1e-6
        logp = []
        for i in range(H):
            obs_i = {k: v[i] for k, v in self.obs_buf.items()}
            _, _, distr = self.actor(self.actor_encoder(obs_i))
            a = self.action_buf[i].clamp(-1.0 + eps, 1.0 - eps)
            logp.append(distr.log_prob(a).sum(-1))
        logp = torch.stack(logp)
        if not torch.isfinite(logp).all():
            n_bad = int((~torch.isfinite(logp)).sum())
            logp = torch.nan_to_num(logp, nan=0.0, posinf=0.0, neginf=0.0)
            info["score_function_nonfinite_logp"] = torch.tensor(float(n_bad))

        info["score_function_adv_std"] = advantage.std(unbiased=False).detach()
        return -(logp * advantage).sum(dim=0).mean()

    def _maybe_save_plan_heatmaps(self, info):
        if not self.save_plan_heatmaps:
            return
        if self.multi_gpu and self.rank != 0:
            return
        if self._last_plan_heatmap_step is not None:
            if self.agent_steps - self._last_plan_heatmap_step < self.save_plan_heatmaps_every:
                return

        transport_plans = info.get("transport_plans")
        if transport_plans is None:
            return

        plt = self._get_plan_heatmap_plt()
        if plt is None:
            return

        plans = transport_plans.detach().to(device="cpu", dtype=torch.float32)
        starts = info["starts"].detach().to(device="cpu", dtype=torch.long)
        losses = info["Lk"].detach().to(device="cpu", dtype=torch.float32)
        best_k = info["best_idx"]
        expert_ids = info.get("expert_ids")
        if expert_ids is not None:
            expert_ids = expert_ids.detach().to(device="cpu", dtype=torch.long)

        num_samples = min(self.save_plan_heatmaps_num_samples, plans.shape[0])
        losses_dir = os.path.join(self.logdir, "losses")
        os.makedirs(losses_dir, exist_ok=True)

        for sample_idx in range(num_samples):
            with open(os.path.join(losses_dir, f"{sample_idx}.csv"), "a+") as f:
                f.write(f"{','.join(map(str, losses[sample_idx].tolist()))}\n")

            for k_idx in range(plans.shape[1]):
                plan = plans[sample_idx, k_idx].numpy()
                fig, ax = plt.subplots(figsize=(5, 4.5))
                im = ax.imshow(
                    plan,
                    origin="lower",
                    aspect="auto",
                    interpolation="nearest",
                    cmap=self._plan_heatmap_mpl.colormaps["Blues"],
                )
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                ax.set_xlabel("Expert timestep")
                ax.set_ylabel("Sim timestep")

                title_parts = [
                    f"step={int(self.agent_steps)}",
                    f"k={k_idx}",
                    f"loss={losses[sample_idx, k_idx].item():.4f}",
                ]
                # if expert_ids is not None:
                #     title_parts.append(f"expert={int(expert_ids[sample_idx, k_idx])}")
                ax.set_title(" | ".join(title_parts))

                filename_parts = [
                    f"step_{int(self.agent_steps):012d}",
                    f"k_{k_idx:02d}",
                    f"start_{int(starts[sample_idx, k_idx]):04d}",
                ]
                if expert_ids is not None:
                    filename_parts.append(f"expert_{int(expert_ids[sample_idx, k_idx]):04d}")

                if k_idx == best_k[sample_idx]:
                    filename_parts.append("best_k")

                out_path = os.path.join(self.plan_heatmap_dir, f"sample_{sample_idx:02d}", "__".join(filename_parts) + ".png")
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                fig.tight_layout()
                fig.savefig(out_path, dpi=150)
                plt.close(fig)

        self._last_plan_heatmap_step = self.agent_steps

    def _get_plan_heatmap_plt(self):
        if self._plan_heatmap_plt is not None:
            return self._plan_heatmap_plt

        try:
            import matplotlib as mpl

            mpl.use("Agg", force=True)
            import matplotlib.pyplot as plt
        except ImportError as exc:
            print(f"Skipping OT plan heatmaps because matplotlib is unavailable: {exc}")
            self._plan_heatmap_mpl = None
            self._plan_heatmap_plt = None
            return None

        self._plan_heatmap_mpl = mpl
        self._plan_heatmap_plt = plt
        return self._plan_heatmap_plt

    def _build_pseudo_rewards(self, per_step_costs: torch.Tensor) -> torch.Tensor:
        if self.critic_reward_mapping == "constant":
            # survival control (R32 (1)): r_t = critic_reward_constant for every step, whatever the cost; no shaping,
            # normalisation or scale, so the demonstrations do not enter the reward
            return torch.full_like(per_step_costs, float(self.focus_config.get("critic_reward_constant", 1.0))).detach()
        if self.critic_reward_mapping == "neg":
            rewards = -per_step_costs
        elif self.critic_reward_mapping == "exp":
            rewards = torch.exp(-per_step_costs)
        elif self.critic_reward_mapping == "log":
            rewards = -torch.log(per_step_costs + 1e-7)
        elif self.critic_reward_mapping == "log_exp":
            rewards = -torch.log(1 - torch.exp(-per_step_costs) + 1e-7)
        elif self.critic_reward_mapping == "1_over_1_plus_loss":
            rewards = 1.0 / (1.0 + per_step_costs)
        else:
            raise NotImplementedError(self.critic_reward_mapping)

        # allows gradients to flow through cost when loss is high and exp goes to 0.
        # NOTE: this makes the reward phi(L) - L, not phi(L), for these mappings.
        if self.critic_reward_minus_cost is None:
            minus_cost = self.critic_reward_shapping and self.critic_reward_mapping in [
                "neg",
                "log_exp",
                "1_over_1_plus_loss",
            ]
        else:
            minus_cost = bool(self.critic_reward_minus_cost)
        if minus_cost:
            rewards = rewards - per_step_costs
        return self._shape_rewards(rewards)

    def _shape_rewards(self, rewards: torch.Tensor) -> torch.Tensor:
        """The post-processing every per-step reward gets (transport or adversarial): optional per-env normalisation,
        the backbone's reward shaper, critic_reward_scale."""
        if self.critic_reward_normalize:
            mean = rewards.mean(dim=1, keepdim=True)
            std = rewards.std(dim=1, keepdim=True, unbiased=False)
            rewards = (rewards - mean) / (std + 1e-6)
        rewards = self.reward_shaper(rewards) * self.critic_reward_scale
        return rewards

    def _adv_normalize(self, obs, obs_rms):
        """Normalise {key: (..., D)} like FOCUS's transport inputs: loss_norm "demos" or the epoch's obs_rms snapshot."""
        if self.loss_norm_stats is not None:
            return self._demo_normalize(obs)
        if obs_rms is not None:
            return {k: obs_rms[k].normalize(v) for k, v in obs.items()}
        return obs

    def _adv_features(self, obs):
        """Features (B, T, Z) of a window {key: (B, T, ...)}: the encoder and loss_feature_dims of the transport cost."""
        z = self._encode_window(obs)
        return z if self.loss_feature_dims is None else z[..., self.loss_feature_dims]

    def _adversarial_rewards(self, prev_window, obs_window, obs_rms):
        """Per-step rewards [B, T] r_t = clamp(-log(1 - D(s_t, s_{t+1}))) of the rollout, differentiable through the
        states (D frozen), after one round of discriminator training on this rollout (see _init_adversarial)."""
        z_next = self._adv_features(obs_window)  # window entries are already normalised (rollout)
        if self.adv_disc_input == "outcome":  # writer R98: D(s_{t+1}) only
            x_agent = z_next  # [B, T, Z]
            with torch.no_grad():
                e_next = self._adv_normalize(self._adv_exp_next, obs_rms)  # the expert's valid next_obs
                x_exp = self._adv_features({k: v[:, None] for k, v in e_next.items()})[:, 0]
        else:
            z_prev = self._adv_features(prev_window)
            if self.loss_use_detached_prev_obs:
                z_prev = z_prev.detach()
            x_agent = torch.cat([z_prev, z_next], dim=-1)  # [B, T, 2Z]
            with torch.no_grad():
                e_prev = self._adv_normalize(self._adv_exp_obs, obs_rms)
                e_next = self._adv_normalize(self._adv_exp_next, obs_rms)
                x_exp = torch.cat([self._adv_features({k: v[:, None] for k, v in e_prev.items()})[:, 0],
                                   self._adv_features({k: v[:, None] for k, v in e_next.items()})[:, 0]], dim=-1)
        if self.adv_guard_input_clip > 0:
            c = self.adv_guard_input_clip
            with torch.no_grad():
                clip_frac = (x_agent.detach().abs() > c).float().mean()
            x_agent, x_exp = x_agent.clamp(-c, c), x_exp.clamp(-c, c)

        self.timer.start("train/compute_actor_loss/disc_update")
        x_replay = self._adv_replay_sample(obs_rms) if self.adv_replay_size > 0 else None
        info = self._adv_train_discriminator(x_exp, x_agent.detach().reshape(-1, x_agent.shape[-1]), x_replay)
        if self.adv_replay_size > 0:  # after the update: the buffer holds earlier rollouts only
            self._adv_replay_add(prev_window, obs_window, obs_rms)
            info["adv_replay_count"] = torch.tensor(float(self._adv_buf_count))
        self.timer.end("train/compute_actor_loss/disc_update")

        bad = None
        if self.adv_guard_nonfinite:
            with torch.no_grad():
                bad = ~torch.isfinite(self.adv_disc.logits_from_features(x_agent.detach()))  # [B, T]
            if bad.any():
                x_agent = torch.where(bad[..., None], torch.zeros_like(x_agent).detach(), x_agent)
        logits = self.adv_disc.logits_from_features(x_agent)  # [B, T]; D's parameters are frozen here
        raw = adversarial_reward(logits, self.adv_reward)
        rewards = raw.clamp(-self.adv_reward_clip, self.adv_reward_clip)
        if bad is not None:
            rewards = torch.where(bad | ~torch.isfinite(rewards), torch.zeros_like(rewards), rewards)
            info["adv_guard_nonfinite_steps"] = bad.float().sum()
        if self.adv_guard_input_clip > 0:
            info["adv_guard_input_clip_frac"] = clip_frac
        with torch.no_grad():
            info["adv_logit_agent_mean"] = logits.mean()
            info["adv_D_agent_mean"] = torch.sigmoid(logits).mean()
            info["adv_reward_raw_mean"] = raw.mean()
            info["adv_reward_raw_max"] = raw.max()
            info["adv_reward_clip_frac"] = (raw.abs() >= self.adv_reward_clip).float().mean()
            # d r / d logit = sigmoid(logit) for "gail": below 1e-3 the step passes almost no gradient
            info["adv_reward_dead_frac"] = (torch.sigmoid(logits) < 1e-3).float().mean()
            info["adv_logit_expert_mean"] = self.adv_disc.logits_from_features(x_exp).mean()
        info["_exp_features"] = x_exp
        return self._shape_rewards(rewards), info

    def _transport_rewards(self, obs_window, obs_rms):
        """The transport reward of the window (FOCUS-T): per-step rewards [B, T], costs, the loss info, expert features."""
        with torch.no_grad():
            if self.loss_norm_stats is not None:
                obs_exp = self._demo_normalize(self.demos["obs"])
            elif self.obs_rms is not None:
                obs_exp = {k: obs_rms[k].normalize(v) for k, v in self.demos["obs"].items()}
            else:
                obs_exp = self.demos["obs"]

        obs_z = self._encode_window(obs_window)
        exp_z = self._encode_window(obs_exp).detach()
        if self.loss_feature_dims is not None:  # match on these feature dimensions only (actor and critic see all)
            obs_z = obs_z[..., self.loss_feature_dims]
            exp_z = exp_z[..., self.loss_feature_dims]
        if self.loss_pair_order is not None:  # writer R55 (2): ordered pairs on both sides
            prev_z = self._encode_window(self._pair_prev_window)
            with torch.no_grad():
                if self.loss_norm_stats is not None:
                    nxt_exp = self._demo_normalize(self.demos["next_obs"])
                elif self.obs_rms is not None:
                    nxt_exp = {k: obs_rms[k].normalize(v) for k, v in self.demos["next_obs"].items()}
                else:
                    nxt_exp = self.demos["next_obs"]
            nxt_z = self._encode_window(nxt_exp).detach()
            if self.loss_feature_dims is not None:
                prev_z = prev_z[..., self.loss_feature_dims]
                nxt_z = nxt_z[..., self.loss_feature_dims]
            # expert pairs (obs_j, next_obs_j): valid within each demonstration (the demos used here run their full
            # length; the bank has no per-demonstration lengths, so every step must be a real transition)
            done = self.demos["done"]
            assert bool((done[:, :-1] == 0).all()), "loss_pair_order: every demonstration must run the bank's full length"
            prev_q = prev_z.detach() if self.loss_pair_detach_prev else prev_z  # R57 (a)
            if self.loss_pair_features == "pose_diff":  # R57 (b)
                rms = obs_rms["obs"]
                dims = self.loss_feature_dims if self.loss_feature_dims is not None else list(range(rms.running_var.shape[0]))
                k = (torch.sqrt(rms.running_var.float() + rms.eps)[dims] / self._pair_diff_std).detach()
                obs_z = torch.cat([obs_z, (obs_z - prev_q) * k], dim=-1)  # [B, T, 2d]: [z_t+1, dz / s]
                exp_z = torch.cat([nxt_z, (nxt_z - exp_z) * k], dim=-1)  # [M, N, 2d]: [x_j+1, dx / s]
            else:
                obs_z = torch.cat([prev_q, obs_z], dim=-1)  # [B, T, 2d]: [s_t, s_t+1]
                exp_z = torch.cat([exp_z, nxt_z], dim=-1)  # [M, N, 2d]: [x_j, x_j+1]

        self.timer.start("train/compute_actor_loss/loss_fn")
        if self._a1_transport is not None and self.loss_fn.scale is None:
            # writer R49 (a1): before the first update, scale = median transport cost / median normalised cost on this
            # first rollout; fixed from then on (logged as a1_scale)
            with torch.no_grad():
                _, t_info = self._a1_transport(obs_z, exp_z, sim_is_window=True)
                norm, _ = self.loss_fn.normalised(obs_z, exp_z)
                self.loss_fn.running_mean = None  # the running mean starts again with the training rollouts
                self.loss_fn.scale = float(t_info["per_step_costs"].median() / norm.median().clamp_min(1e-12))
            print(f"[R49 a1] calibration on the first rollout: scale = {self.loss_fn.scale:.6g}", flush=True)
        if getattr(self.loss_fn, "select", "soft") == "mean_reward" and self.loss_fn.candidates == "sample":
            # writer R71: the mean of the K mapped rewards of the K sampled candidates (drawn as for the soft rule): each
            # candidate's cost goes through the elementwise map of _build_pseudo_rewards, then the K rewards are averaged;
            # gradients through all K terms
            B, T, d = obs_z.shape
            _, binfo = self.loss_fn(obs_z.reshape(B * T, 1, d), exp_z, sim_is_window=True)
            C = binfo["per_candidate_costs"][:, :, 0]  # [B*T, K]
            R = self._build_pseudo_rewards(C)
            per_step_rewards = R.mean(dim=1).reshape(B, T)
            per_step_costs = C.mean(dim=1).reshape(B, T)
            with torch.no_grad():
                info = {"_loss": per_step_costs.mean(), "Lk_min": C.min(dim=1).values.mean(), "Lk_mean": C.mean(),
                        "pool_size": torch.tensor(float(C.shape[1])), "early_mass": binfo["early_mass"]}
            self.timer.end("train/compute_actor_loss/loss_fn")
            return per_step_rewards, per_step_costs, info, exp_z
        if getattr(self.loss_fn, "select", "soft") == "mean_reward":
            # writer R58 (3): the exact expectation of the K = 1 reward: every bank state's cost mapped to a reward
            # (the elementwise map of _build_pseudo_rewards), averaged over the bank; gradients through all terms
            B, T, d = obs_z.shape
            C, frame = self.loss_fn.all_costs(obs_z.reshape(B * T, 1, d), exp_z)
            R = self._build_pseudo_rewards(C)  # [B*T, P]
            per_step_rewards = R.mean(dim=1).reshape(B, T)
            per_step_costs = C.mean(dim=1).reshape(B, T)
            with torch.no_grad():
                info = {"_loss": per_step_costs.mean(), "Lk_min": C.min(dim=1).values.mean(), "Lk_mean": C.mean(),
                        "pool_size": torch.tensor(float(C.shape[1])),
                        "early_mass": (frame < 50).float().mean()}  # uniform weights: the share of the bank in t < 50
            self.timer.end("train/compute_actor_loss/loss_fn")
            return per_step_rewards, per_step_costs, info, exp_z
        if self.loss_sub_window is not None:
            B, T, d = obs_z.shape
            W = self.loss_sub_window
            loss, info = self.loss_fn(obs_z.reshape(B * (T // W), W, d), exp_z, sim_is_window=True)
            info["per_step_costs"] = info["per_step_costs"].reshape(B, T)
            info.pop("transport_plans", None)
        else:
            loss, info = self.loss_fn(obs_z, exp_z, sim_is_window=True)
        self.timer.end("train/compute_actor_loss/loss_fn")

        if "per_step_costs" not in info:
            raise ValueError("BestOfK info missing per_step_costs for FOCUS")
        self._maybe_save_plan_heatmaps(info)
        per_step_costs = info.pop("per_step_costs")  # [B,T]
        info["_loss"] = loss
        return self._build_pseudo_rewards(per_step_costs), per_step_costs, info, exp_z

    def _combine_rewards(self, r_t, r_d, info):
        """writer R42 (2): r = r_transport + r_discriminator, each as in its own arm; with adv_combine_norm
        "running_mean" each is first divided by its running mean (exponential, momentum adv_combine_momentum, over the
        finite steps of each rollout; the divisor is a constant, so gradients pass as through the plain sum)."""
        with torch.no_grad():
            m_t = r_t[torch.isfinite(r_t)].mean() if torch.isfinite(r_t).any() else None
            m_d = r_d[torch.isfinite(r_d)].mean() if torch.isfinite(r_d).any() else None
            info["adv_comb_transport_mean"] = m_t if m_t is not None else torch.tensor(float("nan"))
            info["adv_comb_disc_mean"] = m_d if m_d is not None else torch.tensor(float("nan"))
            if self.adv_combine_norm == "running_mean":
                mom = self.adv_combine_momentum
                for name, m in (("t", m_t), ("d", m_d)):
                    if m is not None:
                        old = self._adv_comb_ema.get(name)
                        self._adv_comb_ema[name] = m.clone() if old is None else mom * old + (1 - mom) * m
                info["adv_comb_ema_transport"] = self._adv_comb_ema.get("t", torch.tensor(float("nan")))
                info["adv_comb_ema_disc"] = self._adv_comb_ema.get("d", torch.tensor(float("nan")))
        if self.adv_combine_norm == "running_mean":
            r_t = r_t / self._adv_comb_ema["t"].clamp_min(1e-6)
            r_d = r_d / self._adv_comb_ema["d"].clamp_min(1e-6)
        return r_t + r_d

    def _adv_raw(self, window, obs_rms):
        """{key: (B, T, D)} normalised window -> {key: (B*T, D)} states in the space the buffer keeps: raw states when
        the normalisation is the running obs_rms (it changes), the normalised ones when it is fixed (loss_norm demos)."""
        out = {}
        for k, v in window.items():
            v = v.detach()
            if self.loss_norm_stats is None and obs_rms is not None:
                v = obs_rms[k].unnormalize(v)
            out[k] = v.reshape(-1, v.shape[-1])
        return out

    @torch.no_grad()
    def _adv_replay_add(self, prev_window, obs_window, obs_rms):
        prev, nxt = self._adv_raw(prev_window, obs_rms), self._adv_raw(obs_window, obs_rms)
        keep = torch.ones(next(iter(prev.values())).shape[0], dtype=torch.bool, device=self.device)
        for v in list(prev.values()) + list(nxt.values()):
            keep &= torch.isfinite(v).all(-1)
        if self._adv_buf_prev is None:
            size = self.adv_replay_size
            self._adv_buf_prev = {k: torch.zeros(size, v.shape[-1], device=self.device) for k, v in prev.items()}
            self._adv_buf_next = {k: torch.zeros(size, v.shape[-1], device=self.device) for k, v in nxt.items()}
        n = int(keep.sum())
        if n == 0:
            return
        n_put = min(n, self.adv_replay_size)
        idx = (self._adv_buf_ptr + torch.arange(n_put, device=self.device)) % self.adv_replay_size
        for buf, src in ((self._adv_buf_prev, prev), (self._adv_buf_next, nxt)):
            for k in buf:
                buf[k][idx] = src[k][keep][-n_put:].float()
        self._adv_buf_ptr = int((self._adv_buf_ptr + n_put) % self.adv_replay_size)
        self._adv_buf_count = int(min(self._adv_buf_count + n_put, self.adv_replay_size))

    @torch.no_grad()
    def _adv_replay_sample(self, obs_rms):
        """D inputs [n, 2Z] of past agent transitions (normalised with the current statistics), or None if too few."""
        if self._adv_buf_prev is None or self._adv_buf_count < self.adv_disc_batch:
            return None
        n = self.adv_disc_updates * self.adv_disc_batch // 2
        idx = torch.randint(0, self._adv_buf_count, (n,), device=self.device)
        prev = {k: v[idx] for k, v in self._adv_buf_prev.items()}
        nxt = {k: v[idx] for k, v in self._adv_buf_next.items()}
        if self.loss_norm_stats is None and obs_rms is not None:
            prev, nxt = self._adv_normalize(prev, obs_rms), self._adv_normalize(nxt, obs_rms)
        z_next = self._adv_features({k: v[:, None] for k, v in nxt.items()})[:, 0]
        if self.adv_disc_input == "outcome":  # writer R98
            return z_next
        return torch.cat([self._adv_features({k: v[:, None] for k, v in prev.items()})[:, 0], z_next], dim=-1)

    @torch.enable_grad()
    def _adv_train_discriminator(self, x_exp, x_agent, x_replay=None):
        """adv_disc_updates Adam steps of BCE (expert 1, agent 0) + adv_gp_weight x gradient penalty, on minibatches
        of adv_disc_batch expert and agent transitions (inputs detached); with x_replay (past agent transitions), half
        of each minibatch's agent negatives come from it. Returns the mean metrics (adv_disc_*)."""
        x_agent = x_agent[torch.isfinite(x_agent).all(-1)]
        x_exp = x_exp[torch.isfinite(x_exp).all(-1)]
        if x_agent.shape[0] == 0 or x_exp.shape[0] == 0 or self.adv_disc_updates <= 0:
            return {}
        if x_replay is not None:
            x_replay = x_replay[torch.isfinite(x_replay).all(-1)]
            if x_replay.shape[0] == 0:
                x_replay = None
        if self.adv_disc_lr_schedule == "linear":  # the actor's current lr relative to its start
            ratio = self.actor_optim.param_groups[0]["lr"] / self.actor_lr
            for g in self.adv_disc_optim.param_groups:
                g["lr"] = self.adv_disc_lr * ratio
        disc = self.adv_disc
        disc.requires_grad_(True)
        logs = []
        for _ in range(self.adv_disc_updates):
            if x_replay is None:
                xa = x_agent[torch.randint(0, x_agent.shape[0], (self.adv_disc_batch,), device=x_agent.device)]
            else:
                half = self.adv_disc_batch // 2
                xa = torch.cat([
                    x_agent[torch.randint(0, x_agent.shape[0], (self.adv_disc_batch - half,), device=x_agent.device)],
                    x_replay[torch.randint(0, x_replay.shape[0], (half,), device=x_replay.device)]])
            xe = x_exp[torch.randint(0, x_exp.shape[0], (self.adv_disc_batch,), device=x_exp.device)]
            loss, m = discriminator_loss(disc.logits_from_features(xe), disc.logits_from_features(xa))
            if self.adv_gp_weight > 0:
                if self.adv_gp_type == "interp":
                    gp = gradient_penalty(disc, xe, xa)
                else:  # AMP: zero-centred penalty on expert inputs
                    x = xe.detach().requires_grad_(True)
                    (g,) = torch.autograd.grad(disc.logits_from_features(x).sum(), x, create_graph=True)
                    gp = g.pow(2).sum(-1).mean()
                loss = loss + self.adv_gp_weight * gp
                m["grad_penalty"] = gp.detach()
            self.adv_disc_optim.zero_grad()
            loss.backward()
            if self.adv_guard_nonfinite:
                ok = bool(torch.isfinite(loss)) and all(
                    bool(torch.isfinite(q.grad).all()) for q in disc.parameters() if q.grad is not None)
                m["skipped"] = torch.tensor(0.0 if ok else 1.0, device=loss.device)
                if not ok:
                    self.adv_disc_optim.zero_grad()
                    m["loss"] = loss.detach()
                    logs.append(m)
                    continue
            self.adv_disc_optim.step()
            m["loss"] = loss.detach()
            logs.append(m)
        disc.requires_grad_(False)
        return {f"adv_disc_{k}": torch.stack([m[k] for m in logs]).mean() for k in logs[0]}

    def save(self, f):
        super().save(f)
        if self.imitation_loss_type == "adversarial":  # the discriminator too (final.pth; resume.pth has it anyway)
            ckpt = torch.load(f, map_location="cpu", weights_only=False)
            ckpt["adv_disc"] = self.adv_disc.state_dict()
            torch.save(ckpt, f)

    def _compute_returns_from_rewards(
        self,
        step_rewards: torch.Tensor,
        next_vs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute returns from per-step costs and rewards, stopping bootstrapping at window boundaries."""
        rewards = step_rewards

        if self.critic_disabled:
            return rewards.sum(dim=0)

        # rewards: [T, B]
        returns = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        rew_acc = torch.zeros_like(returns)
        gamma = torch.ones_like(returns)
        if next_vs is None:
            next_vs = self.avg_next_values if self.actor_loss_avgcritics else self.next_values

        for i in range(self.horizon_len):
            rew_acc = rew_acc + gamma * rewards[i]
            done = self.done_mask[i]
            if i < self.horizon_len - 1:
                term = rew_acc * done + self.gamma * gamma * next_vs[i] * done
                returns = returns + term
            else:
                term = rew_acc + self.gamma * gamma * next_vs[i]
                returns = returns + term
            gamma = gamma * self.gamma
            not_done = 1.0 - done
            rew_acc = rew_acc * not_done
            gamma = gamma * not_done + torch.ones_like(gamma) * done
        return returns

    def _compute_actor_value_term(self, final_obs, pseudo_rewards):
        if self.share_encoder:
            z_value = self.actor_encoder(final_obs)
        else:
            z_value = self.encoder_target(final_obs)

        value_pred = self.critic_target(z_value, return_type=self.actor_value_return_type).squeeze(-1)
        value_returns = pseudo_rewards + self.gamma * value_pred
        value_term = -value_returns.mean()
        stats = {
            "value_return_mean": value_returns.mean().detach(),
            "value_return_std": value_returns.std(unbiased=False).detach(),
            "bootstrap_value_mean": value_pred.mean().detach(),
        }
        return value_term, stats

    def compute_target_values_with_entropy(self):
        """SAPO configs route critic targets here (entropy_in_targets). See backbone_entropy."""
        if self.backbone_entropy == "none":
            return self.compute_target_values()
        return super().compute_target_values_with_entropy()

    def compute_target_values(self):
        """TD(lambda) critic targets: SHAC's recursion, which stops at episode ends through done_mask (the next value
        is zero after a termination and the critic's value after a time-out, as set in the rollout).

        The earlier override here computed r + gamma * (lambda * G' + V(s')) -- the full V(s') at every step instead of
        (1 - lambda) * V(s') -- and dropped the bootstrap at the end of the window: on a constant-reward check it gives
        156 where the lambda-return is 23 (tests/test_focus_criteria.py). It was used by every FOCUS run whose config
        does not route targets through the entropy path, i.e. every SHAC-base run (SAPO-base runs never called it).
        """
        return SHAC.compute_target_values(self)
