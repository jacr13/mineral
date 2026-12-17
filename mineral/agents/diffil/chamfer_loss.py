import torch
import torch.nn as nn


class ChamferImitationLoss(nn.Module):
    """Faithful ILD Chamfer-α loss.

    sim_f: [B, T, d]            learner trajectories
    exp_f: [B_e, T_e, d]        multiple expert trajectories
                                (treated as ONE SINGLE set)
    """

    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, sim_f, exp_f, **kwargs):
        B, T, d = sim_f.shape
        B_e, T_e, d_e = exp_f.shape
        assert d == d_e

        # Combine all expert trajectories into a single point set
        exp_flat = exp_f.reshape(B_e * T_e, d)  # [M, d]

        # Flatten learner trajectories
        sim_flat = sim_f.reshape(B * T, d)  # [N, d]

        # Pairwise distances between sim and expert
        # Using the identity: ||a-b||^2 = ||a||^2 + ||b||^2 - 2a.b
        sim_sq = (sim_flat**2).sum(dim=1, keepdim=True)
        exp_sq = (exp_flat**2).sum(dim=1).unsqueeze(0)
        d2 = sim_sq + exp_sq - 2 * sim_flat @ exp_flat.T
        d2 = d2.clamp_min(0.0)

        # Deviation term
        min_d2_s_to_e, _ = d2.min(dim=1)  # [N]
        deviation = min_d2_s_to_e.mean()

        # Coverage term
        min_d2_e_to_s, _ = d2.min(dim=0)  # [M]
        coverage = min_d2_e_to_s.mean()

        loss = deviation + self.alpha * coverage
        # similar to the paper code we apply a tanh to the loss
        # https://github.com/sail-sg/ILD/blob/df699447bfe025a3e7e4e2fda5342b49c3942a0d/policy/brax_task/train_on_policy.py#L390
        # https://github.com/sail-sg/ILD/blob/df699447bfe025a3e7e4e2fda5342b49c3942a0d/policy/brax_task/train_multi_traj.py#L367
        # Finally, we don't apply it prevents the model from learning on higher loss values
        # loss = torch.tanh(loss)

        # Per-step deviation reshaped back to [B, T]
        per_step = min_d2_s_to_e.view(B, T)

        info = {
            "loss_deviation": deviation.item(),
            "loss_coverage": coverage.item(),
            "per_step_costs": per_step.detach(),
        }

        return loss, info


class ChamferPooledPerStep(nn.Module):
    """ILD's pooled two-sided nearest-neighbour (Chamfer) cost as a per-step FOCUS cost (R32 (3), 2026-11-30).

    sim_f: [B, T, d] agent windows; exp_f: [N, L, d] demonstrations, pooled into one set of M = N * L states (as ILD).
    Ground cost: squared Euclidean distance per dimension (mean over d), as ILD's squared distances on normalised
    states. For each env b, independently:
      deviation_t = min_j D(x_t, y_j)                        (each agent step to its nearest demo state)
      coverage_j  = min_t D(x_t, y_j)                        (each demo state to its nearest agent step)
      cost_t = scale * (deviation_t + alpha * (T / M) * sum_{j: argmin_t D(x_t, y_j) = t} coverage_j)
    so that the mean of cost_t over the window is scale * (mean deviation + alpha * mean coverage), ILD's loss for
    this window. Differentiable (the min / argmin are taken as fixed assignments, as ILD). No segments, no coupling.
    """

    def __init__(self, alpha=1.0, scale=1.0, chunk=8):
        super().__init__()
        self.alpha, self.scale, self.chunk = float(alpha), float(scale), int(chunk)

    def forward(self, sim_f, exp_f, **kwargs):
        B, T, d = sim_f.shape
        Y = exp_f.reshape(-1, exp_f.shape[-1])
        Y = Y[torch.isfinite(Y).all(-1)]
        M = Y.shape[0]
        costs = []
        for b0 in range(0, B, self.chunk):  # chunks of envs: [chunk, T, M] distances at a time
            X = sim_f[b0:b0 + self.chunk]
            D = torch.cdist(X, Y.unsqueeze(0).expand(X.shape[0], -1, -1)).pow(2) / d  # [c, T, M]
            dev = D.min(dim=2).values  # [c, T]
            cov, arg = D.min(dim=1)  # [c, M]
            cov_t = torch.zeros_like(dev).scatter_add_(1, arg, cov) * (T / M)
            costs.append(self.scale * (dev + self.alpha * cov_t))
        per_step = torch.cat(costs)
        return per_step.mean(), {"per_step_costs": per_step}


class NearestCosinePooled(nn.Module):
    """Writer R49 (a2): the simplest "be in a pose near the expert's" cost. For each agent step, the cosine distance
    (1 - cos, in [0, 2]; the ground cost of the transport reward) to its nearest state of the pooled demonstrations;
    no coverage term, no segments. sim_f [B, T, d], exp_f [N, L, d] -> per-step costs [B, T]."""

    def __init__(self, chunk=16, eps=1e-8):
        super().__init__()
        self.chunk, self.eps = int(chunk), float(eps)

    def forward(self, sim_f, exp_f, **kwargs):
        Y = exp_f.reshape(-1, exp_f.shape[-1])
        Y = Y[torch.isfinite(Y).all(-1)]
        Yn = Y / (Y.norm(dim=-1, keepdim=True) + self.eps)
        costs = []
        for b0 in range(0, sim_f.shape[0], self.chunk):
            X = sim_f[b0:b0 + self.chunk]
            Xn = X / (X.norm(dim=-1, keepdim=True) + self.eps)
            costs.append(1.0 - (Xn @ Yn.T).max(dim=-1).values)  # [c, T]: nearest = highest cosine
        per_step = torch.cat(costs)
        return per_step.mean(), {"per_step_costs": per_step}


class ScaledChamferPooled(nn.Module):
    """Writer R49 (a1): the nearest-state control's cost (ChamferPooledPerStep: ILD's two-sided pooled nearest-
    neighbour cost, squared Euclidean per dimension) divided by its running mean (exponential, momentum, over each
    rollout's mean cost; a constant for the gradient) and multiplied by a constant `scale`, so that its typical size is
    that of the transport cost instead of saturating the reward map. `scale` is set once, before the first update
    (FOCUS calls `calibrate` on the first rollout: median transport cost / median normalised cost there), then fixed."""

    def __init__(self, alpha=1.0, momentum=0.99):
        super().__init__()
        self.base = ChamferPooledPerStep(alpha=alpha, scale=1.0)
        self.momentum = float(momentum)
        self.running_mean = None
        self.scale = None

    def normalised(self, sim_f, exp_f):
        _, info = self.base(sim_f, exp_f)
        raw = info["per_step_costs"]
        m = raw.detach()[torch.isfinite(raw.detach())].mean()
        self.running_mean = m if self.running_mean is None else self.momentum * self.running_mean + (1 - self.momentum) * m
        return raw / self.running_mean.clamp_min(1e-12), raw

    def forward(self, sim_f, exp_f, **kwargs):
        norm, raw = self.normalised(sim_f, exp_f)
        assert self.scale is not None, "ScaledChamferPooled: call calibrate() on the first rollout before training"
        per_step = self.scale * norm
        return per_step.mean(), {"per_step_costs": per_step, "a1_raw_mean": raw.detach().mean(),
                                 "a1_running_mean": self.running_mean.detach(), "a1_scale": torch.tensor(self.scale)}
