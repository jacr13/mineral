r"""MENTOR: Mimicking Expert states by iNverting the simulaTOR.

Imitation from state-only demonstrations that were produced by the same differentiable
simulator the learner can query. The simulator plus the demonstrations act as an
interactive expert ("DAgger without an expert"):

1. Invert: recover the action behind every demonstration transition (s, s') by
   Levenberg-Marquardt on min_a ||W (f(s, a) - s')||^2 (finite-difference Jacobian).
2. Rejoin teacher: for any state x the learner visits, plan K open-loop actions in the
   simulator so that the state after K steps lands back on a demonstration (nearest demo
   windows, phase offsets, warm start from the recovered actions, Adam through the sim).
   The first planned action is the label.
3. Distill: DAgger. Behavioural cloning on the recovered actions, then per round: learner
   rollouts, teacher labels, a cost gate, aggregation and supervised regression.

State-only: the demonstrations' stored actions are dropped on load and never read. Demo
rewards are only used to report expert-normalized returns.
"""

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from ...common.demos import get_demos
from ..agent import Agent
from .mentor_sim import OneStep, PhaseCounters, SimCounter, SynergySpec, get_spec


class MentorPolicy(nn.Module):
    """Deterministic MLP policy, input standardised with the demo statistics.

    ``squash='tanh'``: tanh output. ``squash='clip'``: linear output while training (the regression
    keeps its gradient for labels at the action bounds, e.g. muscles that are fully off) and clipped
    to [-1, 1] everywhere else (rollouts, teacher queries, evaluation). ``fitting`` is set by fit().
    """

    def __init__(self, obs_dim, act_dim, mean, std, units=(256, 256), squash='tanh'):
        super().__init__()
        if squash not in ('tanh', 'clip'):
            raise ValueError(f'unknown policy squash {squash!r}')
        self.squash = squash
        self.fitting = False
        self.register_buffer('mean', mean.clone())
        self.register_buffer('std', std.clone())
        layers, d = [], obs_dim
        for u in units:
            layers += [nn.Linear(d, u), nn.ELU()]
            d = u
        layers.append(nn.Linear(d, act_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, obs):
        out = self.net((obs - self.mean) / self.std)
        if self.squash == 'tanh':
            return torch.tanh(out)
        return out if self.fitting else out.clamp(-1, 1)


@torch.no_grad()
def lm_invert(
    step,
    s,
    s1,
    w,
    iters=5,
    starts=1,
    h=1e-2,
    lam0=1e-2,
    reg=0.0,
    param='box',
    generator=None,
    jacobian='fd',
    refresh=0,
    reg_kind='l2',
    target=None,
    x0=None,
    refresh_jacobian='fd',
):
    """Batched Levenberg-Marquardt for min_a ||w * (step(s, a) - s1)||^2 + reg ||a||^2 with |a| <= 1.

    Forward-difference Jacobian (act_dim + 1 forward steps per iteration). The first start
    is a = 0, later ones are uniform in (-1, 1); the best solution per sample is kept.
    ``param='box'`` clips each step to [-1, 1]; ``param='tanh'`` optimises u with a = tanh(u),
    which avoids the clipping distortion when many actions sit at a bound. ``reg > 0`` picks
    one consistent (minimum-norm) solution when the actions outnumber what the next state
    determines, as for muscle-driven bodies (SNU: 152 muscles, 18 dofs).
    ``jacobian='broyden'`` computes the forward-difference Jacobian only at the first iteration of
    each start (and every ``refresh`` iterations if > 0) and otherwise applies Broyden's rank-1
    update, so an iteration costs one forward step instead of act_dim + 1.
    ``reg_kind='activation'`` replaces reg ||a||^2 (which favours a = 0, i.e. half-activated muscles) by
    reg * sum (a + 1) / 2, the total muscle activation (the effort that muscle-driven experts minimise).
    ``target`` (n, act_dim): the l2 term becomes reg ||a - target||^2, e.g. the policy's actions or the mean of the
    neighbouring transitions' solutions; on an over-actuated body it moves only the part of a the next state does
    not determine. ``x0`` (n, act_dim): warm start of the first start, given as actions.
    ``jacobian='autodiff'`` computes the exact Jacobian every iteration through the simulator's backward pass (one
    forward + backward per state coordinate); ``refresh_jacobian`` ('fd' or 'autodiff') is the source of the full
    Jacobians of the Broyden scheme. ``h`` is the forward-difference step (raise it when the simulator is
    nondeterministic and the step map is close to linear in the actions, as for SNU muscles).
    Returns actions (n, act_dim) and the residual part ||w * (step(s, a) - s1)||^2 (n,).
    """
    if jacobian not in ('fd', 'broyden', 'autodiff') or refresh_jacobian not in ('fd', 'autodiff'):
        raise ValueError(f'unknown inversion Jacobian {jacobian!r}')
    if reg_kind not in ('l2', 'activation'):
        raise ValueError(f'unknown inversion reg_kind {reg_kind!r}')
    act_term = reg_kind == 'activation'
    if act_term and target is not None:
        raise ValueError("an inversion target needs reg_kind='l2'")
    tgt = 0.0 if target is None else target

    def penalty(a):
        return ((a + 1) * 0.5).sum(-1) if act_term else ((a - tgt) ** 2).sum(-1)

    if param not in ('box', 'tanh'):
        raise ValueError(f'unknown inversion parametrisation {param!r}')
    n, act_dim = s.shape[0], step.spec.act_dim
    tanh = param == 'tanh'
    to_action = torch.tanh if tanh else (lambda x: x)

    def residual(x):
        return (step(s, to_action(x), grad=False) - s1) * w

    best_a, best_c, best_total = None, None, None
    for k in range(starts):
        if k == 0 and x0 is not None:
            x0c = x0.clamp(-0.999, 0.999) if tanh else x0.clamp(-1, 1)
            x = torch.atanh(x0c) if tanh else x0c.clone()
        elif k == 0:
            x = torch.zeros(n, act_dim, device=s.device)
        else:
            x = torch.rand(n, act_dim, device=s.device, generator=generator) * 2 - 1
            x = torch.atanh(0.9 * x) if tanh else x
        r = residual(x)
        a = to_action(x)
        cost = (r**2).sum(-1)
        total = cost + reg * penalty(a)
        lam = torch.full_like(cost, lam0)
        J = None
        for it in range(iters):
            full = J is None or jacobian in ('fd', 'autodiff') or (refresh > 0 and it % refresh == 0)
            if full and (jacobian == 'autodiff' or (jacobian == 'broyden' and refresh_jacobian == 'autodiff')):
                rows = []
                for i in range(r.shape[1]):  # DFlex's backward cannot be replayed: one forward + backward per row
                    xg = x.detach().clone().requires_grad_(True)
                    with torch.enable_grad():
                        ri = (step(s, to_action(xg), grad=True)[:, i] - s1[:, i]) * w[i]
                        (g,) = torch.autograd.grad(ri.sum(), xg, allow_unused=True)
                    rows.append(torch.zeros_like(x) if g is None else g)
                J = torch.stack(rows, 1)
            elif full:
                cols = []
                for j in range(act_dim):
                    xp = x.clone()
                    if tanh:
                        xp[:, j] = x[:, j] + h
                    else:
                        sign = torch.where(x[:, j] + h > 1, -1.0, 1.0)
                        xp[:, j] = (x[:, j] + sign * h).clamp(-1, 1)
                    dx = (xp[:, j] - x[:, j]).unsqueeze(-1)
                    cols.append((residual(xp) - r) / dx)
                J = torch.stack(cols, -1)
            a = to_action(x)
            da = 1 - a**2 if tanh else torch.ones_like(a)  # d a / d x
            if act_term:  # linear penalty: gradient only (LM damping regularises the step)
                H = J.transpose(1, 2) @ J
                g = (J.transpose(1, 2) @ r.unsqueeze(-1)).squeeze(-1) + 0.25 * reg * da
            else:
                H = J.transpose(1, 2) @ J + reg * torch.diag_embed(da**2)
                g = (J.transpose(1, 2) @ r.unsqueeze(-1)).squeeze(-1) + reg * (a - tgt) * da
            A = H + lam[:, None, None] * torch.diag_embed(torch.diagonal(H, dim1=1, dim2=2).clamp_min(1e-6 if tanh else 1e-12))
            x_new = x - torch.linalg.solve(A, g.unsqueeze(-1)).squeeze(-1)
            x_new = x_new if tanh else x_new.clamp(-1, 1)
            r_new = residual(x_new)
            c_new = (r_new**2).sum(-1)
            t_new = c_new + reg * penalty(to_action(x_new))
            ok = t_new < total
            if jacobian == 'broyden':  # secant update from this trial step, accepted or not
                dx = x_new - x
                denom = (dx**2).sum(-1, keepdim=True).clamp_min(1e-12)
                J = J + ((r_new - r - (J @ dx.unsqueeze(-1)).squeeze(-1)) / denom).unsqueeze(-1) * dx.unsqueeze(1)
            x = torch.where(ok[:, None], x_new, x)
            r = torch.where(ok[:, None], r_new, r)
            cost = torch.where(ok, c_new, cost)
            total = torch.where(ok, t_new, total)
            lam = torch.where(ok, (lam * 0.3).clamp_min(1e-9), (lam * 5.0).clamp_max(1e9))
        a = to_action(x)
        if best_a is None:
            best_a, best_c, best_total = a, cost, total
        else:
            ok = total < best_total
            best_a = torch.where(ok[:, None], a, best_a)
            best_c = torch.where(ok, cost, best_c)
            best_total = torch.where(ok, total, best_total)
    return best_a, best_c


def adam_invert(step, s, s1, w, iters=200, lr=0.05, reg=0.0, param='box', target=None, x0=None):
    """Stage I by Adam on the actions of each transition, through one simulator step.

    min ||w * (step(s, a) - s1)||^2 + reg ||a - target||^2, one forward + backward simulator step per iteration.
    Same parametrisation as lm_invert (box: projected on [-1, 1]; tanh: a = tanh(u)); the best iterate per sample is
    kept. Returns actions (n, act_dim) and the residual part (n,).
    """
    tanh = param == 'tanh'
    n, act_dim = s.shape[0], step.spec.act_dim
    tgt = 0.0 if target is None else target
    if x0 is None:
        x = torch.zeros(n, act_dim, device=s.device)
    else:
        x = torch.atanh(x0.clamp(-0.999, 0.999)) if tanh else x0.clamp(-1, 1).clone()
    x.requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    best_a = (torch.tanh(x) if tanh else x).detach().clone()
    best_c = torch.full((n,), float('inf'), device=s.device)
    best_t = torch.full((n,), float('inf'), device=s.device)
    for it in range(iters + 1):
        last = it == iters
        with torch.set_grad_enabled(not last):
            a = torch.tanh(x) if tanh else x
            r = (step(s, a, grad=not last) - s1) * w
            c = (r**2).sum(-1)
            total = c + reg * ((a - tgt) ** 2).sum(-1)
        with torch.no_grad():
            better = total < best_t
            best_t = torch.where(better, total.detach(), best_t)
            best_c = torch.where(better, c.detach(), best_c)
            best_a[better] = a.detach()[better]
        if last:
            break
        opt.zero_grad()
        total.sum().backward()  # a DFlex step recorded with grad must be back-propagated
        opt.step()
        if not tanh:
            with torch.no_grad():
                x.clamp_(-1, 1)
    return best_a, best_c


class ILQRTeacher:
    """Local corrections around the learner's own rollout, by iLQR with finite-difference Jacobians.

    For a visited state x_0, the current policy runs K steps (x_k, u_k = pi(x_k)). The reference is the
    nearest demo point j and the demo states s_{j+k} that follow. The one-step map is linearised along the
    learner's segment by forward differences (forward simulator steps only, no simulator gradients), and a
    backward pass on the tracking cost sum_k ||x_k - s_{j+k}||_Q^2 (terminal weight qf) plus r ||u_k - a_bar_k||^2,
    a trust region around anchored references a_bar_k = mix pi(x_k) + (1 - mix) a_hat_{j+k}, gives feedforward and
    feedback corrections. A line search
    over the step size runs the corrected controller in the simulator; the label is its first action and the
    gate cost its true tracking cost. This is the local-controller step of mirror-descent guided policy search
    (Montgomery and Levine 2016), here with a demo-tracking cost from state-only demonstrations.
    """

    def __init__(self, spec, S, S1, A_hat, lengths, batch, device, counter, cfg):
        self.spec, self.device, self.counter = spec, device, counter
        self.S, self.A_hat, self.lengths = S, A_hat, lengths
        self.N, self.T, self.D = S.shape
        self.M = spec.act_dim
        self.K = int(cfg.horizon)
        self.n = int(batch)
        self.r = float(cfg.get('ilqr_r', 1.0))
        self.qf = float(cfg.get('ilqr_qf', 1.0))
        self.iters = int(cfg.get('ilqr_iters', 1))
        self.alphas = [float(a) for a in cfg.get('ilqr_alphas', [1.0, 0.5, 0.25])]
        # centre of the trust region: mix * policy action + (1 - mix) * the demo's Stage I action (anchor_mix)
        self.mix = float(cfg.get('ilqr_mix', cfg.get('anchor_mix', 0.5)))
        # weight of the intermediate states in the tracking cost (0 = reach, not track: terminal state only, with the
        # phase offset of the terminal reference chosen on the nominal rollout among teacher.phase_offsets)
        self.stage = float(cfg.get('ilqr_stage', 1.0))
        self.offsets = [int(o) for o in cfg.get('phase_offsets', [0])]
        valid = torch.arange(self.T, device=device)[None] < lengths[:, None]
        self.ws = 1.0 / S[valid].std(0).clamp_min(1e-6)
        self.w = self.ws  # the agent's demo_distance (curriculum selection, signals) reads the teacher's metric as .w
        self.Q = torch.diag(self.ws**2)
        ok = torch.arange(self.T, device=device)[None] <= (lengths[:, None] - 1 - self.K - max(0, max(self.offsets)))
        self.ok_flat = ok.reshape(-1)
        self.S_flat = (S * self.ws).reshape(self.N * self.T, self.D)
        self.h_s, self.h_a = 1e-3 / self.ws, 1e-2
        # ilqr_jacobian: fd (forward differences, gradient-free) or autodiff (exact, through the simulator's backward
        # pass, one forward + backward per state coordinate) -- a diagnostic of the finite-difference Jacobians
        self.jac_kind = str(cfg.get('ilqr_jacobian', 'fd'))
        self.sim = OneStep(spec, self.n, device, counter)
        self.policy = None

    def anchor_to(self, policy):
        self.policy = policy  # the corrections are relative to the policy's own actions

    def _step(self, x, u):
        return torch.nan_to_num(self.sim(x, u.clamp(-1, 1), grad=False), nan=1e3)

    def _cost(self, xs, us, us_pi, ref):
        e = ((xs[:, 1:] - ref[:, 1:]) * self.ws) ** 2  # (n, K, D)
        wk = torch.full((self.K,), self.stage, device=self.device)
        wk[-1] = self.qf
        return (e.sum(-1) * wk).sum(-1) + self.r * ((us - us_pi) ** 2).sum((-1, -2))

    def _jacobians(self, x, u):
        if self.jac_kind == 'autodiff':
            rows_s, rows_a = [], []
            for i in range(self.D):
                xg, ug = x.detach().clone().requires_grad_(True), u.detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    yi = self.sim(xg, ug.clamp(-1, 1), grad=True)[:, i]
                    gx, gu = torch.autograd.grad(yi.sum(), (xg, ug), allow_unused=True)
                rows_s.append(torch.zeros_like(x) if gx is None else gx)
                rows_a.append(torch.zeros_like(u) if gu is None else gu)
            return torch.stack(rows_s, 1), torch.stack(rows_a, 1)
        y = self._step(x, u)
        cols = []
        for j in range(self.D):
            xp = x.clone()
            xp[:, j] += self.h_s[j]
            cols.append((self._step(xp, u) - y) / self.h_s[j])
        for j in range(self.M):
            up = u.clone()
            sign = torch.where(u[:, j] + self.h_a > 1, -1.0, 1.0)
            up[:, j] = (u[:, j] + sign * self.h_a).clamp(-1, 1)
            cols.append((self._step(x, up) - y) / (up[:, j] - u[:, j]).unsqueeze(-1))
        J = torch.stack(cols, -1)
        return J[..., : self.D], J[..., self.D :]

    @torch.no_grad()
    def label(self, x):
        """Corrected first actions (batch, act_dim) and the true tracking costs of the corrected rollouts."""
        if self.policy is None:
            raise ValueError('teacher.kind=ilqr needs the policy (anchor_to)')
        x = x.detach()
        n, K, D, M = x.shape[0], self.K, self.D, self.M
        if n != self.n:
            raise ValueError(f'ILQR teacher built for batch {self.n}, got {n}')
        d = torch.cdist(x * self.ws, self.S_flat).masked_fill(~self.ok_flat[None], float('inf'))
        idx = d.argmin(1)
        traj, j = idx // self.T, idx % self.T
        ref = torch.stack([self.S[traj, j + k] for k in range(K + 1)], 1)  # (n, K+1, D)
        # nominal: the policy's closed-loop rollout
        xs = [x]
        us = []
        for _ in range(K):
            u = self.policy(xs[-1]).clamp(-1, 1)
            us.append(u)
            xs.append(self._step(xs[-1], u))
        xs, us = torch.stack(xs, 1), torch.stack(us, 1)
        a_demo = torch.stack([self.A_hat[traj, j + k] for k in range(K)], 1)
        us_pi = self.mix * us + (1 - self.mix) * a_demo  # trust-region centre (anchored references)
        if self.stage == 0 and len(self.offsets) > 1:  # terminal reference: best phase offset for the nominal end state
            cands = torch.stack([self.S[traj, (j + K + o).clamp(0, self.T - 1)] for o in self.offsets], 1)
            best = (((cands - xs[:, K, None]) * self.ws) ** 2).sum(-1).argmin(1)
            ref = ref.clone()
            ref[:, K] = cands[torch.arange(n, device=self.device), best]
        cost = self._cost(xs, us, us_pi, ref)
        eyeM = torch.eye(M, device=self.device)
        for _ in range(self.iters):
            A, B = zip(*[self._jacobians(xs[:, k], us[:, k]) for k in range(K)], strict=True)
            e = (xs - ref) * self.ws**2  # gradient of ||x - ref||_Q^2 / 2
            Vx = self.qf * e[:, K]
            Vxx = (self.qf * self.Q).expand(n, D, D)
            kff, Kfb = [None] * K, [None] * K
            for k in reversed(range(K)):
                Ak, Bk = A[k], B[k]
                lx = self.stage * e[:, k] if k > 0 else torch.zeros_like(e[:, k])
                lxx = self.stage * self.Q if k > 0 else torch.zeros_like(self.Q)
                Qx = lx + (Ak.transpose(1, 2) @ Vx.unsqueeze(-1)).squeeze(-1)
                Qu = (Bk.transpose(1, 2) @ Vx.unsqueeze(-1)).squeeze(-1) + self.r * (us[:, k] - us_pi[:, k])
                Qxx = lxx + Ak.transpose(1, 2) @ Vxx @ Ak
                Quu = self.r * eyeM + Bk.transpose(1, 2) @ Vxx @ Bk
                Qux = Bk.transpose(1, 2) @ Vxx @ Ak
                kk = -torch.linalg.solve(Quu, Qu.unsqueeze(-1)).squeeze(-1)
                KK = -torch.linalg.solve(Quu, Qux)
                Vx = Qx + (KK.transpose(1, 2) @ (Quu @ kk.unsqueeze(-1) + Qu.unsqueeze(-1))).squeeze(-1)
                Vx = Vx + (Qux.transpose(1, 2) @ kk.unsqueeze(-1)).squeeze(-1)
                Vxx = Qxx + KK.transpose(1, 2) @ Quu @ KK + KK.transpose(1, 2) @ Qux + Qux.transpose(1, 2) @ KK
                Vxx = 0.5 * (Vxx + Vxx.transpose(1, 2))
                kff[k], Kfb[k] = kk, KK
            best_xs, best_us, best_c = xs, us, cost
            for alpha in self.alphas:  # line search on the true simulator, per sample
                xn, un = [x], []
                for k in range(K):
                    u = (us[:, k] + alpha * kff[k] + (Kfb[k] @ (xn[-1] - xs[:, k]).unsqueeze(-1)).squeeze(-1)).clamp(-1, 1)
                    un.append(u)
                    xn.append(self._step(xn[-1], u))
                xn, un = torch.stack(xn, 1), torch.stack(un, 1)
                c = self._cost(xn, un, us_pi, ref)
                better = c < best_c
                best_xs = torch.where(better[:, None, None], xn, best_xs)
                best_us = torch.where(better[:, None, None], un, best_us)
                best_c = torch.where(better, c, best_c)
            xs, us, cost = best_xs, best_us, best_c
        return us[:, 0], cost

    def extend(self, *args, **kwargs):
        raise ValueError('teacher.kind=ilqr does not support the bootstrap library')

    def advantage(self, policy):
        raise ValueError('teacher.kind=ilqr does not support gate.advantage')


class TVLQRTeacher:
    """Time-varying LQR funnel around the demonstrations, built once from the Stage I actions.

    Along every demo transition (s_t, a_hat_t) the one-step map is linearised by forward differences,
    A_t = dF/ds and B_t = dF/da (forward simulator steps only, no simulator gradients), and a backward
    Riccati pass with state cost Q = diag(1 / std(s)^2) and action cost R = r I gives gains K_t and
    cost-to-go matrices P_t. A learner state x is labelled from its nearest demo point j:
    a = a_hat_j - K_j (x - s_j), with cost V = (x - s_j)' P_j (x - s_j), a local quadratic estimate of the
    cost of correcting the deviation (not a verified region of attraction). No simulation per label.
    """

    def __init__(self, spec, S, S1, A_hat, lengths, batch, device, counter, cfg):
        self.spec, self.device, self.counter = spec, device, counter
        self.S, self.A_hat, self.lengths = S, A_hat, lengths
        self.N, self.T, self.D = S.shape
        self.M = spec.act_dim
        self.K = 1
        self.anchor_policy = None
        valid = torch.arange(self.T, device=device)[None] < lengths[:, None]
        self.valid = valid
        s = S[valid]
        self.ws = 1.0 / s.std(0).clamp_min(1e-6)
        r = float(cfg.get('lqr_r', 10.0))
        jb = int(cfg.get('lqr_batch', 2000))
        h_s, h_a = 1e-3 / self.ws, 1e-2
        step = OneStep(spec, jb, device, counter)
        a_valid = A_hat[valid]
        jac = []
        with torch.no_grad():
            for c0 in range(0, s.shape[0], jb):
                x, a = s[c0 : c0 + jb], a_valid[c0 : c0 + jb]
                k = x.shape[0]
                if k < jb:
                    x, a = torch.cat([x, x[:1].expand(jb - k, -1)]), torch.cat([a, a[:1].expand(jb - k, -1)])
                y = step(x, a, grad=False)
                cols = []
                for j in range(self.D):
                    xp = x.clone()
                    xp[:, j] += h_s[j]
                    cols.append((step(xp, a, grad=False) - y) / h_s[j])
                for j in range(self.M):
                    ap = a.clone()
                    sign = torch.where(a[:, j] + h_a > 1, -1.0, 1.0)
                    ap[:, j] = (a[:, j] + sign * h_a).clamp(-1, 1)
                    cols.append((step(x, ap, grad=False) - y) / (ap[:, j] - a[:, j]).unsqueeze(-1))
                jac.append(torch.stack(cols, -1)[:k])
        del step
        torch.cuda.empty_cache()
        AB = torch.zeros(self.N, self.T, self.D, self.D + self.M, device=device)
        AB[valid] = torch.cat(jac)
        Q = torch.diag(self.ws**2)
        R = r * torch.eye(self.M, device=device)
        P = Q.expand(self.N, self.D, self.D).clone()
        self.Kg = torch.zeros(self.N, self.T, self.M, self.D, device=device)
        self.P = torch.zeros(self.N, self.T, self.D, self.D, device=device)
        for t in reversed(range(self.T)):
            At, Bt = AB[:, t, :, : self.D], AB[:, t, :, self.D :]
            BtP = Bt.transpose(1, 2) @ P
            Kt = torch.linalg.solve(R + BtP @ Bt, BtP @ At)
            Pn = Q + At.transpose(1, 2) @ P @ (At - Bt @ Kt)
            Pn = 0.5 * (Pn + Pn.transpose(1, 2))
            on = valid[:, t, None, None]
            P = torch.where(on, Pn, Q.expand_as(P))  # demos restart from the terminal cost after their end
            self.Kg[:, t] = torch.where(on, Kt, torch.zeros_like(Kt))
            self.P[:, t] = P
        self.S_flat = (S * self.ws).reshape(self.N * self.T, self.D)
        self.valid_flat = valid.reshape(-1)
        print(f'[MENTOR] TVLQR teacher: {s.shape[0]} linearisations, r = {r}, {counter.total} sim steps so far')

    def anchor_to(self, policy):
        self.anchor_policy = None  # the funnel labels do not use the policy

    @torch.no_grad()
    def label(self, x):
        """Labels a_hat_j - K_j (x - s_j) at the nearest demo point j, and their costs V_j(x)."""
        x = x.detach()
        d = torch.cdist(x * self.ws, self.S_flat)
        d = d.masked_fill(~self.valid_flat[None], float('inf'))
        idx = d.argmin(1)
        traj, j = idx // self.T, idx % self.T
        dx = x - self.S[traj, j]
        a = self.A_hat[traj, j] - (self.Kg[traj, j] @ dx.unsqueeze(-1)).squeeze(-1)
        v = (dx.unsqueeze(1) @ self.P[traj, j] @ dx.unsqueeze(-1)).squeeze(-1).squeeze(-1)
        return a.clamp(-1, 1), v

    def extend(self, *args, **kwargs):
        raise ValueError('teacher.kind=tvlqr does not support the bootstrap library')

    def advantage(self, policy):
        raise ValueError('teacher.kind=tvlqr does not support gate.advantage')


class RejoinTeacher:
    """K-step open-loop plan from a learner state back onto the demonstration manifold.

    cost(a) = min_tau ||w (x_K(a) - s'_{j+K-1+tau})||^2 + lam ||a - a_ref||^2, where (traj, j)
    is a nearest demo window, tau ranges over ``phase_offsets`` and a_ref are the recovered
    demo actions of that window. ``screen``: rank the ``num_windows`` nearest windows by the
    warm-start cost (forward only) and optimise only the best one, otherwise optimise all
    and keep the best.
    """

    def __init__(self, spec, S, S1, A_hat, lengths, batch, device, counter, cfg):
        self.spec, self.device = spec, device
        self.S, self.S1, self.A_hat, self.lengths = S, S1, A_hat, lengths
        self.batch = batch
        self.K = int(cfg.horizon)
        self.m = min(int(cfg.num_windows), S.shape[0])  # one window per demo trajectory
        self.iters = int(cfg.iters)
        self.lr = float(cfg.lr)
        self.lam = float(cfg.action_reg)
        self.adaptive_tol = float(cfg.get('adaptive_tol', 0.0))
        self.adaptive_patience = int(cfg.get('adaptive_patience', 2))
        self.adaptive_min = int(cfg.get('adaptive_min', 2))
        self.iters_used = []  # Adam iterations actually run per labelled batch (reset by the agent each round)
        self.screen = bool(cfg.screen) and self.m > 1
        # Policy anchor (optional): warm-start and regularise the plan towards the current policy's
        # closed-loop actions (mixed with the demo actions by anchor_mix), so that over-actuated
        # bodies get labels consistent with what the policy already does. Set policy via anchor_to().
        self.anchor_mix = float(cfg.get('anchor_mix', 0.0))
        self.anchor_policy = None
        # Optional terms on the planned actions: effort (activation: sum of (a + 1) / 2, i.e. the muscle activations
        # of the SNU convention; l2: sum of a^2) and temporal smoothness sum_k ||u_k - u_{k-1}||^2 within the plan.
        self.effort = float(cfg.get('effort_weight', 0.0))
        self.effort_kind = str(cfg.get('effort_kind', 'activation'))
        if self.effort_kind not in ('activation', 'l2'):
            raise ValueError(f'unknown teacher effort_kind {self.effort_kind!r}')
        self.smooth = float(cfg.get('smooth_weight', 0.0))
        self.offsets = torch.tensor(list(cfg.phase_offsets), device=device)
        # Partial rejoin (rejoin_alpha < 1): the target is the demo window's motion started from the learner's state,
        # s_{j+K} + (1 - alpha) (x - s_j); alpha = 1 rejoins the demo itself, alpha = 0 only copies its motion.
        self.alpha = float(cfg.get('rejoin_alpha', 1.0))
        # cost on every state of the plan (R7 / factorial F1): running_weight x mean over the plan of the squared
        # distance to the demonstration state k steps after the window start; last_weight scales today's last-state
        # term. Defaults (0, 1) are today's cost exactly.
        self.running = float(cfg.get('running_weight', 0.0))
        # teacher.screen_cost (28 Dec M9.1): how the screened window is chosen among the candidates. objective (default):
        # by the plan's own cost at the reference actions (today's behaviour); track: by the mean phase-adjusted state
        # error over the horizon of the reference rollout (the tracking screen), the same for every objective
        self.screen_cost = str(cfg.get('screen_cost', 'objective'))
        if self.screen_cost not in ('objective', 'track'):
            raise ValueError(f'teacher.screen_cost must be objective or track, not {self.screen_cost!r}')
        self.screen_stats = []  # (share of states whose objective screen picks another window, n) per labelled batch
        self.last_weight = float(cfg.get('last_weight', 1.0))
        # teacher.plan_horizon (29 Dec M11.2): optimise only the first plan_horizon steps (1 = a one-step correction
        # towards the next demonstrated state, nearest phase offset) after the window was chosen exactly as with the
        # full horizon K (same candidates, eligibility, K-step screen and reference); 0 = the full horizon K
        self.plan_k = int(cfg.get('plan_horizon', 0) or 0)
        N, T, D = S.shape
        self.N, self.T, self.D = N, T, D
        valid = torch.arange(T, device=device)[None] < lengths[:, None]
        self.w = 1.0 / S[valid].std(0).clamp_min(1e-6)
        # Optional: observation coordinates the teacher ignores when matching windows and in its cost, e.g. a goal
        # pose the actions cannot change (AllegroHand: "45-52"). Comma-separated 'a-b' (or 'a:b') ranges or indices;
        # prefer 'a-b' on command lines: YAML 1.1 reads an unquoted 45:52 as the base-60 number 2752.
        for part in [p for p in str(cfg.get('ignore_dims', '') or '').split(',') if p.strip()]:
            a_, _, b_ = part.strip().replace(':', '-').partition('-')
            self.w[int(a_) : (int(b_) if b_ else int(a_) + 1)] = 0.0
        # Goal-matched mentor (optional): observation coordinates holding the goal, e.g. "3-6" for the absolute drone;
        # windows come only from demos whose goal equals the learner's (within match_tol)
        self.match_dims, self.match_tol = None, float(cfg.get('match_tol', 1e-4))
        spec_ = str(cfg.get('match_dims', '') or '')
        if spec_.strip():
            idx = []
            for part in [p for p in spec_.split(',') if p.strip()]:
                a_, _, b_ = part.strip().replace(':', '-').partition('-')
                idx += list(range(int(a_), int(b_) if b_ else int(a_) + 1))  # 'a-b' = a .. b-1, as ignore_dims
            self.match_dims = torch.tensor(idx, device=device)
        self.S_flat = (S * self.w).reshape(-1, D)
        # Support barrier (optional): penalise planned states outside the per-coordinate range
        # the demos visit (widened by support_margin standard deviations), e.g. a torso too low.
        self.barrier = float(cfg.get('support_barrier', 0.0))
        spread = float(cfg.get('support_margin', 0.5)) / self.w
        self.lo, self.hi = S[valid].min(0).values - spread, S[valid].max(0).values + spread
        # admissible window starts: a full K-step window plus margin for the phase offsets
        t = torch.arange(T, device=device)[None]
        margin = int(self.offsets.max().clamp_min(0).item()) + 2
        self.window_ok = (t >= 3) & (t <= (lengths[:, None] - self.K - margin))
        if not self.window_ok.any():
            raise ValueError(f'demonstrations too short for a rejoin horizon of {self.K}')
        n_plan = batch * self.m
        self.sim_all = self.make_sim(spec, n_plan, device, counter)
        self.sim_one = self.make_sim(spec, batch, device, counter) if self.screen else None
        # Early stop (Joao): after early_stop_after Adam iterations, replay the plan; at the first step k < K where it
        # is back on expert data, optimise only k steps towards the demo state reached there instead of the K-step
        # target. 'state': within early_stop_tau demo steps of any demo state; 'segment': early_stop_m consecutive
        # plan states within early_stop_tau demo steps of consecutive states of one demo. A demo step is the median
        # distance between consecutive demo states (teacher metric). 'off': the K-step teacher.
        self.early = str(cfg.get('early_stop', 'off'))
        # 'window': the plan state at step k is within early_stop_tau demo steps of its own target demo at the same
        # time (s_{j+k} of the screened window, +-1 step); the target is then that demo state (same demo, same phase)
        if self.early not in ('off', 'state', 'segment', 'window'):
            raise ValueError(f"teacher.early_stop must be off, state, segment or window, not {self.early!r}")
        if self.early != 'off' and not self.screen:
            raise ValueError('teacher.early_stop needs teacher.screen')
        self.early_tau = float(cfg.get('early_stop_tau', 2.0))
        self.early_m = int(cfg.get('early_stop_m', 3))
        self.early_after = int(cfg.get('early_stop_after', 1))
        self.early_min = max(1, int(cfg.get('early_stop_min', 1)))  # never stop before this step
        step_ok = valid[:, 1:] & valid[:, :-1]
        self.demo_step = float((((S[:, 1:] - S[:, :-1]) * self.w).norm(dim=-1))[step_ok].median())
        self.early_stats = []  # (share of states stopped early, mean horizon) per labelled batch (reset by the agent)
        self._sims = {batch: self.sim_one} if self.screen else {}
        self._bucket = max(1, batch // 10)
        # per-state horizon (teacher.per_state.candidates, longest first): see label_per_state
        ps = cfg.get('per_state', {}) or {}
        self.ps_ks = sorted({int(k) for k in (ps.get('candidates', []) or [])}, reverse=True)
        self.ps_tau = float(ps.get('tau', 1.0))
        if self.ps_ks:
            if not self.screen or self.early != 'off':
                raise ValueError('teacher.per_state needs teacher.screen and no early_stop')

    def make_sim(self, spec, n, device, counter):
        return OneStep(spec, n, device, counter)

    def extend(self, S_new, S1_new, A_new, max_extra):
        """Append short trajectories [k, L, ...] to the library, padded to its length T.

        Keeps the original demos and at most max_extra added trajectories (oldest dropped first).
        """
        if not hasattr(self, 'n_original'):
            self.n_original = self.N
        k, L = S_new.shape[:2]
        pad = self.T - L
        if pad < 0:
            S_new, S1_new, A_new, L, pad = S_new[:, : self.T], S1_new[:, : self.T], A_new[:, : self.T], self.T, 0
        padf = lambda x: torch.cat([x, x.new_zeros(k, pad, *x.shape[2:])], 1)
        self.S = torch.cat([self.S, padf(S_new)])
        self.S1 = torch.cat([self.S1, padf(S1_new)])
        self.A_hat = torch.cat([self.A_hat, padf(A_new)])
        self.lengths = torch.cat([self.lengths, torch.full((k,), L, device=self.device, dtype=self.lengths.dtype)])
        extra = self.S.shape[0] - self.n_original
        if extra > max_extra:
            keep = torch.cat(
                [
                    torch.arange(self.n_original, device=self.device),
                    torch.arange(self.S.shape[0] - max_extra, self.S.shape[0], device=self.device),
                ]
            )
            self.S, self.S1, self.A_hat, self.lengths = self.S[keep], self.S1[keep], self.A_hat[keep], self.lengths[keep]
        self.N = self.S.shape[0]
        self.S_flat = (self.S * self.w).reshape(-1, self.D)
        t = torch.arange(self.T, device=self.device)[None]
        margin = int(self.offsets.max().clamp_min(0).item()) + 2
        self.window_ok = (t >= 3) & (t <= (self.lengths[:, None] - self.K - margin))

    def windows(self, x):
        d = torch.cdist(x * self.w, self.S_flat).view(-1, self.N, self.T)
        d = d.masked_fill(~self.window_ok[None], float('inf'))
        if self.match_dims is not None:  # goal-matched mentor: only demos whose goal equals the learner's
            g, G = x[:, self.match_dims], self.S[:, 0, self.match_dims]  # a demo's goal is constant along it
            same = (g[:, None] - G[None]).abs().amax(-1) <= self.match_tol  # (n, N)
            # a learner whose goal no demo has keeps the nearest windows over all demos
            same = same | ~same.any(1, keepdim=True)
            d = d.masked_fill(~same[:, :, None], float('inf'))
        dmin, jmin = d.min(-1)
        vals, top = dmin.topk(self.m, dim=1, largest=False)
        if self.match_dims is not None:  # fewer matching demos than windows: repeat the best one
            top = torch.where(torch.isfinite(vals), top, top[:, :1].expand_as(top))
        return top, jmin.gather(1, top)

    def a_ref(self, traj, j):
        return torch.stack([self.A_hat[traj, j + k] for k in range(self.K)], 1)

    def anchor_to(self, policy):
        self.anchor_policy = policy if self.anchor_mix > 0 else None

    @torch.no_grad()
    def anchored(self, sim, x, a_demo):
        """Reference actions: the demo window's, mixed with the policy's K closed-loop actions from x."""
        if self.anchor_policy is None:
            return a_demo
        y, acts = x, []
        for k in range(self.K):
            a = self.anchor_policy(y).clamp(-1, 1)
            acts.append(a)
            if k < self.K - 1:
                y = sim(y, a, grad=False)
        return (1 - self.anchor_mix) * a_demo + self.anchor_mix * torch.stack(acts, 1)

    def rollout(self, sim, x, a, grad, states=False):
        """Final state and the support-barrier penalty accumulated along the plan (its own length, K by default); with
        teacher.running_weight > 0 or states=True also every state of the plan (n, len, D)."""
        keep = self.running > 0 or states
        y, outside, ys = x, 0.0, []
        for k in range(a.shape[1]):
            y = sim(y, a[:, k], grad=grad)
            if keep:
                ys.append(y)
            if self.barrier > 0:
                outside = outside + (((self.lo - y).clamp_min(0) + (y - self.hi).clamp_min(0)) * self.w).pow(2).sum(-1)
        if keep:
            return y, outside, torch.stack(ys, 1)
        return y, outside

    def running_cost(self, ys, traj, j, x=None):
        """Mean over k = 1..len of the squared distance (mentor scaling) of the plan's state x_k to the demonstration
        state k steps after the window start, nearest over the phase offsets (as the last-state target)."""
        n, L = ys.shape[:2]
        k = torch.arange(L, device=self.device)
        idx = j[:, None, None] + k[None, :, None] + self.offsets[None, None]  # S1[t] = state after step t
        idx = torch.minimum(idx.clamp_min(0), (self.lengths[traj] - 1)[:, None, None])
        tgt = self.S1[traj[:, None, None], idx]  # (n, L, offsets, D)
        if self.alpha < 1.0 and torch.is_tensor(x):
            tgt = tgt + (1.0 - self.alpha) * (x - self.S[traj, j])[:, None, None]
        return (((ys[:, :, None] - tgt) * self.w) ** 2).sum(-1).min(-1).values.mean(-1)

    def targets(self, traj, j, x=None):
        """Rejoin targets (n, offsets, D): the demo state K steps after each window start, per phase offset."""
        idx = j[:, None] + self.K - 1 + self.offsets[None]
        idx = torch.minimum(idx.clamp_min(0), (self.lengths[traj] - 1)[:, None])
        target = self.S1[traj[:, None], idx]
        if self.alpha < 1.0 and torch.is_tensor(x):
            target = target + (1.0 - self.alpha) * (x - self.S[traj, j])[:, None]
        return target

    def cost(self, rolled, a, traj, j, a_ref, x=None, target=None):
        """Rejoin cost; `target` (n, D) replaces the window's K-step targets (early stop)."""
        y, outside = rolled[0], rolled[1]
        if target is None:
            target = self.targets(traj, j, x)
            err = (((y[:, None] - target) * self.w) ** 2).sum(-1).min(-1).values
            if self.running > 0:  # cost on every state of the plan (teacher.running_weight), last-state weight apart
                err = self.last_weight * err + self.running * self.running_cost(rolled[2], traj, j, x)
        else:
            err = (((y - target) * self.w) ** 2).sum(-1)
        c = err + self.lam * ((a - a_ref) ** 2).sum((-1, -2)) + self.barrier * outside
        if self.effort > 0:
            e = (a.clamp(-1, 1) + 1) * 0.5 if self.effort_kind == 'activation' else a**2
            c = c + self.effort * e.sum((-1, -2))
        if self.smooth > 0 and a.shape[1] > 1:
            c = c + self.smooth * ((a[:, 1:] - a[:, :-1]) ** 2).sum((-1, -2))
        return c

    def optimise(self, sim, x, traj, j, a_ref, init=None, target=None, iters=None):
        """Adam on the open-loop plan from `init` (default the reference); `iters` overrides teacher.iters."""
        init = a_ref if init is None else init
        iters = self.iters if iters is None else int(iters)
        a = init.clone().requires_grad_(True)
        opt = torch.optim.Adam([a], lr=self.lr)
        best = torch.full((a.shape[0],), float('inf'), device=self.device)
        best_a = init.clone()
        # adaptive stopping (teacher.adaptive_tol > 0): stop the batch once the mean best cost improved by less than
        # adaptive_tol (relative) over the last adaptive_patience iterations, after at least adaptive_min iterations
        tol, patience, min_it = self.adaptive_tol, self.adaptive_patience, self.adaptive_min
        hist, stop = [], False
        for it in range(iters + 1):
            # the last pass is forward-only: a DFlex step recorded with grad=True must be back-propagated (tape leak)
            last = it == iters or stop
            with torch.set_grad_enabled(not last):
                c = self.cost(self.rollout(sim, x, a, grad=not last), a, traj, j, a_ref, x, target)
            with torch.no_grad():
                better = c < best
                best = torch.where(better, c.detach(), best)
                best_a[better] = a.detach()[better].clamp(-1, 1)
                hist.append(best.mean().item())
            if last:
                self.iters_used.append(it)
                break
            if tol > 0 and it >= max(min_it, patience):  # decide now, stop after this update
                stop = hist[-1 - patience] - hist[-1] < tol * hist[-1 - patience]
            opt.zero_grad()
            c.sum().backward()
            opt.step()
            with torch.no_grad():
                a.clamp_(-1, 1)
        return best_a, best

    def label(self, x):
        """Labels (batch, act_dim) and their rejoin costs (batch,) for learner states x."""
        if self.ps_ks:
            return self.label_per_state(x)
        return self._label_fixed(x)

    def label_per_state(self, x):
        """Per-state horizon (Joao: cut K when the plan cannot get back). Plan every state with the longest candidate
        K; states whose plan ends more than per_state_tau demo steps from its target are planned again with the next
        shorter K, and so on; the shortest K keeps whatever it gets. Each pass runs on the remaining states only
        (padded to a multiple of batch / 10, padding simulated and counted). Logged as early_stop_share (share of
        states below the longest K) and early_stop_horizon_mean."""
        x = x.detach()
        n = x.shape[0]
        K0, sims0 = self.K, (self.sim_all, self.sim_one)
        out_u, out_c = None, torch.zeros(n, device=self.device)
        k_used = torch.full((n,), float(self.ps_ks[0]), device=self.device)
        todo = torch.arange(n, device=self.device)
        try:
            for i, K in enumerate(self.ps_ks):
                self.set_horizon(K)
                r = len(todo)
                self.sim_one, size = self._sim(r)
                self.sim_all, _ = self._sim(size * self.m)
                xs = x[todo]
                xp = torch.cat([xs, xs[:1].expand(size - r, -1)]) if size > r else xs
                u, c = self._label_fixed(xp)
                _, plan, traj, jj = self.last_choice
                if out_u is None:
                    out_u = torch.zeros(n, u.shape[-1], device=self.device)
                if i < len(self.ps_ks) - 1:
                    with torch.no_grad():
                        y = xp
                        for k in range(plan.shape[1]):
                            y = self.sim_one(y, plan[:, k], grad=False)
                        d = ((y[:r, None] - self.targets(traj[:r], jj[:r], xs)) * self.w).norm(dim=-1).min(-1).values
                    ok = d / self.demo_step <= self.ps_tau
                else:
                    ok = torch.ones(r, dtype=torch.bool, device=self.device)
                done = todo[ok]
                out_u[done], out_c[done], k_used[done] = u[:r][ok], c[:r][ok], float(K)
                todo = todo[~ok]
                if len(todo) == 0:
                    break
        finally:
            self.sim_all, self.sim_one = sims0
            self.set_horizon(K0)
        self.last_choice = None  # plan_labels / gate.advantage / auto_horizon are refused with per_state
        self.early_stats.append((float((k_used < self.ps_ks[0]).float().mean()), float(k_used.mean())))
        return out_u, out_c

    def _label_fixed(self, x):
        """Labels and rejoin costs with the current horizon K."""
        x = x.detach()
        n, m = x.shape[0], self.m
        top, j = self.windows(x)
        ar = torch.arange(n, device=self.device)
        xr = x[:, None].expand(n, m, self.D).reshape(-1, self.D)
        traj_all, j_all = top.reshape(-1), j.reshape(-1)
        a_ref_all = self.a_ref(traj_all, j_all)
        if self.screen:
            with torch.no_grad():
                rolled = self.rollout(self.sim_all, xr, a_ref_all, grad=False, states=self.screen_cost == 'track')
                c_obj = self.cost(rolled, a_ref_all, traj_all, j_all, a_ref_all, xr)
                if self.screen_cost == 'track':  # the tracking screen for every objective (ties: lowest index)
                    c0 = self.running_cost(rolled[2], traj_all, j_all, xr)
                    alt = c_obj.view(n, m).argmin(1)
                else:
                    c0 = c_obj
            sel = c0.view(n, m).argmin(1)
            if self.screen_cost == 'track':
                self.screen_stats.append(((alt != sel).float().mean().item(), n))
                c0 = c_obj  # the returned cost when iters == 0 stays the plan's own objective
            traj, jj = top[ar, sel], j[ar, sel]
            a_ref = self.a_ref(traj, jj)
            if self.anchor_policy is not None:
                a_ref = self.anchored(self.sim_one, x, a_ref)
            if self.iters == 0:
                return a_ref[:, 0], c0.view(n, m)[ar, sel]
            if self.early != 'off' and self.iters > self.early_after:
                best_a, best = self.label_early_stop(x, traj, jj, a_ref)
                self.last_choice = None  # plan_labels / gate.advantage are refused with early_stop (see the agent)
                return best_a[:, 0], best
            if 0 < self.plan_k < self.K:  # M11.2: a shorter plan after the K-step selection (targets follow self.K)
                K0 = self.K
                self.K = self.plan_k
                try:
                    best_a, best = self.optimise(self.sim_one, x, traj, jj, a_ref[:, : self.plan_k])
                finally:
                    self.K = K0
                self.last_choice = (x, best_a, traj, jj)
                return best_a[:, 0], best
            best_a, best = self.optimise(self.sim_one, x, traj, jj, a_ref)
            self.last_choice = (x, best_a, traj, jj)
            return best_a[:, 0], best
        if self.anchor_policy is not None:
            a_ref_all = self.anchored(self.sim_all, xr, a_ref_all)
        best_a, best = self.optimise(self.sim_all, xr, traj_all, j_all, a_ref_all)
        sel = best.view(n, m).argmin(1)
        plan = best_a.view(n, m, self.K, -1)[ar, sel]
        self.last_choice = (x, plan, top[ar, sel], j[ar, sel])
        return plan[:, 0], best.view(n, m)[ar, sel]

    def _sim(self, n):
        """A one-step simulator for at least n states: batch sizes rounded up to a multiple of batch / 10 and cached;
        the padding rows are simulated and counted like any other."""
        size = -(-n // self._bucket) * self._bucket
        if size not in self._sims:
            self._sims[size] = self.make_sim(self.spec, size, self.device, self.sim_all.counter)
        return self._sims[size], size

    @torch.no_grad()
    def nearest_demo(self, y):
        """Distance (teacher metric), demo index and time of the nearest demo state, for states y (n, D)."""
        valid = torch.arange(self.T, device=self.device)[None] < self.lengths[:, None]
        out = []
        for c in range(0, y.shape[0], 1024):
            d = torch.cdist(y[c : c + 1024] * self.w, self.S_flat).view(-1, self.N, self.T)
            dm, tm = d.masked_fill(~valid[None], float('inf')).min(-1)
            dd, nn = dm.min(-1)
            out.append((dd, nn, tm.gather(1, nn[:, None])[:, 0]))
        return tuple(torch.cat(z) for z in zip(*out))

    def set_horizon(self, K):
        """Change the rejoin horizon; the admissible window starts follow (as in __init__ / extend)."""
        self.K = int(K)
        t = torch.arange(self.T, device=self.device)[None]
        margin = int(self.offsets.max().clamp_min(0).item()) + 2
        self.window_ok = (t >= 3) & (t <= (self.lengths[:, None] - self.K - margin))
        if not self.window_ok.any():
            raise ValueError(f'demonstrations too short for a rejoin horizon of {self.K}')

    def choose_horizon(self, x, candidates, tol=0.0, mode='miss', tau=0.5, q=0.5):
        """Automatic horizon (Joao): label the batch x with every candidate K, replay each chosen plan and measure the
        median distance of its end state to the window's target, in demo steps (the miss). Keep the largest K whose
        miss is within (1 + tol) of the smallest. Uses states and the simulator only; every step is counted.
        Returns the chosen K and the miss per candidate."""
        miss, share = {}, {}
        for K in sorted(candidates):
            self.set_horizon(K)
            self.label(x)
            _, plan, traj, jj = self.last_choice
            sim, size = self._sim(x.shape[0])
            with torch.no_grad():
                pad = size - x.shape[0]
                y = torch.cat([x, x[:1].expand(pad, -1)]) if pad else x
                p = torch.cat([plan, plan[:1].expand(pad, -1, -1)]) if pad else plan
                for k in range(p.shape[1]):
                    y = sim(y, p[:, k], grad=False)
                y = y[: x.shape[0]]
                d = ((y[:, None] - self.targets(traj, jj, x)) * self.w).norm(dim=-1).min(-1).values
            miss[K] = float(d.median()) / self.demo_step
            share[K] = float((d / self.demo_step <= tau).float().mean())
        if mode == 'share':  # longest K whose plans bring at least a share q of the states within tau demo steps
            ok = [k for k, v in share.items() if v >= q]
            K = max(ok) if ok else min(share)
        else:
            best = min(miss.values())
            K = max(k for k, v in miss.items() if v <= (1.0 + tol) * best)
        self.set_horizon(K)
        self.last_share = share
        return K, miss

    @torch.no_grad()
    def early_stop_points(self, x, plan, traj=None, jj=None):
        """First step k in early_stop_min .. K - 1 at which the replayed plan is back on expert data (0 = none),
        and the demo state reached there (n, D)."""
        n, K, D = x.shape[0], plan.shape[1], self.D
        ys, y = [], x
        for k in range(K):
            y = self.sim_one(y, plan[:, k], grad=False)
            ys.append(y)
        Y = torch.stack(ys, 1)  # states after steps 1 .. K
        tau = self.early_tau * self.demo_step
        ar = torch.arange(n, device=self.device)
        if self.early == 'window':  # own target demo, same time: S1[traj, j + k - 1] = s_{j+k}, within +-1 step
            last = (self.lengths[traj] - 1)[:, None]
            base = jj[:, None] + torch.arange(K, device=self.device)[None]  # step k (1-based) -> index j + k - 1
            best_d, best_i = None, None
            for off in (-1, 0, 1):
                i = (base + off).clamp(min=0).minimum(last)
                d = ((Y - self.S1[traj[:, None], i]) * self.w).norm(dim=-1)
                if best_d is None:
                    best_d, best_i = d, i
                else:
                    better = d < best_d
                    best_d, best_i = torch.where(better, d, best_d), torch.where(better, i, best_i)
            hit = best_d <= tau
            hit[:, : self.early_min - 1] = False
            hit[:, K - 1 :] = False
            k_stop = torch.where(hit.any(1), hit.float().argmax(1) + 1, torch.zeros(n, dtype=torch.long, device=self.device))
            at = (k_stop - 1).clamp_min(0)
            return k_stop, self.S1[traj, best_i[ar, at]]
        dist, nn, tt = (z.view(n, K) for z in self.nearest_demo(Y.reshape(-1, D)))
        hit = dist <= tau
        if self.early == 'segment':  # m consecutive plan states follow one demo from the matched state on
            m = self.early_m
            seg = torch.zeros_like(hit)
            for k in range(K - m + 1):
                ok = hit[:, k].clone()
                for t in range(1, m):
                    idx = tt[:, k] + t
                    ok &= idx < self.lengths[nn[:, k]]
                    s = self.S[nn[:, k], idx.clamp(max=self.T - 1)]
                    ok &= ((Y[:, k + t] - s) * self.w).norm(dim=-1) <= tau
                seg[:, k] = ok
            hit = seg
        hit[:, : self.early_min - 1] = False
        hit[:, K - 1 :] = False  # stopping at K saves nothing
        k_stop = torch.where(hit.any(1), hit.float().argmax(1) + 1, torch.zeros(n, dtype=torch.long, device=self.device))
        at = (k_stop - 1).clamp_min(0)
        return k_stop, self.S[nn[ar, at], tt[ar, at]]

    def label_early_stop(self, x, traj, jj, a_ref):
        """early_stop_after Adam iterations on the K-step plan, then per state: optimise only up to the first step
        where the plan is back on expert data (towards the demo state reached there), else the K-step plan as usual
        (continued from the same iterate). States grouped by horizon; the iteration budget is teacher.iters overall."""
        n, K = x.shape[0], self.K
        plan1, _ = self.optimise(self.sim_one, x, traj, jj, a_ref, iters=self.early_after)
        k_stop, target = self.early_stop_points(x, plan1, traj, jj)
        best_a, best = plan1.clone(), torch.zeros(n, device=self.device)
        rest = self.iters - self.early_after
        for h in k_stop.unique().tolist():
            idx = (k_stop == h).nonzero().flatten()
            hh = K if h == 0 else h
            sim, size = self._sim(len(idx))
            pad = torch.cat([idx, idx[:1].expand(size - len(idx))])
            a_g, c_g = self.optimise(sim, x[pad], traj[pad], jj[pad], a_ref[pad, :hh], init=plan1[pad, :hh],
                                     target=None if h == 0 else target[pad], iters=rest)
            best_a[idx, :hh], best[idx] = a_g[: len(idx)], c_g[: len(idx)]
        stopped = k_stop > 0
        self.early_stats.append((float(stopped.float().mean()), float(torch.where(stopped, k_stop, K).float().mean())))
        return best_a, best

    def terminal_error(self, y, traj, j, x=None):
        return (((y[:, None] - self.targets(traj, j, x)) * self.w) ** 2).sum(-1).min(-1).values

    @torch.no_grad()
    def advantage(self, policy):
        """Rejoin errors of the teacher's plan and of the policy after K steps.

        From the states and windows of the last label() call; the policy runs closed loop. The
        teacher helps where its error is lower.
        """
        x, plan, traj, j = self.last_choice
        if getattr(self, 'sim_eval', None) is None:
            self.sim_eval = (
                self.sim_one if self.sim_one is not None else OneStep(self.spec, self.batch, self.device, self.sim_all.counter)
            )
        y_t, y_p = x, x
        for k in range(self.K):
            y_t = self.sim_eval(y_t, plan[:, k], grad=False)
            y_p = self.sim_eval(y_p, policy(y_p), grad=False)
        return self.terminal_error(y_t, traj, j, x), self.terminal_error(y_p, traj, j, x)


class SampleTeacher(RejoinTeacher):
    """Gradient-free rejoin teacher: random search on the same open-loop plan the Adam teacher optimises.

    Same windows, screening, anchored references a_ref (warm start) and rejoin cost as RejoinTeacher. Instead of
    Adam steps, sample_n open-loop sequences are rolled out per round: the anchored references themselves, the
    window's demo actions, and a_best + sigma eps, eps ~ N(0, I), with a_best the best sequence so far; sample_iters
    rounds. Each is scored by the rejoin cost (regulariser towards a_ref, as for Adam); the label is the first action
    of the best one. Forward simulator steps only, and the warm-start label (iters = 0) is always a candidate.
    """

    def __init__(self, spec, S, S1, A_hat, lengths, batch, device, counter, cfg):
        super().__init__(spec, S, S1, A_hat, lengths, batch, device, counter, cfg)
        self.P = int(cfg.get('sample_n', 8))
        self.sigma = float(cfg.get('sample_noise', 0.3))
        self.sample_iters = int(cfg.get('sample_iters', 1))
        # sample_mode: best (keep the best sequence, re-sample around it) or cem (re-sample around the mean of the
        # best quarter, with its spread); sample_u0_iters > 0 then refines the first action alone (CEM, 32 samples,
        # noise sample_u0_noise) with the rest of the plan fixed, so the cost measures the label itself
        self.sample_mode = str(cfg.get('sample_mode', 'best'))
        self.u0_iters = int(cfg.get('sample_u0_iters', 0))
        self.u0_noise = float(cfg.get('sample_u0_noise', 0.2))
        self.sim_sample = self.sim_one if self.sim_one is not None else self.make_sim(spec, batch, device, counter)

    @torch.no_grad()
    def label(self, x):
        x = x.detach()
        n, m = x.shape[0], self.m
        top, j = self.windows(x)
        ar = torch.arange(n, device=self.device)
        if m > 1:  # screening: forward-only warm-start cost of each window
            xr = x[:, None].expand(n, m, self.D).reshape(-1, self.D)
            traj_all, j_all = top.reshape(-1), j.reshape(-1)
            a_all = self.a_ref(traj_all, j_all)
            c0 = self.cost(self.rollout(self.sim_all, xr, a_all, grad=False), a_all, traj_all, j_all, a_all, xr)
            sel = c0.view(n, m).argmin(1)
            traj, jj = top[ar, sel], j[ar, sel]
        else:
            traj, jj = top[:, 0], j[:, 0]
        a_demo = self.a_ref(traj, jj)
        a_ref = self.anchored(self.sim_sample, x, a_demo) if self.anchor_policy is not None else a_demo
        def cost(a):
            return self.cost(self.rollout(self.sim_sample, x, a, grad=False), a, traj, jj, a_ref, x)

        best_a, best_c = a_ref, cost(a_ref)
        c_demo = cost(a_demo)
        better = c_demo < best_c
        best_a, best_c = torch.where(better[:, None, None], a_demo, best_a), torch.where(better, c_demo, best_c)
        mean, std = best_a.clone(), torch.full_like(best_a, self.sigma)
        for _ in range(self.sample_iters):
            centre = best_a if self.sample_mode == 'best' else mean
            cands = torch.stack([(centre + std * torch.randn_like(centre)).clamp(-1, 1) for _ in range(self.P)], 1)
            cs = torch.stack([cost(cands[:, i]) for i in range(self.P)], 1)
            b = cs.argmin(1)
            better = cs[ar, b] < best_c
            best_a = torch.where(better[:, None, None], cands[ar, b], best_a)
            best_c = torch.where(better, cs[ar, b], best_c)
            if self.sample_mode == 'cem':
                top = cs.topk(max(1, self.P // 4), dim=1, largest=False).indices
                elite = cands[ar[:, None], top]
                mean, std = elite.mean(1), elite.std(1).clamp_min(0.01)
        if self.sample_mode == 'cem':  # the elite mean if it beats the best single sample
            c_mean = cost(mean)
            better = c_mean < best_c
            best_a, best_c = torch.where(better[:, None, None], mean, best_a), torch.where(better, c_mean, best_c)
        if self.u0_iters > 0:  # first action alone, rest of the plan fixed
            m0, s0 = best_a[:, 0].clone(), torch.full_like(best_a[:, 0], self.u0_noise)
            for _ in range(self.u0_iters):
                U = torch.stack([(m0 + s0 * torch.randn_like(m0)).clamp(-1, 1) for _ in range(32)], 1)
                cs = []
                for i in range(32):
                    a = best_a.clone()
                    a[:, 0] = U[:, i]
                    cs.append(cost(a))
                cs = torch.stack(cs, 1)
                el = U[ar[:, None], cs.topk(8, dim=1, largest=False).indices]
                m0, s0 = el.mean(1), el.std(1).clamp_min(0.01)
            a = best_a.clone()
            a[:, 0] = m0
            c = cost(a)
            better = c < best_c
            best_a, best_c = torch.where(better[:, None, None], a, best_a), torch.where(better, c, best_c)
        self.last_choice = (x, best_a, traj, jj)
        return best_a[:, 0], best_c


class MENTOR(Agent):
    r"""MENTOR: Mimicking Expert states by iNverting the simulaTOR (see module docstring)."""

    # agent_steps is the total of simulator steps of every phase (learner rollouts + PhaseCounters), so that the
    # shared protocol (eval curve, budget.json, scores.json) and the tables count MENTOR's steps as the protocol asks.
    # The learner's own rollout steps are kept in learner_steps.
    @property
    def agent_steps(self):
        counters = self.__dict__.get('counters')
        return self.learner_steps + (int(counters.total) if counters is not None else 0)

    @agent_steps.setter
    def agent_steps(self, value):
        counters = self.__dict__.get('counters')
        self.learner_steps = int(value) - (int(counters.total) if counters is not None else 0)

    def __init__(self, full_cfg, **kwargs):
        self.network_config = full_cfg.agent.network
        self.mentor_config = cfg = full_cfg.agent.mentor
        self.num_actors = int(cfg.num_actors)
        self.learner_steps = 0
        super().__init__(full_cfg, **kwargs)
        if self.resume_ckpt:  # the generic resume (mineral/common/resume.py) is not checked on MENTOR's state yet
            raise ValueError('MENTOR does not support agent.resume_ckpt yet: do not launch it with --resumable')
        if self.normalize_input:
            raise ValueError('MENTOR standardises inputs with the demo statistics; set network.normalize_input=False')

        self.seed = int(full_cfg.seed)
        self.env_name = full_cfg.task.env.env_name
        if str(full_cfg.task.name) == 'Rewarped':  # full-state mode: plans start from saved simulator states
            from .mentor_rewarped import RewarpedSpec

            self.spec = RewarpedSpec(
                full_cfg, cfg.get('obs_keys', 'joint_q|com_q'), str(cfg.get('stage1', 'joint_velocity')), self.device
            )
        else:
            self.spec = get_spec(self.env_name)
            if hasattr(self.spec, 'set_task'):  # envs the agent builds itself (eval, library) use the task's settings
                self.spec.set_task(full_cfg.task.env)
        self.full_state = bool(getattr(self.spec, 'full_state', False))
        self.state_bank = None
        self.counters = PhaseCounters()  # simulator transitions per phase (each step call adds its batch size)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(self.seed)

        # --- Demonstrations (state only) ---
        demo_cfg = {k: v for k, v in dict(cfg.demos).items() if k != 'stage1_path'}
        demos = get_demos(self.device, **demo_cfg)
        stored_actions = demos.pop('act')  # never read (state-only imitation), except by the flagged audit below
        self.expert_return = float(demos['expert_return'])
        D = self.spec.obs_dim
        obs, next_obs = demos['obs'], demos['next_obs']
        if self.full_state:  # selected observation keys, flattened per step
            N_, T_ = demos['done'].shape[:2]
            ks = self.spec.key_slices
            self.S = torch.cat([obs[k].reshape(N_, T_, -1)[..., ks[k]] for k in self.spec.obs_keys], -1).float().contiguous()
            self.S1 = torch.cat([next_obs[k].reshape(N_, T_, -1)[..., ks[k]] for k in self.spec.obs_keys], -1)
            self.S1 = self.S1.float().contiguous()
        else:
            obs = obs['obs'] if isinstance(obs, dict) else obs
            next_obs = next_obs['obs'] if isinstance(next_obs, dict) else next_obs
            self.S = obs[..., :D].float().contiguous()
            self.S1 = next_obs[..., :D].float().contiguous()
        self.lengths = self._lengths(demos['done'])
        # End each demo at its first non-finite step (e.g. the SNU simulator goes NaN at the terminal step of a fall);
        # Rewarped zeroes the observations of envs that went NaN instead. One NaN target would otherwise reach the
        # residual weights below and every Stage I residual.
        bad = ~torch.isfinite(self.S).all(-1) | ~torch.isfinite(self.S1).all(-1)
        if self.full_state:
            bad |= (self.S.abs().sum(-1) == 0) | (self.S1.abs().sum(-1) == 0)
        valid_before = torch.arange(bad.shape[1], device=bad.device)[None] < self.lengths[:, None]
        n_cut = 0
        for i in range(bad.shape[0]):
            idx = (bad[i] & valid_before[i]).nonzero(as_tuple=True)[0]
            if len(idx) > 0:
                self.lengths[i] = min(int(self.lengths[i]), int(idx[0]))
                n_cut += 1
        if n_cut:
            print(f'[MENTOR] {n_cut} demonstrations cut at their first non-finite or zeroed step')
        self.S, self.S1 = torch.nan_to_num(self.S), torch.nan_to_num(self.S1)  # beyond the cut, never used
        # AUDIT ONLY (invert.audit_true_actions): replace the recovered actions by the stored expert actions, to
        # measure what action recovery costs. This reads demonstrator actions: never use it for reported results.
        # True / 'both': the Stage I labels and the teacher's reference actions; 'labels' or 'teacher': only one of them.
        self.audit_actions, self.audit_mode = None, None
        mode = cfg.invert.get('audit_true_actions', False)
        mode = 'both' if mode is True else (None if mode in (False, None, 'none') else str(mode))
        if mode is not None:
            if mode not in ('both', 'labels', 'teacher'):
                raise ValueError(f'unknown invert.audit_true_actions {mode!r}')
            self.audit_actions, self.audit_mode = stored_actions[..., : self.spec.act_dim].float().clamp(-1, 1).contiguous(), mode
            print(f'[MENTOR] AUDIT ({mode}): using the STORED EXPERT ACTIONS (diagnostic run, not state-only)')
        del stored_actions
        T = self.S.shape[1]
        self.valid = torch.arange(T, device=self.device)[None] < self.lengths[:, None]
        S_valid = self.S[self.valid]
        # Stage I inputs. demos.stage1_path (DIAGNOSTIC, 27 Dec P1): Stage I inverts the transitions of another file of
        # the same episodes (same shapes and lengths; e.g. clean vs noisy states) while everything downstream (reference
        # selection, teacher targets, resets, replay) uses demos.path. w_step (the Stage I residual weights) is used by
        # Stage I only, so it is taken from the Stage I file.
        self.S_stage1, self.S1_stage1 = self.S, self.S1
        st1 = cfg.demos.get('stage1_path', None)
        if st1:
            d1 = get_demos(self.device, **{**demo_cfg, 'path': st1})
            o1, n1 = d1['obs'], d1['next_obs']
            o1 = o1['obs'] if isinstance(o1, dict) else o1
            n1 = n1['obs'] if isinstance(n1, dict) else n1
            S_a, S1_a = o1[..., :D].float().contiguous(), n1[..., :D].float().contiguous()
            if S_a.shape != self.S.shape or bool((self._lengths(d1['done']) < self.lengths).any()):
                raise ValueError(f'demos.stage1_path {st1}: shapes or lengths differ from demos.path')
            if not (torch.isfinite(S_a[self.valid]).all() and torch.isfinite(S1_a[self.valid]).all()):
                raise ValueError(f'demos.stage1_path {st1}: non-finite states within the valid steps')
            self.S_stage1, self.S1_stage1 = torch.nan_to_num(S_a), torch.nan_to_num(S1_a)
            print(f'[MENTOR] DIAGNOSTIC: Stage I inverts {st1}; downstream uses {cfg.demos.path}')
        self.w_step = 1.0 / (self.S1_stage1[self.valid] - self.S_stage1[self.valid]).std(0).clamp_min(1e-8)
        self.w_state = 1.0 / S_valid.std(0).clamp_min(1e-6)  # state spread, for distances between dataset states

        # --- Policy ---
        units = tuple(self.network_config.get('units', [256, 256]))
        n_syn = int(cfg.get('synergies', {}).get('dims', 0))
        self.policy = MentorPolicy(
            D,
            n_syn or self.spec.act_dim,
            S_valid.mean(0),
            S_valid.std(0).clamp_min(1e-6),
            units,
            squash=str(self.network_config.get('squash', 'tanh')),
        )
        self.policy = self.policy.to(self.device)
        print(self.policy, '\n')

        # --- State ---
        self.A_hat = None
        self.data_s = None
        self.data_a = None
        self.teacher = None
        self.round = 0
        self.stage1_steps = 0
        self.t_start = None
        self.wall_offset = 0.0
        self.obs = None

    # ---- helpers ----
    def _lengths(self, done):
        lengths = torch.full((done.shape[0],), done.shape[1], device=self.device, dtype=torch.long)
        for i in range(done.shape[0]):
            idx = (done[i] == 1).nonzero(as_tuple=True)[0]
            if len(idx) > 0:
                lengths[i] = idx[0] + 1
        return lengths

    def _state_obs(self, obs):
        if self.full_state:
            return self.spec.obs_vec(obs)
        obs = obs['obs'] if isinstance(obs, dict) else obs
        return obs[:, : self.spec.obs_dim]

    def _wall(self):
        return self.wall_offset + (time.time() - self.t_start if self.t_start is not None else 0.0)

    def _sim_stats(self):
        learner = int(self.learner_steps)
        return {
            'sim_steps/learner': learner,
            'sim_steps/stage1': int(self.counters['stage1'].total),
            **{f'sim_steps/{p}_{k}': int(getattr(c, k)) for p, c in self.counters.phases.items() for k in ('fwd', 'fwdbwd')},
            'sim_steps/total': learner + int(self.counters.total),
        }

    def env_action(self, a):
        """Policy/teacher action → the env's action (decodes synergies when they are on)."""
        return self.spec.decode(a) if isinstance(self.spec, SynergySpec) else a

    def use_synergies(self, mean, basis, scale):
        self.spec_base = getattr(self, 'spec_base', self.spec)
        self.spec = SynergySpec(self.spec_base, mean, basis, scale)

    def fit_synergies(self):
        """PCA of the recovered actions; switch the teacher, labels and policy to synergy space."""
        d = int(self.mentor_config.synergies.dims)
        A = self.A_hat[self.valid]
        mean = A.mean(0)
        U, S, V = torch.linalg.svd(A - mean, full_matrices=False)
        basis = V[:d].T  # (act_dim, d)
        scale = 3.0 * (S[:d] / (A.shape[0] - 1) ** 0.5)  # 3 std per component
        explained = float((S[:d] ** 2).sum() / (S**2).sum())
        self.use_synergies(mean, basis, scale)
        z = torch.zeros(*self.A_hat.shape[:2], d, device=self.device)
        z[self.valid] = self.spec.encode(A)
        self.A_hat = self.A_labels = z
        print(f'[MENTOR] synergies: {d} of {A.shape[1]} dims, explained variance {explained:.3f}')
        return {'synergies/explained_variance': explained}

    def get_actions(self, obs, sample: bool = False):
        return self.env_action(self.policy(self._state_obs(obs)))

    def protocol_act(self, obs, sample=False, t=None):
        # the policy is deterministic: the stochastic protocol score (scores_stochastic.json) is the same policy
        return self.env_action(self.policy(self._state_obs(obs)))

    # ---- Stage I ----
    def invert(self):
        cfg = self.mentor_config.invert
        s, s1 = self.S_stage1[self.valid], self.S1_stage1[self.valid]  # = S, S1 unless demos.stage1_path
        n = s.shape[0]
        if self.full_state and self.spec.stage1 != 'invert':  # actions read off the observations, no simulation
            t0 = time.time()
            A_hat = torch.zeros(*self.S.shape[:2], self.spec.act_dim, device=self.device)
            A_hat[self.valid] = self.spec.recover_actions(s, s1)
            self.A_hat = self.A_labels = A_hat
            self.stage1_steps = 0
            print(f'[MENTOR] Stage I ({self.spec.stage1}): {n} transitions, no simulation')
            return {'stage1/sim_steps': 0, 'stage1/time': time.time() - t0}
        t0 = time.time()
        a_flat, cost = self._lm_solve(s, s1, int(cfg.iters), int(cfg.get('refresh', 0)))
        mu, sweeps = float(cfg.get('smooth', 0.0)), int(cfg.get('smooth_sweeps', 0))
        for _ in range(sweeps if mu > 0 else 0):  # couple neighbouring transitions: + mu ||a_t - mean(a_t-1, a_t+1)||^2
            target, reg = self._stage1_target(a_flat)
            a_flat, cost = self._lm_solve(
                s, s1, int(cfg.get('sweep_iters', 10)), int(cfg.get('refresh', 0)), target=target, x0=a_flat, reg=reg
            )
        self.stage1_steps = self.counters['stage1'].total
        A_hat = torch.zeros(*self.S.shape[:2], self.spec.act_dim, device=self.device)
        A_hat[self.valid] = a_flat
        self.A_hat = self.A_labels = A_hat  # teacher reference actions and Stage I labels
        if self.audit_actions is not None:
            A_true = torch.zeros_like(A_hat)
            A_true[self.valid] = self.audit_actions[self.valid]
            print(f'[MENTOR] AUDIT: rms(recovered - stored) = {((a_flat - A_true[self.valid]) ** 2).mean().sqrt().item():.3f}')
            if self.audit_mode in ('both', 'teacher'):
                self.A_hat = A_true
            if self.audit_mode in ('both', 'labels'):
                self.A_labels = A_true
        rel = cost.sqrt() / ((s1 - s) * self.w_step).norm(dim=-1).clamp_min(1e-9)
        q = torch.quantile(rel, torch.tensor([0.5, 0.95, 0.99], device=self.device))
        stats = {
            'stage1/rel_residual_q50': q[0].item(),
            'stage1/rel_residual_q95': q[1].item(),
            'stage1/rel_residual_q99': q[2].item(),
            'stage1/frac_rel_residual_gt_1e-2': (rel > 1e-2).float().mean().item(),
            'stage1/sim_steps': int(self.stage1_steps),
            'stage1/time': time.time() - t0,
        }
        print(
            f'[MENTOR] Stage I: {n} transitions, {self.stage1_steps} sim steps, {stats["stage1/time"]:.0f}s, rel residual q50/95/99 {q.tolist()}'
        )
        return stats

    def _lm_solve(self, s, s1, iters, refresh, target=None, x0=None, reg=None, phase='stage1'):
        """Stage I Levenberg-Marquardt over all (s, s1) pairs in fixed-size batches; returns actions and residuals."""
        cfg = self.mentor_config.invert
        counter = self.counters[phase]
        batch = int(cfg.batch)
        if self.full_state:  # Levenberg-Marquardt through Rewarped via the adapter's observation-to-state map
            step = self.spec.make_obs_step(batch, self.device, counter)
        else:
            step = OneStep(self.spec, batch, self.device, counter)
        acts, costs = [], []
        n = s.shape[0]
        for c0 in range(0, n, batch):
            parts = [s[c0 : c0 + batch], s1[c0 : c0 + batch]]
            parts += [None if v is None else v[c0 : c0 + batch] for v in (target, x0)]
            k = parts[0].shape[0]
            if k < batch:  # OneStep has a fixed batch: pad with copies of the first row
                parts = [None if v is None else torch.cat([v, v[:1].expand(batch - k, -1)]) for v in parts]
            x, y, tg, w0 = parts
            if str(cfg.get('method', 'lm')) == 'adam':
                a, c = adam_invert(
                    step,
                    x,
                    y,
                    self.w_step,
                    iters=iters,
                    lr=float(cfg.get('adam_lr', 0.05)),
                    reg=float(cfg.get('reg', 0.0)) if reg is None else reg,
                    param=str(cfg.get('param', 'box')),
                    target=tg,
                    x0=w0,
                )
                acts.append(a[:k])
                costs.append(c[:k])
                continue
            a, c = lm_invert(
                step,
                x,
                y,
                self.w_step,
                iters=iters,
                starts=int(cfg.starts) if w0 is None else 1,
                reg=float(cfg.get('reg', 0.0)) if reg is None else reg,
                param=str(cfg.get('param', 'box')),
                generator=self.generator,
                jacobian=str(cfg.get('jacobian', 'fd')),
                refresh=refresh,
                reg_kind=str(cfg.get('reg_kind', 'l2')),
                target=tg,
                x0=w0,
                h=float(cfg.get('fd_step', 1e-2)),
                refresh_jacobian=str(cfg.get('refresh_jacobian', 'fd')),
            )
            acts.append(a[:k])
            costs.append(c[:k])
        del step
        torch.cuda.empty_cache()
        return torch.cat(acts), torch.cat(costs)

    def _stage1_target(self, a_flat, prior=None):
        """Target and total weight (reg + smooth) of the Stage I action term for the coupled solves.

        target = (reg * prior + smooth * neighbour mean) / (reg + smooth), prior = 0 or the policy's actions; the
        neighbour mean is over the adjacent transitions of the same demo.
        """
        cfg = self.mentor_config.invert
        reg, mu = float(cfg.get('reg', 0.0)), float(cfg.get('smooth', 0.0))
        tgt = torch.zeros_like(a_flat) if prior is None else prior.clone()
        if mu > 0:
            A = torch.zeros(*self.S.shape[:2], a_flat.shape[-1], device=self.device)
            A[self.valid] = a_flat
            v = self.valid.float().unsqueeze(-1)
            tot = torch.zeros_like(A)
            cnt = torch.zeros_like(v)
            tot[:, 1:] += A[:, :-1] * v[:, :-1]
            cnt[:, 1:] += v[:, :-1]
            tot[:, :-1] += A[:, 1:] * v[:, 1:]
            cnt[:, :-1] += v[:, 1:]
            nbr = (tot / cnt.clamp_min(1))[self.valid]
            tgt = (reg * tgt + mu * nbr) / max(reg + mu, 1e-12)
        return tgt, reg + mu

    @torch.no_grad()
    def relabel_stage1(self):
        """Re-solve the Stage I labels with the policy as prior, reg ||a - pi(s_t)||^2 (+ smoothness).

        Warm-started from the current labels. On an over-actuated body this changes only the part of each label that
        the next state does not determine, towards a pattern the policy already represents. Updates the dataset's
        Stage I pairs and the teacher's reference actions in place.
        """
        cfg = self.mentor_config.invert
        if self.full_state and self.spec.stage1 != 'invert':
            raise ValueError('invert.policy_prior needs a Levenberg-Marquardt Stage I (stage1=invert)')
        if self.audit_actions is not None or int(self.mentor_config.get('synergies', {}).get('dims', 0)) > 0:
            raise ValueError('invert.policy_prior is incompatible with the action audit and with synergies')
        s, s1 = self.S_stage1[self.valid], self.S1_stage1[self.valid]
        t0 = time.time()
        self.policy.eval()
        prior = torch.cat([self.policy(s[i : i + 65536]).clamp(-1, 1) for i in range(0, s.shape[0], 65536)])
        a_old = self.A_labels[self.valid]
        target, reg = self._stage1_target(a_old, prior=prior)
        a_new, cost = self._lm_solve(
            s, s1, int(cfg.get('relabel_iters', 10)), int(cfg.get('refresh', 0)), target=target, x0=a_old, reg=reg,
            phase='relabel',
        )
        self.A_labels[self.valid] = a_new  # A_hat is the same tensor (the teacher's reference actions)
        self.data_a[: a_new.shape[0]] = a_new  # the Stage I pairs come first in the dataset
        rel = cost.sqrt() / ((s1 - s) * self.w_step).norm(dim=-1).clamp_min(1e-9)
        stats = {
            'stage1/relabel_change_rms': ((a_new - a_old) ** 2).mean().sqrt().item(),
            'stage1/relabel_policy_gap_rms': ((a_new - prior) ** 2).mean().sqrt().item(),
            'stage1/relabel_rel_residual_q50': rel.median().item(),
            'stage1/relabel_sim_steps': int(self.counters['relabel'].total),  # cumulative over all relabels
            'stage1/relabel_time': time.time() - t0,
        }
        print(
            f"[MENTOR] Stage I relabel (policy prior): change rms {stats['stage1/relabel_change_rms']:.3f}, "
            f"label-policy gap rms {stats['stage1/relabel_policy_gap_rms']:.3f}, residual q50 {rel.median().item():.2e}"
        )
        return stats

    # ---- Stage III ----
    @torch.no_grad()
    def sync_jacobians(self, h=1e-2, batch=1000):
        """Weighted action Jacobians W df/da at every dataset (state, label) pair not covered yet.

        Forward differences through one simulator step (act_dim + 1 forward steps per sample),
        with W = 1/std(s' - s) as in Stage I. Used by the effect-space fit loss.
        """
        n_have = 0 if getattr(self, 'data_J', None) is None else self.data_J.shape[0]
        n_all = self.data_s.shape[0]
        if n_have >= n_all:
            return
        if getattr(self, 'jac_step', None) is None:
            self.jac_step = OneStep(self.spec, batch, self.device, self.counters['jacobian'])
        out = []
        for c0 in range(n_have, n_all, batch):
            s = self.data_s[c0 : c0 + batch]
            a = self.data_a[c0 : c0 + batch].clamp(-1, 1)
            k = s.shape[0]
            if k < batch:
                s = torch.cat([s, s[:1].expand(batch - k, -1)])
                a = torch.cat([a, a[:1].expand(batch - k, -1)])
            y = self.jac_step(s, a, grad=False)
            cols = []
            for j in range(self.spec.act_dim):
                ap = a.clone()
                sign = torch.where(a[:, j] + h > 1, -1.0, 1.0)
                ap[:, j] = (a[:, j] + sign * h).clamp(-1, 1)
                da = (ap[:, j] - a[:, j]).unsqueeze(-1)
                cols.append((self.jac_step(s, ap, grad=False) - y) * self.w_step / da)
            out.append(torch.stack(cols, -1)[:k])
        new = torch.cat(out)
        self.data_J = new if n_have == 0 else torch.cat([self.data_J, new])

    @torch.no_grad()
    def label_weights(self):
        """Per-row fit weights, or None (all 1).

        fit.plan_decay g: a label k steps along a teacher plan weighs g^k. fit.offpolicy_sigma s > 0: every row not
        at a visited state (Stage I pairs, plan labels, labels on demo-derived states) also weighs
        exp(-d^2 / (2 s^2)), d = distance (state-spread units, per sqrt(dim)) to the nearest state the current policy
        visited in the last rollouts. Labels at the policy's own visited states keep weight 1.
        """
        cfg = self.mentor_config.fit
        gamma, sigma = float(cfg.get('plan_decay', 1.0)), float(cfg.get('offpolicy_sigma', 0.0))
        k = getattr(self, 'data_k', None)
        if k is None or (gamma == 1.0 and sigma <= 0):
            return None
        w = torch.ones(k.shape[0], device=self.device)
        if gamma != 1.0:
            w = torch.where(k > 0, gamma ** k.clamp_min(0).float(), w)
        visited = getattr(self, 'last_visited', None)
        if sigma > 0 and visited is not None:
            v = visited[torch.randperm(visited.shape[0], device=self.device)[:20000]] * self.w_state
            off = (k != 0).nonzero().flatten()
            if len(off):
                d = []
                for i in range(0, len(off), 8192):
                    d.append(torch.cdist(self.data_s[off[i : i + 8192]] * self.w_state, v).min(1).values)
                d = torch.cat(d) / self.data_s.shape[1] ** 0.5
                w[off] = w[off] * torch.exp(-(d**2) / (2 * sigma**2))
        return w

    def fit(self, steps, lr, round_idx):
        cfg = self.mentor_config.fit
        effect = str(cfg.get('loss', 'action')) == 'effect'
        if effect:  # fit the action's effect on the next state, ||W J (pi(s) - a*)||^2 (+ small action term)
            self.sync_jacobians()
            action_weight = float(cfg.get('action_weight', 1e-3))
        opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=float(cfg.lr_min))
        g = torch.Generator(device=self.device)
        g.manual_seed(self.seed * 100 + round_idx)
        bs = int(cfg.batch_size)
        weights = self.label_weights()
        n_init = int(getattr(self, 'n_init', 0) or 0)
        share = float(cfg.get('init_share', 0.0) or 0.0)
        n0 = int(round(share * bs)) if (share > 0 and round_idx > 0 and 0 < n_init < self.data_s.shape[0]) else 0
        self.policy.train()
        self.policy.fitting = True
        for _ in range(steps):
            if n0 > 0:  # M14.5: a fixed share of every minibatch from the initial Stage I pairs (rows [0, n_init))
                idx = torch.cat([torch.randint(0, n_init, (n0,), device=self.device, generator=g),
                                 torch.randint(n_init, self.data_s.shape[0], (bs - n0,), device=self.device, generator=g)])
            else:
                idx = torch.randint(0, self.data_s.shape[0], (bs,), device=self.device, generator=g)
            diff = self.policy(self.data_s[idx]) - self.data_a[idx]
            if effect:
                moved = (self.data_J[idx] @ diff.unsqueeze(-1)).squeeze(-1)
                loss = (moved**2).sum(-1).mean() + action_weight * (diff**2).sum(-1).mean()
            elif weights is not None:
                wi = weights[idx]
                loss = (wi * (diff**2).sum(-1)).sum() / wi.sum().clamp_min(1e-8)
            else:
                loss = (diff**2).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()
        self.policy.fitting = False
        self.policy.eval()
        with torch.no_grad():
            full = (
                sum(
                    ((self.policy(self.data_s[i : i + 65536]) - self.data_a[i : i + 65536]) ** 2).sum()
                    for i in range(0, self.data_s.shape[0], 65536)
                )
                / self.data_s.shape[0]
            )
        return float(full)

    @torch.no_grad()
    def collect(self):
        cfg = self.mentor_config.rollout
        T, noise, reset_every = int(cfg.length), float(cfg.noise), int(cfg.reset_every)
        frac = float(cfg.get('reset_fraction', 1.0))
        if self.obs is None:
            self.obs = self._state_obs(self._convert_obs(self.env.reset()))
        elif int(self.round) in [int(r_) for r_ in (cfg.get('reset_at_rounds', []) or [])]:
            # M14.5: all training envs to fresh starts of the standard distribution before this round's collection
            # (observations and episode clocks refreshed by the env's reset); later collections stay continuous
            self.obs = self._state_obs(self._convert_obs(self.env.reset()))
        if str(getattr(self.spec, 'env_name', '')).startswith('drone'):  # M14.5 diagnostics only (never a training input)
            d0 = self.obs[:, 0:3].norm(dim=-1)
            v0 = self.obs[:, 12:15].norm(dim=-1)
            q = torch.tensor([0.5, 0.9], device=self.device)
            self.collect_start_stats = {
                'collect/start_dist_q50': float(d0.quantile(q[0])), 'collect/start_dist_q90': float(d0.quantile(q[1])),
                'collect/start_dist_far10': float((d0 > 10).float().mean()), 'collect/start_speed_q50': float(v0.quantile(q[0]))}
        n_reset = int(round(frac * self.num_actors))
        visited, nexts, acts, breaks = [], [], [], []
        if self.full_state:  # save the full state of the (step, env) pairs the teacher will label
            tcfg = self.mentor_config.teacher
            need = int(tcfg.batch) * int(tcfg.batches_per_round)
            if need > T * self.num_actors:
                raise ValueError(f'rollouts give {T * self.num_actors} states, the teacher needs {need}')
            pick = torch.randperm(T * self.num_actors, device=self.device, generator=self.generator)[:need]
            bank_obs, bank_states = [], []
        for t in range(T):
            broken = torch.zeros(self.num_actors, dtype=torch.bool, device=self.device)
            if reset_every > 0 and t % reset_every == 0 and n_reset > 0:
                ids = torch.arange(n_reset, device=self.device)
                self.env.reset(env_ids=ids)
                ob = self.env.obs_buf
                ob = {k: v.clone() for k, v in ob.items()} if isinstance(ob, dict) else ob.clone()
                self.obs = self._state_obs(self._convert_obs(ob))
                broken[ids] = t > 0
            a = self.policy(self.obs)
            if noise > 0:
                a = (a + noise * torch.randn(a.shape, device=self.device, generator=self.generator)).clamp(-1, 1)
            visited.append(self.obs.clone())
            if self.full_state:
                ids = pick[pick // self.num_actors == t] % self.num_actors
                if len(ids) > 0:
                    bank_obs.append(self.obs[ids].detach().clone())
                    bank_states.append(self.spec.get_states(self.env, ids))
            obs, rew, done, info = self.env.step(self.env_action(a))
            before_reset = info.get('obs_before_reset') if isinstance(info, dict) else None
            before_reset = obs if before_reset is None else before_reset  # Rewarped sets None when no env reset
            nexts.append(self._state_obs(self._convert_obs(before_reset)).clone())
            acts.append(a.clone())
            breaks.append(broken | done.bool())
            self.obs = self._state_obs(self._convert_obs(obs)).clone()
            self.learner_steps += self.num_actors
        # per-step tensors [T, n, ...] for library bootstrapping
        self.last_rollout = {
            'obs': torch.stack(visited),
            'next': torch.stack(nexts),
            'act': torch.stack(acts),
            'broken': torch.stack(breaks),
        }
        if self.full_state:
            self.state_bank = (torch.cat(bank_obs), self.spec.cat_states(bank_states))
        return torch.cat(visited)

    def bootstrap_library(self, cost):
        """Add learner segments that stayed up and close to the demos to the teacher's library.

        A segment is one env's rollout of this round (bootstrap.min_len steps or more, no fall or
        reset); it is accepted when every labelled state in it has rejoin cost <= bootstrap.tau.
        Its states, next states and executed actions become a new (short) library trajectory.
        """
        bcfg = self.mentor_config.get('bootstrap', {})
        if not bcfg or not bool(bcfg.get('enabled', False)):
            return {}
        roll, n = self.last_rollout, self.num_actors
        T = roll['obs'].shape[0]
        idx = self.last_label_index
        env_of = idx % n
        q = float(bcfg.get('quantile', 0.8))  # robust per-segment cost (1.0 = the worst labelled state)
        seg_cost = torch.full((n,), float('inf'), device=self.device)
        labelled = torch.zeros(n, device=self.device).scatter_add(0, env_of, torch.ones_like(cost))
        for e in range(n):
            c = cost[env_of == e]
            if len(c):
                seg_cost[e] = c.quantile(q)
        intact = ~roll['broken'].any(0)
        ok = intact & (labelled >= int(bcfg.get('min_labelled', 8))) & (seg_cost <= float(bcfg.get('tau', 0.1)))
        envs = ok.nonzero().flatten()[: int(bcfg.get('max_new', 8))]
        if len(envs) and T >= self.teacher.K + 12:
            self.teacher.extend(
                roll['obs'][:, envs].transpose(0, 1),
                roll['next'][:, envs].transpose(0, 1),
                roll['act'][:, envs].transpose(0, 1),
                int(bcfg.get('max_extra', 64)),
            )
        finite = seg_cost[intact & torch.isfinite(seg_cost)]
        return {
            'train/library_trajs': self.teacher.N,
            'train/library_added': int(len(envs)),
            'train/segments_ok': int(ok.sum()),
            'train/segments_intact': int(intact.sum()),
            'train/segment_cost_median': float(finite.median()) if len(finite) else float('nan'),
        }

    def teacher_demonstrations(self):
        """Roll out the closed-loop teacher from random initial states before DAgger.

        Trajectories that never fall and whose rejoin-cost quantile is <= bootstrap.teacher_tau
        join the teacher's library and their (state, teacher action) pairs join the dataset:
        a few demonstrations become many simulator-checked reference trajectories.
        """
        cfg = self.mentor_config
        bcfg = cfg.bootstrap
        steps, n = int(bcfg.teacher_steps), self.num_actors
        tau = float(bcfg.get('teacher_tau', bcfg.get('tau', 0.1)))
        q = float(bcfg.get('quantile', 0.8))
        t0 = time.time()
        driver = RejoinTeacher(
            self.spec, self.S, self.S1, self.A_hat, self.lengths, n, self.device, self.counters['teacher'], cfg.teacher
        )
        env_cfg = self.full_cfg.task.env
        env = self.spec.make_env(
            n,
            self.device,
            seed=self.seed + 777,
            stochastic_init=bool(env_cfg.get('stochastic_init', True)),
            early_termination=bool(env_cfg.get('early_termination', True)),
        )
        with torch.no_grad():
            obs = self._state_obs(env.reset()).detach().clone()
        alive = torch.ones(n, dtype=torch.bool, device=self.device)
        S, S1, A, C = [], [], [], []
        for _ in range(steps):
            a, c = driver.label(obs)
            with torch.no_grad():
                o, _, done, info = env.step(self.env_action(a))
            before = info.get('obs_before_reset', o) if isinstance(info, dict) else o
            S.append(obs)
            S1.append(self._state_obs(before).detach().clone())
            A.append(a.detach())
            C.append(c.detach())
            alive &= ~done.bool()
            obs = self._state_obs(o).detach().clone()
        S, S1, A, C = torch.stack(S, 1), torch.stack(S1, 1), torch.stack(A, 1), torch.stack(C, 1)
        ok = alive & (C.quantile(q, dim=1) <= tau)
        keep = ok.nonzero().flatten()
        if len(keep):
            self.teacher.extend(S[keep], S1[keep], A[keep], int(bcfg.get('max_extra', 64)))
            good = (
                C[keep] <= float(cfg.gate.tau) if float(cfg.gate.quantile) == 0 else torch.ones_like(C[keep], dtype=torch.bool)
            )
            self.data_s = torch.cat([self.data_s, S[keep][good]])
            self.data_a = torch.cat([self.data_a, A[keep][good]])
            self.data_k = torch.cat([self.data_k, torch.full((int(good.sum()),), -1, dtype=torch.long, device=self.device)])
        del driver, env
        torch.cuda.empty_cache()
        print(
            f'[MENTOR] teacher demonstrations: {int(alive.sum())}/{n} stayed up for {steps} steps, {len(keep)} accepted, '
            f'library {self.teacher.N} trajectories, {time.time() - t0:.0f}s'
        )
        self.writer.add(
            self.agent_steps, {'bootstrap/teacher_alive': int(alive.sum()), 'bootstrap/teacher_accepted': len(keep)}
        )
        self.writer.write()

    @torch.no_grad()
    def replay_demo_states(self, count, steps, noise):
        """Physically consistent states near the demos.

        From a random demo state, replay its recovered actions plus Gaussian noise for 1..steps
        simulator steps (count must be a multiple of teacher.batch).
        """
        B = int(self.mentor_config.teacher.batch)
        if getattr(self, 'replay_step', None) is None:
            self.replay_step = OneStep(self.spec, B, self.device, self.counters['replay'])
        out = []
        for _ in range(0, count, B):
            traj = torch.randint(0, self.S.shape[0], (B,), device=self.device, generator=self.generator)
            room = (self.lengths[traj] - steps - 1).clamp_min(1)
            t = (torch.rand(B, device=self.device, generator=self.generator) * room).long()
            k = torch.randint(1, steps + 1, (B,), device=self.device, generator=self.generator)
            x, states = self.S[traj, t], []
            for j in range(steps):
                a = self.A_hat[traj, t + j] + noise * torch.randn(
                    B, self.spec.act_dim, device=self.device, generator=self.generator
                )
                x = self.replay_step(x, a.clamp(-1, 1), grad=False)
                states.append(x)
            out.append(torch.stack(states, 1)[torch.arange(B, device=self.device), k - 1])
        return torch.cat(out)[:count]

    def perturbed_demo_states(self, count):
        """Demo states plus Gaussian noise of augment.perturb_scale demo standard deviations per coordinate."""
        scale = float(self.mentor_config.get('augment', {}).get('perturb_scale', 0.1))
        demo = self.S[self.valid]
        idx = torch.randint(0, demo.shape[0], (count,), device=self.device, generator=self.generator)
        noise = torch.randn(count, demo.shape[1], device=self.device, generator=self.generator)
        return demo[idx] + scale * demo.std(0) * noise

    @torch.no_grad()
    def demo_distance(self, x, chunk=2048):
        """Distance of each state to its nearest demo state, in the teacher's weighted metric (no simulation)."""
        w = self.teacher.w
        demo = self.S[self.valid] * w
        return torch.cat([torch.cdist(x[i : i + chunk] * w, demo).min(1).values for i in range(0, x.shape[0], chunk)])

    def label(self, visited, n_batches=None):
        cfg = self.mentor_config.teacher
        batch = int(cfg.batch)
        # teacher.select (learner states only): random, or far = the states farthest from the demonstrations first,
        # i.e. where the policy has left the data and a label is most informative
        select = str(cfg.get('select', 'random')) if n_batches is None else 'random'
        n_batches = int(cfg.batches_per_round) if n_batches is None else n_batches
        need = batch * n_batches
        if need == 0:  # no labels on visited states (ablation: labels on demo-derived states only)
            self.last_label_index = torch.zeros(0, dtype=torch.long, device=self.device)
            self.last_label_k = torch.zeros(0, dtype=torch.long, device=self.device)
            return visited[:0], visited.new_zeros(0, self.A_hat.shape[-1]), visited.new_zeros(0)
        if visited.shape[0] < need:
            raise ValueError(f'rollouts give {visited.shape[0]} states, the teacher needs {need}; raise rollout.length')
        perm = torch.randperm(visited.shape[0], device=self.device, generator=self.generator)[:need]
        if select == 'far' and not self.full_state:
            perm = self.demo_distance(visited).topk(need).indices
        elif select == 'curriculum' and not self.full_state:
            # closest fraction f of the visited states (distance to the nearest demo state), sampled at random; f grows
            # linearly from select_start in round 1 to 1 in round select_rounds (then the same as random)
            f0, R = float(cfg.get('select_start', 0.3)), max(1, int(cfg.get('select_rounds', 6)))
            f = min(1.0, f0 + (1.0 - f0) * (self.round - 1) / max(1, R - 1))
            n_keep = max(need, int(round(f * visited.shape[0])))
            close = self.demo_distance(visited).topk(n_keep, largest=False).indices
            perm = close[torch.randperm(n_keep, device=self.device, generator=self.generator)[:need]]
        elif select not in ('random', 'far', 'curriculum'):
            raise ValueError(f'teacher.select must be random, far or curriculum, not {select!r}')
        if self.full_state:  # label the states saved during the rollouts (bank holds exactly `need` of them)
            if self.state_bank is None or self.state_bank[0].shape[0] < need:
                raise ValueError('full-state MENTOR labels the states saved by collect(); the bank is too small')
            perm = torch.arange(need, device=self.device)
            visited = self.state_bank[0]
        self.last_label_index = perm
        xs, labels, costs, adv, ks = [], [], [], [], []
        use_adv = float(self.mentor_config.gate.get('advantage', 0.0)) > 0
        # plan_labels > 1: also label the states along the teacher's plan with the plan's own next actions
        n_plan = int(cfg.get('plan_labels', 1))
        if n_plan > 1:
            ok = type(self.teacher) is RejoinTeacher and self.teacher.screen and self.teacher.iters > 0
            if not ok or self.full_state or use_adv:
                raise ValueError(
                    'teacher.plan_labels > 1 needs the rejoin teacher with screening and iters > 0, '
                    'no full-state MENTOR and no gate.advantage'
                )
            n_plan = min(n_plan, self.teacher.K)
        for c0 in range(0, need, batch):
            x = visited[perm[c0 : c0 + batch]]
            if self.full_state:
                from .mentor_rewarped import RewarpedSpec

                a0, c = self.teacher.label((x, RewarpedSpec.take(self.state_bank[1], perm[c0 : c0 + batch])))
            else:
                a0, c = self.teacher.label(x)
            xs.append(x)
            labels.append(a0.detach())
            costs.append(c.detach())
            ks.append(torch.zeros(x.shape[0], dtype=torch.long, device=self.device))
            if n_plan > 1:  # replay the plan: (x_k, u_k) for k = 1 .. n_plan - 1, gated with the plan's cost
                _, plan, _, _ = self.teacher.last_choice
                y = x
                with torch.no_grad():
                    for k in range(1, n_plan):
                        y = self.teacher.sim_one(y, plan[:, k - 1], grad=False)
                        xs.append(y)
                        labels.append(plan[:, k].detach())
                        costs.append(c.detach())
                        ks.append(torch.full((x.shape[0],), k, dtype=torch.long, device=self.device))
            if use_adv:
                adv.append(torch.stack(self.teacher.advantage(self.policy), 1))
        if use_adv:  # (teacher error, policy error) per label, consumed by the gate in train()
            self.pending_advantage.append(torch.cat(adv))
        # origin of each label for the fit weights: 0 = a visited state, k > 0 = k steps along the teacher's plan
        self.last_label_k = torch.cat(ks)
        return torch.cat(xs), torch.cat(labels), torch.cat(costs)

    # ---- training loop ----
    def train(self):
        cfg = self.mentor_config
        if (cfg.get('paired', {}) or {}).get('history'):  # M10.3 diagnostic: paired fits on a saved history
            from .mentor_paired import paired_train

            return paired_train(self)
        self.t_start = time.time()
        rounds = int(cfg.rounds)
        max_sim_steps = int(cfg.get('max_sim_steps', 0) or 0)
        self.protocol_begin()  # with eval_every_steps > 0: evaluation of the initial policy at step 0
        if self.A_hat is None:
            stats = self.invert()
            if int(cfg.get('synergies', {}).get('dims', 0)) > 0:
                stats.update(self.fit_synergies())
            self.data_s = self.S[self.valid].clone()
            self.data_a = getattr(self, 'A_labels', self.A_hat)[self.valid].clone()
            # origin tags: -1 = demo-side (Stage I pairs, labels on demo-derived states), 0 = visited, k = plan step
            self.data_k = torch.full((self.data_s.shape[0],), -1, dtype=torch.long, device=self.device)
            self.n_init = int(self.data_s.shape[0])  # rows [0, n_init) = the initial Stage I pairs (fit.init_share)
            fit_loss = self.fit(int(cfg.fit.init_steps), float(cfg.fit.init_lr), 0)
            self.epoch = 0
            self._log_round({**stats, 'train/fit_loss': fit_loss, 'train/dataset_size': self.data_s.shape[0]})
        if self.full_state:
            from .mentor_rewarped import make_state_teacher_class

            TeacherCls = make_state_teacher_class(RejoinTeacher)
            unsupported = {
                'augment.replay_batches': int(cfg.get('augment', {}).get('replay_batches', 0)),
                'augment.perturb_batches': int(cfg.get('augment', {}).get('perturb_batches', 0)),
                'gate.auto_noise': float(cfg.gate.get('auto_noise', 0.0)),
                'gate.advantage': float(cfg.gate.get('advantage', 0.0)),
                'bootstrap.max_segments': int(cfg.get('bootstrap', {}).get('max_segments', 0)),
                'bootstrap.teacher_steps': int(cfg.get('bootstrap', {}).get('teacher_steps', 0)),
            }
            bad = [k for k, v in unsupported.items() if v > 0]
            if bad:
                raise ValueError(f'full-state MENTOR has no observation-to-state map, so these need to be off: {bad}')
        else:
            TeacherCls = RejoinTeacher
        kind = str(cfg.teacher.get('kind', 'rejoin'))
        if kind == 'tvlqr':
            if self.full_state:
                raise ValueError('teacher.kind=tvlqr needs an observation-to-state map (DFlex bodies)')
            TeacherCls = TVLQRTeacher
        elif kind == 'sample':
            if self.full_state:
                raise ValueError('teacher.kind=sample is not wired for full-state MENTOR yet')
            TeacherCls = SampleTeacher
        elif kind == 'ilqr':
            if self.full_state:
                raise ValueError('teacher.kind=ilqr needs an observation-to-state map (DFlex bodies)')
            TeacherCls = ILQRTeacher
        elif kind != 'rejoin':
            raise ValueError(f'unknown teacher.kind {kind!r}')
        self.teacher = TeacherCls(
            self.spec,
            self.S,
            self.S1,
            self.A_hat,
            self.lengths,
            int(cfg.teacher.batch),
            self.device,
            self.counters['teacher'],
            cfg.teacher,
        )
        if str(cfg.teacher.get('early_stop', 'off')) != 'off' and (
            float(cfg.gate.get('advantage', 0.0)) > 0 or int(cfg.teacher.get('plan_labels', 1)) > 1
        ):
            raise ValueError('teacher.early_stop does not keep the K-step plan: no gate.advantage, no plan_labels')
        gate_tau, gate_q = float(cfg.gate.tau), float(cfg.gate.quantile)
        self.pending_advantage = []
        self.teacher.anchor_to(self.policy)
        auto_noise = float(cfg.gate.get('auto_noise', 0.0))

        def calibrate_gate():  # tau = factor x median teacher cost on states a few noisy demo-replay steps away
            n_cal = int(cfg.gate.get('auto_batches', 3))
            xs = self.replay_demo_states(n_cal * int(cfg.teacher.batch), int(cfg.gate.get('auto_steps', 4)), auto_noise)
            _, _, c_cal = self.label(xs, n_cal)
            tau = float(cfg.gate.get('auto_factor', 2.0)) * c_cal.median().item()
            self.pending_advantage = []
            print(f'[MENTOR] calibrated gate: tau = {tau:.4g} (median calibration cost {c_cal.median().item():.4g})')
            self.writer.add(self.agent_steps, {'gate/auto_tau': tau, 'gate/calibration_cost_median': c_cal.median().item()})
            self.writer.write()
            return tau

        if auto_noise > 0:
            gate_tau, gate_q = calibrate_gate(), 0.0
        # automatic horizon (teacher.auto_horizon.candidates non-empty): at round 1, and every `every` rounds after if
        # every > 0, the teacher labels one batch of visited states with each candidate K and keeps the K whose plans
        # end closest to their demo targets (see RejoinTeacher.choose_horizon); the gate is recalibrated if K changes
        ah = cfg.teacher.get('auto_horizon', {}) or {}
        ah_cands = [int(k) for k in (ah.get('candidates', []) or [])]
        ah_every, ah_tol = int(ah.get('every', 0)), float(ah.get('tol', 0.0))
        ah_mode, ah_tau, ah_q = str(ah.get('mode', 'miss')), float(ah.get('tau', 0.5)), float(ah.get('q', 0.5))
        if getattr(self.teacher, 'ps_ks', None) and (
            ah_cands or float(cfg.gate.get('advantage', 0.0)) > 0 or int(cfg.teacher.get('plan_labels', 1)) > 1
        ):
            raise ValueError('teacher.per_state keeps no single plan: no auto_horizon, gate.advantage or plan_labels')
        if ah_cands and (str(cfg.teacher.get('early_stop', 'off')) != 'off' or not hasattr(self.teacher, 'choose_horizon')):
            raise ValueError('teacher.auto_horizon needs the rejoin teacher without early_stop')
        if int(cfg.get('bootstrap', {}).get('teacher_steps', 0)) > 0 and self.round == 0:
            self.teacher_demonstrations()
        while self.round < rounds:
            if self.job_clock is not None:
                _, safe_stop = self.job_clock.step(check_safe_stop=True)
                if safe_stop:
                    print('Not enough time left for another round. Exiting cleanly.')
                    self.protocol_clock_stop()
                    break
            if max_sim_steps > 0 and self.agent_steps >= max_sim_steps:
                print(f'[MENTOR] simulator-step budget {max_sim_steps:,} reached at {int(self.agent_steps):,}: stopping')
                break
            self.round += 1
            self.epoch = self.round
            relabel_stats = {}
            every = int(cfg.invert.get('relabel_every', 0))
            if cfg.invert.get('policy_prior', False) and every > 0 and (self.round - 1) % every == 0:
                relabel_stats = self.relabel_stage1()
            t0 = time.time()
            visited = self.collect()
            self.last_visited = visited
            t_roll = time.time() - t0
            horizon_stats = {}
            if ah_cands and (self.round == 1 or (ah_every > 0 and (self.round - 1) % ah_every == 0)):
                g = torch.Generator(device=self.device)
                g.manual_seed(self.seed * 1000 + self.round)
                xb = visited[torch.randperm(visited.shape[0], device=self.device, generator=g)[: int(cfg.teacher.batch)]]
                K_old = self.teacher.K
                with torch.random.fork_rng(devices=[self.device]):
                    K_new, miss = self.teacher.choose_horizon(xb, ah_cands, ah_tol, ah_mode, ah_tau, ah_q)
                print(f'[MENTOR] round {self.round}: horizon {K_old} -> {K_new}, miss (demo steps) '
                      + ', '.join(f'K{k}: {v:.3f}' for k, v in miss.items()))
                horizon_stats = {f'horizon/miss_k{k}': v for k, v in miss.items()}
                horizon_stats.update({f'horizon/share_k{k}': v for k, v in self.teacher.last_share.items()})
                if K_new != K_old and auto_noise > 0:
                    gate_tau = calibrate_gate()
            horizon_stats['horizon/K'] = float(self.teacher.K)
            # reward-free signal (candidate for choosing the horizon and the gate without the task return): distance of
            # the learner's rollout states, collected with the policy of the previous round, to the nearest demo state
            dd = self.demo_distance(visited)
            qd = torch.quantile(dd, torch.tensor([0.5, 0.9], device=self.device))
            signal_stats = {'signal/demo_dist_mean': dd.mean().item(), 'signal/demo_dist_q50': qd[0].item(),
                            'signal/demo_dist_q90': qd[1].item()}
            x, a0, cost = self.label(visited)
            kk = self.last_label_k
            src = torch.zeros(x.shape[0], dtype=torch.long, device=self.device)  # 0 visited, 1 perturbed, 2 replay
            library_stats = self.bootstrap_library(cost)
            n_perturb = int(cfg.get('augment', {}).get('perturb_batches', 0))
            if n_perturb > 0:  # teacher labels on noisy copies of demo states (DART-style coverage)
                xp, ap, cp = self.label(self.perturbed_demo_states(n_perturb * int(cfg.teacher.batch)), n_perturb)
                x, a0, cost = torch.cat([x, xp]), torch.cat([a0, ap]), torch.cat([cost, cp])
                kk = torch.cat([kk, torch.full_like(self.last_label_k, -1)])
                src = torch.cat([src, torch.full((xp.shape[0],), 1, dtype=torch.long, device=self.device)])
            aug = cfg.get('augment', {})
            n_replay = int(aug.get('replay_batches', 0))
            if n_replay > 0:  # teacher labels on states reached by noisy replays of the demo actions
                xs = self.replay_demo_states(
                    n_replay * int(cfg.teacher.batch), int(aug.get('replay_steps', 4)), float(aug.get('replay_noise', 0.2))
                )
                xr, ar, cr = self.label(xs, n_replay)
                x, a0, cost = torch.cat([x, xr]), torch.cat([a0, ar]), torch.cat([cost, cr])
                kk = torch.cat([kk, torch.full_like(self.last_label_k, -1)])
                src = torch.cat([src, torch.full((xr.shape[0],), 2, dtype=torch.long, device=self.device)])
            threshold = max(gate_tau, cost.quantile(gate_q).item()) if gate_q > 0 else gate_tau
            keep = cost <= threshold
            adv_stats = {}
            if self.pending_advantage:  # keep a label only where the teacher's plan beats the policy
                errs = torch.cat(self.pending_advantage)
                beats = errs[:, 0] <= float(cfg.gate.advantage) * errs[:, 1]
                keep = keep & beats
                adv_stats = {
                    'gate/teacher_beats_policy': beats.float().mean().item(),
                    'gate/teacher_err_q50': errs[:, 0].median().item(),
                    'gate/policy_err_q50': errs[:, 1].median().item(),
                }
            self.pending_advantage = []
            if bool(cfg.get('save_rounds', False)):  # D3: the policy that received this round's labels, and the labels
                self._save_round_labels(x, a0, cost, keep, kk, src, threshold)
            self.data_s = torch.cat([self.data_s, x[keep]])
            self.data_a = torch.cat([self.data_a, a0[keep]])
            self.data_k = torch.cat([self.data_k, kk[keep]])
            t_teach = time.time() - t0 - t_roll
            torch.cuda.empty_cache()
            t1 = time.time()
            fit_loss = self.fit(int(cfg.fit.steps), float(cfg.fit.lr), self.round)
            if self.round in [int(r_) for r_ in (cfg.get('ckpt_rounds', []) or [])]:  # M12.4: checkpoints at chosen rounds
                if bool(cfg.get('ckpt_policy_only', False)):  # M12.7: the policy only (a full checkpoint is ~0.15 GB)
                    torch.save({'round': int(self.round), 'policy': self.policy.state_dict(),
                                'agent_steps': int(self.agent_steps)}, os.path.join(self.ckpt_dir, f'round_{self.round:02d}_policy.pth'))
                else:
                    self.save(os.path.join(self.ckpt_dir, f'round_{self.round:02d}.pth'))
            q = torch.quantile(cost, torch.tensor([0.1, 0.5, 0.9], device=self.device))
            self._log_round(
                {
                    **horizon_stats,
                    'train/teacher_cost_q10': q[0].item(),
                    'train/teacher_cost_q50': q[1].item(),
                    'train/teacher_cost_q90': q[2].item(),
                    'train/gate_threshold': threshold,
                    'train/kept_fraction': keep.float().mean().item(),
                    'train/dataset_size': self.data_s.shape[0],
                    'train/fit_loss': fit_loss,
                    **library_stats,
                    **signal_stats,
                    **adv_stats,
                    **relabel_stats,
                    **self._teacher_iter_stats(),
                    **getattr(self, 'collect_start_stats', {}),
                    'time/rollout': t_roll,
                    'time/teacher': t_teach,
                    'time/fit': time.time() - t1,
                }
            )
        # budget.json: the budget is the step cap when one is set, else the rounds (reached = every round ran)
        budget = max_sim_steps if max_sim_steps > 0 else (self.agent_steps if self.round >= rounds else self.agent_steps + 1)
        self.protocol_end(budget)
        self.save(os.path.join(self.ckpt_dir, 'final.pth'))

    def _teacher_iter_stats(self):
        used = getattr(self.teacher, 'iters_used', None)
        if not used:
            return {}
        stats = {'train/teacher_iters_mean': float(np.mean(used)), 'train/teacher_iters_max': float(np.max(used))}
        cap = int(getattr(self.teacher, 'iters', 0) or 0)
        if cap > 0:  # M13.1: share of optimisation batches that ran to the iteration limit
            stats['train/teacher_iters_at_cap'] = float(np.mean([u >= cap for u in used]))
        self.teacher.iters_used = []
        early = getattr(self.teacher, 'early_stats', None)
        if early:  # teacher.early_stop: share of labels whose plan stopped early, and the mean horizon used
            stats['train/early_stop_share'] = float(np.mean([e[0] for e in early]))
            stats['train/early_stop_horizon_mean'] = float(np.mean([e[1] for e in early]))
            self.teacher.early_stats = []
        sc = getattr(self.teacher, 'screen_stats', None)
        if sc:  # teacher.screen_cost track: share of states where the objective screen would pick another window
            stats['train/screen_disagree'] = float(sum(a * b for a, b in sc) / max(1, sum(b for _, b in sc)))
            self.teacher.screen_stats = []
        return stats

    def _protocol_round(self):
        """Shared protocol at the end of a round (the policy only changes in a round's fit): periodic evaluation on the
        dedicated env (eval_curve.jsonl) when due, training-time budget. Returns the evaluation record, or None."""
        if not self.protocol_eval:
            return None
        curve = os.path.join(self.logdir, 'eval_curve.jsonl')
        n_before = sum(1 for _ in open(curve)) if os.path.exists(curve) else 0
        self.protocol_step()
        if not os.path.exists(curve):
            return None
        lines = open(curve).read().splitlines()
        return json.loads(lines[-1]) if len(lines) > n_before else None

    def _log_round(self, train_stats):
        t0 = time.time()
        rec = self._protocol_round()
        if self.protocol_eval:  # one evaluation per round: the protocol's (64 dedicated envs, 2 episodes each)
            if rec is None:  # not due this round (eval_every_steps > 1)
                returns, lengths = None, None
            else:
                returns, lengths = rec['episode_rewards'], rec['episode_lengths']
        else:
            returns, lengths = self.evaluate(int(self.mentor_config.eval_episodes_per_env))
        if returns is None:
            metrics = {'round': self.round, **train_stats, **self._sim_stats(), 'time/wall': self._wall()}
            self.writer.add(self.agent_steps, metrics)
            self.writer.write()
            print(f'[MENTOR] round {self.round}: sim steps {metrics["sim_steps/total"]:.3g}, wall {metrics["time/wall"]:.0f}s')
            return
        mean_ret = float(np.mean(returns))
        metrics = {
            'round': self.round,
            **train_stats,
            **self._sim_stats(),
            'time/eval': time.time() - t0,
            'time/wall': self._wall(),
            'eval_scores/num_episodes': len(returns),
            'eval_scores/episode_rewards': mean_ret,
            'eval_scores/episode_lengths': float(np.mean(lengths)),
            'eval_scores/normalized_return': mean_ret / self.expert_return,
        }
        if getattr(self, 'last_eval_successes', None):
            metrics['eval_scores/success_rate'] = float(np.mean(self.last_eval_successes))
        self.writer.add(self.agent_steps, metrics)
        self.writer.write()
        print(
            f'[MENTOR] round {self.round}: return {mean_ret:.0f} ({mean_ret / self.expert_return:.3f} of expert), '
            f'len {np.mean(lengths):.0f}, sim steps {metrics["sim_steps/total"]:.3g}, wall {metrics["time/wall"]:.0f}s'
        )
        self._write_scores(returns, lengths)
        self._checkpoint_save(mean_ret)

    @property
    def _scores_file(self):
        # under the protocol, scores.json is the protocol's final score (protocol_final); MENTOR's per-round file,
        # with the per-phase step counters, goes next to it
        return 'mentor_scores.json' if self.protocol_eval else 'scores.json'

    def _write_scores(self, returns, lengths):
        scores = {
            'epoch': self.epoch,
            'mini_epoch': self.mini_epoch,
            'agent_steps': self.agent_steps,
            **self._sim_stats(),
            'expert_return': self.expert_return,
            'eval_scores/num_episodes': len(returns),
            'eval_scores/episode_rewards': returns,
            'eval_scores/episode_lengths': lengths,
        }
        json.dump(scores, open(os.path.join(self.logdir, self._scores_file), 'w'), indent=4)

    @torch.no_grad()
    def evaluate(self, episodes_per_env=2):
        """Deterministic policy, separate env (stochastic init, early termination as in training).

        Every env contributes its first ``episodes_per_env`` episodes, as in SHAC/FOCUS eval.
        """
        if not hasattr(self, 'eval_env') and self.full_state:
            self.eval_env = self.spec.make_env(self.num_actors, self.device, seed=self.seed + 12345, grad=False)
        if not hasattr(self, 'eval_env'):
            env_cfg = self.full_cfg.task.env
            self.eval_env = self.spec.make_env(
                self.num_actors,
                self.device,
                seed=self.seed + 12345,
                stochastic_init=bool(env_cfg.get('stochastic_init', True)),
                early_termination=bool(env_cfg.get('early_termination', True)),
            )
        env = self.eval_env
        self.policy.eval()
        obs = self._state_obs(self._convert_obs(env.reset()))
        n = self.num_actors
        ret = torch.zeros(n, device=self.device)
        length = torch.zeros(n, dtype=torch.long, device=self.device)
        count = torch.zeros(n, dtype=torch.long, device=self.device)
        returns, lengths = [], []
        max_steps = episodes_per_env * env.episode_length + 10
        self.last_eval_successes = []  # goal-reaching envs report a per-episode success flag (info['successes'])
        for _ in range(max_steps):
            with torch.no_grad():
                o, r, d, info = env.step(self.env_action(self.policy(obs)))
            succ = info.get('successes') if isinstance(info, dict) else None
            obs = self._state_obs(self._convert_obs(o)).clone()
            ret += r
            length += 1
            for i in d.nonzero(as_tuple=False).flatten().tolist():
                if count[i] < episodes_per_env:
                    returns.append(ret[i].item())
                    lengths.append(int(length[i].item()))
                    if isinstance(succ, torch.Tensor) and succ.dtype == torch.bool:
                        self.last_eval_successes.append(bool(succ[i]))
                count[i] += 1
                ret[i] = 0.0
                length[i] = 0
            if bool((count >= episodes_per_env).all()):
                break
        return returns, lengths

    def eval(self):
        returns, lengths = self.evaluate(int(self.mentor_config.eval_episodes_per_env))
        mean_ret = float(np.mean(returns))
        metrics = {
            'eval_scores/num_episodes': len(returns),
            'eval_scores/episode_rewards': mean_ret,
            'eval_scores/episode_lengths': float(np.mean(lengths)),
            'eval_scores/normalized_return': mean_ret / self.expert_return,
        }
        print(metrics)
        self.writer.add(self.agent_steps, metrics)
        self.writer.write()
        self._write_scores(returns, lengths)

    def set_train(self):
        self.policy.train()

    def set_eval(self):
        self.policy.eval()

    def _save_round_labels(self, x, a0, cost, keep, kk, src, threshold):
        """mentor.save_rounds (D3): before this round's fit, the policy that received the labels
        (ckpt/round_<r>_policy.pth, the policy that collected this round's states) and every proposed label with its
        state, cost, gate decision and origin (ckpt/round_<r>_labels.pt). Writes files only: nothing in training
        changes (no random draw, no tensor modified)."""
        r = int(self.round)
        torch.save({'round': r, 'policy': self.policy.state_dict(), 'agent_steps': self.agent_steps},
                   os.path.join(self.ckpt_dir, f'round_{r:02d}_policy.pth'))
        torch.save({'round': r, 'x': x.detach().cpu(), 'a': a0.detach().cpu(), 'cost': cost.detach().cpu(),
                    'kept': keep.detach().cpu(), 'plan_k': kk.detach().cpu(), 'source': src.detach().cpu(),
                    'threshold': float(threshold), 'K': int(getattr(self.teacher, 'K', 0)),
                    'source_names': ['visited', 'perturbed', 'replay']},
                   os.path.join(self.ckpt_dir, f'round_{r:02d}_labels.pt'))

    def save(self, f):
        ckpt = {
            'epoch': self.epoch,
            'round': self.round,
            'agent_steps': self.agent_steps,  # total simulator steps (learner + every phase counter)
            'learner_steps': self.learner_steps,
            'policy': self.policy.state_dict(),
            'A_hat': self.A_hat,
            'synergies': (self.spec.mean, self.spec.basis, self.spec.scale) if isinstance(self.spec, SynergySpec) else None,
            'data_s': self.data_s,
            'data_a': self.data_a,
            'data_k': getattr(self, 'data_k', None),
            'counters': self.counters.state_dict(),
            'stage1_steps': self.stage1_steps,
            'wall': self._wall(),
        }
        torch.save(ckpt, f)

    def load(self, f, ckpt_keys=''):
        ckpt = torch.load(f, map_location=self.device)
        self.policy.load_state_dict(ckpt['policy'])
        self.epoch, self.round = ckpt['epoch'], ckpt['round']
        self.A_hat, self.data_s, self.data_a = ckpt['A_hat'], ckpt['data_s'], ckpt['data_a']
        self.data_k = ckpt.get('data_k')
        if self.data_k is None:
            self.data_k = torch.zeros(self.data_s.shape[0], dtype=torch.long, device=self.device)
        if ckpt.get('synergies') is not None:
            self.use_synergies(*ckpt['synergies'])
        if 'counters' in ckpt:
            self.counters.load_state_dict(ckpt['counters'])
        else:  # older checkpoints kept one counter for everything after the learner: keep its total under teacher
            self.counters['teacher'].load_state_dict(ckpt['counter'])
        # checkpoints before learner_steps existed stored the learner's rollout steps as agent_steps
        self.learner_steps = int(ckpt.get('learner_steps', ckpt['agent_steps']))
        self.stage1_steps = ckpt['stage1_steps']
        self.wall_offset = ckpt.get('wall', 0.0)
        self.policy.eval()
