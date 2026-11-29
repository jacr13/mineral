"""TUTOR: continuation from the demonstration (teacher.kind=cont) and LM-Broyden started from the demonstration's
response (teacher.kind=lmbrG). REQUESTS R12. Forward simulator steps only; no model, no simulator gradient.

Response of the demonstrations, measured once (its own phase, `response_steps`): for every demonstration step t, one
rollout of K steps from s*_t with the Stage I actions and A rollouts with one coordinate of the first action moved by
h (Stage I actions after it); differences against the first rollout give R_t[l], the response of the state after l
steps to the action at t (l = 1 .. K). Window j's response to its action k is R_{j+k}[K - k]: G_j (D x K A, unweighted
landing state) is the forward-difference Jacobian of the landing y(s*_j, .) at the Stage I actions. Cost (A + 1) K
steps per demonstration step.

cont: the window is chosen as the rejoin teacher chooses it (cont uses the screened window, num_windows candidates).
The plan starts at the window's Stage I actions a* (which land on s*_{j+K}) and the response G_j, and is carried to the
learner's state x along x_lambda = P(s*_j + lambda (x - s*_j)), lambda = 0 -> 1 in cont_stages uniform stages
(P: valid state, normalised root quaternion, pose-derived observations recomputed, as R9). One stage:
  1. roll the previous plan from x_lambda: landing y1, cost c1 (the start's move is in it; no state sensitivity);
  2. cont_corrections times: the lmplan step (residual [w (y - s*), sqrt(action_reg) (u - a*)], LM damping) with
     J = w G in place of a measured Jacobian; roll the corrected plan: y2, c2; if c2 >= c1 raise the damping (x5)
     and retry, up to cont_retries times; every rollout pair gives a secant (Broyden) update of G in the unweighted
     landing state; accept where c2 < c1 (damping x 0.3);
  3. a stage whose corrections never lowered c1 is halved (lambda goes back, the stage length halves), down to
     cont_floor of the initial stage length; a state below the floor gets no label (reported, cost inf).
Phase offset: 0 along the line; at lambda = 1 the teacher's offsets (best one per iteration, as lmplan).
The label is the first action of the plan at lambda = 1; its reported cost is the teacher's objective (rejoin error
plus action_reg towards the anchored references, as every other teacher, so the gate and the R1 table compare like
with like). Stage results (x_lambda, first action, cost) are kept in `stage_labels` for R13.

lmbrG: lmplan with lm_jacobian=broyden whose first Jacobian is w G_j instead of a forward-difference one (control (b)).
"""

import torch

from .mentor_gf import LMPlanTeacher
from .mentor_sim import OneStep, SimCounter


def project(spec, env, x):
    q, qd = spec.to_state(env, x)
    if spec.env_name in ('ant', 'humanoid'):
        q = torch.cat([q[:, :3], q[:, 3:7] / q[:, 3:7].norm(dim=-1, keepdim=True).clamp_min(1e-9), q[:, 7:]], 1)
    return spec.from_state(env, q, qd)


class _Response:
    """R (N, T, K, D, A): response of the state after l = 1 .. K steps to the action at each demonstration step."""

    _cache = {}

    def init_response(self, cfg):
        key = (self.S.data_ptr(), self.K, float(self.fd_h), self.spec.env_name)
        self.response_counter = SimCounter()
        if key in _Response._cache:
            self.R, self.response_steps = _Response._cache[key]
            return
        N, T, D, K, A = self.N, self.T, self.D, self.K, self.A
        width = int(cfg.get('cont_resp_chunk', 2000))
        sim = OneStep(self.spec, width, self.device, self.response_counter)
        tr = torch.arange(N, device=self.device)[:, None].expand(N, T).reshape(-1)
        tt = torch.arange(T, device=self.device)[None].expand(N, T).reshape(-1)
        ok = tt < self.lengths[tr]
        tr, tt = tr[ok], tt[ok]
        last = (self.lengths[tr] - 1)[:, None]
        acts = self.A_hat[tr[:, None], torch.minimum(tt[:, None] + torch.arange(K, device=self.device)[None], last)]  # (n, K, A)
        h = self.fd_h
        R = torch.zeros(N, T, K, D, A, device=self.device)
        for c0 in range(0, tr.shape[0], width // (A + 1)):
            sl = slice(c0, c0 + width // (A + 1))
            a0, s0 = acts[sl], self.S[tr[sl], tt[sl]]
            m = a0.shape[0]
            sign = torch.where(a0[:, 0] + h > 1, -1.0, 1.0)  # (m, A)
            pert = a0[:, None].repeat(1, A + 1, 1, 1)  # (m, A + 1, K, A): [base, coordinate 0 moved, ...]
            idx = torch.arange(A, device=self.device)
            pert[:, 1 + idx, 0, idx] = pert[:, 1 + idx, 0, idx] + sign * h
            xs = s0[:, None].expand(m, A + 1, D).reshape(-1, D)
            us = pert.reshape(-1, K, A)
            k_ = xs.shape[0]
            if k_ < width:
                xs = torch.cat([xs, xs[:1].expand(width - k_, D)])
                us = torch.cat([us, us[:1].expand(width - k_, K, A)])
            y, ys = xs, []
            for k in range(K):
                y = sim(y, us[:, k].clamp(-1, 1), grad=False)
                ys.append(y[:k_].view(m, A + 1, D))
            Y = torch.stack(ys, 1)  # (m, K, A + 1, D)
            d = (Y[:, :, 1:] - Y[:, :, :1]) / sign[:, None, :, None]  # (m, K, A, D)
            R[tr[sl], tt[sl]] = d.transpose(2, 3) / h
        self.R = R
        self.response_steps = int(self.response_counter.total)
        _Response._cache[key] = (R, self.response_steps)

    def G_of(self, traj, j):
        """Unweighted landing response of windows (traj, j): (n, D, K A), column index k A + a."""
        K = self.K
        cols = []
        for k in range(K):
            jj = torch.minimum(j + k, self.lengths[traj] - 1)
            cols.append(self.R[traj, jj, K - 1 - k])  # lag K - k -> index K - k - 1; (n, D, A)
        return torch.cat(cols, -1)


class LMBroydenFromResponse(_Response, LMPlanTeacher):
    """lmplan, lm_jacobian=broyden, with w G_j as the first Jacobian (control (b) of R12)."""

    def __init__(self, spec, S, S1, A_hat, lengths, batch, device, counter, cfg):
        super().__init__(spec, S, S1, A_hat, lengths, batch, device, counter, cfg)
        if self.jac != 'broyden':
            raise ValueError('teacher.kind=lmbrG needs teacher.lm_jacobian=broyden')
        self.init_response(cfg)
        self._G_next = None

    def jacobian(self, x, flat, y):
        if self._G_next is not None:
            J, self._G_next = self._G_next * self.w[None, :, None], None
            return J
        return super().jacobian(x, flat, y)

    def optimise(self, sim, x, traj, j, a_ref):
        self._G_next = self.G_of(traj, j)
        return super().optimise(sim, x, traj, j, a_ref)


class ContinuationTeacher(_Response, LMPlanTeacher):
    def __init__(self, spec, S, S1, A_hat, lengths, batch, device, counter, cfg):
        super().__init__(spec, S, S1, A_hat, lengths, batch, device, counter, cfg)
        self.init_response(cfg)
        self.M = int(cfg.get('cont_stages', 8))
        self.n_corr = int(cfg.get('cont_corrections', 1))
        self.retries = int(cfg.get('cont_retries', 2))
        self.floor = float(cfg.get('cont_floor', 0.25))
        self.tau = float(cfg.get('cont_gate', 30.0))  # for the 'under the gate' statistic only
        self.diag_jac = int(cfg.get('cont_diag_jac', 0))
        # regulariser of the LM step: demo = the window's Stage I actions a* (as proposed); anchored = the teacher's
        # anchored references (demo actions mixed with the policy's) at every stage; final = a* along the line and the
        # anchored references at lambda = 1
        self.reg = str(cfg.get('cont_reg', 'demo'))
        if self.reg not in ('demo', 'anchored', 'final'):
            raise ValueError(f'teacher.cont_reg must be demo, anchored or final, not {self.reg!r}')  # states of the first batch whose G is compared with FD
        self.zero = int((self.offsets == 0).nonzero()[0, 0]) if (self.offsets == 0).any() else None
        self.stats = []
        self.stage_labels = []

    def _roll(self, x, flat, active, final, traj, j, ar):
        """Residual of plans from x; the rollout counts only the active states' steps."""
        y, _ = self.rollout(self.sim_base, x, flat.view(-1, self.K, self.A), grad=False)
        self.sim_base.counter.fwd -= int((~active).sum()) * self.K
        tg = self.targets(traj, j, x)
        e = (y[:, None] - tg) * self.w
        k = (e**2).sum(-1).argmin(-1)
        if self.zero is not None:
            k = torch.where(final, k, torch.full_like(k, self.zero))
        r_state = e[torch.arange(x.shape[0], device=x.device), k]
        r_act = (self.lam**0.5) * (flat - ar)
        return y, r_state, r_act, (r_state**2).sum(-1) + (r_act**2).sum(-1)

    @torch.no_grad()
    def optimise(self, sim, x, traj, j, a_ref):
        n, KA, dev = x.shape[0], self.K * self.A, x.device
        a_star = self.a_ref(traj, j).reshape(n, KA)  # the demonstration's actions: start and regulariser
        flat = a_star.clone()
        G = self.G_of(traj, j).clone()
        G0 = G.clone()
        s0 = self.S[traj, j]
        env = self.sim_base.env
        lam_d = torch.full((n,), self.lam0, device=dev)
        lam_now = torch.zeros(n, device=dev)
        d0 = 1.0 / self.M
        dl = torch.full((n,), d0, device=dev)
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        halvings = torch.zeros(n, device=dev)
        I = torch.eye(KA, device=dev)[None]
        cost_at = torch.full((n, self.M), float('nan'), device=dev)
        cost_final = torch.full((n,), float('inf'), device=dev)
        for _ in range(8 * self.M):
            active = alive & (lam_now < 1 - 1e-6)
            if not active.any():
                break
            lam_new = torch.where(active, torch.clamp(lam_now + dl, max=1.0), lam_now)
            final = lam_new >= 1 - 1e-6
            xl = project(self.spec, env, s0 + lam_new[:, None] * (x - s0))
            ar_anch = a_ref.reshape(n, KA)
            if self.reg == 'demo':
                ar = a_star
            elif self.reg == 'anchored':
                ar = ar_anch
            else:
                ar = torch.where(final[:, None], ar_anch, a_star)
            y1, rs1, ra1, c1 = self._roll(xl, flat, active, final, traj, j, ar)
            improved = torch.zeros(n, dtype=torch.bool, device=dev)
            for _c in range(self.n_corr):
                todo = active.clone()
                for _r in range(self.retries + 1):
                    if not todo.any():
                        break
                    J = G * self.w[None, :, None]
                    H = J.transpose(1, 2) @ J + self.lam * I
                    g = (J.transpose(1, 2) @ rs1[..., None]).squeeze(-1) + (self.lam**0.5) * ra1
                    A_ = H + lam_d[:, None, None] * torch.diag_embed(torch.diagonal(H, dim1=1, dim2=2).clamp_min(1e-12))
                    new = (flat - torch.linalg.solve(A_, g[..., None]).squeeze(-1)).clamp(-1, 1)
                    y2, rs2, ra2, c2 = self._roll(xl, new, todo, final, traj, j, ar)
                    du = new - flat
                    den = (du**2).sum(-1, keepdim=True).clamp_min(1e-12)
                    upd = (((y2 - y1) - (G @ du[..., None]).squeeze(-1)) / den)[..., None] * du[:, None]
                    G = torch.where(todo[:, None, None], G + upd, G)
                    ok = todo & (c2 < c1)
                    flat = torch.where(ok[:, None], new, flat)
                    y1 = torch.where(ok[:, None], y2, y1)
                    rs1 = torch.where(ok[:, None], rs2, rs1)
                    ra1 = torch.where(ok[:, None], ra2, ra1)
                    c1 = torch.where(ok, c2, c1)
                    lam_d = torch.where(ok, (lam_d * 0.3).clamp_min(1e-9), torch.where(todo, (lam_d * 5).clamp_max(1e9), lam_d))
                    improved = improved | ok
                    todo = todo & ~ok
            # stage outcome: accepted if a correction lowered the cost (or the previous plan already lands: c1 tiny)
            acc = active & (improved | (c1 < 1e-6))
            fail = active & ~acc
            lam_now = torch.where(acc, lam_new, lam_now)
            for b in range(self.M):  # cost at the stage boundaries b + 1 / M
                hit = acc & (lam_new >= (b + 1) / self.M - 1e-6) & torch.isnan(cost_at[:, b])
                cost_at[:, b] = torch.where(hit, c1, cost_at[:, b])
            if acc.any():
                self.stage_labels.append((xl[acc], flat.view(n, self.K, self.A)[acc, 0], c1[acc], lam_new[acc]))
            halvings = halvings + fail.float()
            dl = torch.where(fail, dl / 2, dl)
            alive = alive & ~(fail & (dl < self.floor * d0 - 1e-9))
        reached = lam_now >= 1 - 1e-6
        a = flat.view(n, self.K, self.A)
        cost = self.one_cost(x, a, traj, j, a_ref)  # the teacher's objective (anchored references) for the table
        cost = torch.where(reached, cost, torch.full_like(cost, float('inf')))
        st = {'reached': reached.float().mean().item(), 'under_gate': (cost <= self.tau).float().mean().item(),
              'halvings_mean': halvings.mean().item(),
              'demo_dist_reached': ((x - s0) * self.w).norm(dim=-1)[reached].median().item() if reached.any() else float('nan'),
              'demo_dist_failed': ((x - s0) * self.w).norm(dim=-1)[~reached].median().item() if (~reached).any() else float('nan')}
        for b in range(self.M):
            v = cost_at[:, b][~torch.isnan(cost_at[:, b])]
            st[f'cost_lambda_{(b + 1) / self.M:.3f}'] = v.median().item() if v.numel() else float('nan')
        if not reached.all() and self.spec.env_name in ('ant', 'humanoid'):  # where it breaks: height, base rotation
            dv = (x - s0) * self.w
            st['height_dev_failed'] = dv[~reached, 0].abs().median().item()
            st['height_dev_reached'] = dv[reached, 0].abs().median().item() if reached.any() else float('nan')
            st['rot_dev_failed'] = dv[~reached, 1:5].norm(dim=-1).median().item()
            st['rot_dev_reached'] = dv[reached, 1:5].norm(dim=-1).median().item() if reached.any() else float('nan')
        if self.diag_jac > 0 and not self.stats:  # first batch: G carried to lambda = 1 against FD at the state
            m = min(self.diag_jac, n)
            dc = SimCounter()
            saved = self.sim_wide.counter, self.sim_base.counter
            self.sim_wide.counter = self.sim_base.counter = dc
            y, _ = self.rollout(self.sim_base, x, a, grad=False)
            Jfd = self.jacobian(x, flat, y)[:m]  # weighted (m, D, KA)
            self.sim_wide.counter, self.sim_base.counter = saved
            rel = lambda Gm: ((Gm[:m] * self.w[None, :, None] - Jfd).norm(dim=(1, 2)) / Jfd.norm(dim=(1, 2)).clamp_min(1e-9))
            ok = reached[:m]
            st['jac_rel_carried'] = rel(G)[ok].median().item() if ok.any() else float('nan')
            st['jac_rel_demo'] = rel(G0)[ok].median().item() if ok.any() else float('nan')
        self.stats.append(st)
        self.iters_used.append(self.M * self.n_corr)
        return a, cost
