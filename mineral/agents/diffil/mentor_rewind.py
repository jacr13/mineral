"""TUTOR without a teacher (teacher.kind=rewind): labels are the actions of rewound and replayed demonstration segments.

REQUESTS R10. No plan is optimised at any learner state. From a demonstration state s_j the segment is rewound L steps
with noisy demonstration actions u_{j-k} = clip(a_hat_{j-k} + eps), eps ~ rw_sigma N(0, I): each backward step is a
learned backward model's proposal (an MLP (x', u) -> w (x' - x), trained once on the demonstration transitions and
noisy one-step replays from their states) followed by rw_iters fixed-point corrector steps x <- P(x + alpha (x' - F(x, u)))
(forward simulator steps only; P = valid state: normalised root quaternion, pose-derived observations recomputed).
The segment is then replayed forward from the rewound start with the same actions: y_0 .. y_L is a true trajectory,
and (y_k, u_k), k < L, are the labels. A segment is kept if its landing error e = min over the phase offsets of
||w (y_L - s_{j+delta})|| passes the gate (cost e^2, MENTOR's gate.tau) and its start is not farther from the
demonstrations than the farthest state the learner visited this round (rejected otherwise).

Modes (rw_mode):
  oneshot  in round 1, rw_budget simulator steps of rewinds seeded at random admissible demonstration states; later
           rounds add nothing (run it with rounds = 1)
  rounds   every round, one rewind per labelled learner state (teacher.batch x batches_per_round), seeded at the
           demonstration state rw_shift steps after the one nearest to the learner state (so that the rewound start
           lies near that state's demonstration neighbour); rw_sigma adapts (x / 1.25 per round, within
           [rw_sigma_min, rw_sigma_max]) so that the kept states' median distance to the demonstrations approaches
           the visited states' median distance
Cost per kept state: (L (rw_iters + 1) + L) / (L kept fraction) forward steps, plus the model's data once.
"""

import torch
import torch.nn as nn

from .mentor import RejoinTeacher
from .mentor_sim import OneStep


class RewindTeacher(RejoinTeacher):
    def __init__(self, spec, S, S1, A_hat, lengths, batch, device, counter, cfg):
        super().__init__(spec, S, S1, A_hat, lengths, batch, device, counter, cfg)
        g = lambda k, d: cfg.get(k, d)
        self.L = int(g('rw_L', 8))
        self.sigma = float(g('rw_sigma', 0.1))
        self.sigma_min, self.sigma_max = float(g('rw_sigma_min', 0.02)), float(g('rw_sigma_max', 0.6))
        self.noise_form = str(g('rw_noise', 'iid'))
        self.rw_iters, self.rw_alpha = int(g('rw_iters', 10)), float(g('rw_alpha', 0.5))
        self.mode = str(g('rw_mode', 'rounds'))
        self.adapt = bool(g('rw_adapt', True))
        self.shift = int(g('rw_shift', self.L))
        self.budget = int(g('rw_budget', 0))
        self.model_steps = int(g('rw_model_steps', 20000))
        self.copies, self.replay_noise = int(g('rw_replay_copies', 6)), float(g('rw_replay_noise', 0.2))
        self.chunk = int(g('rw_chunk', 2000))
        if self.mode not in ('oneshot', 'rounds'):
            raise ValueError(f'teacher.rw_mode must be oneshot or rounds, not {self.mode!r}')
        if self.mode == 'oneshot' and self.budget <= 0:
            raise ValueError('teacher.rw_mode=oneshot needs teacher.rw_budget > 0 (simulator steps)')
        self.sim = OneStep(spec, self.chunk, device, counter)
        self.counter = counter
        self.quat = spec.env_name in ('ant', 'humanoid')
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(int(g('gf_seed', 0)))
        self.net = None
        self.done_oneshot = False
        self.valid = torch.arange(self.T, device=device)[None] < lengths[:, None]
        self.hi = int(self.offsets.max().item()) + 1
        self._stats = {}

    def anchor_to(self, policy):  # no plan, no anchor
        self.anchor_policy = None

    def label(self, x):
        raise RuntimeError('teacher.kind=rewind labels no learner state; TUTOR.label calls rewinds()')

    # ---- simulator helpers (chunked to the one-step simulator's width) ----
    def _chunked(self, fn, *xs):
        out, B = [], self.chunk
        for i in range(0, xs[0].shape[0], B):
            parts = [x[i : i + B] for x in xs]
            k = parts[0].shape[0]
            if k < B:
                parts = [torch.cat([p, p[:1].expand(B - k, *p.shape[1:])]) for p in parts]
            out.append(fn(*parts)[:k])
        return torch.cat(out)

    def F(self, x, u):
        return self._chunked(lambda a, b: self.sim(a, b.clamp(-1, 1), grad=False), x, u)

    def P(self, x):
        env, spec = self.sim.env, self.spec

        def p(xs):
            q, qd = spec.to_state(env, xs)
            if self.quat:
                q = torch.cat([q[:, :3], q[:, 3:7] / q[:, 3:7].norm(dim=-1, keepdim=True).clamp_min(1e-9), q[:, 7:]], 1)
            return spec.from_state(env, q, qd)

        return self._chunked(p, x)

    def demo_dist(self, x, chunk=2048):
        return torch.cat([torch.cdist(x[i : i + chunk] * self.w, self.S_flat[self.valid.reshape(-1)]).min(1).values
                          for i in range(0, x.shape[0], chunk)])

    # ---- learned backward model (once) ----
    @torch.no_grad()
    def _fit_model(self):
        S, S1, A = self.S[self.valid], self.S1[self.valid], self.A_hat[self.valid]
        xs, us, ys = [S], [A], [S1]
        for _ in range(self.copies):
            u = (A + self.replay_noise * torch.randn(A.shape, device=A.device, generator=self.gen)).clamp(-1, 1)
            xs.append(S), us.append(u), ys.append(self.F(S, u))
        X, U, Y = torch.cat(xs), torch.cat(us), torch.cat(ys)
        self.ws = 1.0 / (S1 - S).std(0).clamp_min(1e-8)
        self.mu, self.sd = Y.mean(0), Y.std(0).clamp_min(1e-6)
        D, Ad = X.shape[1], U.shape[1]
        net = nn.Sequential(nn.Linear(D + Ad, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 512),
                            nn.SiLU(), nn.Linear(512, D)).to(X.device)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.model_steps)
        target = (Y - X) * self.ws
        with torch.enable_grad():
            for _ in range(self.model_steps):
                i = torch.randint(0, X.shape[0], (1024,), device=X.device, generator=self.gen)
                loss = ((net(torch.cat([(Y[i] - self.mu) / self.sd, U[i]], -1)) - target[i]) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
        self.net = net.eval()
        self._stats['teacher/rw_model_loss'] = float(loss)

    @torch.no_grad()
    def _rewind_step(self, x1, u):
        x = x1 - self.net(torch.cat([(x1 - self.mu) / self.sd, u.clamp(-1, 1)], -1)) / self.ws
        x = self.P(x)
        for _ in range(self.rw_iters):
            x = self.P(x + self.rw_alpha * (x1 - self.F(x, u)))
        return x

    # ---- segments ----
    @torch.no_grad()
    def segments(self, tr, j, sigma, d_max, tau):
        """Rewind from s_j (tr, j), replay; returns states (M, L, D), actions (M, L, A), cost e^2 (M,), stats."""
        L, M, A = self.L, tr.shape[0], self.A_hat.shape[-1]
        if self.noise_form == 'corr':
            eps = sigma * torch.randn(M, 1, A, device=self.device, generator=self.gen).expand(M, L, A)
        else:
            eps = sigma * torch.randn(M, L, A, device=self.device, generator=self.gen)
        ahat = torch.stack([self.A_hat[tr, j - L + i] for i in range(L)], 1)
        u = (ahat + eps).clamp(-1, 1)
        x = self.S[tr, j]
        for k in range(L - 1, -1, -1):
            x = self._rewind_step(x, u[:, k])
        bad = ~torch.isfinite(x).all(-1)
        x = torch.where(bad[:, None], self.S[tr, j], x)
        far = bad | (self.demo_dist(x) > d_max)
        ys, y = [], x
        for i in range(L):
            ys.append(y)
            y = self.F(y, u[:, i])
        idx = torch.minimum((j[:, None] + self.offsets[None]).clamp_min(0), (self.lengths[tr] - 1)[:, None])
        e2 = (((y[:, None] - self.S[tr[:, None], idx]) * self.w) ** 2).sum(-1).min(-1).values
        e2 = torch.where(torch.isfinite(e2) & ~far, e2, torch.full_like(e2, float('inf')))
        keep = e2 <= tau
        Y = torch.stack(ys, 1)
        st = {'teacher/rw_segments': M, 'teacher/rw_kept': keep.float().mean().item(),
              'teacher/rw_rejected_far': far.float().mean().item(),
              'teacher/rw_e2_q50': e2[torch.isfinite(e2)].median().item() if torch.isfinite(e2).any() else float('nan'),
              'teacher/rw_corr_rms': ((u - ahat) ** 2).mean((-1, -2)).sqrt()[keep].median().item() if keep.any() else 0.0}
        return Y, u, e2, keep, st

    def admissible(self):
        t = torch.arange(self.T, device=self.device)[None].expand(self.N, self.T)
        tr = torch.arange(self.N, device=self.device)[:, None].expand(self.N, self.T)
        ok = (t >= self.L + 3) & (t + self.hi < self.lengths[:, None])
        return tr[ok], t[ok]

    @torch.no_grad()
    def rewinds(self, visited, need, tau):
        """Labels for one round: (states, actions, cost) with cost = the segment's e^2 for each of its L states."""
        if self.net is None:
            self._fit_model()
        D, A = self.D, self.A_hat.shape[-1]
        empty = (visited[:0], visited.new_zeros(0, A), visited.new_zeros(0))
        d_vis = self.demo_dist(visited[torch.randperm(visited.shape[0], device=self.device, generator=self.gen)[:20000]])
        d_max = d_vis.max().item()
        if self.mode == 'oneshot':
            if self.done_oneshot:
                return empty
            per = self.L * (self.rw_iters + 1) + self.L
            M = max(1, self.budget // per)
            ctr, ct = self.admissible()
            pick = torch.randint(0, ctr.shape[0], (M,), device=self.device, generator=self.gen)
            tr, j = ctr[pick], ct[pick]
            self.done_oneshot = True
        else:
            pick = torch.randperm(visited.shape[0], device=self.device, generator=self.gen)[:need]
            xv = visited[pick]
            d = torch.cat([torch.cdist(xv[i : i + 2048] * self.w, self.S_flat).view(-1, self.N, self.T)
                           .masked_fill(~self.valid[None], float('inf')).flatten(1).min(1).indices
                           for i in range(0, xv.shape[0], 2048)])
            tr, j = d // self.T, d % self.T + self.shift
            j = torch.minimum(j.clamp_min(self.L + 3), self.lengths[tr] - self.hi - 1)
        outs = []
        stats = []
        for c0 in range(0, tr.shape[0], 20000):  # bounded memory
            Y, u, e2, keep, st = self.segments(tr[c0 : c0 + 20000], j[c0 : c0 + 20000], self.sigma, d_max, tau)
            outs.append((Y[keep].reshape(-1, D), u[keep].reshape(-1, A), e2[keep][:, None].expand(-1, self.L).reshape(-1)))
            stats.append(st)
        xs, us, cs = (torch.cat([o[i] for o in outs]) for i in range(3))
        st = {k: sum(s[k] * s['teacher/rw_segments'] for s in stats) / tr.shape[0] for k in stats[0] if k != 'teacher/rw_segments'}
        st['teacher/rw_segments'] = tr.shape[0]
        st['teacher/rw_sigma'] = self.sigma
        st['teacher/rw_visited_demo_dist_q50'] = d_vis.median().item()
        if xs.shape[0]:
            dk = self.demo_dist(xs[torch.randperm(xs.shape[0], device=self.device, generator=self.gen)[:20000]]).median().item()
            st['teacher/rw_kept_demo_dist_q50'] = dk
            if self.mode == 'rounds' and self.adapt:  # widen the rewinds towards the learner's distance, or narrow them
                f = 1.25 if dk < st['teacher/rw_visited_demo_dist_q50'] else 1 / 1.25
                self.sigma = min(self.sigma_max, max(self.sigma_min, self.sigma * f))
        self._stats.update(st)
        return xs, us, cs

    def round_stats(self):
        st, self._stats = self._stats, {}
        return st
