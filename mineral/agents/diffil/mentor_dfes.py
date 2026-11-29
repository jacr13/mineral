"""TUTOR: Diffusion-ES teacher (teacher.kind=dfes): evolutionary search on the K-step plan with a flow-matching prior over
plans as the sampler and mutation operator (in the spirit of Diffusion-ES, Yang et al. 2024). No dynamics model, no
inverse model, no simulator gradient: the prior is a distribution of action sequences given the state, and every
candidate is scored by forward simulation (the rejoin teacher's cost).

Prior: rectified-flow velocity field v(a_t, t, x) on plans (K A), trained once on the demonstration windows
(s*_t, a_hat[t : t + K]) with dfes_aug noisy copies (state jitter dfes_state_noise in state-spread units, plan noise
dfes_plan_noise), and in training runs on the policy's executed K-step windows from every round's rollouts
(observe_rollout), refitted dfes_round_steps per round.
Search at a learner state x (window as the rejoin teacher chooses it): dfes_pop candidates = the anchored references
plus samples of the prior given x (Euler, dfes_ode_steps); then dfes_iters rounds: the dfes_elites best are mutated by
noising them to flow time 1 - m (m = dfes_mut) and integrating back to 1 given x (dfes_pop // dfes_elites mutants each);
every candidate is scored by the simulator. Label = the first action of the best plan found.
Cost per label: (dfes_iters + 1) dfes_pop K steps, plus screening num_windows K, anchor K - 1, final K.
"""

import math

import torch
import torch.nn as nn

from .mentor_gf import _GFTeacher


class _Velocity(nn.Module):
    def __init__(self, KA, D, units=512, n_freq=16):
        super().__init__()
        self.n_freq = n_freq
        self.net = nn.Sequential(nn.Linear(KA + D + 2 * n_freq, units), nn.SiLU(), nn.Linear(units, units), nn.SiLU(),
                                 nn.Linear(units, units), nn.SiLU(), nn.Linear(units, KA))

    def forward(self, a, t, x):
        f = t[:, None] * torch.arange(1, self.n_freq + 1, device=a.device)[None] * math.pi
        return self.net(torch.cat([a, x, torch.sin(f), torch.cos(f)], -1))


class DiffusionESTeacher(_GFTeacher):
    def __init__(self, spec, S, S1, A_hat, lengths, batch, device, counter, cfg):
        super().__init__(spec, S, S1, A_hat, lengths, batch, device, counter, cfg)
        g = lambda k, d: cfg.get(k, d)
        self.pop = int(g('dfes_pop', 32))
        self.elites = int(g('dfes_elites', 8))
        self.n_iter = int(g('dfes_iters', 3))
        self.mut = float(g('dfes_mut', 0.4))
        self.ode = int(g('dfes_ode_steps', 10))
        self.fit_steps = int(g('dfes_fit_steps', 20000))
        self.round_steps = int(g('dfes_round_steps', 2000))
        self.aug = int(g('dfes_aug', 4))
        self.state_noise = float(g('dfes_state_noise', 0.1))
        self.plan_noise = float(g('dfes_plan_noise', 0.1))
        self.max_data = int(g('dfes_max_data', 400000))
        K, A = self.K, self.A
        valid = torch.arange(self.T, device=device)[None] < (lengths[:, None] - K)
        tr = torch.arange(self.N, device=device)[:, None].expand(self.N, self.T)[valid]
        tt = torch.arange(self.T, device=device)[None].expand(self.N, self.T)[valid]
        X = S[tr, tt]
        P = torch.stack([A_hat[tr, tt + k] for k in range(K)], 1).reshape(-1, K * A)
        self.sd = S[torch.arange(self.T, device=device)[None] < lengths[:, None]].std(0).clamp_min(1e-6)
        self.mu = S[torch.arange(self.T, device=device)[None] < lengths[:, None]].mean(0)
        xs, ps = [X], [P]
        for _ in range(self.aug):
            xs.append(X + self.state_noise * self.sd * torch.randn(X.shape, device=device, generator=self.gen))
            ps.append((P + self.plan_noise * torch.randn(P.shape, device=device, generator=self.gen)).clamp(-1, 1))
        self.data_x, self.data_p = torch.cat(xs), torch.cat(ps)
        self.n_demo = self.data_x.shape[0]
        self.v = _Velocity(K * A, self.D).to(device)
        self.opt = torch.optim.Adam(self.v.parameters(), lr=3e-4)
        self._fit(self.fit_steps)
        self.stats = []

    def _fit(self, steps):
        self.v.train()
        with torch.enable_grad():
            for _ in range(steps):
                i = torch.randint(0, self.data_x.shape[0], (1024,), device=self.device, generator=self.gen)
                a1, x = self.data_p[i], (self.data_x[i] - self.mu) / self.sd
                a0 = torch.randn(a1.shape, device=self.device, generator=self.gen)
                t = torch.rand(a1.shape[0], device=self.device, generator=self.gen)
                at = (1 - t[:, None]) * a0 + t[:, None] * a1
                loss = ((self.v(at, t, x) - (a1 - a0)) ** 2).mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
        self.v.eval()
        self.fit_loss = float(loss)

    def observe_rollout(self, rollout):
        """Add the policy's executed K-step windows (no break inside) to the prior's data; refit."""
        obs, act, brk = rollout['obs'], rollout['act'], rollout['broken']
        Tn, n = obs.shape[:2]
        K = self.K
        xs, ps = [], []
        for t in range(0, Tn - K + 1, K):
            ok = ~brk[t + 1 : t + K].any(0) if K > 1 else torch.ones(n, dtype=torch.bool, device=obs.device)
            xs.append(obs[t][ok])
            ps.append(act[t : t + K][:, ok].transpose(0, 1).reshape(-1, K * self.A))
        if xs:
            X, P = torch.cat(xs), torch.cat(ps)
            demo = slice(0, self.n_demo)
            extra_x = torch.cat([self.data_x[self.n_demo :], X])[-(self.max_data - self.n_demo) :]
            extra_p = torch.cat([self.data_p[self.n_demo :], P])[-(self.max_data - self.n_demo) :]
            self.data_x = torch.cat([self.data_x[demo], extra_x])
            self.data_p = torch.cat([self.data_p[demo], extra_p])
        self._fit(self.round_steps)

    @torch.no_grad()
    def _integrate(self, a, t0, x):
        n_steps = max(1, int(round(self.ode * (1 - t0))))
        dt = (1 - t0) / n_steps
        t = torch.full((a.shape[0],), t0, device=a.device)
        xn = (x - self.mu) / self.sd
        for _ in range(n_steps):
            a = a + dt * self.v(a, t, xn)
            t = t + dt
        return a.clamp(-1, 1)

    @torch.no_grad()
    def optimise(self, sim, x, traj, j, a_ref):
        n, K, A, P = x.shape[0], self.K, self.A, self.pop
        KA = K * A
        xr = x.repeat_interleave(P - 1, 0)
        samp = self._integrate(torch.randn(n * (P - 1), KA, device=x.device, generator=self.gen), 0.0, xr)
        cand = torch.cat([a_ref.reshape(n, 1, KA), samp.view(n, P - 1, KA)], 1)  # (n, P, KA)
        cost = self.costs(x, cand.view(n, P, K, A), traj, j, a_ref)
        best_c, bi = cost.min(1)
        best = cand[torch.arange(n, device=x.device), bi]
        E = min(self.elites, P)
        per = max(1, P // E)
        for _ in range(self.n_iter):
            ec, top = cost.topk(E, dim=1, largest=False)  # elite costs and indices (n, E)
            el = torch.gather(cand, 1, top[..., None].expand(n, E, KA))  # (n, E, KA)
            src = el.repeat_interleave(per, 1).reshape(-1, KA)  # (n E per, KA)
            t0 = 1 - self.mut
            noised = (1 - t0) * torch.randn(src.shape, device=x.device, generator=self.gen) + t0 * src
            mutants = self._integrate(noised, t0, x.repeat_interleave(E * per, 0)).view(n, E * per, KA)
            mc = self.costs(x, mutants.view(n, E * per, K, A), traj, j, a_ref)
            c_min, ci = mc.min(1)
            better = c_min < best_c
            best = torch.where(better[:, None], mutants[torch.arange(n, device=x.device), ci], best)
            best_c = torch.where(better, c_min, best_c)
            cand, cost = torch.cat([el, mutants], 1), torch.cat([ec, mc], 1)  # elites stay in the population
        self.iters_used.append(self.n_iter)
        a = best.view(n, K, A)
        self.stats.append({'prior_fit_loss': self.fit_loss, 'best_is_ref': (bi == 0).float().mean().item()})
        return a, self.one_cost(x, a, traj, j, a_ref)
