"""TUTOR without labels at learner states: policy gradient from simulator resets (teacher.kind=pg).

No teacher, no plan, no dynamics or inverse model, no simulator gradient. Every round, after the rollout:
  1. pg_states learner states x are drawn from the visited states (default teacher.batch x batches_per_round);
  2. the simulator is reset to each x, pg_group closed-loop rollouts of K steps with the policy's actions plus
     pg_sigma Gaussian noise (pre-clip actions kept for the likelihood);
  3. reward = - the rejoin teacher's terminal error: min over the phase offsets of ||w (y_K - s*_{j+K+delta})||^2, with
     the window j of the demonstration state nearest to x (the teacher's windows(), nearest one);
  4. advantages relative to the group of the same state (GRPO): (R - mean) / (std + eps);
  5. PPO (clipped ratio per step, the same advantage for the K steps of a rollout), pg_epochs over minibatches, plus a
     cloning term pg_bc x MSE on the Stage I pairs (the regression of MENTOR's Stage III is replaced by this update).
Stability (third sweep: one round's update can wreck the policy, Ant terminal error 11 -> 186): gradient norm clipped
to pg_grad_clip; the epochs stop once the KL to the round's starting policy (fixed sigma: ||mu - mu_old||^2 / 2 sigma^2,
mean over the round's states) exceeds pg_target_kl; rollback: if the median terminal error at this round's states
exceeds pg_rollback x the previous round's, the previous round's policy and optimiser are restored and the rollouts
redone (0 disables each).
Cost per round: pg_states x pg_group x K forward steps.
"""

import torch

from .mentor import RejoinTeacher
from .mentor_sim import OneStep


class PolicyGradientTeacher(RejoinTeacher):
    def __init__(self, spec, S, S1, A_hat, lengths, batch, device, counter, cfg):
        super().__init__(spec, S, S1, A_hat, lengths, batch, device, counter, cfg)
        g = lambda k, d: cfg.get(k, d)
        self.n_states = int(g('pg_states', 0)) or int(cfg.batch) * int(cfg.batches_per_round)
        self.P = int(g('pg_group', 16))
        self.sigma = float(g('pg_sigma', 0.2))
        self.epochs = int(g('pg_epochs', 4))
        self.mb = int(g('pg_minibatch', 4096))
        self.lr = float(g('pg_lr', 3e-4))
        self.clip = float(g('pg_clip', 0.2))
        self.bc = float(g('pg_bc', 1.0))
        self.width = int(g('pg_width', 8192))
        self.sim = OneStep(spec, self.width, device, counter)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(int(g('gf_seed', 0)))
        self.grad_clip = float(g('pg_grad_clip', 0.0))
        self.target_kl = float(g('pg_target_kl', 0.0))
        self.rollback = float(g('pg_rollback', 0.0))
        self.prev = None  # (policy state, optimiser state, err_q50) at the start of the previous update
        self.n_rollbacks = 0
        self.visited = None
        self._stats = {}
        self.opt = None

    def anchor_to(self, policy):
        self.anchor_policy = None

    def label(self, x):
        raise RuntimeError('teacher.kind=pg labels no state; TUTOR.fit calls update()')

    @torch.no_grad()
    def _rollouts(self, policy, x):
        """Group rollouts from x: states (m, K, D), pre-clip actions (m, K, A), final states (m, D); m = n P."""
        K, P = self.K, self.P
        xs = x.repeat_interleave(P, 0)
        Ys, As, Fin = [], [], []
        W = self.width
        for c0 in range(0, xs.shape[0], W):
            y = xs[c0 : c0 + W]
            k_ = y.shape[0]
            if k_ < W:
                y = torch.cat([y, y[:1].expand(W - k_, -1)])
            ys, acts = [], []
            for _ in range(K):
                a = policy(y) + self.sigma * torch.randn(y.shape[0], self.A_hat.shape[-1], device=y.device, generator=self.gen)
                ys.append(y[:k_])
                acts.append(a[:k_])
                y = self.sim(y, a.clamp(-1, 1), grad=False)
            Ys.append(torch.stack(ys, 1)), As.append(torch.stack(acts, 1)), Fin.append(y[:k_])
        return torch.cat(Ys), torch.cat(As), torch.cat(Fin)

    def update(self, agent):
        policy = agent.policy
        visited = self.visited
        n = min(self.n_states, visited.shape[0])
        x = visited[torch.randperm(visited.shape[0], device=self.device, generator=self.gen)[:n]]
        top, jj = self.windows(x)
        traj, j = top[:, 0], jj[:, 0]
        policy.eval()
        P = self.P
        tr_r, j_r = traj.repeat_interleave(P), j.repeat_interleave(P)

        def roll():
            Y, Apre, yK = self._rollouts(policy, x)
            err = self.terminal_error(yK, tr_r, j_r)
            return Y, Apre, torch.where(torch.isfinite(err), err, torch.full_like(err, 1e6))

        Y, Apre, err = roll()
        rolled_back = False
        if self.rollback > 0 and self.prev is not None and err.median().item() > self.rollback * self.prev[2]:
            policy.load_state_dict(self.prev[0])
            self.opt.load_state_dict(self.prev[1])
            Y, Apre, err = roll()
            rolled_back = True
            self.n_rollbacks += 1
        R = -err.view(n, P)
        adv = ((R - R.mean(1, keepdim=True)) / (R.std(1, keepdim=True) + 1e-6)).reshape(-1)
        m, K, D = Y.shape
        Yf, Af = Y.reshape(-1, D), Apre.reshape(-1, Apre.shape[-1])
        adv_f = adv.repeat_interleave(K)
        with torch.no_grad():
            mu_old = torch.cat([policy(Yf[i : i + 65536]) for i in range(0, Yf.shape[0], 65536)])
        logp = lambda mu: -((Af_b - mu) ** 2).sum(-1) / (2 * self.sigma**2)
        if self.opt is None:
            self.opt = torch.optim.Adam(policy.parameters(), lr=self.lr)
        if self.rollback > 0:
            clone = lambda sd: {k: (v.clone() if torch.is_tensor(v) else v) for k, v in sd.items()}
            opt_sd = self.opt.state_dict()
            opt_sd = {'state': {k: clone(v) for k, v in opt_sd['state'].items()}, 'param_groups': opt_sd['param_groups']}
            self.prev = (clone(policy.state_dict()), opt_sd, err.median().item())
        S_bc, A_bc = agent.data_s, agent.data_a
        policy.train()
        policy.fitting = True
        clipped, losses = [], []
        N = Yf.shape[0]
        kl, epochs_done = 0.0, 0
        for _ in range(self.epochs):
            if self.target_kl > 0 and epochs_done > 0:
                with torch.no_grad():
                    sub = torch.randperm(N, device=self.device, generator=self.gen)[:65536]
                    kl = (((policy(Yf[sub]) - mu_old[sub]) ** 2).sum(-1) / (2 * self.sigma**2)).mean().item()
                if kl > self.target_kl:
                    break
            epochs_done += 1
            perm = torch.randperm(N, device=self.device, generator=self.gen)
            for c0 in range(0, N, self.mb):
                idx = perm[c0 : c0 + self.mb]
                Af_b = Af[idx]
                mu = policy(Yf[idx])
                ratio = torch.exp((logp(mu) - logp(mu_old[idx])).clamp(-20, 20))
                a_b = adv_f[idx]
                pg = -torch.min(ratio * a_b, ratio.clamp(1 - self.clip, 1 + self.clip) * a_b).mean()
                bi = torch.randint(0, S_bc.shape[0], (1024,), device=self.device, generator=self.gen)
                bc = ((policy(S_bc[bi]) - A_bc[bi]) ** 2).sum(-1).mean()
                loss = pg + self.bc * bc
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), self.grad_clip)
                self.opt.step()
                clipped.append(((ratio - 1).abs() > self.clip).float().mean().item())
                losses.append((pg.item(), bc.item()))
        policy.fitting = False
        policy.eval()
        self._stats = {'teacher/pg_err_q50': err.median().item(), 'teacher/pg_err_mean_group_best': (-R.max(1).values).median().item(),
                       'teacher/pg_adv_std': adv.std().item(), 'teacher/pg_clipfrac': sum(clipped) / max(1, len(clipped)),
                       'teacher/pg_loss': losses[-1][0], 'teacher/pg_bc_loss': losses[-1][1], 'teacher/pg_states': n,
                       'teacher/pg_epochs_done': epochs_done, 'teacher/pg_kl_before_last_epoch': kl,
                       'teacher/pg_rolled_back': float(rolled_back), 'teacher/pg_rollbacks_total': self.n_rollbacks}
        return losses[-1][1]

    def round_stats(self):
        st, self._stats = self._stats, {}
        return st
