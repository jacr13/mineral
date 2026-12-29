"""M10.3 (requests of 29 Dec): fit two students to the same saved queries, varying only the first-action label.

Diagnostic (mentor.paired.history set): no rollout and no new query. The history is one saved MENTOR run with
mentor.save_rounds (final.pth for Stage I's data, round_<r>_policy.pth = the collecting policy before round r's fit,
round_<r>_labels.pt = every proposed state of round r with its source). Two copies of the round-one pre-fit policy
(tracking-label copy and rejoining-label copy) are carried through all rounds:
  - each round, both teachers plan from the exact saved states with the saved collecting policy as the anchor
    reference, one common window choice (the tracking screen: lowest mean phase-adjusted state error of the
    reference rollout, ties at the lowest index), the same reference, initialisation, phase offsets, base λ and a
    fixed budget of mentor.paired.iters Adam iterations: tracking (running 1, last 0), rejoining (running 0, last 1);
  - one common mask: all proposals when the gate is off; otherwise the original gate (threshold = max(tau, cost
    quantile) over the full round) applied to each teacher's own costs, intersection kept;
  - identical rows in identical order are appended to each copy's data (Stage I pairs first), only the first-action
    target differs; each copy is fitted with the agent's own fit() (same steps, schedule, minibatch generator);
  - the copies never collect and never anchor the teacher.
Before the paired fits, two copies with identical data are fitted mentor.paired.check_steps steps from the same start:
their largest parameter difference is logged (should be 0).
Logs per round (paired_log.jsonl): proposals and retained counts by source, both acceptances and overlap, first-action
disagreement ||u_rejoin - u_track|| by source, each copy's fit error and its protocol evaluation (128 deterministic
episodes, the learning curve), and timing by phase. Writes ckpt/final.pth (rejoining copy; the run's protocol_final
scores it), ckpt/final_track.pth and paired_scores.json (final deterministic evaluation of both copies).
Reads no expert action or reward.
"""
import copy
import glob
import json
import os
import time

import numpy as np
import torch
from omegaconf import OmegaConf


def _teacher(self, M, running, last, iters):
    cfg = copy.deepcopy(self.mentor_config.teacher)
    OmegaConf.set_struct(cfg, False)
    cfg.running_weight, cfg.last_weight, cfg.screen_cost = running, last, 'track'
    cfg.iters, cfg.adaptive_tol, cfg.early_stop = iters, 0.0, 'off'
    return M.RejoinTeacher(self.spec, self.S, self.S1, self.A_hat, self.lengths, int(cfg.batch), self.device,
                           self.counters['teacher'], cfg)


@torch.no_grad()
def _select(T, x):
    """The shared tracking screen (RejoinTeacher._label_fixed with screen_cost track): window, start, reference."""
    n, m = x.shape[0], T.m
    top, j = T.windows(x)
    ar = torch.arange(n, device=T.device)
    xr = x[:, None].expand(n, m, T.D).reshape(-1, T.D)
    traj_all, j_all = top.reshape(-1), j.reshape(-1)
    a_ref_all = T.a_ref(traj_all, j_all)
    rolled = T.rollout(T.sim_all, xr, a_ref_all, grad=False, states=True)
    sel = T.running_cost(rolled[2], traj_all, j_all, xr).view(n, m).argmin(1)
    traj, jj = top[ar, sel], j[ar, sel]
    a_ref = T.a_ref(traj, jj)
    if T.anchor_policy is not None:
        a_ref = T.anchored(T.sim_one, x, a_ref)
    return traj, jj, a_ref


def _evaluate(self, policy):
    self.policy = policy
    self._protocol_mode(False)
    rew, lengths = self.protocol_evaluate(sample=False)
    return rew, lengths


def paired_train(self):
    from . import mentor as M

    cfg, pc = self.mentor_config, self.mentor_config.paired
    H = str(pc.history)
    if not os.path.isabs(H):
        H = os.path.join(os.getcwd(), H)
    iters, check_steps = int(pc.get('iters', 20)), int(pc.get('check_steps', 200))
    log_path = os.path.join(self.logdir, 'paired_log.jsonl')
    self.load(os.path.join(H, 'final.pth'))  # Stage I's inverted actions and data, the counters
    nv = int(self.valid.sum())
    s1_s, s1_a = self.data_s[:nv].clone(), self.data_a[:nv].clone()
    head = dict(history=H, stage1_rows=nv, stage1_states_match=bool(torch.equal(s1_s, self.S[self.valid])),
                stage1_labels_vs_A_hat_maxdiff=float((s1_a - self.A_hat[self.valid]).abs().max()))
    R = len(glob.glob(os.path.join(H, 'round_*_labels.pt')))
    if int(pc.get('max_rounds', 0) or 0) > 0:  # smoke tests only
        R = min(R, int(pc.max_rounds))
    collector = self.policy  # the saved collecting policy of each round: the teachers' anchor
    start = torch.load(os.path.join(H, 'round_01_policy.pth'), map_location=self.device)['policy']
    copies = {}
    for k in ('track', 'rejoin', 'check_a', 'check_b'):
        copies[k] = copy.deepcopy(collector)
        copies[k].load_state_dict(start)
        copies[k].eval()
    steps, lr = int(cfg.fit.steps), float(cfg.fit.lr)
    # identical data, identical start: the two fitted copies must agree
    for k in ('check_a', 'check_b'):
        self.policy, self.data_s, self.data_a = copies[k], s1_s.clone(), s1_a.clone()
        self.data_k = torch.full((nv,), -1, dtype=torch.long, device=self.device)
        self.fit(check_steps, lr, 1)
    head['identical_copies_max_param_diff'] = max(
        float((a - b).abs().max()) for a, b in zip(copies['check_a'].parameters(), copies['check_b'].parameters()))
    del copies['check_a'], copies['check_b']
    gate_tau, gate_q = float(cfg.gate.tau), float(cfg.gate.quantile)
    head.update(rounds=R, iters=iters, action_reg=float(cfg.teacher.action_reg), gate_tau=gate_tau, gate_quantile=gate_q,
                fit_steps=steps, fit_lr=lr)
    print('[PAIRED]', json.dumps(head), flush=True)
    with open(log_path, 'w') as f:
        f.write(json.dumps(dict(header=head)) + '\n')
    Tt, Te = _teacher(self, M, 1.0, 0.0, iters), _teacher(self, M, 0.0, 1.0, iters)
    for T in (Tt, Te):
        T.anchor_policy = collector if T.anchor_mix > 0 else None
    data = {k: (s1_s.clone(), s1_a.clone()) for k in ('track', 'rejoin')}
    bs = Tt.batch
    for r in range(1, R + 1):
        t0 = time.time()
        lab = torch.load(os.path.join(H, f'round_{r:02d}_labels.pt'), map_location=self.device)
        collector.load_state_dict(torch.load(os.path.join(H, f'round_{r:02d}_policy.pth'), map_location=self.device)['policy'])
        collector.eval()
        x, src, names = lab['x'].float(), lab['source'], lab['source_names']
        n = x.shape[0]
        u = {'track': [], 'rejoin': []}
        cost = {'track': [], 'rejoin': []}
        for c in range(0, n, bs):
            xs = x[c: c + bs]
            pad = bs - xs.shape[0]
            if pad:  # the teachers' simulators hold exactly one batch
                xs = torch.cat([xs, xs[:1].expand(pad, -1)])
            traj, jj, a_ref = _select(Tt, xs)
            for k, T in (('track', Tt), ('rejoin', Te)):
                with torch.random.fork_rng(devices=[self.device]):
                    torch.manual_seed(1000 * r + c)
                    plan, cst = T.optimise(T.sim_one, xs, traj, jj, a_ref)
                u[k].append(plan[: bs - pad, 0].detach())
                cost[k].append(cst[: bs - pad].detach())
        u = {k: torch.cat(v) for k, v in u.items()}
        cost = {k: torch.cat(v) for k, v in cost.items()}
        t_plan = time.time() - t0
        thr, acc = {}, {}
        for k in u:
            thr[k] = max(gate_tau, cost[k].quantile(gate_q).item()) if gate_q > 0 else gate_tau
            acc[k] = cost[k] <= thr[k]
        mask = acc['track'] & acc['rejoin']
        with torch.no_grad():
            a_col = collector(x).clamp(-1, 1)
        dis = (u['rejoin'] - u['track']).norm(dim=-1)
        rec = dict(round=r, n=n, retained=int(mask.sum()), threshold=thr,
                   accepted={k: int(v.sum()) for k, v in acc.items()}, overlap=int(mask.sum()),
                   by_source={})
        for si, sn in enumerate(names):
            ms = src == si
            if not ms.any():
                continue
            rec['by_source'][sn] = dict(
                n=int(ms.sum()), retained=int((ms & mask).sum()),
                accepted_track=int((ms & acc['track']).sum()), accepted_rejoin=int((ms & acc['rejoin']).sum()),
                disagreement_mean=float(dis[ms].mean()), disagreement_retained_mean=float(dis[ms & mask].mean()) if (ms & mask).any() else None,
                dist_collector_track=float((u['track'][ms] - a_col[ms]).norm(dim=-1).mean()),
                dist_collector_rejoin=float((u['rejoin'][ms] - a_col[ms]).norm(dim=-1).mean()))
        t1 = time.time()
        rec['fit_error'] = {}
        for k in ('track', 'rejoin'):
            ds, da = data[k]
            ds, da = torch.cat([ds, x[mask]]), torch.cat([da, u[k][mask]])
            data[k] = (ds, da)
            self.policy, self.data_s, self.data_a = copies[k], ds, da
            self.data_k = torch.zeros(ds.shape[0], dtype=torch.long, device=self.device)
            rec['fit_error'][k] = self.fit(steps, lr, r)
        assert torch.equal(data['track'][0], data['rejoin'][0])
        t_fit = time.time() - t1
        t2 = time.time()
        rec['eval_mean_return'] = {}
        for k in ('track', 'rejoin'):
            rew, _ = _evaluate(self, copies[k])
            rec['eval_mean_return'][k] = float(np.mean(rew))
        rec['time'] = dict(plan=t_plan, fit=t_fit, eval=time.time() - t2)
        rec['teacher_sim_steps'] = dict(fwd=int(self.counters['teacher'].fwd), fwdbwd=int(self.counters['teacher'].fwdbwd))
        print(f'[PAIRED] round {r}/{R}: retained {rec["retained"]}/{n}, return track {rec["eval_mean_return"]["track"]:.1f} '
              f'rejoin {rec["eval_mean_return"]["rejoin"]:.1f}, plan {t_plan:.0f}s fit {t_fit:.0f}s', flush=True)
        with open(log_path, 'a') as f:
            f.write(json.dumps(rec) + '\n')
    final = {}
    for k in ('track', 'rejoin'):
        rew, lengths = _evaluate(self, copies[k])
        final[k] = dict(episode_rewards=rew, episode_lengths=lengths, mean=float(np.mean(rew)))
    json.dump(dict(header=head, final=final), open(os.path.join(self.logdir, 'paired_scores.json'), 'w'), indent=1)
    for k, name in (('track', 'final_track.pth'), ('rejoin', 'final.pth')):
        self.policy, (self.data_s, self.data_a) = copies[k], data[k]
        self.data_k = torch.zeros(self.data_s.shape[0], dtype=torch.long, device=self.device)
        self.save(os.path.join(self.ckpt_dir, name))
    print(f'[PAIRED] final: track {final["track"]["mean"]:.1f}, rejoin {final["rejoin"]["mean"]:.1f}', flush=True)
