"""Writer R49 (B): the reward audit. What each reward pays three probe sets, relative to what it pays the expert.
Analysis of final checkpoints, no training.

usage (from the code-adv checkout, CPU only):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/r49_audit.py [--tasks ...] [--seeds 100 200 300]
      [--rewards ...] [--episodes 16] [--threads 4] [--out TSV]
  python scripts/focus/r49_audit.py --summarize TSV [TSV ...]      # tables and macros only

Rewards, per step, each in the normalised state space of the run it comes from (that run's final obs_rms), mapped and
shaped as in training (the run's reward map, shaper and critic_reward_scale); the procedure of R42 (1) (r42_diag.py):
  transport  f_fix_ot__anneal's reward: 32-step windows, the run's eight demonstrations, one best-of-K draw per window;
  sn         f_fix_adv_sn__anneal's final discriminator D(s, s'), r = clamp(softplus(logit), +-clip), per transition;
  nearest    f_fix_ab_cost_chamfer__anneal's reward (the nearest-state control: ILD's two-sided pooled nearest-
             neighbour cost, squared Euclidean, the run's own scale), on the same 32-step windows;
  a1, a2     the two rescaled nearest-state rewards of R49 (A), defined on f_fix_ot__anneal's run (its config, map,
             obs_rms, demonstrations) with only the cost changed, scored before any training:
             a2 = cosine distance of each window state to its nearest pooled demonstration state;
             a1 = the control's cost x (median transport cost / median control cost) on a calibration rollout of
             random actions (uniform in [-1, 1], 16 envs, one 32-step window each from the reset, seed + 777): the
             rule R49 (A) applies to the untrained policy's first rollout (scale / running mean, the mean cancels).
Probe sets (the same states for every reward of a task and seed):
  expert     held-out clean expert episodes (demonstrations 8 .. 71 of the clean file; never trained on), the divisor;
  standing   the constant-reward control's final policy (f_fix_ab_alive__anneal, same seed), deterministic, protocol
             env with termination, --episodes episodes (its length and forward speed are reported);
  fallen     bodies that fell under zero action and lie still: termination off, 64 envs, steps 300 .. 399 after the
             reset (the env's own termination test and the state change per step are reported);
  noisy      the eight demonstrations with noise sigma 2 that the sigma-2 runs trained on (<clean>_noise2.pt).
Ratio = mean reward per step on the probe / mean reward per step on the expert episodes.

Writes --out (default results/data/r49_audit.tsv: per run and quantity), results/tables/r49_audit.md and
results/tables/r49_audit_values.tex (\\fv{audit:<task>:<reward>:<standing|fallen|noisy>}: ratios, means over the seeds;
also :<probe>_raw and :expert_raw, the mean rewards per step).
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r42_diag as R42  # noqa: E402
import table  # noqa: E402

T = 32
TASKS = ('hopper', 'ant', 'humanoid', 'snu_humanoid')
ARMS = {'transport': 'f_fix_ot__anneal', 'sn': 'f_fix_adv_sn__anneal', 'nearest': 'f_fix_ab_cost_chamfer__anneal'}
ALIVE = 'f_fix_ab_alive__anneal'
TASK_DEMO = {'hopper': 'DFlex_hopper_demos128_return4812_len1000.pt', 'ant': 'DFlex_ant_demos128_return9318_len1000.pt',
             'humanoid': 'DFlex_humanoid_demos128_return8116_len984.pt', 'snu_humanoid': 'DFlex_snu_demos128_return6246_len929.pt'}
REWARDS = ('transport', 'sn', 'nearest', 'a1', 'a2')
PROBES = ('standing', 'fallen', 'noisy')
NAMES = {'hopper': 'Hopper', 'ant': 'Ant', 'humanoid': 'Humanoid', 'snu_humanoid': 'SNU Humanoid'}
LABEL = {'transport': 'transport (FOCUS)', 'sn': 'SN discriminator', 'nearest': 'nearest state (control)',
         'a1': 'nearest state, rescaled (a1)', 'a2': 'nearest state, cosine (a2)'}


class CostReward(R42.Reward):
    """A run's reward with its cost replaced (a1, a2) or built from its own config (transport, nearest)."""

    def __init__(self, rid, cost=None):
        super().__init__(rid)
        self.cost = cost or self.fc.get('imitation_loss_type', 'ot')
        self.adv = self.cost == 'adversarial'
        self.comb = False

    def _loss(self):
        from mineral.agents.diffil import chamfer_loss as C
        from mineral.agents.diffil.reward import build_focus_loss

        fc = self.fc
        if self.cost in ('ot', 'a1_transport'):
            return build_focus_loss(dict(fc, imitation_loss_type='ot'), T, self.d, 'cpu')
        if self.cost == 'chamfer_pooled':
            return C.ChamferPooledPerStep(alpha=float(fc.get('loss_chamfer_alpha', 1.0)),
                                          scale=float(fc.get('loss_chamfer_scale', 1.0)))
        if self.cost == 'nearest_cosine':
            return C.NearestCosinePooled()
        if self.cost == 'chamfer_pooled_scaled':
            return C.ChamferPooledPerStep(alpha=float(fc.get('loss_chamfer_alpha', 1.0)), scale=1.0)
        if self.cost == 'segment_chamfer_cosine':
            return build_focus_loss(dict(fc, imitation_loss_type='segment_chamfer_cosine'), T, self.d, 'cpu')
        raise ValueError(self.cost)

    def _transport_scorer(self):
        from types import SimpleNamespace

        from mineral.agents.diffil.focus import FOCUS

        fc = self.fc
        assert fc.get('loss_mlp_features_dim') is None and fc.get('loss_feature_dims') is None
        assert int(self.cfg.agent.shac.horizon_len) == T
        loss_fn = self._loss()
        self.mult = 1.0  # a1: the calibration constant (set by calibrate)
        shell = SimpleNamespace(
            critic_reward_mapping=fc.get('critic_reward_mapping', 'log_exp'),
            critic_reward_shapping=fc.get('critic_reward_shapping', True),
            critic_reward_minus_cost=fc.get('critic_reward_minus_cost', None),
            critic_reward_normalize=fc.get('critic_reward_normalize', False),
            critic_reward_scale=self.scale, focus_config=fc, reward_shaper=self.shaper)
        shell._shape_rewards = lambda r: FOCUS._shape_rewards(shell, r)
        self._costs = lambda w, bank: self._windows_costs(loss_fn, w, bank)

        @torch.no_grad()
        def score(windows, bank):
            return FOCUS._build_pseudo_rewards(shell, self.mult * self._costs(windows, bank))

        return score

    @staticmethod
    @torch.no_grad()
    def _windows_costs(loss_fn, windows, bank):
        out = []
        for i in range(0, len(windows), R42.cutgap.CHUNK):
            w = windows[i:i + R42.cutgap.CHUNK]
            pad = w.shape[0] == bank.shape[0]  # BestOfK treats B == M as per-row experts, never the case in training
            if pad:
                w = torch.cat([w, w[:1]])
            _, info = loss_fn(w, bank, sim_is_window=True)
            c = info['per_step_costs']
            out.append(c[:-1] if pad else c)
        return torch.cat(out)

    @torch.no_grad()
    def calibrate(self, env, seed):
        """a1: mult = median transport cost / median control cost on random-action windows from the reset."""
        from mineral.agents.diffil.reward import build_focus_loss

        torch.manual_seed(seed)
        X, _, _ = R42.rollout(env, lambda o: 2 * torch.rand(o.shape[0], env.num_actions) - 1, T, noterm=False)
        w = self.norm(X[:, 1:T + 1].float())
        assert w.shape[1] == T, 'a calibration window ended early'
        c_t = self._windows_costs(build_focus_loss(dict(self.fc, imitation_loss_type='ot'), T, self.d, 'cpu'), w, self.bank)
        c_n = self._costs(w, self.bank)
        self.mult = float(c_t.median() / c_n.median().clamp_min(1e-12))
        return self.mult


def probes(task, seed, ids, n_eps):
    """The probe states of a task and seed: lists of raw state sequences [L + 1, d]."""
    from mineral.render.render_rollout import load_policy

    alive = R42.Reward(ids[(task, ALIVE, seed)])
    aenv = R42.env_for(alive.cfg, n_eps, int(alive.cfg.seed) + 12345, noterm=False)
    act, _ = load_policy(alive.logdir, aenv, 'cpu')
    A, _, lens = R42.rollout(aenv, act, 1000, noterm=False)
    stand = [A[e, :int(lens[e]) + 1] for e in range(A.shape[0])]
    zenv = R42.env_for(alive.cfg, 64, 4242, noterm=True)
    Z, zf, _ = R42.rollout(zenv, lambda o: torch.zeros(o.shape[0], zenv.num_actions), 400, noterm=True)
    still = Z[:, 300:401]
    clean_name = os.path.basename(alive.demo_path)
    clean = R42.demo_file(clean_name)
    P = dict(expert=R42.load_demos(clean, 8, 64), standing=stand, fallen=list(still),
             noisy=R42.load_demos(R42.demo_file(clean_name[:-3] + '_noise2.pt'), 0, 8))
    info = dict(standing_len=float(lens.float().mean()),
                standing_fwd_speed=R42.mean([float(s[:, 5].mean()) for s in stand]),
                fallen_frac=float(zf[:, 299:400].float().mean()),
                fallen_state_change=float((still[:, 1:] - still[:, :-1]).norm(dim=-1).mean()))
    return P, info


def audit(tasks, seeds, rewards, n_eps, rows):
    ids = R42.run_ids()
    for task in tasks:
        for seed in seeds:
            t0 = time.time()
            P, info = probes(task, seed, ids, n_eps)
            for k, v in info.items():
                rows.append(dict(task=task, reward='probe', seed=seed, quantity=k, value=v))
            print(f'{task} s{seed}: probes ' + ', '.join(f'{k} {v:.3f}' for k, v in info.items())
                  + f' ({time.time() - t0:.0f} s)', flush=True)
            for rname in rewards:
                t1 = time.time()
                if rname in ('a1', 'a2'):
                    R = CostReward(ids[(task, ARMS['transport'], seed)],
                                   cost='chamfer_pooled_scaled' if rname == 'a1' else 'nearest_cosine')
                else:
                    R = CostReward(ids[(task, ARMS[rname], seed)])
                env = R42.env_for(R.cfg, 16, int(R.cfg.seed) + 777, noterm=False)
                R.setup(env)
                if rname == 'a1':
                    rows.append(dict(task=task, reward=rname, seed=seed, quantity='a1_scale', value=R.calibrate(env, int(R.cfg.seed) + 777)))
                m = {p: R42.mean(torch.cat([R.per_step(s) for s in P[p]]).tolist()) for p in ('expert',) + PROBES}
                for p, v in m.items():
                    rows.append(dict(task=task, reward=rname, seed=seed, quantity=f'{p}_raw', value=v))
                for p in PROBES:
                    rows.append(dict(task=task, reward=rname, seed=seed, quantity=p, value=m[p] / m['expert']))
                rows.append(dict(task=task, reward=rname, seed=seed, quantity='seconds', value=time.time() - t1))
                print(f'  {rname}: expert {m["expert"]:.3f}; ' + ', '.join(f'{p} {m[p] / m["expert"]:.3f}' for p in PROBES)
                      + f' ({time.time() - t1:.0f} s)', flush=True)


TRAINED = {'a1': 'f_fix_r49_a1__anneal', 'a2': 'f_fix_r49_a2__anneal', 'a3': 'f_fix_r49_a3__anneal'}


def a1_scale_from_log(logdir):
    """The constant a1 fixed on its first rollout (printed by FOCUS: '[R49 a1] calibration ... scale = x')."""
    import glob
    import re

    for f in [os.path.join(logdir, 'log.txt')] + glob.glob(os.path.join(logdir, '..', 'out', '*.out')):
        if os.path.exists(f):
            m = re.search(r'\[R49 a1\] calibration on the first rollout: scale = ([0-9.eE+-]+)', open(f, errors='ignore').read())
            if m:
                return float(m.group(1))
    raise ValueError(f'no a1 calibration line under {logdir}')


def trained(tasks, seeds, audit_seeds, n_eps, rows):
    """R49 (A) as trained: each run's final policy (length, forward speed / the expert's: median over its own rollouts in
    the protocol env, episodes whose state blows up counted and left out) and its own reward as trained on the probes (audit seeds only). a1 as trained: the logged constant x
    raw cost / running mean, the running mean (not saved) taken as the mean raw cost of the final policy's own 32-step
    windows, which is what the running mean tracks at the end of training."""
    from mineral.render.render_rollout import load_policy

    ids = R42.run_ids()
    for task in tasks:
        clean = R42.load_demos(R42.demo_file(TASK_DEMO[task]), 0, 8)
        v_exp = R42.mean([float(x[:, 5].mean()) for x in clean])
        for seed in seeds:
            P = probes(task, seed, ids, n_eps)[0] if seed in audit_seeds else None
            for rname, arm in TRAINED.items():
                t1 = time.time()
                R = CostReward(ids[(task, arm, seed)])
                env = R42.env_for(R.cfg, n_eps, int(R.cfg.seed) + 12345, noterm=False)
                R.setup(env)
                act, _ = load_policy(R.logdir, env, 'cpu')
                X, _, lens = R42.rollout(env, act, 1000, noterm=False)
                own = [X[e, :int(lens[e]) + 1] for e in range(X.shape[0])]
                # an episode whose state blows up (|obs| > 1e3: a simulator explosion) is counted, not averaged
                bad = [bool((~torch.isfinite(x)).any() or x.abs().max() > 1e3) for x in own]
                speeds = [float(x[:, 5].mean()) for x, b in zip(own, bad) if not b]
                q = dict(length=float(lens.float().mean()), exploded_episodes=float(sum(bad)),
                         fwd_speed_over_expert=(float(np.median(speeds)) if speeds else float('nan')) / v_exp)
                own = [x for x, b in zip(own, bad) if not b]
                if rname == 'a1':
                    scale = a1_scale_from_log(R.logdir)
                    w = [R.norm(x[1:1 + (len(x) - 1) // T * T].float()).reshape(-1, T, R.d) for x in own if len(x) > T]
                    raw = R._costs(torch.cat(w), R.bank)
                    q['a1_scale_trained'] = scale
                    q['a1_running_mean_est'] = float(raw.mean())
                    R.mult = scale / float(raw.mean())
                if P is not None:
                    m = {p: R42.mean(torch.cat([R.per_step(s_) for s_ in P[p]]).tolist()) for p in ('expert',) + PROBES}
                    for p_ in m:
                        q[f'{p_}_raw'] = m[p_]
                    for p_ in PROBES:
                        q[p_] = m[p_] / m['expert']
                for k, v in q.items():
                    rows.append(dict(task=task, reward=f'{rname}_trained', seed=seed, quantity=k, value=v))
                print(f'{task} {rname} s{seed}: ' + ', '.join(f'{k} {v:.3f}' for k, v in q.items())
                      + f' ({time.time() - t1:.0f} s)', flush=True)


def summarize_trained(path, snapshot):
    """R49 (A) table: per arm, the protocol score (snapshot of p11nearest) with length, forward speed / the expert's and
    the audit of the reward as trained -> results/tables/r49a.md, r49a_values.tex (\\fv{r49a:<task>:<a1|a2|a3>:<q>})."""
    rows = [r for p in path.split(',') for r in csv.DictReader(open(p), delimiter='\t')]
    snap = list(csv.DictReader(open(snapshot), delimiter='\t'))
    agg = {}
    for r in rows:
        agg.setdefault((r['task'], r['reward'].replace('_trained', ''), r['quantity']), []).append(float(r['value']))
    for r in snap:
        agg.setdefault((r['task'], r['arm'].replace('f_fix_r49_', '').replace('__anneal', ''), 'score'), []).append(float(r['return_norm']))
    g = lambda *k: float(np.nanmean(agg[k])) if k in agg else float('nan')  # noqa: E731
    vals, md = {}, ['## R49 (A): the nearest-state rewards with an unsaturated map (seeds 100-500)', '',
                    'Score = protocol return / expert (p11nearest snapshot). Length, forward speed / the expert\'s: the final '
                    'policy\'s own rollouts (16 episodes, protocol env; speed = median over episodes). Audit: the reward as '
                    'trained, per probe / per held-out expert episode (seeds 100-300).', '',
                    '| task | reward | score | length | speed / expert | standing | fallen, still | noisy | stands (< 0.3, full length) |',
                    '|:-|:-|-:|-:|-:|-:|-:|-:|:-|']
    for t in [t for t in TASKS if any(k[0] == t for k in agg)]:
        for a in ('a1', 'a2', 'a3'):
            sc = agg.get((t, a, 'score'), [])
            ln = agg.get((t, a, 'length'), [])
            st = sum(1 for x, l_ in zip(sc, ln) if x < 0.3 and l_ >= 990)
            for q in ('score', 'length', 'fwd_speed_over_expert', 'standing', 'fallen', 'noisy', 'a1_scale_trained', 'exploded_episodes'):
                if (t, a, q) in agg:
                    vals[f'r49a:{t}:{a}:{q.replace("fwd_speed_over_expert", "speed")}'] = f'{g(t, a, q):.2f}'
            vals[f'r49a:{t}:{a}:stands'] = str(st)
            md.append(f"| {NAMES[t]} | {a} | {g(t, a, 'score'):.2f} | {g(t, a, 'length'):.0f} | {g(t, a, 'fwd_speed_over_expert'):.2f} | "
                      f"{g(t, a, 'standing'):.2f} | {g(t, a, 'fallen'):.2f} | {g(t, a, 'noisy'):.2f} | {st} of {len(sc)} |")
    sc1 = [f"{NAMES[r['task']]} s{r['seed']} {float(r['value']):.3g}" for r in rows if r['quantity'] == 'a1_scale_trained']
    ex = sum(float(r['value']) for r in rows if r['quantity'] == 'exploded_episodes')
    md += ['', 'a1 constants as trained (fixed on each run\'s first rollout, before any update; printed in its log): ' + '; '.join(sc1) + '.',
           f'Episodes left out of the speed because their state blew up in these CPU rollouts (sporadic; not reproduced in a '
           f'standalone rollout of the same run and seed): {ex:.0f} of {16 * len([r for r in rows if r["quantity"] == "length"])}.']
    open(os.path.join(table.TABLES, 'r49a.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r49a_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r49_audit.py --summarize-trained (writer R49 (A)); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))
    print(f'{len(vals)} macros')


def summarize(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += list(csv.DictReader(f, delimiter='\t'))
    agg = {}
    for r in rows:
        agg.setdefault((r['task'], r['reward'], r['quantity']), []).append(float(r['value']))
    g = lambda *k: float(np.nanmean(agg[k])) if k in agg else float('nan')  # noqa: E731
    vals = {}
    for (t, rw, q), v in agg.items():
        if rw != 'probe' and q != 'seconds':
            vals[f'audit:{t}:{rw}:{q}'] = f'{np.nanmean(v):.2f}'
            if q in PROBES:
                vals[f'audit:{t}:{rw}:{q}:n'] = str(len(v))
    md = ['## R49 (B): the reward audit', '',
          'Mean reward per step on each probe / mean reward per step on held-out clean expert episodes (1 = pays it '
          'like the expert). Means over seeds 100 / 200 / 300 (per seed in r49_audit.tsv). Each reward in its run\'s '
          'normalised state space, mapped and shaped as in training; a1 and a2 scored before any training.', '',
          '| task | reward | standing | fallen, still | noisy demos (sigma 2) | expert (raw) |',
          '|:-|:-|-:|-:|-:|-:|']
    for t in TASKS:
        for rw in REWARDS:
            if (t, rw, 'standing') not in agg:
                continue
            md.append(f"| {NAMES[t]} | {LABEL[rw]} | {g(t, rw, 'standing'):.2f} | {g(t, rw, 'fallen'):.2f} | "
                      f"{g(t, rw, 'noisy'):.2f} | {g(t, rw, 'expert_raw'):.3f} |")
        if (t, 'probe', 'standing_len') in agg:
            md.append(f"| {NAMES[t]} | probes | standing policy: length {g(t, 'probe', 'standing_len'):.0f}, forward "
                      f"speed {g(t, 'probe', 'standing_fwd_speed'):.2f}; still bodies: fallen "
                      f"{g(t, 'probe', 'fallen_frac'):.2f}, state change {g(t, 'probe', 'fallen_state_change'):.4f} | | | |")
    sec = {rw: [float(r['value']) for r in rows if r['reward'] == rw and r['quantity'] == 'seconds'] for rw in REWARDS}
    small = [f"{NAMES[t]} {g(t, rw, 'expert_raw'):.3f}" for t in TASKS for rw in REWARDS
             if (t, rw, 'expert_raw') in agg and g(t, rw, 'expert_raw') < 0.05]
    if small:
        md += ['', 'Rewards that pay the expert almost nothing per step (raw mean below 0.05: '
               + ', '.join(small) + '): their ratios divide two numbers near zero and vary across seeds by orders of '
               'magnitude (per seed in r49_audit.tsv); read the raw means, not the ratios.']
    md += ['', 'Time to score one reward on the probes of one task and seed (CPU), seconds: '
           + ', '.join(f'{rw} {np.median(v):.0f}' for rw, v in sec.items() if v) + '.']
    if any(r['quantity'] == 'a1_scale' for r in rows):
        md.append('a1 calibration constants (median transport cost / median control cost, random-action windows): '
                  + '; '.join(f"{NAMES[r['task']]} s{r['seed']} {float(r['value']):.3g}" for r in rows if r['quantity'] == 'a1_scale') + '.')
    with open(os.path.join(table.TABLES, 'r49_audit.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r49_audit_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r49_audit.py (writer R49 (B)); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))
    print(f'{len(vals)} macros')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', nargs='+', default=list(TASKS))
    ap.add_argument('--seeds', nargs='+', type=int, default=[100, 200, 300])
    ap.add_argument('--rewards', nargs='+', default=list(REWARDS))
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(table.DATA, 'r49_audit.tsv'))
    ap.add_argument('--summarize', nargs='+', default=None, metavar='TSV')
    ap.add_argument('--summarize-trained', nargs=2, default=None, metavar=('TSV', 'SNAPSHOT'))
    ap.add_argument('--trained', action='store_true', help='R49 (A) runs as trained (Ant, Humanoid; seeds 100-500)')
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.summarize)
    if a.summarize_trained:
        return summarize_trained(*a.summarize_trained)
    torch.set_num_threads(a.threads)
    rows = []
    if a.trained:
        trained(list(a.tasks), a.seeds, [100, 200, 300], a.episodes, rows)
    else:
        audit(a.tasks, a.seeds, a.rewards, a.episodes, rows)
    with open(a.out, 'w') as f:
        w = csv.DictWriter(f, fieldnames=['task', 'reward', 'seed', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {a.out} ({len(rows)} rows)')


if __name__ == '__main__':
    main()
