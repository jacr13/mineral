"""Writer R42 (1): why each row of the map comes out as it does. Analysis of final checkpoints, no training.

usage (from the code-adv checkout, CPU only):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/r42_diag.py [--part a b] [--seeds 100 200 300]
      [--episodes 16] [--threads 4]

Rewards (each run's own, rebuilt from its resolved_config.yaml and ckpt/final.pth, in the run's normalised state space
(its final obs_rms), shaped as in training: reward shaper x critic_reward_scale):
  transport  FOCUS's criterion and reward map (cutgap.build_scorer): T = 32-step windows (offset 0), each scored alone
             against the run's eight demonstrations, one best-of-K draw per window;
  sn / gp    the run's final discriminator D(s, s') (spectral norm / gradient penalty without LayerNorm, rebuilt as
             FOCUS._init_adversarial), r = clamp(softplus(logit), +-adv_reward_clip), per transition.

(a) The reward of a fallen body. Humanoid and SNU Humanoid, the runs trained without termination (f_fix_ot__anneal__noterm,
    f_fix_adv_sn__anneal__noterm, f_fix_adv_gp10_noln__anneal__noterm). Each final policy (deterministic) is rolled out in
    the run's own training env (early termination off, every episode its full 1000 steps; --episodes worlds, seed run
    seed + 12345); a step is fallen when the env's termination test holds (torso height below the task's termination
    height: info['termination']). Per run: fraction of steps fallen, mean reward on fallen and on upright steps. Probe
    set, the same states for every run: 64 held-out expert episodes (demonstrations 8..71 of the clean file, upright) and
    64 bodies that have fallen and lie still (zero action, termination off, steps 300..399 after the reset; the fallen
    flag and the speed are reported).
(b) The reward under noise. Hopper and Humanoid, sigma 2: f_fix_ot__anneal__n2, f_fix_ab_cost_l2__anneal__n2 (squared
    Euclidean cost), f_fix_adv_sn__anneal__n2, f_fix_adv_gp10_noln__anneal__n2. Mean reward per step on (i) clean expert
    episodes (64 held-out demonstrations), (ii) the constant-reward control's final policy (f_fix_ab_alive__anneal, same
    seed; protocol env, --episodes episodes), (iii) the eight noisy demonstrations the run trained on.

Writes results/data/r42_diag.tsv (per run and quantity), results/tables/r42_diag.md and results/tables/r42_diag_values.tex
(\\fv{diag2:<task>:<reward>:<quantity>}: means over the seeds).
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cutgap  # noqa: E402
import table  # noqa: E402

RESULTS = os.path.expanduser('~/docker/cluster-supervisor/results')
SHARED = os.path.expanduser('~/Desktop/ilfo_simlab/shared')
T = 32
PART_A = {'transport': 'f_fix_ot__anneal__noterm', 'sn': 'f_fix_adv_sn__anneal__noterm',
          'gp': 'f_fix_adv_gp10_noln__anneal__noterm'}
PART_B = {'transport': 'f_fix_ot__anneal__n2', 'transport_l2': 'f_fix_ab_cost_l2__anneal__n2',
          'sn': 'f_fix_adv_sn__anneal__n2', 'gp': 'f_fix_adv_gp10_noln__anneal__n2'}
ALIVE = 'f_fix_ab_alive__anneal'
# writer R44 (2): the normalised transport + SN sum (p9combx, seeds 100-500), scored as trained (comb: r_t / m_t + r_d / m_d,
# the run's final running means m from its log) and by each term alone (comb_t: its transport reward, comb_d: its
# discriminator's reward, both shaped as in training, before the division)
COMB = {'a': 'f_fix_combn_sn__anneal__noterm', 'b': 'f_fix_combn_sn__anneal__n2'}
REWARDS = None  # --rewards: restrict to these reward names (e.g. comb)


def comb_parts(rname):
    return [('comb', None), ('comb_t', 't'), ('comb_d', 'd')] if rname == 'comb' else [(rname, None)]
TASKS = None


def run_ids():
    last = {}
    with open(os.path.join(table.DATA, 'manifest.tsv')) as f:
        for r in csv.DictReader(f, delimiter='\t'):
            last[(r['task'], r['arm'], int(r['seed']))] = r['run_id']  # file order: the latest launch wins
    return last


def demo_file(name):
    for p in [os.path.join(SHARED, 'demos', name)] + glob.glob(os.path.join(SHARED, 'attach', '*', '**', name), recursive=True):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def load_demos(path, first, n):
    d = torch.load(path, map_location='cpu', weights_only=False)
    seqs = []
    for e in range(first, first + n):
        L = int(d['lengths'][e])
        seqs.append(torch.cat([d['obs']['obs'][e, :L], d['next_obs']['obs'][e, L - 1:L]], 0).float())
    return seqs  # list of [L + 1, d] state sequences s_0 .. s_L


class Reward:
    """One run's reward: transport (FOCUS's criterion) or its final discriminator, in its normalised state space."""

    def __init__(self, rid):
        from omegaconf import OmegaConf

        self.logdir = os.path.join(RESULTS, rid, 'results')
        self.cfg = OmegaConf.load(os.path.join(self.logdir, 'resolved_config.yaml'))
        self.fc = OmegaConf.to_container(self.cfg.agent.focus, resolve=True)
        self.sd = torch.load(os.path.join(self.logdir, 'ckpt', 'final.pth'), map_location='cpu', weights_only=False)
        demos = self.cfg.agent.focus.demos if 'demos' in self.cfg.agent.focus else None
        dpath = str(demos.path) if demos is not None else str(self.cfg.agent.demos.path)
        self.demo_path = demo_file(os.path.basename(dpath))
        self.adv = self.fc.get('imitation_loss_type') == 'adversarial'
        self.comb = self.adv and bool(self.fc.get('adv_add_transport', False))
        self.rms = None
        if self.comb:
            assert self.fc.get('adv_combine_norm') == 'running_mean', self.fc.get('adv_combine_norm')
            self.m_t, self.m_d = self._final_scalars(['train_stats/adv_comb_ema_transport', 'train_stats/adv_comb_ema_disc'])

    def _final_scalars(self, tags):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        files = sorted(glob.glob(os.path.join(self.logdir, '**', 'events.out.tfevents*'), recursive=True))
        assert files, f'no event file in {self.logdir}'
        last = {}
        for f in files:  # a resumed run writes several files: the last value over all of them
            e = EventAccumulator(f, size_guidance={'scalars': 0})
            e.Reload()
            for tg in tags:
                if tg in e.Tags()['scalars']:
                    ev = e.Scalars(tg)[-1]
                    if tg not in last or ev.step >= last[tg][0]:
                        last[tg] = (ev.step, ev.value)
        missing = [tg for tg in tags if tg not in last]
        assert not missing, f'{missing} not logged in {self.logdir}'
        return [float(last[tg][1]) for tg in tags]

    def setup(self, env):
        from omegaconf import OmegaConf

        from mineral.common.reward_shaper import RewardShaper

        self.rms = cutgap.load_obs_rms(self.logdir, env, self.cfg)
        self.d = env.num_obs
        self.shaper = RewardShaper(**OmegaConf.to_container(self.cfg.agent.shac.reward_shaper, resolve=True))
        self.scale = float(self.fc.get('critic_reward_scale', 1.0))
        assert not self.fc.get('critic_reward_normalize', False)
        if self.adv:
            from mineral.agents.il.models import TransitionDiscriminator

            sn = bool(self.fc.get('adv_disc_spectral_norm', False))
            ln = self.fc.get('adv_disc_layernorm', None)
            ln = (not sn) if ln is None else bool(ln)
            units = [int(u) for u in self.fc.get('adv_disc_units', [128, 128])]
            self.D = TransitionDiscriminator({'obs': (self.d,)}, use_actions=False,
                                             mlp_kwargs={'units': units, 'norm_type': 'LayerNorm' if ln else None,
                                                         'act_type': 'SiLU'})
            if sn:
                for _, mod in list(self.D.named_modules()):
                    if isinstance(mod, torch.nn.Linear):
                        torch.nn.utils.parametrizations.spectral_norm(mod)
            self.D.load_state_dict(self.sd['adv_disc'])
            self.D.eval()
            self.clip = float(self.fc.get('adv_reward_clip', 10.0))
            assert self.fc.get('adv_reward', 'gail') == 'gail'
        if not self.adv or self.comb:
            self.score = self._transport_scorer()
            self.bank = self.norm(torch.stack([s[:-1] for s in load_demos(self.demo_path, 0, 8)]))

    def _transport_scorer(self):
        """cutgap.build_scorer for this branch: FOCUS's criterion and reward map from the run's config (focus-adv's
        _build_pseudo_rewards ends with _shape_rewards, so the shell gets it)."""
        from types import SimpleNamespace

        from mineral.agents.diffil.focus import FOCUS
        from mineral.agents.diffil.reward import build_focus_loss

        fc = self.fc
        assert fc.get('loss_mlp_features_dim') is None and fc.get('loss_feature_dims') is None
        assert fc.get('input_type', 'state') == 'state' and self.cfg.agent.network.get('encoder') is None
        lt = fc.get('adv_transport_loss_type', 'ot') if self.comb else fc.get('imitation_loss_type', 'ot')
        assert int(self.cfg.agent.shac.horizon_len) == T
        loss_fn = build_focus_loss(dict(fc, imitation_loss_type=lt), T, self.d, 'cpu')
        shell = SimpleNamespace(
            critic_reward_mapping=fc.get('critic_reward_mapping', 'log_exp'),
            critic_reward_shapping=fc.get('critic_reward_shapping', True),
            critic_reward_minus_cost=fc.get('critic_reward_minus_cost', None),
            critic_reward_normalize=fc.get('critic_reward_normalize', False),
            critic_reward_scale=self.scale, focus_config=fc, reward_shaper=self.shaper)
        shell._shape_rewards = lambda r: FOCUS._shape_rewards(shell, r)

        @torch.no_grad()
        def score(windows, bank):
            out = []
            for i in range(0, len(windows), cutgap.CHUNK):
                w = windows[i:i + cutgap.CHUNK]
                pad = w.shape[0] == bank.shape[0]  # BestOfK treats B == M as per-row experts, never the case in training
                if pad:
                    w = torch.cat([w, w[:1]])
                _, info = loss_fn(w, bank, sim_is_window=True)
                r = FOCUS._build_pseudo_rewards(shell, info['per_step_costs'])
                out.append(r[:-1] if pad else r)
            return torch.cat(out)

        return score

    def norm(self, x):
        return self.rms['obs'].normalize(x) if self.rms is not None else x

    @torch.no_grad()
    def per_step(self, seq, part=None):
        """seq [L + 1, d] raw states s_0 .. s_L -> rewards of the steps 1 .. L (r_t scores s_t, from s_(t-1) for D),
        nan where a step is not scored (transport: the tail shorter than a window). A combined run: part None the
        reward as trained (r_t / m_t + r_d / m_d), 't' / 'd' one term alone."""
        x = self.norm(seq.float())
        L = x.shape[0] - 1
        r_d = r_t = None
        if self.adv:
            logits = self.D.logits_from_features(torch.cat([x[:-1], x[1:]], -1))
            r = torch.nn.functional.softplus(logits).clamp(-self.clip, self.clip)
            r_d = self.shaper(r[None])[0] * self.scale
        if not self.adv or self.comb:
            r_t = torch.full((L,), float('nan'))
            nw = L // T
            if nw:
                w = x[1:1 + nw * T].reshape(nw, T, -1)
                r_t[:nw * T] = self.score(w, self.bank).reshape(-1).float()
        if not self.comb:
            return (r_d if self.adv else r_t).float()
        if part == 't':
            return r_t
        if part == 'd':
            return r_d.float()
        return (r_t / max(self.m_t, 1e-6) + r_d / max(self.m_d, 1e-6)).float()


def env_for(run_cfg, n, seed, noterm):
    from mineral.envs.dflex import make_envs
    from mineral.render.render_rollout import _prepare_dflex, env_config

    _prepare_dflex()
    cfg = env_config(str(run_cfg.task.env.env_name), n, 'cpu', seed, run_cfg)
    if noterm:
        cfg.task.env.early_termination = False
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed % (2 ** 32))
    return make_envs(cfg)


@torch.no_grad()
def rollout(env, act, steps, noterm):
    """[n, steps + 1, d] states (s_0 = reset), fallen flags [n, steps] (noterm envs), lengths [n] (first episode)."""
    obs = env.reset()
    n = obs.shape[0]
    X = torch.zeros(n, steps + 1, env.num_obs)
    X[:, 0] = obs.cpu().float()
    fallen = torch.zeros(n, steps, dtype=torch.bool)
    lens = torch.full((n,), steps, dtype=torch.long)
    live = torch.ones(n, dtype=torch.bool)
    for t in range(steps):
        obs, rew, done, info = env.step(act(obs))
        done = done.view(-1).bool().cpu()
        x = obs.detach().cpu().float().clone()
        if done.any() and info.get('obs_before_reset', None) is not None:
            x[done] = info['obs_before_reset'].detach().cpu().float()[done]
        X[:, t + 1] = x
        if noterm:
            fallen[:, t] = info['termination'].view(-1).bool().cpu()
        if not noterm:
            ended = live & done
            lens[ended] = t + 1
            live &= ~done
            if not live.any():
                X = X[:, :t + 2]
                fallen = fallen[:, :t + 1]
                break
    return X, fallen, lens


def mean(xs):
    xs = [float(v) for v in xs if np.isfinite(v)]
    return float(np.mean(xs)) if xs else float('nan')


def part_a(ids, seeds, n_eps, rows):
    from mineral.render.render_rollout import load_policy

    for task in [t for t in ('humanoid', 'snu_humanoid') if TASKS is None or t in TASKS]:
        probe = None
        for rname, arm in {**PART_A, 'comb': COMB['a']}.items():
            if REWARDS is not None and rname not in REWARDS:
                continue
            for seed in seeds:
                R = Reward(ids[(task, arm, seed)])
                env = env_for(R.cfg, n_eps, int(R.cfg.seed) + 12345, noterm=True)
                R.setup(env)
                if probe is None:  # the same probe states for every run of the task
                    expert = load_demos(demo_file(os.path.basename(R.demo_path).split('_noise')[0].split('_stand')[0]),
                                        8, 64)
                    zenv = env_for(R.cfg, 64, 4242, noterm=True)
                    Z, zf, _ = rollout(zenv, lambda o: torch.zeros(o.shape[0], zenv.num_actions), 400, noterm=True)
                    still = Z[:, 300:401]
                    speed = float((still[:, 1:] - still[:, :-1]).norm(dim=-1).mean())
                    probe = dict(expert=expert, still=still, still_fallen=float(zf[:, 299:400].float().mean()),
                                 still_speed=speed)
                    rows.append(dict(part='a', task=task, reward='probe', seed='', quantity='still_fallen_frac',
                                     value=probe['still_fallen']))
                    rows.append(dict(part='a', task=task, reward='probe', seed='', quantity='still_state_change',
                                     value=speed))
                act, _ = load_policy(R.logdir, env, 'cpu')
                X, fallen, _ = rollout(env, act, 1000, noterm=True)
                for name, part in comb_parts(rname):
                    rf, ru = [], []
                    for e in range(X.shape[0]):
                        r = R.per_step(X[e], part)
                        ok = torch.isfinite(r)
                        rf += r[ok & fallen[e]].tolist()
                        ru += r[ok & ~fallen[e]].tolist()
                    r_exp = torch.cat([R.per_step(s, part) for s in probe['expert']])
                    r_still = torch.cat([R.per_step(s, part) for s in probe['still']])
                    q = dict(fallen_frac=float(fallen.float().mean()), r_fallen=mean(rf), r_upright=mean(ru),
                             probe_r_expert=mean(r_exp.tolist()), probe_r_still=mean(r_still.tolist()))
                    for k, v in q.items():
                        rows.append(dict(part='a', task=task, reward=name, seed=seed, quantity=k, value=v))
                    print(f'(a) {task} {name} s{seed}: ' + ', '.join(f'{k} {v:.3f}' for k, v in q.items()), flush=True)


def part_b(ids, seeds, n_eps, rows):
    from mineral.render.render_rollout import load_policy

    for task in [t for t in ('hopper', 'humanoid') if TASKS is None or t in TASKS]:
        for seed in seeds:
            alive = Reward(ids[(task, ALIVE, seed)])
            aenv = env_for(alive.cfg, n_eps, int(alive.cfg.seed) + 12345, noterm=False)
            act, _ = load_policy(alive.logdir, aenv, 'cpu')
            A, _, lens = rollout(aenv, act, 1000, noterm=False)
            stand = [A[e, :int(lens[e]) + 1] for e in range(A.shape[0])]
            rows.append(dict(part='b', task=task, reward='alive', seed=seed, quantity='alive_len',
                             value=float(lens.float().mean())))
            rows.append(dict(part='b', task=task, reward='alive', seed=seed, quantity='alive_fwd_speed',
                             value=mean([float(s[:, 5].mean()) for s in stand])))
            for rname, arm in {**PART_B, 'comb': COMB['b']}.items():
                if REWARDS is not None and rname not in REWARDS:
                    continue
                R = Reward(ids[(task, arm, seed)])
                env = env_for(R.cfg, 1, 0, noterm=False)
                R.setup(env)
                clean = load_demos(demo_file(os.path.basename(R.demo_path).split('_noise')[0] + '.pt'), 8, 64)
                noisy = load_demos(R.demo_path, 0, 8)
                for name, part in comb_parts(rname):
                    q = dict(r_clean_expert=mean(torch.cat([R.per_step(s, part) for s in clean]).tolist()),
                             r_standing=mean(torch.cat([R.per_step(s, part) for s in stand]).tolist()),
                             r_noisy_demos=mean(torch.cat([R.per_step(s, part) for s in noisy]).tolist()))
                    for k, v in q.items():
                        rows.append(dict(part='b', task=task, reward=name, seed=seed, quantity=k, value=v))
                    print(f'(b) {task} {name} s{seed}: ' + ', '.join(f'{k} {v:.3f}' for k, v in q.items()), flush=True)


def summarize(paths):
    """Means over the seeds of the per-run rows of one or more TSVs -> r42_diag.md and r42_diag_values.tex."""
    rows = []
    for p in paths:
        with open(p) as f:
            rows += list(csv.DictReader(f, delimiter='\t'))
    with open(os.path.join(table.DATA, 'r42_diag.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=['part', 'task', 'reward', 'seed', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    agg = {}
    for r in rows:
        agg.setdefault((r['part'], r['task'], r['reward'], r['quantity']), []).append(float(r['value']))
    vals = {f'diag2:{t}:{rw}:{q}': f'{np.nanmean(v):.3f}' for (_, t, rw, q), v in agg.items()}
    vals.update({f'diag2:{t}:{rw}:{q}:n': str(len(v)) for (_, t, rw, q), v in agg.items() if rw != 'probe'})
    names = {'humanoid': 'Humanoid', 'snu_humanoid': 'SNU Humanoid', 'hopper': 'Hopper'}
    md = ['## R42 (1): the reward of a fallen body and the reward under noise', '',
          'Means over the seeds (100 / 200 / 300) of each run\'s own final reward, per step, in its normalised state space.', '',
          '### (a) Trained without termination: reward on fallen and upright steps of the final policy; probe states', '',
          '| task | reward | fallen fraction | r fallen | r upright | probe: expert | probe: fallen, still | still / expert |',
          '|:-|:-|-:|-:|-:|-:|-:|-:|']
    g = lambda *k: np.nanmean(agg.get(k, [float('nan')]))  # noqa: E731
    for t in ('humanoid', 'snu_humanoid'):
        for rw in ('transport', 'sn', 'gp', 'comb', 'comb_t', 'comb_d'):
            if ('a', t, rw, 'fallen_frac') not in agg:
                continue
            e, st = g('a', t, rw, 'probe_r_expert'), g('a', t, rw, 'probe_r_still')
            vals[f'diag2:{t}:{rw}:still_over_expert'] = f'{st / e:.3f}'
            md.append(f"| {names[t]} | {rw} | {g('a', t, rw, 'fallen_frac'):.2f} | {g('a', t, rw, 'r_fallen'):.3f} | "
                      f"{g('a', t, rw, 'r_upright'):.3f} | {e:.3f} | {st:.3f} | {st / e:.2f} |")
        if ('a', t, 'probe', 'still_fallen_frac') in agg:
            md.append(f"| {names[t]} | probe | still bodies fallen {g('a', t, 'probe', 'still_fallen_frac'):.2f}, "
                      f"mean state change per step {g('a', t, 'probe', 'still_state_change'):.4f} | | | | | |")
    md += ['', '### (b) sigma 2: reward on clean expert episodes, the standing policy and the noisy demonstrations', '',
           '| task | reward | clean expert | standing policy | noisy demos | expert > standing | noisy / expert |',
           '|:-|:-|-:|-:|-:|:-|-:|']
    for t in ('hopper', 'humanoid'):
        for rw in ('transport', 'transport_l2', 'sn', 'gp', 'comb', 'comb_t', 'comb_d'):
            if ('b', t, rw, 'r_clean_expert') not in agg:
                continue
            ce, sp, nd = g('b', t, rw, 'r_clean_expert'), g('b', t, rw, 'r_standing'), g('b', t, rw, 'r_noisy_demos')
            vals[f'diag2:{t}:{rw}:noisy_over_expert'] = f'{nd / ce:.3f}'
            vals[f'diag2:{t}:{rw}:standing_over_expert'] = f'{sp / ce:.3f}'
            md.append(f"| {names[t]} | {rw} | {ce:.3f} | {sp:.3f} | {nd:.3f} | {'yes' if ce > sp else 'no'} | {nd / ce:.2f} |")
        if ('b', t, 'alive', 'alive_len') in agg:
            md.append(f"| {names[t]} | standing policy | length {g('b', t, 'alive', 'alive_len'):.0f}, forward speed "
                      f"{g('b', t, 'alive', 'alive_fwd_speed'):.2f} | | | | |")
    with open(os.path.join(table.TABLES, 'r42_diag.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r42_diag_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r42_diag.py (writer R42 (1)); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))
    print(f'{len(vals)} macros')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', nargs='+', default=['a', 'b'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[100, 200, 300])
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--tasks', nargs='+', default=None, help='restrict to these tasks (test runs)')
    ap.add_argument('--rewards', nargs='+', default=None, help='restrict to these rewards (e.g. comb, writer R44 (2))')
    ap.add_argument('--out', default=os.path.join(table.DATA, 'r42_diag.tsv'))
    ap.add_argument('--summarize', nargs='+', default=None, metavar='TSV', help='only write the tables from these TSVs')
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.summarize)
    global TASKS, REWARDS
    TASKS, REWARDS = a.tasks, a.rewards
    torch.set_num_threads(a.threads)
    ids = run_ids()
    rows = []
    if 'a' in a.part:
        part_a(ids, a.seeds, a.episodes, rows)
    if 'b' in a.part:
        part_b(ids, a.seeds, a.episodes, rows)
    with open(a.out, 'w') as f:
        w = csv.DictWriter(f, fieldnames=['part', 'task', 'reward', 'seed', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {a.out} ({len(rows)} rows)')


if __name__ == '__main__':
    main()
