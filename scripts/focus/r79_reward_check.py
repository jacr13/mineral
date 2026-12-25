"""Writer R79: the detached per-state reward of the PPO arm sc_w1_mpo_n4096 against FOCUS's (the default f_fix_win1__anneal)
on identical observations, candidates and running statistics. No training, CPU.

usage (from the code-adv checkout): python scripts/focus/r79_reward_check.py [--tasks ant humanoid snu_humanoid]

Per task: both configs are composed exactly as a job composes them (spawner overrides + Hydra), from the R79 task file of
the PPO arm (tasks/focus/p32ppow1probe/<task>_sc_w1_mpo_n4096.yaml) and the default's (tasks/focus/p11window/
<task>_f_fix_win1__anneal.yaml). (1) The reward-defining keys of agent.focus are compared, and each agent's reward
shaper. (2) One window of states [B = 64, T = 32] (the first eight demonstrations' states plus noise) and one running
normaliser fitted to it are scored by FOCUS._transport_rewards (FOCUS's own method) and by
DetachedOTRewardMixin._compute_detached_ot_rewards (the PPO arm's), each with its own loss built by its own code path, with
the global RNG reset before each call (identical sampled candidates). Per-step rewards must agree to float tolerance.
"""
import argparse, json, os, sys, types

import torch
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

sys.path.insert(0, os.getcwd())
import spawner  # noqa: E402
from mineral.agents.diffil.focus import FOCUS  # noqa: E402
from mineral.agents.diffil.reward import DetachedOTRewardMixin, build_focus_loss  # noqa: E402
from mineral.common.reward_shaper import RewardShaper  # noqa: E402
from mineral.common.normalizers import RunningMeanStd  # noqa: E402

KEYS = ['imitation_loss_type', 'input_type', 'loss_ot_cost_type', 'loss_best_of_k_k', 'loss_best_of_k_tau', 'loss_best_of_k_relative',
        'loss_cost_units', 'loss_sub_window', 'loss_best_of_k_candidates', 'loss_best_of_k_select', 'loss_norm',
        'critic_reward_mapping', 'critic_reward_shapping', 'critic_reward_minus_cost', 'critic_reward_normalize',
        'critic_reward_scale']
SHARED = os.path.expanduser('~/Desktop/ilfo_simlab/shared/demos')


def composed(path):
    b = yaml.safe_load(open(path))
    for k in ('spawner', 'sweep', 'logdir'):
        b.pop(k, None)
    ov = [o.strip().replace('"', '') for o in spawner._build_overrides(b, 'local', indent='')]
    with initialize_config_dir(config_dir=os.path.abspath('mineral/cfgs'), version_base=None):
        return compose(config_name='config', overrides=ov)


class Timer:
    def start(self, *a):
        pass

    def end(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', nargs='+', default=['ant', 'humanoid', 'snu_humanoid'])
    ap.add_argument('--out', default='../results/data/r79_reward_check.json')
    a = ap.parse_args()
    rec, ok_all = {}, True
    for task in a.tasks:
        cp = composed(f'tasks/focus/p32ppow1probe/{task}_sc_w1_mpo_n4096.yaml')
        cf = composed(f'tasks/focus/p11window/{task}_f_fix_win1__anneal.yaml')
        fp, ff = OmegaConf.to_container(cp.agent.focus, resolve=True), OmegaConf.to_container(cf.agent.focus, resolve=True)
        keydiff = {k: (ff.get(k), fp.get(k)) for k in KEYS if ff.get(k) != fp.get(k)}
        demos_same = (ff['demos']['path'] == fp['demos']['path'], int(ff['demos']['n_trajs']) == int(fp['demos']['n_trajs']))
        rs_f = OmegaConf.to_container(cf.agent.shac.reward_shaper, resolve=True)
        rs_p = OmegaConf.to_container(cp.agent.ppo.reward_shaper, resolve=True)
        # common inputs: the run's own demonstration file (shared copy), a window of perturbed demonstration states
        dpath = os.path.join(SHARED, os.path.basename(fp['demos']['path']))
        for c in (fp, ff):
            c['demos'] = dict(c['demos'], path=dpath)
        torch.manual_seed(1)
        D = torch.load(dpath, map_location='cpu', weights_only=False)
        X = D['obs']['obs'][:8].float()
        d = X.shape[-1]
        idx = torch.randint(0, X.shape[1] - 32, (64,))
        win = torch.stack([X[i % 8, s:s + 32] for i, s in enumerate(idx)]) + 0.3 * torch.randn(64, 32, d)
        rms = {'obs': RunningMeanStd((d,))}
        rms['obs'].update(win.reshape(-1, d))

        # FOCUS path (its own method on a minimal agent: no encoder, no feature selection, no pairs, obs_rms normalisation)
        f = types.SimpleNamespace(focus_config=ff, loss_norm_stats=None, obs_rms=rms, loss_feature_dims=None, loss_pair_order=None,
                                  timer=Timer(), _a1_transport=None, loss_sub_window=1, horizon_len=32,
                                  critic_reward_mapping=ff['critic_reward_mapping'], critic_reward_shapping=ff['critic_reward_shapping'],
                                  critic_reward_normalize=ff['critic_reward_normalize'], critic_reward_scale=ff['critic_reward_scale'],
                                  critic_reward_minus_cost=ff.get('critic_reward_minus_cost'), reward_shaper=RewardShaper(**rs_f))
        from mineral.common.demos import get_demos
        f.demos = get_demos('cpu', **ff['demos'])
        f._encode_window = lambda o: o['obs']
        f._maybe_save_plan_heatmaps = lambda info: None
        f._build_pseudo_rewards = types.MethodType(FOCUS._build_pseudo_rewards, f)
        f._shape_rewards = types.MethodType(FOCUS._shape_rewards, f)
        cfg = dict(ff, imitation_loss_type=ff['imitation_loss_type'])
        f.loss_fn = build_focus_loss(cfg, 1, d, 'cpu')
        torch.manual_seed(123)
        r_f, c_f, _, _ = FOCUS._transport_rewards(f, {'obs': rms['obs'].normalize(win)}, rms)  # FOCUS scores a normalised window

        # PPO arm path (the mixin's own init and reward)
        p = types.SimpleNamespace(full_cfg=OmegaConf.create({'agent': {'focus': fp}, 'seed': 10}), device='cpu', obs_rms=rms,
                                  _ot_reward_horizon=32, reward_shaper=RewardShaper(**rs_p))
        p._encode_ot_obs = lambda o: o['obs']
        p._normalize_ot_obs = DetachedOTRewardMixin._normalize_ot_obs
        DetachedOTRewardMixin._init_detached_ot_reward(p)
        p._shape_rewards = types.MethodType(DetachedOTRewardMixin._shape_rewards, p)
        torch.manual_seed(123)
        r_p = DetachedOTRewardMixin._compute_detached_ot_rewards(p, {'obs': [win[:, t] for t in range(32)]}, rms)
        err = float((r_f - r_p).abs().max())
        # keys unset in the PPO config take build_focus_loss's defaults: compare the two built losses' scalar settings
        sf = {k: v for k, v in vars(f.loss_fn).items() if isinstance(v, (int, float, str, bool, type(None))) and not k.startswith('_')}
        sp = {k: v for k, v in vars(p.loss_fn).items() if isinstance(v, (int, float, str, bool, type(None))) and not k.startswith('_')}
        loss_diff = {k: (sf.get(k), sp.get(k)) for k in set(sf) | set(sp) if sf.get(k) != sp.get(k) and k != 'pair_reverse_seed'}
        keydiff = {k: v for k, v in keydiff.items() if not (v[1] is None and k != 'loss_norm')}  # unset -> default, checked above
        if keydiff.get('loss_norm') == ('agent', None):  # the PPO mixin always normalises with the agent's obs_rms
            keydiff.pop('loss_norm')
        ok = not loss_diff and not keydiff and all(demos_same) and rs_f == rs_p and err < 1e-5 and p.ot_sub_window == 1
        ok_all &= ok
        rec[task] = dict(ok=ok, reward_key_differences=keydiff, built_loss_differences=loss_diff, demos_same_path_and_n=demos_same, reward_shaper_focus=rs_f,
                         reward_shaper_ppo=rs_p, ppo_sub_window=p.ot_sub_window, max_abs_reward_diff=err,
                         reward_mean=float(r_f.mean()), reward_std=float(r_f.std()), shape=list(r_f.shape))
        print(f"{'PASS' if ok else 'FAIL'} {task}: key diffs {keydiff or 'none'}, built-loss diffs {loss_diff or 'none'}, demos {demos_same}, shaper focus {rs_f} / ppo {rs_p}, "
              f"sub-window {p.ot_sub_window}, max |r_focus - r_ppo| {err:.2e} (reward mean {float(r_f.mean()):.3f})")
    json.dump(dict(rec, all_ok=bool(ok_all)), open(a.out, 'w'), indent=1)
    print('ALL PASS' if ok_all else 'SOME CHECKS FAILED')
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
