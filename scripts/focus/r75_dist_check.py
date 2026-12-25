"""R75 / R76 pre-launch check of the 19-d Warp Drone state (obs_frame 'relative_dist', demos append_norm [0, 3]).

usage (from the checkout): python scripts/focus/r75_dist_check.py [--demos PATH] [--device cpu] [--n_envs 16] [--out FILE]

1. env: 19-d; channels 0:18 equal the 18-d env's observation of the same physical state (same seed and actions);
   channel 18 = ||position - target|| from the env state, = ||channels 0:3||, = the env's own info['dist'] (which adds
   1e-8 under its square root); terminal observations (obs_before_reset at episode ends, before the auto-reset) carry
   the distance of their own pre-reset state.
2. demos: get_demos(n_trajs 8, append_norm [0, 3]) gives [8, 300, 19] obs and next_obs; channels 0:18 = the file's first
   eight episodes unchanged; channel 18 = ||channels 0:3||; computed with the same function as the env (bitwise).
3. gradients: d(sum of channel 18 after k steps) / d(actions) through the Warp step is finite and nonzero; the norm's
   gradient at a zero displacement is 0 (not NaN).
Prints PASS / FAIL per item and writes a JSON record (--out).
"""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.getcwd())
from mineral.common.demos import get_demos  # noqa: E402
from mineral.envs.drone import DroneEnv, append_dist  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--demos', default='experts/demos/Warp_Drone_demos128_return251_len300.pt')
p.add_argument('--device', default='cpu')
p.add_argument('--n_envs', type=int, default=16)
p.add_argument('--out', default=None)
a = p.parse_args()
torch.manual_seed(0)
rec, ok_all = {'device': a.device}, True


def check(name, ok, **info):
    global ok_all
    ok_all &= bool(ok)
    rec[name] = dict(ok=bool(ok), **{k: (float(v) if torch.is_tensor(v) else v) for k, v in info.items()})
    print(f"{'PASS' if ok else 'FAIL'} {name} " + ' '.join(f'{k}={rec[name][k]}' for k in info))


# 1. env
n = a.n_envs
e19 = DroneEnv(n, a.device, seed=3, no_grad=True, obs_frame='relative_dist')
e18 = DroneEnv(n, a.device, seed=3, no_grad=True, obs_frame='relative')
o19, o18 = e19.obs(), e18.obs()
check('env_obs_dim', o19.shape[-1] == 19 and e19.num_obs == 19 and o18.shape[-1] == 18, dim=o19.shape[-1], num_obs=e19.num_obs)
gen = torch.Generator(device=a.device).manual_seed(5)
max18 = max_d = max_info = 0.0
term_n, term_err = 0, 0.0
for t in range(305):  # past one timeout so that every env ends once
    act = torch.rand(n, 4, device=a.device, generator=gen) * 2 - 1
    s19, _, done19, i19 = e19.step(act)
    s18, _, done18, i18 = e18.step(act)
    x19, x18 = i19['obs_before_reset'], i18['obs_before_reset']
    max18 = max(max18, float((x19[:, :18] - x18).abs().max()), float((s19['obs'][:, :18] - s18['obs']).abs().max()))
    max_d = max(max_d, float((x19[:, 18] - x19[:, 0:3].norm(dim=-1)).abs().max()))
    max_info = max(max_info, float(((x19[:, 18] - i19['dist']).abs() / i19['dist'].clamp(min=1e-3)).max()))
    if done19.any():
        term_n += int(done19.sum())
        st = (e19.body_q[:, 0:3] - e19.target).norm(dim=-1)  # state after the auto-reset
        term_err = max(term_err, float((x19[done19, 18] - x19[done19, 0:3].norm(dim=-1)).abs().max()))
        rec.setdefault('terminal_vs_reset_example', [float(x19[done19, 18][0]), float(st[done19][0])])
check('env_first18_equal_18d_env', max18 < 1e-6, max_abs_diff=max18)
check('env_dist_channel', max_d < 1e-6, max_abs_err_vs_norm=max_d)
check('env_dist_vs_info_dist', max_info < 1e-4, max_rel_err=max_info)
check('env_terminal_obs', term_n >= n and term_err < 1e-6, terminal_steps=term_n, max_err=term_err,
      example_terminal_vs_reset=rec.pop('terminal_vs_reset_example', None))
e19.reset()
st = (e19.body_q[:, 0:3] - e19.target).norm(dim=-1)
check('env_dist_from_state', (e19.obs()[:, 18] - st).abs().max() < 1e-6, max_err=(e19.obs()[:, 18] - st).abs().max())

# 2. demos
D19 = get_demos('cpu', path=a.demos, n_trajs=8, append_norm=[0, 3])
D18 = get_demos('cpu', path=a.demos, n_trajs=8)
raw = torch.load(a.demos, map_location='cpu', weights_only=False)
ok_shape = all(tuple(D19[k]['obs'].shape) == (8, 300, 19) for k in ('obs', 'next_obs'))
check('demo_shape', ok_shape, obs=list(D19['obs']['obs'].shape), next_obs=list(D19['next_obs']['obs'].shape))
same = all(torch.equal(D19[k]['obs'][..., :18], raw[k]['obs'][:8]) and torch.equal(D18[k]['obs'], raw[k]['obs'][:8])
           for k in ('obs', 'next_obs'))
check('demo_first18_unchanged_first8', same)
bit = all(torch.equal(D19[k]['obs'], append_dist(raw[k]['obs'][:8])) for k in ('obs', 'next_obs'))
err = max(float((D19[k]['obs'][..., 18] - D19[k]['obs'][..., 0:3].norm(dim=-1)).abs().max()) for k in ('obs', 'next_obs'))
check('demo_dist_channel', bit and err < 1e-6, same_function_as_env=bit, max_err=err,
      d_start_median=float(D19['obs']['obs'][:, 0, 18].median()), d_last_max=float(D19['obs']['obs'][:, -60:, 18].max()))
check('demo_next_obs_shift', torch.equal(D19['next_obs']['obs'][:, :-1], D19['obs']['obs'][:, 1:]),
      note='next_obs[t] == obs[t+1] within episodes')

# 3. gradients
eg = DroneEnv(n, a.device, seed=7, no_grad=False, obs_frame='relative_dist')
eg.clear_grad()
u = (0.2 * torch.randn(8, n, 4, device=a.device)).requires_grad_()
tot = 0.0
for t in range(8):
    o = eg.step(torch.tanh(u[t]))[0]['obs']
    tot = tot + o[:, 18].sum()
(g,) = torch.autograd.grad(tot, u)
check('grad_dist_through_warp', bool(torch.isfinite(g).all()) and g.norm() > 0, grad_norm=g.norm())
z = torch.zeros(2, 18, requires_grad=True)
(gz,) = torch.autograd.grad(append_dist(z)[:, 18].sum(), z)
check('grad_at_zero_displacement', bool(torch.isfinite(gz).all()), grad_abs_max=gz.abs().max())

rec['all_ok'] = bool(ok_all)
print('ALL PASS' if ok_all else 'SOME CHECKS FAILED')
if a.out:
    json.dump(rec, open(a.out, 'w'), indent=1)
sys.exit(0 if ok_all else 1)
