"""R74 pre-launch check for the Warp Drone pilot (p27drone): frames and gradients, no training.

usage (from the checkout): python scripts/focus/r74_drone_check.py [--demos PATH] [--device cuda:0] [--out FILE]

Checks
1. env frame: obs is 18-d, obs[:, 0:3] == position - target, obs[:, 3:12] a rotation, obs[:, 12:15] == linear velocity,
   obs[:, 15:18] == angular velocity (state read from the env, not from the observation).
2. demo frame: demos are [N, 300, 18], rotation block orthonormal, channels 12:15 match finite differences of
   channels 0:3 (dt = 1/60), final 60 steps within 0.1 m, start distances in the env's reset range.
3. gradients: 32-step unroll of DroneEnv(64, no_grad=False) with a linear tanh policy; the window-1 matching cost
   (soft minimum over demo frames of the squared 18-d distance) is backpropagated to the policy; gradients must be
   finite and nonzero, and the first-step gradient through the Warp step is compared with central differences.
Prints PASS / FAIL per item and writes a JSON record (--out).
"""
import argparse, json, math, os, sys

import torch

sys.path.insert(0, os.getcwd())
from mineral.envs.drone import DroneEnv, quat_to_mat  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--demos', default='experts/demos/Warp_Drone_demos128_return251_len300.pt')
p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
p.add_argument('--n_envs', type=int, default=64)
p.add_argument('--steps', type=int, default=32)
p.add_argument('--out', default=None)
a = p.parse_args()
torch.manual_seed(0)
rec, ok_all = {'device': a.device}, True


def check(name, ok, **info):
    global ok_all
    ok_all &= bool(ok)
    rec[name] = dict(ok=bool(ok), **{k: (float(v) if torch.is_tensor(v) else v) for k, v in info.items()})
    print(f"{'PASS' if ok else 'FAIL'} {name} " + ' '.join(f'{k}={rec[name][k]}' for k in info))


# 1. env frame
env = DroneEnv(a.n_envs, a.device, seed=0, no_grad=False, obs_frame='relative')
o = env.reset()['obs']
for _ in range(3):  # a few random steps so that velocities are nonzero
    o = env.step(torch.rand(a.n_envs, 4, device=a.device) * 2 - 1)[0]
    o = o['obs'] if isinstance(o, dict) else o
q, qd, tgt = env.body_q.detach(), env.body_qd.detach(), env.target.detach()
o = o.detach()
check('env_obs_dim', o.shape[-1] == 18, dim=o.shape[-1])
check('env_rel_position', (o[:, 0:3] - (q[:, 0:3] - tgt)).abs().max() < 1e-5, max_err=(o[:, 0:3] - (q[:, 0:3] - tgt)).abs().max())
check('env_rotation', (o[:, 3:12] - quat_to_mat(q[:, 3:7])).abs().max() < 1e-5, max_err=(o[:, 3:12] - quat_to_mat(q[:, 3:7])).abs().max())
check('env_velocities', max((o[:, 12:15] - qd[:, 3:6]).abs().max(), (o[:, 15:18] - qd[:, 0:3]).abs().max()) < 1e-5,
      v_err=(o[:, 12:15] - qd[:, 3:6]).abs().max(), w_err=(o[:, 15:18] - qd[:, 0:3]).abs().max())
env.reset()
d0_env = env.obs()[:, 0:3].detach().norm(dim=-1)

# 2. demo frame
D = torch.load(a.demos, map_location='cpu', weights_only=False)
X = D['obs']['obs'] if isinstance(D['obs'], dict) else D['obs']
check('demo_shape', tuple(X.shape[1:]) == (300, 18), shape=list(X.shape))
R = X[..., 3:12].reshape(-1, 3, 3)
orth = (R @ R.transpose(1, 2) - torch.eye(3)).abs().max()
check('demo_rotation_orthonormal', orth < 1e-3, max_err=orth)
fd_v = (X[:, 1:, 0:3] - X[:, :-1, 0:3]) * 60.0
v_mid = 0.5 * (X[:, 1:, 12:15] + X[:, :-1, 12:15])
rel = ((fd_v - v_mid).norm(dim=-1).mean() / v_mid.norm(dim=-1).mean())
rel_w = ((fd_v - 0.5 * (X[:, 1:, 15:18] + X[:, :-1, 15:18])).norm(dim=-1).mean() / v_mid.norm(dim=-1).mean())
check('demo_velocity_channels', rel < 0.1 and rel_w > 0.3, fd_rel_err_v=rel, fd_rel_err_if_w=rel_w)
hold = X[:, -60:, 0:3].norm(dim=-1).max()
check('demo_final_hold', hold < 0.1, max_dist_last60=hold)
d0_dem = X[:, 0, 0:3].norm(dim=-1)
qs = torch.tensor([0.1, 0.5, 0.9])
check('demo_start_range', abs(d0_dem.median() - d0_env.median()) < 0.25 * d0_env.median(),
      demo_q=[round(float(x), 3) for x in d0_dem.quantile(qs)], env_q=[round(float(x), 3) for x in d0_env.cpu().quantile(qs)])

# 3. gradients through the Warp step with a window-1 matching cost
bank = X[:8].reshape(-1, 18).to(a.device)  # n_trajs 8, as in the task files
W = (0.1 * torch.randn(18, 4, device=a.device)).requires_grad_()
b = torch.zeros(4, device=a.device, requires_grad=True)


def rollout(W, b, steps):
    env.reset()
    env.clear_grad()
    obs, cost = env.obs(), 0.0
    for _ in range(steps):
        act = torch.tanh(obs @ W + b)
        obs = env.step(act)[0]
        obs = obs['obs'] if isinstance(obs, dict) else obs
        d2 = torch.cdist(obs, bank).pow(2)
        cost = cost - 0.1 * torch.logsumexp(-d2 / 0.1, dim=1).mean()
    return cost / steps


env.gen.manual_seed(1)
c = rollout(W, b, a.steps)
gW, gb = torch.autograd.grad(c, (W, b))
fin = bool(torch.isfinite(gW).all() and torch.isfinite(gb).all())
check('grad_finite_nonzero', fin and gW.norm() > 0 and gb.norm() > 0, cost=c.detach(), gW=gW.norm(), gb=gb.norm())
# central differences on the bias, short horizon (same resets via the env generator)
h, k = 1e-3, 4
env.gen.manual_seed(1)
c1 = rollout(W, b, k)
g1 = torch.autograd.grad(c1, b)[0]
fd = torch.zeros(4)
with torch.no_grad():
    for i in range(4):
        e = torch.zeros(4, device=a.device)
        e[i] = h
        env.gen.manual_seed(1); cp = rollout(W, b + e, k)
        env.gen.manual_seed(1); cm = rollout(W, b - e, k)
        fd[i] = (cp - cm) / (2 * h)
cos = torch.nn.functional.cosine_similarity(g1.cpu(), fd, dim=0)
check('grad_vs_central_diff', cos > 0.9, cosine=cos, grad=[round(float(x), 5) for x in g1], fd=[round(float(x), 5) for x in fd])

rec['all_ok'] = bool(ok_all)
print('ALL PASS' if ok_all else 'SOME CHECKS FAILED')
if a.out:
    json.dump(rec, open(a.out, 'w'), indent=1)
sys.exit(0 if ok_all else 1)
