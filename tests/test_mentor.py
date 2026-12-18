"""MENTOR simulator maps, Stage I inversion and rejoin teacher on real DFlex envs (GPU only).

The stored demo actions are read here only to check the simulator maps and the inversion;
the MENTOR agent itself never reads them.
"""

import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DEMOS = {
    'hopper': ROOT / 'experts/demos/DFlex_hopper_demos128_return4812_len1000.pt',
    'ant': ROOT / 'experts/demos/DFlex_ant_demos128_return9318_len1000.pt',
    'humanoid': ROOT / 'experts/demos/DFlex_humanoid_demos128_return8116_len984.pt',
}
CARTPOLE = ROOT / 'experts/demos/DFlex_cartpoleswingup_demos128_return-286_len240.pt'
DEV = 'cuda:0'


def _load(env, n_traj=1):
    d = torch.load(DEMOS[env], map_location=DEV)
    return d['obs']['obs'][:n_traj], d['next_obs']['obs'][:n_traj], d['act'][:n_traj]


@unittest.skipUnless(torch.cuda.is_available(), 'needs a CUDA device for DFlex')
class MentorSimTests(unittest.TestCase):
    def _step(self, env, n):
        from mineral.agents.diffil.mentor_sim import OneStep, SimCounter, get_spec

        spec = get_spec(env)
        return spec, OneStep(spec, n, DEV, SimCounter())

    def test_maps_reproduce_demo_transitions(self):
        for env, path in DEMOS.items():
            if not path.exists():
                continue
            with self.subTest(env=env):
                n = 256
                spec, step = self._step(env, n)
                obs, nxt, act = _load(env)
                D = spec.obs_dim
                s, s1, a = obs[0, 100 : 100 + n, :D], nxt[0, 100 : 100 + n, :D], act[0, 100 : 100 + n]
                pred = step(s, a.clamp(-1, 1), grad=False)
                rel = (pred - s1).norm(dim=-1) / (s1 - s).norm(dim=-1).clamp_min(1e-9)
                self.assertLess(rel.median().item(), 1e-3, f'{env}: rel residual median {rel.median().item():.2e}')
                self.assertEqual(step.counter.fwd, n)

    @unittest.skipUnless(CARTPOLE.exists(), 'CartPole demos missing')
    def test_cartpole_replay_across_angle_boundary(self):
        # every transition of the 8 training demos, the worst one (not the median): the pole joint's spring sees the
        # unwrapped angle, so a state read a full turn off gives a wrong step (results review of 18 Dec, V1)
        d = torch.load(CARTPOLE, map_location=DEV, weights_only=False)
        L = d['lengths'][:8]
        valid = torch.arange(d['obs']['obs'].shape[1], device=DEV)[None] < L.to(DEV)[:, None]
        s, s1, a = d['obs']['obs'][:8][valid], d['next_obs']['obs'][:8][valid], d['act'][:8][valid]
        n = s.shape[0]
        spec, step = self._step('cartpoleswingup', n)
        th = torch.atan2(s[:, 2], s[:, 3])
        self.assertGreater(int((th > 0).sum()), 0, 'no demo state beyond the principal branch: the test checks nothing')
        pred = step(s, a.clamp(-1, 1), grad=False)
        rel = (pred - s1).norm(dim=-1) / (s1 - s).norm(dim=-1).clamp_min(1e-9)
        self.assertLess(rel.max().item(), 1e-3, f'worst rel residual {rel.max().item():.2e} over {n} transitions')

    def test_step_is_differentiable(self):
        spec, step = self._step('hopper', 64)
        obs, nxt, _ = _load('hopper')
        a = torch.zeros(64, spec.act_dim, device=DEV, requires_grad=True)
        loss = ((step(obs[0, :64, :11], a) - nxt[0, :64, :11]) ** 2).sum()
        loss.backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertGreater(a.grad.abs().sum().item(), 0)
        self.assertEqual(step.counter.fwdbwd, 64)

    def test_lm_inversion_recovers_actions(self):
        from mineral.agents.diffil.mentor import lm_invert

        n = 512
        spec, step = self._step('hopper', n)
        obs, nxt, act = _load('hopper')
        s, s1 = obs[0, :n, :11], nxt[0, :n, :11]
        w = 1.0 / (s1 - s).std(0)
        a_hat, cost = lm_invert(step, s, s1, w, iters=5, starts=1)
        err = (a_hat - act[0, :n].clamp(-1, 1)).abs()
        self.assertLess(err.median().item(), 1e-3)
        self.assertLess(cost.median().item(), 1e-6)

    def test_rejoin_teacher_on_demo_states(self):
        from omegaconf import OmegaConf

        from mineral.agents.diffil.mentor import RejoinTeacher
        from mineral.agents.diffil.mentor_sim import SimCounter, get_spec

        spec = get_spec('hopper')
        obs, nxt, act = _load('hopper', n_traj=3)
        S, S1 = obs[..., :11].contiguous(), nxt[..., :11].contiguous()
        A = act.clamp(-1, 1)  # stand-in for Stage I output
        lengths = torch.full((3,), S.shape[1], device=DEV, dtype=torch.long)
        cfg = OmegaConf.create(
            {
                'horizon': 8,
                'num_windows': 3,
                'screen': True,
                'iters': 5,
                'lr': 0.2,
                'action_reg': 0.05,
                'phase_offsets': [-2, 0, 2],
                'batch': 32,
            }
        )
        counter = SimCounter()
        teacher = RejoinTeacher(spec, S, S1, A, lengths, 32, DEV, counter, cfg)
        x = S[0, 200:232] + 0.01 * torch.randn(32, 11, device=DEV)
        labels, cost = teacher.label(x)
        self.assertEqual(labels.shape, (32, 3))
        self.assertTrue(((labels >= -1) & (labels <= 1)).all())
        self.assertLess(cost.median().item(), 1.0)
        # screening (3 windows x 8 steps forward) + 5 Adam iterations and a final forward on the best window
        self.assertEqual(counter.fwd, 32 * 3 * 8 + 32 * 8)
        self.assertEqual(counter.fwdbwd, 32 * 8 * 5)


if __name__ == '__main__':
    unittest.main()


@unittest.skipUnless(torch.cuda.is_available(), 'needs a CUDA device for DFlex')
class MentorSNUTests(unittest.TestCase):
    """SNU: 152 muscle actions, activation = (clip(a) * 0.5 + 0.5) * strength, no hidden state."""

    def test_map_reproduces_env_steps_and_tanh_inversion_converges(self):
        from mineral.agents.diffil.mentor import lm_invert
        from mineral.agents.diffil.mentor_sim import OneStep, SimCounter, get_spec

        spec, n = get_spec('snu_humanoid'), 32
        env = spec.make_env(n, DEV, seed=3, stochastic_init=True)
        env.reset()
        torch.manual_seed(0)
        with torch.no_grad():
            for _ in range(20):
                env.step(torch.rand(n, 152, device=DEV) * 2 - 1)
            obs = env.obs_buf.clone()
            a = torch.rand(n, 152, device=DEV) * 2 - 1
            env.step(a)
            nxt = env.obs_buf.clone()
        alive = nxt[:, 0] > 0.5
        step = OneStep(spec, n, DEV, SimCounter())
        pred = step(obs, a, grad=False)
        rel = ((pred - nxt).norm(dim=-1) / (nxt - obs).norm(dim=-1).clamp_min(1e-9))[alive]
        self.assertLess(rel.median().item(), 1e-4)  # exact up to float32: the next state needs no hidden state
        w = 1.0 / (nxt - obs).std(0).clamp_min(1e-8)
        before = (((step(obs, torch.zeros_like(a), grad=False) - nxt) * w) ** 2).sum(-1)
        a_hat, cost = lm_invert(step, obs, nxt, w, iters=3, param='tanh', reg=1e-4)
        self.assertTrue(((a_hat >= -1) & (a_hat <= 1)).all())  # float32 tanh can round to +-1
        self.assertLess(cost[alive].median().item(), 0.1 * before[alive].median().item())
