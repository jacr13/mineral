"""Writer R72, mechanism check (existing checkpoints only, no training): where the reward gradient points on SNU for standing and
walking states, under six ways of combining matches.

usage (code-adv, CPU): CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/r72_grad.py [--seeds 100 200 300 400 500]

Per seed: probe states as R51 (r49_audit.probes): 'standing' = the constant-reward control's final policy (f_fix_ab_alive__anneal,
same seed, 8 deterministic episodes), 'walking' = 8 held-out clean expert episodes (demonstrations 8..15). One frozen learner normaliser
and one bank per seed: the final obs_rms of the default run (p11window f_fix_win1__anneal, same seed) and its eight demonstrations,
normalised by it; the same for every reward. Rewards (the default's config, only the combination rule / bank changes; the training
derivative, i.e. the relative soft weighting with its detached temperature scale, the log_exp map and the run's reward shaper / scale):
  soft8 / soft512   relative soft weighting over 8 / 512 fresh draws; the gradient averaged over M draws (torch seeds 72000 + j);
  softall           relative soft weighting over the full bank (8 x 1000 states);
  softall_trim50start / softall_trim50end   the same over the bank without its first / last 50 steps (8 x 950);
  meanall           the mean of the mapped rewards over the full bank.
Per probe, reward and seed: g5 = mean signed component of d reward / d state along channel 5 (forward velocity, normalised space),
fwd_pos = share of steps with that component > 0, gnorm = mean gradient norm. These are local derivatives of the reward at fixed states,
not policy updates. Writes results/data/r72_grad.tsv, results/tables/r72_grad.md and r72_grad_values.tex (\\fv{r72g:<probe>:<reward>:<g5|fwdpos|gnorm>}).
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r42_diag as R42  # noqa: E402
import r49_audit as A  # noqa: E402
import r51_grad_check as G51  # noqa: E402
import table  # noqa: E402

TASK = 'snu_humanoid'
REWARDS = ('soft8', 'soft512', 'softall', 'softall_trim50start', 'softall_trim50end', 'meanall')
DRAWS = {'soft8': 32, 'soft512': 8}


def batch_id(batch, arm, seed):
    rid = None
    for r in csv.DictReader(open(os.path.join(table.DATA, 'manifest.tsv')), delimiter='\t'):
        if r['batch'] == batch and r['task'] == TASK and r['arm'] == arm and int(r['seed']) == seed:
            rid = r['run_id']
    return rid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[100, 200, 300, 400, 500])
    ap.add_argument('--threads', type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from mineral.agents.diffil.reward import build_focus_loss
    ids = R42.run_ids()
    rows = []
    for seed in a.seeds:
        P, _ = A.probes(TASK, seed, ids, 8)
        R = A.CostReward(batch_id('p11window', 'f_fix_win1__anneal', seed))
        env = R42.env_for(R.cfg, 1, 0, noterm=False)
        R.setup(env)
        _, rmap = G51.shell_of(R)
        fc = dict(R.fc, imitation_loss_type='ot', loss_sub_window=1)
        bank = R.bank
        L = bank.shape[1]
        banks = {'full': bank, 'trim50start': bank[:, 50:], 'trim50end': bank[:, :L - 50]}
        mk = lambda **kw: build_focus_loss(dict(fc, **kw), 1, R.d, 'cpu')  # noqa: E731
        loss = {'soft8': mk(loss_best_of_k_k=8, loss_best_of_k_candidates='sample', loss_best_of_k_select='soft'),
                'soft512': mk(loss_best_of_k_k=512, loss_best_of_k_candidates='sample', loss_best_of_k_select='soft'),
                'all': mk(loss_best_of_k_candidates='all', loss_best_of_k_select='soft'),
                'mean': mk(loss_best_of_k_candidates='all', loss_best_of_k_select='mean_reward')}

        def reward_sum(name, z):
            q = z[:, None, :]
            if name in DRAWS:
                tot = 0.0
                for j in range(DRAWS[name]):
                    torch.manual_seed(72000 + j)
                    _, info = loss[name](q, banks['full'], sim_is_window=True)
                    tot = tot + rmap(info['per_step_costs']).sum()
                return tot / DRAWS[name]
            if name == 'meanall':
                C, _ = loss['mean'].all_costs(q, banks['full'])
                return rmap(C).mean(dim=1).sum()
            b = banks['full' if name == 'softall' else name.split('_')[1]]
            _, info = loss['all'](q, b, sim_is_window=True)
            return rmap(info['per_step_costs']).sum()

        print(f'seed {seed}: bank {tuple(bank.shape)}, trims {tuple(banks["trim50start"].shape)} / {tuple(banks["trim50end"].shape)}', flush=True)
        for probe, seqs in (('standing', P['standing'][:8]), ('walking', P['expert'][:8])):
            for name in REWARDS:
                g5, pos, gn = [], [], []
                for s in seqs:
                    z = R.norm(s.float())[1:].detach().clone().requires_grad_(True)
                    g, = torch.autograd.grad(reward_sum(name, z), z)
                    ok = torch.isfinite(g).all(-1) & (g.norm(dim=-1) > 0)
                    g = g[ok]
                    g5.append(g[:, 5])
                    gn.append(g.norm(dim=-1))
                g5, gn = torch.cat(g5), torch.cat(gn)
                q = dict(g5=float(g5.mean()), fwd_pos=float((g5 > 0).float().mean()), gnorm=float(gn.mean()), n=float(len(g5)))
                rows += [dict(seed=seed, probe=probe, reward=name, quantity=k, value=v) for k, v in q.items()]
                print(f'  {probe} {name}: ' + ', '.join(f'{k} {v:.4g}' for k, v in q.items()), flush=True)
    with open(os.path.join(table.DATA, 'r72_grad.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=['seed', 'probe', 'reward', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    get = lambda p, r, k: [float(x['value']) for x in rows if x['probe'] == p and x['reward'] == r and x['quantity'] == k]  # noqa: E731
    lab = {'soft8': 'soft over 8 fresh draws (default)', 'soft512': 'soft over 512 fresh draws', 'softall': 'soft over the full bank',
           'softall_trim50start': 'soft over the full bank without its first 50 steps', 'softall_trim50end': 'soft over the full bank without its last 50 steps',
           'meanall': 'mean of mapped rewards over the full bank'}
    vals = {}
    md = ['## R72 mechanism check: reward gradient on SNU at standing and walking states (seeds ' + ', '.join(map(str, a.seeds)) + ')', '',
          'Local derivative of the per-step reward w.r.t. the normalised state (the training derivative), not a policy update. g5: mean signed '
          'component along forward velocity (channel 5); fwd+: share of steps where it is positive; |g|: mean gradient norm. Means over seeds '
          '(per seed in results/data/r72_grad.tsv).', '',
          '| states | reward | g5 | fwd+ | \\|g\\| | g5 per seed |', '|:-|:-|-:|-:|-:|:-|']
    for p in ('standing', 'walking'):
        for r in REWARDS:
            g5, fp, gn = get(p, r, 'g5'), get(p, r, 'fwd_pos'), get(p, r, 'gnorm')
            vals.update({f'r72g:{p}:{r}:g5': f'{np.mean(g5):+.4f}', f'r72g:{p}:{r}:fwdpos': f'{np.mean(fp):.2f}', f'r72g:{p}:{r}:gnorm': f'{np.mean(gn):.4f}'})
            md.append(f'| {p} | {lab[r]} | {np.mean(g5):+.4f} | {np.mean(fp):.2f} | {np.mean(gn):.4f} | ' + ' '.join(f'{x:+.4f}' for x in g5) + ' |')
    open(os.path.join(table.TABLES, 'r72_grad.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r72_grad_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r72_grad.py (writer R72 mechanism check); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
