"""Writer R57: on the expert's data, the share of the squared norm of a pair query that its motion carries.

usage (from the code-adv checkout, CPU only):  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/r57_norm_share.py

Over the eight demonstrations' transitions (x_j, x_j+1), in each plain-pair run's normalised space (its final obs_rms,
p16pair f_fix_pos_pair__anneal, seeds 100-500) on the p14pos pose mask:
  plain pair [x_j, x_j+1]: ||x_j+1 - x_j||^2 / (||x_j||^2 + ||x_j+1||^2)  (how small the change is against the poses);
  R57 (b) [x_j+1, dx / s]: ||dx / s||^2 / (||x_j+1||^2 + ||dx / s||^2), dx the raw difference, s its per-dimension std over the
  demonstrations (floor 1e-6), so the difference block does not depend on the normalisation;
and the mean cosine similarity between the pair queries of consecutive expert transitions in both forms (how much the
query changes from one step to the next). Writes results/data/r57_norm_share.tsv and prints the means over runs.
"""
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cutgap  # noqa: E402
import r42_diag as R42  # noqa: E402
import table  # noqa: E402

DEMO = 'DFlex_snu_demos128_return6246_len929.pt'


def main():
    ids = R42.run_ids()
    d = torch.load(R42.demo_file(DEMO), map_location='cpu', weights_only=False)
    o, n = d['obs']['obs'][:8].double(), d['next_obs']['obs'][:8].double()
    rows = []
    for seed in (100, 200, 300, 400, 500):
        R = R42.Reward(ids[('snu_humanoid', 'f_fix_pos_pair__anneal', seed)])
        env = R42.env_for(R.cfg, 1, 0, noterm=False)
        rms = cutgap.load_obs_rms(R.logdir, env, R.cfg)['obs']
        dims = list(R.fc['loss_feature_dims'])
        mu, sd = rms.running_mean.double(), torch.sqrt(rms.running_var.double() + rms.eps)
        x, y = ((o - mu) / sd)[..., dims], ((n - mu) / sd)[..., dims]
        raw = (n - o)[..., dims]
        s = raw.reshape(-1, len(dims)).std(0, unbiased=False).clamp_min(1e-6)
        dxs = raw / s
        plain = ((y - x) ** 2).sum(-1) / ((x ** 2).sum(-1) + (y ** 2).sum(-1))
        diffb = (dxs ** 2).sum(-1) / ((y ** 2).sum(-1) + (dxs ** 2).sum(-1))
        qp, qd = torch.cat([x, y], -1), torch.cat([y, dxs], -1)
        cos = lambda q: torch.nn.functional.cosine_similarity(q[:, :-1], q[:, 1:], dim=-1).mean()  # noqa: E731
        q = dict(plain_share=float(plain.mean()), posediff_share=float(diffb.mean()), plain_step_cos=float(cos(qp)),
                 posediff_step_cos=float(cos(qd)), floored_dims=float((raw.reshape(-1, len(dims)).std(0) < 1e-6).sum()))
        rows += [dict(seed=seed, quantity=k, value=v) for k, v in q.items()]
        print(f's{seed}: ' + ', '.join(f'{k} {v:.4f}' for k, v in q.items()), flush=True)
    with open(os.path.join(table.DATA, 'r57_norm_share.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=['seed', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    for k in ('plain_share', 'posediff_share', 'plain_step_cos', 'posediff_step_cos', 'floored_dims'):
        print(k, f"{np.mean([r['value'] for r in rows if r['quantity'] == k]):.4f}")


if __name__ == '__main__':
    main()
