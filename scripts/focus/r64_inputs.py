"""Writer R64: check the sigma-4 corruption draws that the FOCUS-T and FOCUS-D arms load against R63's (no GPU).

usage: python scripts/focus/r64_inputs.py

Per (task, training seed): the loader with the __dn4 settings (make_task_files.R63_NOISE_BASE) gives the obs / next_obs digest of
R63's sigma-4 row (results/data/r63_manifest.tsv), and the noise on next_obs[t] equals the noise on obs[t + 1] at sigma 4
(the FOCUS-D discriminator reads the demonstrations as (obs, next_obs) transitions). Writes focus/results/data/r64_inputs.tsv.
"""
import csv
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../..'))
sys.path.insert(0, HERE)
from make_task_files import R63_NOISE_BASE, R63_SEEDS  # noqa: E402
from mineral.common.demos import get_demos  # noqa: E402
from r63_inputs import FILES, SHARED  # noqa: E402

DATA = os.path.abspath(os.path.join(HERE, '../../../results/data'))
CPU = torch.device('cpu')


def main():
    ref = {(r['task'], int(r['seed'])): r['obs_digest'] for r in csv.DictReader(open(os.path.join(DATA, 'r63_manifest.tsv')), delimiter='\t')
           if r['sigma'] == '4'}
    rows, ok = [], True
    for t, f in FILES.items():
        clean = os.path.join(SHARED, 'demos', f + '.pt')
        cl = get_demos(CPU, path=clean, n_trajs=8)
        for s in R63_SEEDS:
            d = get_demos(CPU, path=clean, n_trajs=8, noise_sigma=4, noise_seed_base=R63_NOISE_BASE[t], noise_seed_seeds=R63_SEEDS, run_seed=s)
            shared = all(torch.allclose(d['next_obs'][k][:, :-1] - cl['next_obs'][k][:, :-1], d['obs'][k][:, 1:] - cl['obs'][k][:, 1:], atol=1e-4)
                         for k in d['obs'])
            match = d['noise_info']['obs_digest'] == ref[(t, s)]
            ok &= shared and match
            rows.append((t, s, d['noise_info']['noise_seed'], 4, f + '.pt', d['noise_info']['obs_digest'], ref[(t, s)],
                         f'equals R63 sigma-4 digest {match}; shared next_obs / obs noise {shared}'))
    with open(os.path.join(DATA, 'r64_inputs.tsv'), 'w') as fh:
        fh.write('task\tseed\tnoise_seed\tsigma\tsource\tobs_digest\tr63_digest\tcheck\n')
        for r in rows:
            fh.write('\t'.join(map(str, r)) + '\n')
    print(f'{len(rows)} rows; all checks pass: {ok}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
