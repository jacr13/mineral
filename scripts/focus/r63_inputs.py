"""Writer R63: check and record the in-job corruption draws before training (no GPU, no files shipped).

usage: python scripts/focus/r63_inputs.py   (reads the clean pools and the archived R62 files under ilfo_simlab/shared)

(a) noise seed 0 reproduces the archived R62 files (shared/attach/noisy_demos/<task>_<sigma>) exactly at sigma 2 and 4;
(b) per (task, training seed): the noise seed of make_task_files.R63_NOISE_BASE, the digest of the observations the job
    loads (mineral/common/demos.py obs_digest of obs and next_obs, first 8 episodes), loaded twice (the K = 1 and K = 8 arms
    share one draw), sigma 4 noise = 2 x sigma 2 noise (float32 rounding), next_obs[t] noise = obs[t + 1] noise; all draws differ.
Writes focus/results/data/r63_inputs.tsv: task seed noise_seed sigma source obs_digest check.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../..'))
sys.path.insert(0, HERE)
from make_task_files import R63_NOISE_BASE, R63_SEEDS  # noqa: E402
from mineral.common.demos import get_demos, obs_digest  # noqa: E402

SHARED = os.path.abspath(os.path.join(HERE, '../../../../shared'))
OUT = os.path.abspath(os.path.join(HERE, '../../../results/data/r63_inputs.tsv'))
FILES = {'hopper': 'DFlex_hopper_demos128_return4812_len1000', 'ant': 'DFlex_ant_demos128_return9318_len1000',
         'humanoid': 'DFlex_humanoid_demos128_return8116_len984', 'snu_humanoid': 'DFlex_snu_demos128_return6246_len929'}
CPU = torch.device('cpu')


def same(a, b):
    return all(torch.equal(a[p][k], b[p][k]) for p in ('obs', 'next_obs') for k in a['obs'])


def main():
    rows, ok = [], True
    for t, f in FILES.items():
        clean = os.path.join(SHARED, 'demos', f + '.pt')
        for sig in (2, 4):
            arch = get_demos(CPU, path=os.path.join(SHARED, f'attach/noisy_demos/{t}_{sig}/{f}_noise{sig}.pt'), n_trajs=8)
            mine = get_demos(CPU, path=clean, n_trajs=8, noise_sigma=sig, noise_seed=0)
            eq = same(arch, mine)
            ok &= eq
            rows.append((t, 'R62', 0, sig, f + '.pt', mine['noise_info']['obs_digest'], f'equals archived R62 file: {eq}'))
        cl = get_demos(CPU, path=clean, n_trajs=8)
        digests = []
        for s in R63_SEEDS:
            kw = dict(path=clean, n_trajs=8, noise_seed_base=R63_NOISE_BASE[t], noise_seed_seeds=R63_SEEDS, run_seed=s)
            a, b, c = (get_demos(CPU, noise_sigma=sg, **kw) for sg in (2, 2, 4))
            r = max(float(((c[p][k] - cl[p][k]) - 2 * (a[p][k] - cl[p][k])).abs().max()) for p in ('obs', 'next_obs') for k in a['obs'])
            shared = all(torch.allclose(a['next_obs'][k][:, :-1] - cl['next_obs'][k][:, :-1], a['obs'][k][:, 1:] - cl['obs'][k][:, 1:],
                                        atol=1e-4) for k in a['obs'])
            good = same(a, b) and r < 1e-4 and shared
            ok &= good
            digests.append(a['noise_info']['obs_digest'])
            ns = a['noise_info']['noise_seed']
            rows.append((t, s, ns, 2, f + '.pt', a['noise_info']['obs_digest'], f'reload equal {same(a, b)}; shared next_obs noise {shared}'))
            rows.append((t, s, ns, 4, f + '.pt', c['noise_info']['obs_digest'], f'sigma4 - 2 x sigma2 noise max {r:.1e}'))
        distinct = len(set(digests)) == len(digests)
        ok &= distinct
        print(t, 'draws distinct:', distinct)
    with open(OUT, 'w') as fh:
        fh.write('task\tseed\tnoise_seed\tsigma\tsource\tobs_digest\tcheck\n')
        for r in rows:
            fh.write('\t'.join(map(str, r)) + '\n')
    print(f'wrote {OUT} ({len(rows)} rows); all checks pass: {ok}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
