"""Derived demonstration files for two mechanism tests of the writer's R36 (Joao 2026-12-04).

usage:
  python scripts/focus/make_derived_demos.py lowpass OUT_DIR NOISY_FILE CLEAN_FILE [--widths 1 2 3 5 8 12]
  python scripts/focus/make_derived_demos.py stand OUT_DIR CLEAN_FILE PCT [PCT ...]

lowpass (R36 (3), "would a filter rescue the baselines?"): each episode of a noisy file (make_noisy_demos.py) is a
state sequence s_0 .. s_L (obs[t] = s_t, next_obs[L-1] = s_L, which share their noise). Every dimension is smoothed
along time with a zero-phase Gaussian kernel of width w steps (reflected at the episode's ends; padding past an
episode's length is left alone), and obs / next_obs are rebuilt from the smoothed sequence, so they stay consistent.
The width is chosen per file from --widths as the one closest to the clean demonstrations (mean squared error per
dimension in units of the clean per-dimension std, over the kept episodes' valid steps): an oracle choice, so the
result is an upper bound on what low-pass filtering can do for a method. Output <name>_lp.pt (the noisy file's name
+ _lp) and a .json with the width, the error of every width and of the unfiltered file.

stand (R36 (2b), "does a standing part make the policy stand?"): the first 8 episodes of a clean file, each with its
own first state (the reset pose) repeated for round(PCT / 100 x length) steps at the start; the episode keeps its
length, so its end is cut. The inserted steps have zero action and reward; the done flag stays on the last valid
step. Output <name>_stand<PCT>.pt and a .json.

The demonstrations are DFlex experts' rollouts (no motion-capture data).
"""
import argparse
import json
import math
import os

import torch


def gaussian_kernel(w):
    r = max(1, int(math.ceil(3 * w)))
    x = torch.arange(-r, r + 1, dtype=torch.float64)
    k = torch.exp(-0.5 * (x / w) ** 2)
    return k / k.sum(), r


def smooth(seq, w):
    """seq [L, D] -> zero-phase Gaussian smoothing along L, reflected at both ends."""
    if w <= 0:
        return seq.clone()
    k, r = gaussian_kernel(w)
    L = seq.shape[0]
    if r > L - 1:  # reflect padding needs r < L: truncate the kernel and renormalise
        c = len(k) // 2
        r = L - 1
        k = k[c - r: c + r + 1] / k[c - r: c + r + 1].sum()
    x = seq.double().T[None]  # [1, D, L]
    x = torch.nn.functional.pad(x, (r, r), mode='reflect')
    D = x.shape[1]
    y = torch.nn.functional.conv1d(x, k.view(1, 1, -1).repeat(D, 1, 1), groups=D)
    return y[0].T.to(seq.dtype)


def sequences(d, key, n):
    """Per episode: the state sequence s_0 .. s_L from obs / next_obs (valid steps only)."""
    out = []
    for e in range(n):
        L = int(d['lengths'][e])
        out.append(torch.cat([d['obs'][key][e, :L], d['next_obs'][key][e, L - 1:L]], 0))
    return out


def lowpass(out_dir, noisy_path, clean_path, widths):
    dn = torch.load(noisy_path, map_location='cpu', weights_only=False)
    dc = torch.load(clean_path, map_location='cpu', weights_only=False)
    n = dn['lengths'].shape[0]
    assert torch.equal(dn['lengths'], dc['lengths'][:n]), 'noisy and clean files do not match'
    report = {}
    best = None
    for key in dn['obs']:
        noisy_seqs, clean_seqs = sequences(dn, key, n), sequences(dc, key, n)
        sd = torch.cat(clean_seqs).float().std(0) + 1e-8
        errs = {}
        for w in [0] + list(widths):
            se = torch.cat([((smooth(s, w).float() - c.float()) / sd) ** 2 for s, c in zip(noisy_seqs, clean_seqs)])
            errs[w] = float(se.mean())
        w_best = min(widths, key=lambda w: errs[w])
        report[key] = dict(width=w_best, mse_by_width={str(k): v for k, v in errs.items()})
        best = w_best if best is None else best
    out = dict(dn)
    out['obs'], out['next_obs'] = {}, {}
    for key in dn['obs']:
        w = report[key]['width']
        o, no = dn['obs'][key].clone(), dn['next_obs'][key].clone()
        for e, s in enumerate(sequences(dn, key, n)):
            L = int(dn['lengths'][e])
            f = smooth(s, w)
            o[e, :L], no[e, :L] = f[:L], f[1:L + 1]
        out['obs'][key], out['next_obs'][key] = o, no
    dst = os.path.join(out_dir, os.path.basename(noisy_path)[:-3] + '_lp.pt')
    torch.save(out, dst)
    json.dump(dict(source=os.path.basename(noisy_path), clean=os.path.basename(clean_path), widths_tried=list(widths),
                   per_key=report, note='width chosen against the clean demonstrations (oracle): an upper bound'),
              open(dst[:-3] + '.json', 'w'), indent=1)
    return dst, report


def stand(out_dir, clean_path, pct, keep=8):
    d = torch.load(clean_path, map_location='cpu', weights_only=False)
    out = {k: (v[:keep].clone() if torch.is_tensor(v) else v) for k, v in d.items() if k not in ('obs', 'next_obs')}
    out['obs'], out['next_obs'] = {}, {}
    inserted = []
    for key in d['obs']:
        o, no = d['obs'][key][:keep].clone(), d['next_obs'][key][:keep].clone()
        for e in range(keep):
            L = int(d['lengths'][e])
            S = int(round(pct / 100 * L))
            seq = torch.cat([d['obs'][key][e, :L], d['next_obs'][key][e, L - 1:L]], 0)  # s_0 .. s_L
            new = torch.cat([seq[:1].repeat(S, 1), seq], 0)[: L + 1]
            o[e, :L], no[e, :L] = new[:L], new[1:L + 1]
            if key == next(iter(d['obs'])):
                inserted.append(S)
        out['obs'][key], out['next_obs'][key] = o, no
    for e, S in enumerate(inserted):
        L = int(d['lengths'][e])
        for k in ('act', 'rew'):
            if k in out:
                v = d[k][e, :L].clone()
                out[k][e, :L] = torch.cat([torch.zeros_like(v[:S]), v], 0)[:L]
    dst = os.path.join(out_dir, os.path.basename(clean_path)[:-3] + f'_stand{pct:g}.pt')
    torch.save(out, dst)
    json.dump(dict(source=os.path.basename(clean_path), pct=pct, episodes=keep, inserted_steps=inserted,
                   note='first state repeated at the start; episode length kept, end cut'),
              open(dst[:-3] + '.json', 'w'), indent=1)
    return dst, inserted


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='mode', required=True)
    a = sub.add_parser('lowpass')
    a.add_argument('out_dir'); a.add_argument('noisy'); a.add_argument('clean')
    a.add_argument('--widths', nargs='+', type=float, default=[1, 2, 3, 5, 8, 12])
    b = sub.add_parser('stand')
    b.add_argument('out_dir'); b.add_argument('clean'); b.add_argument('pct', nargs='+', type=float)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.mode == 'lowpass':
        dst, rep = lowpass(args.out_dir, args.noisy, args.clean, args.widths)
        print(dst, {k: (v['width'], round(v['mse_by_width']['0'], 3), round(v['mse_by_width'][str(v['width'])], 3)) for k, v in rep.items()})
    else:
        for p in args.pct:
            print(*stand(args.out_dir, args.clean, p))
