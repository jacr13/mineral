"""Writer R55 (1) and (2) on SNU Humanoid (seeds 100-500): scores, paired effects, motion of the final policies, and for
(1) where the matching weight goes. Analysis of final checkpoints and the batch snapshots, no training.

usage (from the code-adv checkout, CPU only):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/r55_report.py [--episodes 16] [--draws 16]

R55 (1): candidate availability x selection at W = 1 (cosine cost, relative weighting at tau 0.1):
  sampled-8 soft = p11window f_fix_win1__anneal;  sampled-8 hard = p16avail f_fix_win1_hard__anneal;
  all-8000 soft = p16avail f_fix_win1_all__anneal; all-8000 hard = p11nearest f_fix_r49_a2__anneal (nearest pooled state).
  Effects (paired by seed, 95 % bootstrap interval, seed wins): availability = all - sampled under each rule; selection =
  hard - soft within each pool. Per run, from its final policy's own 16 deterministic episodes: speed / expert (median of
  the mean forward velocity, observation 5), standing (speed below 0.1 of the expert's), length; and early weight = the
  matching weight that the arm's own rule puts on expert frames t < 50 for the policy's states (the run's normalisation,
  its own eight demonstrations; sampled rules averaged over --draws draws per state; hard: the share of selected matches),
  split into the policy's first 50 steps after each reset and its later steps.
R55 (2): ordered pose pairs, chronological (p16pair f_fix_pos_pair__anneal) vs expert pairs reversed with p 0.5
  (f_fix_pos_pairrev__anneal), paired by seed; context (R52, p14pos): one pose (f_fix_pos_win1), unordered W = 2
  (f_fix_pos_win2), positions-only discriminator (f_fix_adv_sn_pos), full-state W = 1 (p11window f_fix_win1). Motion as (1).
R57 (same table): f_fix_pos_pair_sg__anneal and f_fix_pos_pair_diff__anneal (p17pair) against the plain pair, one pose,
  the positions-only discriminator and full-state W = 1.
Writes results/data/r55.tsv, results/tables/r55.md and r55_values.tex (\\fv{r55:<cell>:<stat>}, \\fv{r55:eff:<name>:<d|lo|hi>}).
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
import cutgap  # noqa: E402
import r42_diag as R42  # noqa: E402
import table  # noqa: E402

TASK, DEMO = 'snu_humanoid', 'DFlex_snu_demos128_return6246_len929.pt'
SEEDS = (100, 200, 300, 400, 500)
EARLY = 50
CELLS = {  # name: (arm, snapshot batch, rule for the early weight or None)
    'soft8': ('f_fix_win1__anneal', 'p11window', 'soft8'),
    'hard8': ('f_fix_win1_hard__anneal', 'p16avail', 'hard8'),
    'softall': ('f_fix_win1_all__anneal', 'p16avail', 'softall'),
    'hardall': ('f_fix_r49_a2__anneal', 'p11nearest', 'hardall'),
    'pair': ('f_fix_pos_pair__anneal', 'p16pair', None),
    'pairrev': ('f_fix_pos_pairrev__anneal', 'p16pair', None),
    'pos1': ('f_fix_pos_win1__anneal', 'p14pos', None),
    'pos2': ('f_fix_pos_win2__anneal', 'p14pos', None),
    'posadv': ('f_fix_adv_sn_pos__anneal', 'p14pos', None),
    # writer R57: the pose-pair reward with the earlier state detached / with pose and expert-scaled difference
    'pairsg': ('f_fix_pos_pair_sg__anneal', 'p17pair', None),
    'pairdiff': ('f_fix_pos_pair_diff__anneal', 'p17pair', None),
    # writer R58 (2), (3): a fixed candidate subset per environment; the exact mean of the K = 1 reward over the bank
    'fixed': ('f_fix_win1_fixed__anneal', 'p18cand', None),
    'mean': ('f_fix_win1_mean__anneal', 'p18cand', None),
    'k1': ('f_fix_win1_k1__anneal', 'p13wink', None),
    # writer R59 (2): K = 64 / 512 fresh candidates; (3) W = 1 and W = 32 on the 45 %-standing demonstrations
    'k64': ('f_fix_win1_k64__anneal', 'p19k', 'soft64'),
    'k512': ('f_fix_win1_k512__anneal', 'p19k', 'soft512'),
    'st45w1': ('f_fix_win1__anneal__st45', 'p19st45', None),
    'st45w32': ('f_fix_ot__anneal__st45', 'p12offset', None),
    # writer R69 (5): the whole-bank soft arm with the bounded map exp(-c) in place of -log(1 - exp(-c) + delta)
    'softall_exp': ('f_fix_win1_all_expmap__anneal', 'p23map', 'softall'),
}
LABEL = {'soft8': '8 sampled, relative soft (p11window)', 'hard8': '8 sampled, hard minimum (new)',
         'softall': 'all 8,000, relative soft (new)', 'hardall': 'all 8,000, hard nearest (a2, p11nearest)',
         'pair': 'pose pairs, chronological (new)', 'pairrev': 'pose pairs, expert reversed p 0.5 (new)',
         'pos1': 'one pose, W = 1 (R52)', 'pos2': 'poses, unordered W = 2 (R52)', 'posadv': 'positions-only discriminator (R52)',
         'pairsg': 'pose pairs, earlier state detached (R57 a)', 'pairdiff': 'pose and scaled difference (R57 b)',
         'fixed': '8 fixed per environment, soft (R58 2)', 'mean': 'mean of the K = 1 reward over all 8,000 (R58 3)',
         'k1': 'one random state, K = 1 (p13wink)', 'k64': '64 sampled, relative soft (R59 2)',
         'k512': '512 sampled, relative soft (R59 2)', 'st45w1': 'W = 1 on 45 %-standing demos (R59 3)',
         'st45w32': 'W = 32 on 45 %-standing demos (ot_st45)',
         'softall_exp': 'all 8,000, relative soft, bounded map exp(-c) (R69 5)'}
EFFECTS = [('avail_hard', 'hardall', 'hard8'), ('avail_soft', 'softall', 'soft8'), ('select_sampled', 'hard8', 'soft8'),
           ('select_all', 'hardall', 'softall'), ('pair_order', 'pair', 'pairrev'), ('pair_vs_pos1', 'pair', 'pos1'),
           ('pairrev_vs_pos1', 'pairrev', 'pos1'),
           ('sg_vs_pair', 'pairsg', 'pair'), ('sg_vs_pos1', 'pairsg', 'pos1'), ('sg_vs_posadv', 'pairsg', 'posadv'),
           ('sg_vs_full', 'pairsg', 'soft8'), ('diff_vs_pair', 'pairdiff', 'pair'), ('diff_vs_pos1', 'pairdiff', 'pos1'),
           ('diff_vs_posadv', 'pairdiff', 'posadv'), ('diff_vs_full', 'pairdiff', 'soft8'),
           ('fixed_vs_soft8', 'fixed', 'soft8'), ('fixed_vs_softall', 'fixed', 'softall'), ('mean_vs_k1', 'mean', 'k1'),
           ('mean_vs_soft8', 'mean', 'soft8'), ('mean_vs_softall', 'mean', 'softall'), ('mean_vs_hardall', 'mean', 'hardall'),
           ('expmap_vs_softall', 'softall_exp', 'softall')]


def snap(batch, arm):
    return {int(r['seed']): float(r['return_norm']) for r in csv.DictReader(open(os.path.join(table.DATA, f'snapshot_{batch}.tsv')),
                                                                            delimiter='\t')
            if r['task'] == TASK and r['arm'] == arm and int(r['seed']) in SEEDS}


@torch.no_grad()
def early_weight(rule, X, bank_flat, frame, draws, gen):
    """Weight on expert frames t < EARLY for states X [n, d] under the rule (cosine cost, relative weighting tau 0.1)."""
    Xn = X / (X.norm(dim=-1, keepdim=True) + 1e-8)
    Yn = bank_flat / (bank_flat.norm(dim=-1, keepdim=True) + 1e-8)
    early = (frame < EARLY).float()
    if rule in ('softall', 'hardall'):
        C = 1 - Xn @ Yn.T  # [n, P]
        if rule == 'hardall':
            return early[C.argmin(1)]
        w = torch.softmax(-(C / C.mean(1, keepdim=True).clamp_min(1e-12)) / 0.1, dim=1)
        return (w * early[None]).sum(1)
    out = torch.zeros(X.shape[0])
    K = int(rule[4:]) if rule.startswith('soft') and rule[4:].isdigit() else 8  # soft64 / soft512: K sampled candidates
    for _ in range(draws):
        idx = torch.randint(0, bank_flat.shape[0], (X.shape[0], K), generator=gen)
        C = 1 - (Xn[:, None] * Yn[idx]).sum(-1)  # [n, 8]
        if rule == 'hard8':
            out += early[idx.gather(1, C.argmin(1, keepdim=True)).squeeze(1)]
        else:
            w = torch.softmax(-(C / C.mean(1, keepdim=True).clamp_min(1e-12)) / 0.1, dim=1)
            out += (w * early[idx]).sum(1)
    return out / draws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--draws', type=int, default=16)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--cells', nargs='*', default=list(CELLS))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from mineral.render.render_rollout import load_policy

    ids = R42.run_ids()
    demos = R42.load_demos(R42.demo_file(DEMO), 0, 8)
    v_exp = float(np.mean([x[:, 5].mean().item() for x in demos]))
    gen = torch.Generator().manual_seed(0)
    rows = []
    for cell in a.cells:
        arm, batch, rule = CELLS[cell]
        sc = snap(batch, arm)
        for seed in SEEDS:
            R = R42.Reward(ids[(TASK, arm, seed)])
            env = R42.env_for(R.cfg, a.episodes, int(R.cfg.seed) + 12345, noterm=False)
            rms = cutgap.load_obs_rms(R.logdir, env, R.cfg)
            act, _ = load_policy(R.logdir, env, 'cpu')
            X, _, lens = R42.rollout(env, act, 1000, noterm=False)
            eps = [X[e, :int(lens[e]) + 1] for e in range(X.shape[0])]
            good = [x for x in eps if bool(torch.isfinite(x).all()) and float(x.abs().max()) <= 1e3]
            speed = float(np.median([x[:, 5].mean().item() for x in good])) / v_exp if good else float('nan')
            q = dict(score=sc.get(seed, float('nan')), length=float(lens.float().mean()), speed=speed,
                     standing=float(speed < 0.1), exploded_episodes=float(len(eps) - len(good)))
            if rule is not None and good:
                norm = (lambda x: rms['obs'].normalize(x)) if rms is not None else (lambda x: x)
                dims = R.fc.get('loss_feature_dims')
                sel = (lambda z: z[..., list(dims)]) if dims not in (None, 'null') else (lambda z: z)
                bank = sel(norm(torch.stack([s[:-1] for s in demos]).float()))  # [8, L, d], the run's own normalisation
                L = bank.shape[1]
                bank_flat, frame = bank.reshape(-1, bank.shape[-1]), torch.arange(L).repeat(bank.shape[0])
                ew_reset, ew_later = [], []
                for x in good:
                    z = sel(norm(x[1:].float()))  # states after each step; the episode step of z[i] is i + 1
                    w = early_weight(rule, z, bank_flat, frame, a.draws, gen)
                    step = torch.arange(1, len(z) + 1)
                    ew_reset.append(w[step <= EARLY])
                    ew_later.append(w[step > EARLY])
                r_, l_ = torch.cat(ew_reset), torch.cat(ew_later)
                q.update(early_all=float(torch.cat([r_, l_]).mean()), early_first50=float(r_.mean()) if len(r_) else float('nan'),
                         early_later=float(l_.mean()) if len(l_) else float('nan'))
            rows += [dict(cell=cell, seed=seed, quantity=k, value=v) for k, v in q.items()]
            print(f'{cell} s{seed}: ' + ', '.join(f'{k} {v:.3f}' for k, v in q.items()), flush=True)
    path = os.path.join(table.DATA, 'r55.tsv')
    if set(a.cells) != set(CELLS) and os.path.exists(path):  # keep the other cells' rows
        rows = [r for r in csv.DictReader(open(path), delimiter='\t') if r['cell'] not in a.cells] + rows
    with open(path, 'w') as f:
        w = csv.DictWriter(f, fieldnames=['cell', 'seed', 'quantity', 'value'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    summarize(rows)


def summarize(rows):
    rng = np.random.default_rng(0)
    get = lambda c, q: {int(r['seed']): float(r['value']) for r in rows if r['cell'] == c and r['quantity'] == q}  # noqa: E731
    m = lambda d: float(np.nanmean(list(d.values()))) if d else float('nan')  # noqa: E731
    vals = {}
    md = ['## R55 (1) and (2) on SNU Humanoid (seeds 100-500)', '',
          'Score = protocol return / expert. Speed / expert and standing (speed < 0.1) from each final policy\'s own 16 '
          'episodes. Early weight: matching weight the arm\'s own rule puts on expert frames t < 50 for the policy\'s states '
          '(hard: share of selected matches), overall / in the first 50 steps after a reset / later.', '',
          '| cell | score | per seed | standing | speed / expert | length | early weight: all / first 50 steps / later |',
          '|:-|-:|:-|-:|-:|-:|:-|']
    for c in CELLS:
        s, sp, st, ln = (get(c, q) for q in ('score', 'speed', 'standing', 'length'))
        if not s:
            continue
        e = [m(get(c, q)) for q in ('early_all', 'early_first50', 'early_later')]
        ew = ' / '.join(f'{v:.2f}' for v in e) if np.isfinite(e[0]) else '–'
        md.append(f"| {LABEL[c]} | {m(s):.3f} | {', '.join(f'{s[k]:.2f}' for k in SEEDS if k in s)} | {int(sum(st.values()))}/{len(st)} | "
                  f"{m(sp):.2f} | {m(ln):.0f} | {ew} |")
        for k, v in (('score', m(s)), ('speed', m(sp)), ('standing', sum(st.values())), ('earlyall', e[0]),
                     ('earlyfirst50', e[1]), ('earlylater', e[2])):
            if np.isfinite(v):
                vals[f'r55:{c}:{k}'] = f'{v:.3f}' if k == 'score' else (f'{int(v)}' if k == 'standing' else f'{v:.2f}')
    md += ['', '| effect (paired by seed) | score d [95 % CI] · wins | speed d [95 % CI] |', '|:-|:-|:-|']
    names = {'avail_hard': 'availability under hard selection (all - sampled)', 'avail_soft': 'availability under soft weighting (all - sampled)',
             'select_sampled': 'selection in the sampled pool (hard - soft)', 'select_all': 'selection in the full pool (hard - soft)',
             'pair_order': 'direction: chronological - reversed expert pairs', 'pair_vs_pos1': 'chronological pairs - one pose',
             'pairrev_vs_pos1': 'reversed pairs - one pose',
             'sg_vs_pair': 'R57 (a) - plain pairs', 'sg_vs_pos1': 'R57 (a) - one pose', 'sg_vs_posadv': 'R57 (a) - positions-only discriminator',
             'sg_vs_full': 'R57 (a) - full state W = 1', 'diff_vs_pair': 'R57 (b) - plain pairs', 'diff_vs_pos1': 'R57 (b) - one pose',
             'diff_vs_posadv': 'R57 (b) - positions-only discriminator', 'diff_vs_full': 'R57 (b) - full state W = 1',
             'fixed_vs_soft8': 'R58 (2) fixed 8 - fresh 8', 'fixed_vs_softall': 'R58 (2) fixed 8 - all 8,000 soft',
             'mean_vs_k1': 'R58 (3) exact mean - one random state', 'mean_vs_soft8': 'R58 (3) exact mean - 8 sampled soft',
             'mean_vs_softall': 'R58 (3) exact mean - all 8,000 soft', 'mean_vs_hardall': 'R58 (3) exact mean - all 8,000 hard (a2)',
             'expmap_vs_softall': 'R69 (5) bounded map exp(-c) - all 8,000 soft (-log map)',
             'k64_vs_soft8': 'R59 (2) K = 64 - K = 8', 'k512_vs_soft8': 'R59 (2) K = 512 - K = 8',
             'k512_vs_softall': 'R59 (2) K = 512 - all 8,000', 'st45_w1_vs_w32': 'R59 (3) 45 % standing: W = 1 - W = 32',
             'st45w1_vs_clean': 'R59 (3) W = 1: 45 % standing - clean'}
    for name, a_, b_ in EFFECTS:
        cells = []
        for q in ('score', 'speed'):
            A, B = get(a_, q), get(b_, q)
            sd = [k for k in SEEDS if k in A and k in B and np.isfinite(A[k]) and np.isfinite(B[k])]
            if len(sd) < 2:
                cells.append('–')
                continue
            d = np.array([A[k] - B[k] for k in sd])
            bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            cells.append(f'{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]' + (f' · {int((d > 0).sum())}/{len(d)}' if q == 'score' else ''))
            vals.update({f'r55:eff:{name}:{q}:d': f'{d.mean():+.3f}', f'r55:eff:{name}:{q}:lo': f'{lo:+.3f}',
                         f'r55:eff:{name}:{q}:hi': f'{hi:+.3f}'})
        md.append(f'| {names[name]} | {cells[0]} | {cells[1]} |')
    ex = {c: int(sum(get(c, 'exploded_episodes').values())) for c in CELLS if get(c, 'exploded_episodes')}
    md += ['', 'Episodes left out of speed and early weight (state blew up, CPU simulator), by cell: '
           + ', '.join(f'{c} {v}' for c, v in ex.items()) + '. Scores are the protocol\'s.']
    open(os.path.join(table.TABLES, 'r55.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r55_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r55_report.py (writer R55 (1), (2)); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
