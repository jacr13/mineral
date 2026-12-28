"""Writer R84: R72's full-bank soft rule on SNU Humanoid replicated on seeds 600-1000 (p37snutrim: untrimmed, without the
first 50 frames, without the last 50), with a separate R72-protocol replay of every new policy and of the five R80 SNU
nearest-state policies (p33matchten f_fix_r49_a2__anneal, seeds 600-1000). Analysis only, no training.

usage (from the code-adv checkout, CPU only):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD uv run --locked python scripts/focus/r84_report.py [--episodes 16] [--summarize-only]

Primary (final outcomes): score = protocol return / expert (128 deterministic final evaluations, snapshot_p37snutrim.tsv,
unchanged SNU denominator). Start cut minus end cut paired by seed, and both cuts minus untrimmed: per-seed differences,
mean, wins, 95 % bootstrap interval (10 000 resamples of the seed pairs), for the five new seeds and for all ten (seeds
100-500 from R72: r72.tsv for the cuts, snapshot_p16avail for the untrimmed rule). Bank check from each run's resolved
config: first eight demonstrations (episode indices 0-7), frames kept = 8000 / 7600 / 7600.
Replay (exploratory, separate): R72's protocol, per checkpoint 16 deterministic episodes on the CPU simulator (env seed =
run seed + 12345), the checkpoint's own normaliser; speed / expert = median over non-excluded episodes of the mean forward
velocity (observation 5) / the expert's (eight demonstrations); standing = speed / expert < 0.1; completion = share of
episodes reaching 1000 steps; exclusions = episodes whose state is non-finite or exceeds 1e3. Start-frame weight: for the
replay states, the weight the run's own rule puts on frames t < 50 of the UNCUT bank (8000 states, the checkpoint's
normaliser): full-bank relative soft rule (cosine, tau 0.1) for the soft arms, the nearest state (hard minimum) for the
nearest arm; split into learner steps 1-50 after the reset and later steps. Final checkpoints for all; the common early
snapshots snap_1000k / 2000k / 4000k / 8000k where they exist (p37snutrim only; the R80 nearest runs kept final.pth only).
Writes results/data/r84.tsv, results/tables/r84.md and r84_values.tex (\\fv{r84:...}).
"""
import argparse, csv, os, sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r42_diag as R42  # noqa: E402
import table  # noqa: E402
from r55_report import early_weight  # noqa: E402

TASK, DEMO = 'snu_humanoid', 'DFlex_snu_demos128_return6246_len929.pt'
NEW, OLD = (600, 700, 800, 900, 1000), (100, 200, 300, 400, 500)
EARLY = 50
ARMS = {'none': ('p37snutrim', 'f_fix_win1_all__anneal', (0, None), 8000, 'softall'),
        'start': ('p37snutrim', 'f_fix_win1_all_trim50start__anneal', (50, None), 7600, 'softall'),
        'end': ('p37snutrim', 'f_fix_win1_all_trim50end__anneal', (0, 950), 7600, 'softall'),
        'nearest': ('p33matchten', 'f_fix_r49_a2__anneal', None, None, 'hardall')}
LAB = {'none': 'soft, untrimmed full bank (8000 states)', 'start': 'soft, without the first 50 frames (50-999, 7600)',
       'end': 'soft, without the last 50 frames (0-949, 7600)', 'nearest': 'nearest state, full bank (R80, p33matchten)'}
CKS = ('snap_1000k', 'snap_2000k', 'snap_4000k', 'snap_8000k', 'final')
RESULTS = os.path.expanduser('~/docker/cluster-supervisor/results')


def snap(batch, arm, seeds):
    p = os.path.join(table.DATA, f'snapshot_{batch}.tsv')
    if not os.path.exists(p):
        return {}
    return {int(r['seed']): float(r['return_norm']) for r in csv.DictReader(open(p), delimiter='\t')
            if r['task'] == TASK and r['arm'] == arm and int(r['seed']) in seeds}


def load_rms(logdir, env, run_cfg, ck):
    from omegaconf import OmegaConf

    from mineral.render.render_rollout import _rms

    net = OmegaConf.to_container(run_cfg.agent.network, resolve=True)
    cfg = ({'eps': 1e-5, 'correction': 0, 'initial_count': 1e-4, 'dtype': torch.float32} if net.get('tanh_clamp', False)
           else {'eps': 1e-5, 'initial_count': 1, 'dtype': torch.float64})
    rms = _rms({'obs': (env.num_obs,)}, net, cfg)
    if rms is None:
        return None
    rms.load_state_dict(torch.load(os.path.join(logdir, 'ckpt', ck + '.pth'), map_location='cpu', weights_only=False)['obs_rms'])
    return rms


def replay(rid, ck, rule, demos, v_exp, episodes):
    from mineral.render.render_rollout import load_policy

    R = R42.Reward(rid)
    env = R42.env_for(R.cfg, episodes, int(R.cfg.seed) + 12345, noterm=False)
    rms = load_rms(R.logdir, env, R.cfg, ck)
    act, _ = load_policy(R.logdir, env, 'cpu', ckpt_name=ck + '.pth')
    X, _, lens = R42.rollout(env, act, 1000, noterm=False)
    eps = [X[e, :int(lens[e]) + 1] for e in range(X.shape[0])]
    good = [x for x in eps if bool(torch.isfinite(x).all()) and float(x.abs().max()) <= 1e3]
    speed = float(np.median([x[:, 5].mean().item() for x in good])) / v_exp if good else float('nan')
    q = dict(replay_length=float(lens.float().mean()), replay_speed=speed, replay_standing=float(speed < 0.1),
             replay_completion=float((lens >= 1000).float().mean()), replay_exclusions=float(len(eps) - len(good)))
    if good:
        norm = (lambda x: rms['obs'].normalize(x)) if rms is not None else (lambda x: x)
        bank = norm(torch.stack([s[:-1] for s in demos]).float())  # [8, 1000, d]
        bank_flat, frame = bank.reshape(-1, bank.shape[-1]), torch.arange(bank.shape[1]).repeat(bank.shape[0])
        wr, wl = [], []
        for x in good:
            z = norm(x[1:].float())
            w = early_weight(rule, z, bank_flat, frame, 1, None)
            step = torch.arange(1, len(z) + 1)
            wr.append(w[step <= EARLY]), wl.append(w[step > EARLY])
        q['startw_reset'] = float(torch.cat(wr).mean())
        q['startw_later'] = float(torch.cat(wl).mean()) if any(len(e) for e in wl) else float('nan')
    return q, R


def boot(d, rng):
    return np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--summarize-only', action='store_true')
    a = ap.parse_args()
    path = os.path.join(table.DATA, 'r84.tsv')
    demos = R42.load_demos(R42.demo_file(DEMO), 0, 8)
    assert all(len(x) == 1001 for x in demos), [len(x) for x in demos]
    v_exp = float(np.mean([x[:, 5].mean().item() for x in demos]))
    if not a.summarize_only:
        torch.set_num_threads(a.threads)
        ids = R42.run_ids()
        rows = []
        for short, (batch, arm, cut, frames, rule) in ARMS.items():
            for seed in NEW:
                rid = ids.get((TASK, arm, seed))
                if rid is None or not os.path.exists(os.path.join(RESULTS, rid, 'results', 'ckpt', 'final.pth')):
                    rows.append(dict(arm=short, seed=seed, ckpt='final', run_id=rid or '', quantity='missing', value=1.0))
                    print('missing', short, seed, rid, flush=True)
                    continue
                for ck in CKS:
                    if not os.path.exists(os.path.join(RESULTS, rid, 'results', 'ckpt', ck + '.pth')):
                        continue
                    q, R = replay(rid, ck, rule, demos, v_exp, a.episodes)
                    if ck == 'final' and cut is not None:
                        dc = R.fc.get('demos', {}) or {}
                        got = (int(dc.get('trim_start') or 0), None if dc.get('max_len') in (None, 'null') else int(dc['max_len']))
                        assert got == cut and int(dc.get('n_trajs')) == 8, (short, seed, got, dc.get('n_trajs'))
                        q['bank_frames'] = float(sum(min(len(x) - 1, got[1] or 10**9) - got[0] for x in demos))
                        assert q['bank_frames'] == frames, (short, seed, q['bank_frames'])
                    rows += [dict(arm=short, seed=seed, ckpt=ck, run_id=rid, quantity=k, value=v) for k, v in q.items()]
                    print(f'{short} s{seed} {ck} ({rid[:8]}): ' + ', '.join(f'{k} {v:.3f}' for k, v in q.items()), flush=True)
        with open(path, 'w') as f:
            w = csv.DictWriter(f, fieldnames=['arm', 'seed', 'ckpt', 'run_id', 'quantity', 'value'], delimiter='\t')
            w.writeheader()
            w.writerows(rows)
    summarize(list(csv.DictReader(open(path), delimiter='\t')), v_exp)


def summarize(rows, v_exp):
    rng = np.random.default_rng(0)
    sc = {s: snap('p37snutrim', ARMS[s][1], NEW) for s in ('none', 'start', 'end')}
    sc['nearest'] = snap('p33matchten', ARMS['nearest'][1], NEW)
    r72 = {}
    for r in csv.DictReader(open(os.path.join(table.DATA, 'r72.tsv')), delimiter='\t'):
        if r['quantity'] == 'score':
            r72.setdefault(r['arm'], {})[int(r['seed'])] = float(r['value'])
    old = {'start': r72.get('start', {}), 'end': r72.get('end', {}), 'none': snap('p16avail', ARMS['none'][1], OLD)}
    g = {}
    for r in rows:
        g.setdefault((r['arm'], r['ckpt']), {}).setdefault(r['quantity'].replace('replay_', ''), {})[int(r['seed'])] = float(r['value'])
    vals, md = {}, ['## R84: SNU Humanoid full-bank soft rule without the first / last 50 frames, seeds 600-1000 (replication of R72)', '',
                    'Score = protocol return / expert (128 deterministic final evaluations, unchanged SNU denominator). Hardware: seeds '
                    '600-900 on RTX 5090 (cu128 build, focus-adv-cu128 1d5dff8), seed 1000 untrimmed and start cut on the RTX 4090 pc '
                    '(cu126), seed 1000 end cut on RTX 5090; R72 (seeds 100-500) on the cluster GPUs of that batch.', '',
                    '### Final scores', '', '| rule | ' + ' | '.join(str(s) for s in NEW) + ' | mean (new) | seeds 100-500 (R72 / R55) | mean (all ten) |',
                    '|:-|' + '-:|' * len(NEW) + '-:|:-|-:|']
    for c in ('none', 'start', 'end', 'nearest'):
        x = sc[c]
        cells = [f'{x[s]:.3f}' if s in x else '-' for s in NEW]
        mn = np.mean([x[s] for s in NEW if s in x]) if x else float('nan')
        o = old.get(c, {})
        oc = ', '.join(f'{o[s]:.3f}' for s in OLD if s in o) if o else '-'
        al = [x[s] for s in NEW if s in x] + [o[s] for s in OLD if s in o]
        md.append(f"| {LAB[c]} | {' | '.join(cells)} | {mn:.3f} | {oc} | {np.mean(al) if o else float('nan'):.3f} |")
        vals[f'r84:{c}:newmean'] = f'{mn:.3f}'
    md += ['', '### Paired contrasts (by seed)', '', '| contrast | seeds | per-seed differences | mean | 95 % bootstrap | wins |', '|:-|:-|:-|-:|:-|-:|']
    for name, (p, q, lab) in {'start_minus_end': ('start', 'end', 'without first 50 minus without last 50 (primary)'),
                              'start_minus_none': ('start', 'none', 'without first 50 minus untrimmed'),
                              'end_minus_none': ('end', 'none', 'without last 50 minus untrimmed')}.items():
        for tag, seeds, src in (('new', NEW, lambda c: sc[c]), ('all', OLD + NEW, lambda c: {**old.get(c, {}), **sc[c]})):
            P, Q = src(p), src(q)
            ss = [s for s in seeds if s in P and s in Q]
            if len(ss) < 2:
                md.append(f'| {lab} | {tag} | missing ({len(ss)} pairs) | | | |')
                continue
            d = np.array([P[s] - Q[s] for s in ss])
            lo, hi = boot(d, rng)
            w = int((d > 0).sum())
            md.append(f"| {lab} | {'600-1000' if tag == 'new' else 'all ten'} ({len(ss)}) | {', '.join(f'{v:+.3f}' for v in d)} | "
                      f'{d.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] | {w}/{len(ss)} |')
            vals.update({f'r84:eff:{name}:{tag}:d': f'{d.mean():+.3f}', f'r84:eff:{name}:{tag}:lo': f'{lo:+.3f}',
                         f'r84:eff:{name}:{tag}:hi': f'{hi:+.3f}', f'r84:eff:{name}:{tag}:wins': f'{w}'})
    md += ['', '### Replay (exploratory; R72 protocol, 16 deterministic CPU episodes per checkpoint, separate from the final outcomes)', '',
           '| rule | checkpoint | speed / expert per seed (600-1000) | standing (< 0.1) | completion (mean) | exclusions | '
           'weight on uncut frames t < 50: steps 1-50 / later |', '|:-|:-|:-|-:|-:|-:|:-|']
    missing = []
    for c in ('none', 'start', 'end', 'nearest'):
        for ck in CKS:
            x = g.get((c, ck))
            if not x:
                if ck == 'final' or c != 'nearest':
                    missing.append(f'{c} {ck}')
                continue
            sp = x.get('speed', {})
            m = lambda k: float(np.nanmean([x.get(k, {}).get(s, np.nan) for s in NEW]))  # noqa: E731
            md.append(f"| {LAB[c]} | {ck} | {', '.join(f'{sp[s]:.2f}' if s in sp else '-' for s in NEW)} | "
                      f"{int(sum(x.get('standing', {}).values()))}/{len(sp)} | {m('completion'):.2f} | "
                      f"{int(sum(x.get('exclusions', {}).values()))}/{16 * len(sp)} | {m('startw_reset'):.3f} / {m('startw_later'):.3f} |")
            if ck == 'final':
                vals.update({f'r84:{c}:standing': f"{int(sum(x.get('standing', {}).values()))}", f'r84:{c}:speed': f"{m('speed'):.2f}",
                             f'r84:{c}:startwreset': f"{m('startw_reset'):.3f}", f'r84:{c}:startwlater': f"{m('startw_later'):.3f}"})
    md += ['', 'Snapshots exist only for p37snutrim (1M, 2M, 4M, 8M steps); the R80 nearest runs kept their final checkpoint only.']
    if missing:
        md.append('Missing: ' + '; '.join(missing))
    open(os.path.join(table.TABLES, 'r84.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(table.TABLES, 'r84_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/r84_report.py (writer R84); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
