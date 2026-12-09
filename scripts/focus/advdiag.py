"""Writer R40 (3): the gradient of the reward in the state, along training, for the three rewards of p8advdiag
(f_fix_diag_ot / _gp10 / _sn__anneal; Humanoid and SNU Humanoid; tuning seeds 10 / 20 / 30; logging runs, no reported
score).

usage: python scripts/focus/advdiag.py [--manifest results/data/manifest.tsv]

Per run (latest launch of each cell, from the supervisor's local results): every 25 epochs |d r / d s| per (env, step)
in the normalised state space (mean and 95th percentile, diag_drds_*); every epoch the actor gradient norm before
clipping, the fraction of actor updates the clip changed, the reward scale (FOCUS: pseudo-reward mean; discriminators:
raw -log(1 - D) mean and the fraction at the clip) and D's accuracy on expert and agent samples.

Collapse: a run whose periodic deterministic evaluation reached 0.9 of the expert and ends below 0.5. Its onset is the
first epoch whose reward is non-finite although every state of the window is finite (D's output is non-finite: logged
as diag_envs_nonfinite_cost_finite_obs), else the last evaluation at or above 0.9. The script also counts, per reward,
the epochs with an exploding state (finite, |s| > 1e6) and whether D turns non-finite in one of them. "Before the collapse" = the 50 epochs (two diag_drds readings) before that epoch; "baseline" =
the median over the quarter of training that ends 50 epochs before the collapse.

Writes results/data/advdiag_p8advdiag.tsv (one row per run and epoch with a diag_drds reading), results/figures/
advdiag_p8advdiag.pdf/.png (steps on x, one line per reward = median over seeds, seeds thin; Humanoid and SNU Humanoid
as columns; rows: |dr/ds| mean, p95, actor gradient norm before clipping, fraction clipped) and results/tables/
advdiag_values.tex: \\fv{advdiag:<task>:<reward>:<quantity>:lastq} (median over the last quarter of training, all seeds),
\\fv{advdiag:<task>:<reward>:<quantity>:init} (epoch-0 reading, median over seeds), and for each collapse
\\fv{advdiag:<task>:gp10:s<seed>:<quantity>:pre} / :base / :ratio, plus \\fv{advdiag:collapses}.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table  # noqa: E402

RESULTS = os.path.expanduser('~/docker/cluster-supervisor/results')
ARMS = {'f_fix_diag_ot__anneal': 'ot', 'f_fix_diag_gp10__anneal': 'gp10', 'f_fix_diag_sn__anneal': 'sn'}
TASKS = ['humanoid', 'snu_humanoid']
EPOCH_STEPS = 2048
Q = {  # quantity -> data.csv tag(s)
    'drds_mean': 'train_stats/diag_drds_mean',
    'drds_p95': 'train_stats/diag_drds_p95',
    'actor_grad': 'train_stats/grad_norm_before_clip/actor',
    'clipped': 'train_stats/diag_actor_clipped',
    'rew_mean': ('train_stats/pseudo_reward_mean', 'train_stats/adv_reward_raw_mean'),
    'rew_clip_frac': 'train_stats/adv_reward_clip_frac',
    'acc_expert': 'train_stats/adv_disc_acc_expert',
    'acc_policy': 'train_stats/adv_disc_acc_policy',
    'd_nan': 'train_stats/diag_envs_nonfinite_cost_finite_obs',  # envs whose reward is non-finite with finite states
    'exploding': 'train_stats/diag_envs_exploding_obs',  # envs with a finite state above 1e6 in the window
    'disc_loss': 'train_stats/adv_disc_loss',
    'gp': 'train_stats/adv_disc_grad_penalty',
}


def load(rid):
    R = os.path.join(RESULTS, rid, 'results')
    series = {}
    with open(os.path.join(R, 'data.csv')) as f:
        for row in csv.DictReader(f):
            series.setdefault(row['tag'], []).append((int(row['global_step']), float(row['value'])))
    out = {}
    for q, tags in Q.items():
        for tag in (tags if isinstance(tags, tuple) else (tags,)):
            if tag in series:
                a = np.array(sorted(series[tag]))
                out[q] = a
                break
    out['train_ret'] = np.array(sorted(series['train_scores/episode_rewards']))
    out['eval'] = [json.loads(l) for l in open(os.path.join(R, 'eval_curve.jsonl'))]
    sc = json.load(open(os.path.join(R, 'scores.json')))
    out['final'] = float(np.mean(sc['eval_scores/episode_rewards']))  # the final 128-episode evaluation
    return out


def collapsed(task, d):
    ev = [table.norm(task, e['mean_return']) for e in d['eval']]
    return bool(ev) and max(ev) >= 0.9 and table.norm(task, d['final']) < 0.5  # ends below 0.5: the final evaluation


def collapse_step(task, d):
    """Onset of a collapse: the first epoch whose reward is non-finite although every state is finite (D's output is
    non-finite); without such an epoch, the last evaluation step at or above 0.9 of the expert."""
    if not collapsed(task, d):
        return None
    a = d.get('d_nan')
    if a is not None and (a[:, 1] > 0).any():
        return int(a[np.argmax(a[:, 1] > 0), 0])
    ok = [e['agent_steps'] for e in d['eval'] if table.norm(task, e['mean_return']) >= 0.9]
    return int(ok[-1])


def window(a, lo, hi):
    m = (a[:, 0] > lo) & (a[:, 0] <= hi)
    return a[m, 1][np.isfinite(a[m, 1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=os.path.join(table.DATA, 'manifest.tsv'))
    args = ap.parse_args()
    latest = {}
    with open(args.manifest) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            if row['batch'] == 'p8advdiag':
                latest[(row['task'], row['arm'], int(row['seed']))] = row['run_id']  # file order: last launch wins
    runs = {}
    for (t, a, s), rid in sorted(latest.items()):
        runs[(t, ARMS[a], s)] = load(rid)
    print(f'{len(runs)} runs')

    # per-run TSV at the diag readings
    rows = []
    for (t, r, s), d in sorted(runs.items()):
        for step, v in d['drds_mean']:
            rec = {'task': t, 'reward': r, 'seed': s, 'step': int(step), 'drds_mean': v}
            for q in ('drds_p95', 'actor_grad', 'clipped', 'rew_mean', 'rew_clip_frac', 'acc_expert', 'acc_policy'):
                a = d.get(q)
                rec[q] = '' if a is None else float(a[np.argmin(np.abs(a[:, 0] - step)), 1])
            rows.append(rec)
    with open(os.path.join(table.DATA, 'advdiag_p8advdiag.tsv'), 'w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)

    vals, report = {}, []
    qs = ('drds_mean', 'drds_p95', 'actor_grad', 'clipped', 'rew_mean', 'rew_clip_frac', 'acc_expert', 'acc_policy')
    for t in TASKS:
        for r in ('ot', 'gp10', 'sn'):
            for q in qs:
                last, init = [], []
                for s in (10, 20, 30):
                    a = runs.get((t, r, s), {}).get(q)
                    if a is None or not len(a):
                        continue
                    T = a[-1, 0]
                    c = collapse_step(t, runs[(t, r, s)])
                    end = c if c is not None else T  # a collapsed run's last quarter ends at its onset
                    last.extend(a[(a[:, 0] > 0.75 * end) & (a[:, 0] <= end), 1])
                    init.append(a[0, 1])
                last = [x for x in last if np.isfinite(x)]
                if last:
                    vals[f'advdiag:{t}:{r}:{q}:lastq'] = f'{np.median(last):.3g}'
                    vals[f'advdiag:{t}:{r}:{q}:init'] = f'{np.nanmedian(init):.3g}'
                    report.append(f'{t:13s} {r:5s} {q:13s} init {np.nanmedian(init):9.3g}  last quarter {np.median(last):9.3g}')
    # exploding-state epochs and the epochs from which D's output is non-finite, per reward
    for r in ('ot', 'gp10', 'sn'):
        n_ex = n_nan = n_runs_nan = 0
        for (t, rr, s), d in runs.items():
            if rr != r:
                continue
            n_ex += int((d['exploding'][:, 1] > 0).sum()) if d.get('exploding') is not None else 0
            dn = d.get('d_nan')
            if dn is not None and (dn[:, 1] > 0).any():
                n_runs_nan += 1
                on = dn[np.argmax(dn[:, 1] > 0), 0]
                ex = d['exploding']
                n_nan += int(((ex[:, 0] == on) & (ex[:, 1] > 0)).any())
        vals[f'advdiag:{r}:exploding_epochs'] = str(n_ex)
        vals[f'advdiag:{r}:runs_dnan'] = str(n_runs_nan)
        vals[f'advdiag:{r}:dnan_at_exploding'] = str(n_nan)
        report.append(f'{r:5s}: {n_ex} exploding-state epochs over 6 runs; {n_runs_nan} runs whose D output turns '
                      f'non-finite, {n_nan} of them in an exploding-state epoch')
    n_coll = 0
    for (t, r, s), d in sorted(runs.items()):
        c = collapse_step(t, d)
        if c is None:
            continue
        n_coll += 1
        pre_lo = c - 50 * EPOCH_STEPS
        base_lo = pre_lo - 0.25 * d['train_ret'][-1, 0]
        line = [f'collapse {t} {r} s{s} at {c / 1e6:.2f}M:']
        for q in ('drds_mean', 'drds_p95', 'actor_grad', 'clipped', 'rew_mean', 'rew_clip_frac', 'acc_policy',
                  'disc_loss', 'gp'):
            a = d.get(q)
            if a is None:
                continue
            pre, base = window(a, pre_lo, c), window(a, base_lo, pre_lo)
            if not len(pre) or not len(base):
                continue
            p, b = float(np.median(pre)), float(np.median(base))
            vals[f'advdiag:{t}:{r}:s{s}:{q}:pre'] = f'{p:.3g}'
            vals[f'advdiag:{t}:{r}:s{s}:{q}:base'] = f'{b:.3g}'
            vals[f'advdiag:{t}:{r}:s{s}:{q}:ratio'] = f'{p / b:.2f}' if b else 'nan'
            line.append(f'{q} {b:.3g}->{p:.3g} (x{p / b if b else float("nan"):.2f})')
        report.append(' '.join(line))
    vals['advdiag:collapses'] = str(n_coll)
    with open(os.path.join(table.TABLES, 'advdiag_values.tex'), 'w') as f:
        f.write('% generated by scripts/focus/advdiag.py (writer R40 (3)); one definition per number\n')
        f.write('\\providecommand{\\fv}[1]{\\csname fv@#1\\endcsname}\n')
        for k, v in vals.items():
            f.write(f'\\expandafter\\def\\csname fv@{k}\\endcsname{{{v}}}\n')
    with open(os.path.join(table.DATA, 'advdiag_p8advdiag.md'), 'w') as f:
        f.write('\n'.join(report) + '\n')
    print('\n'.join(report))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'ot': '#2a6fdb', 'gp10': '#d1495b', 'sn': '#3b9b5c'}
    labels = {'ot': 'transport (FOCUS)', 'gp10': 'discriminator, gradient penalty', 'sn': 'discriminator, spectral norm'}
    rowsq = [('drds_mean', r'$|\partial r/\partial s|$ mean'), ('drds_p95', r'$|\partial r/\partial s|$ p95'),
             ('actor_grad', 'actor grad. norm (before clip)'), ('clipped', 'updates clipped')]
    fig, axes = plt.subplots(len(rowsq), 2, figsize=(9, 9), sharex='col')
    for j, t in enumerate(TASKS):
        for i, (q, lab) in enumerate(rowsq):
            ax = axes[i, j]
            for r in ('ot', 'gp10', 'sn'):
                curves = [runs[(t, r, s)].get(q) for s in (10, 20, 30) if (t, r, s) in runs]
                curves = [c for c in curves if c is not None and len(c)]
                if not curves:
                    continue
                k = 1 if q.startswith('drds') else 25  # smooth the per-epoch series over 25 epochs
                for c in curves:
                    y = np.convolve(c[:, 1], np.ones(k) / k, mode='same') if k > 1 else c[:, 1]
                    ax.plot(c[:, 0] / 1e6, y, color=colors[r], lw=0.5, alpha=0.35)
                n = min(len(c) for c in curves)
                med = np.median(np.stack([c[:n, 1] for c in curves]), 0)
                if k > 1:
                    med = np.convolve(med, np.ones(k) / k, mode='same')
                ax.plot(curves[0][:n, 0] / 1e6, med, color=colors[r], lw=1.6, label=labels[r] if (i, j) == (0, 0) else None)
            for s in (10, 20, 30):
                if (t, 'gp10', s) in runs:
                    c = collapse_step(t, runs[(t, 'gp10', s)])
                    if c:
                        ax.axvline(c / 1e6, color=colors['gp10'], ls=':', lw=0.8)
            if q.startswith('drds') or q == 'actor_grad':
                ax.set_yscale('log')
            if j == 0:
                ax.set_ylabel(lab)
            if i == len(rowsq) - 1:
                ax.set_xlabel('agent steps (M)')
            if i == 0:
                ax.set_title({'humanoid': 'Humanoid', 'snu_humanoid': 'SNU Humanoid'}[t])
    fig.legend(loc='lower center', ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(table.FOCUS, 'results/figures', f'advdiag_p8advdiag.{ext}'), dpi=150)
    print(f'{len(vals)} macros; figure results/figures/advdiag_p8advdiag.pdf')


if __name__ == '__main__':
    main()
