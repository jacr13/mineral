"""FOCUS main arm vs baselines: return against environment steps (step budget, row 1) and against RTX 3090 hours
(time-matched budget, row 2), with the score of each method when FOCUS's time ends. Reference for the paper's plotter.
usage (from focus/code): python scripts/focus/steps_time.py OUT.png
Row 2: x = each run's own train_seconds x t5_3090 / t_run(s5) (timing.py's rule, pointwise); FOCUS normal runs and the
baselines' __tm runs. Reads results/data/{manifest,curves_p3main,timing_p3time,snapshot_p3main}.tsv only.
"""
import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, 'scripts/focus')
import table

DATA = '../results/data'
OUT = sys.argv[1]
TASKS = ['hopper', 'ant', 'humanoid', 'snu_humanoid', 'cheetah', 'cartpoleswingup']
M = 'f_fix_ot__anneal'
BL = ['bl_ild_tuned', 'bl_opolo', 'bl_dac', 'bl_pwil_tuned', 'bl_diffmimic', 'bl_gail_tuned', 'bl_gaifo_tuned',
      'bl_maad_tuned']
NAMES = {M: 'FOCUS', 'bl_ild_tuned': 'ILD', 'bl_opolo': 'OPOLO', 'bl_dac': 'DAC', 'bl_pwil_tuned': 'PWIL',
         'bl_diffmimic': 'DiffMimic', 'bl_gail_tuned': 'GAIL', 'bl_gaifo_tuned': 'GAIfO', 'bl_maad_tuned': 'MAAD'}
COL = dict(zip(BL, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']))
COL[M] = '#1a1a19'

latest = {}
for r in csv.DictReader(open(f'{DATA}/manifest.tsv'), delimiter='\t'):
    if r['batch'] == 'p3main':
        latest[(r['task'], r['arm'], r['seed'])] = r['run_id']
curves = {}
for r in csv.DictReader(open(f'{DATA}/curves_p3main.tsv'), delimiter='\t'):
    curves.setdefault(r['run_id'], []).append((int(r['agent_steps']), float(r['train_seconds']), float(r['return_raw'])))
curves = {k: sorted(v) for k, v in curves.items()}
tim = {(r['task'], r['arm']): (float(r['train_seconds']), int(r['agent_steps']))
       for r in csv.DictReader(open(f'{DATA}/timing_p3time.tsv'), delimiter='\t')}
done = {}  # completed runs only: the snapshot holds finished runs
for r in csv.DictReader(open(f'{DATA}/snapshot_p3main.tsv'), delimiter='\t'):
    done[r['run_id']] = True


def runs(task, arm):
    return [curves[rid] for (t, a, s), rid in latest.items() if t == task and a == arm and rid in curves and rid in done]


def to_h3090(c, task, base):
    t5, s5 = tim[(task, base)]
    ts5 = np.interp(s5, [p[0] for p in c], [p[1] for p in c])
    return [(p[1] * t5 / ts5 / 3600, table.norm(task, p[2])) for p in c]


def mean_band(xs_list, ys_list, grid):
    Y = np.array([np.interp(grid, x, y) for x, y in zip(xs_list, ys_list)])
    m = Y.mean(0)
    if len(Y) > 1:
        rng = np.random.default_rng(0)
        b = Y[rng.integers(0, len(Y), (2000, len(Y)))].mean(1)
        lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    else:
        lo = hi = m
    return m, lo, hi


parity = {}
fig, axs = plt.subplots(2, len(TASKS), figsize=(3.75 * len(TASKS), 7.0))
for j, task in enumerate(TASKS):
    for row in (0, 1):
        ax = axs[row, j]
        focus_h = None
        for arm in [M] + BL:
            a = arm if (row == 0 or arm == M) else arm + '__tm'
            rs = runs(task, a)
            if not rs:
                continue
            if row == 0:
                xs = [[p[0] / 1e6 for p in c] for c in rs]
                ys = [[table.norm(task, p[2]) for p in c] for c in rs]
            else:
                hy = [to_h3090(c, task, arm) for c in rs]
                xs = [[p[0] for p in h] for h in hy]
                ys = [[p[1] for p in h] for h in hy]
            end = min(x[-1] for x in xs)
            grid = np.linspace(0, end, 80)
            m, lo, hi = mean_band(xs, ys, grid)
            lw, z = (2.4, 5) if arm == M else (1.4, 3)
            ax.plot(grid, m, color=COL[arm], lw=lw, zorder=z, label=NAMES[arm] if j == 0 and row == 0 else None)
            ax.fill_between(grid, lo, hi, color=COL[arm], alpha=0.12, lw=0, zorder=z - 1)
            if row == 1 and arm == M:
                focus_h = end
                parity[task] = {}
            if row == 1:
                parity[task][arm] = (float(np.interp(focus_h, grid, m)) if end >= focus_h else None, m[-1], len(rs))
        if row == 1 and focus_h:
            ax.axvline(focus_h, color='#888', ls=':', lw=1)
            ax.text(focus_h, 1.08, 'FOCUS time ', color='#555', fontsize=7, va='top', ha='right')
        ax.set_ylim(-0.03, 1.1)
        ax.grid(alpha=0.25, lw=0.5)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        if row == 0:
            ax.set_title(table.TASK_NAMES[task])
        ax.set_xlabel('environment steps (M)' if row == 0 else 'training time (h, RTX 3090)')
axs[0, 0].set_ylabel('return / expert\n(step budget)')
axs[1, 0].set_ylabel('return / expert\n(time-matched budget)')
fig.text(0.5, 0.005, 'Mean of completed seeds, 95 % bootstrap band; a curve ends at its shortest run. '
         'Row 2: baselines given 1.3x FOCUS time (time-matched runs; partial, see table for seeds finished).',
         ha='center', fontsize=7.5, color='#555')
fig.legend(loc='upper center', ncol=9, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0.02, 1, 0.955))
fig.savefig(OUT, dpi=110)
print('wrote', OUT)

print('task | method | at FOCUS time | at 1.3x (end) | n')
for t, d in parity.items():
    for a, (p, e, n) in d.items():
        print(t, NAMES[a], f'{p:.2f}' if p is not None else '-', f'{e:.2f}', n, sep=' | ')
