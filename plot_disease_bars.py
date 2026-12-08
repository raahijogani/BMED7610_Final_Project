"""Bar-chart view of the disease-state sweep.

Run after the disease sweep (``condition_sweep.py --output
data/condition_sweep``):

    .venv/bin/python plot_disease_bars.py

One bar per condition (severity-ordered) at two representative forces —
20 mN (innocuous, allodynia zone) and 200 mN (noxious, hyperalgesia zone):

- bar height  = mean pNK1 firing rate across the paired trials,
- dots        = individual trial rates (the same 3 afferent seeds are
  paired across conditions, so between-bar differences are purely the
  perturbation),
- label above = mean ± SD across trials.

Writes ``data/plots/condition_sweep/disease_state_bars.png/.svg``.
"""

import argparse
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import disease_states as ds
from condition_sweep import duration_ms_from_file, validate_trial
from force_sweep import ROOT

# Severity order: healthy first, then diseases in ascending pNK1-rate order
# (the same order as disease_states.CONDITION_COLORS' inferno ramp, so the
# bar colors read as the severity gradient).
BAR_ORDER = ('baseline', 'chloride_dysregulation', 'ipv_ablation',
             'partial_irb', 'complete_irb')
PANEL_NOTE = {20: 'Low-force input — allodynia zone',
              200: 'High-force input — hyperalgesia zone'}


def collect(output, condition, force, trials):
    """Per-trial pNK1 rates for one (condition, force), plus mean and SD."""
    duration = duration_ms_from_file(output, condition, force, 1)
    values = [validate_trial(output, condition, force, t,
                             duration)['mean_rate_hz']
              for t in range(1, trials + 1)]
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if trials > 1 else 0.0
    return values, mean, sd


def plot_panel(ax, output, force, trials):
    positions = np.arange(len(BAR_ORDER))
    means, sds, dot_sets = [], [], []
    for condition in BAR_ORDER:
        values, mean, sd = collect(output, condition, force, trials)
        means.append(mean)
        sds.append(sd)
        dot_sets.append(values)
    colors = [ds.CONDITION_COLORS[c] for c in BAR_ORDER]
    ax.bar(positions, means, width=0.62, color=colors,
           edgecolor='#444444', linewidth=0.7, zorder=2)
    rng = np.random.default_rng(7)          # fixed jitter -> stable output
    for pos, values, color in zip(positions, dot_sets, colors):
        jitter = rng.uniform(-0.15, 0.15, len(values))
        ax.scatter(pos + jitter, values, s=28, color=color,
                   edgecolor='white', linewidth=0.7, zorder=3)
    for pos, mean, sd in zip(positions, means, sds):
        ax.annotate(f'{mean:.2f}\n± {sd:.2f}', (pos, mean + sd + 1.2),
                    ha='center', va='bottom', fontsize=9)
    note = PANEL_NOTE.get(force, 'Mechanical input')
    ax.set_title(f'{force} mN\n({note})', fontsize=11)
    ax.set_xticks(positions)
    # Wrap labels to <=16 chars/line so the five x-tick labels never collide.
    ax.set_xticklabels([textwrap.fill(ds.CONDITION_LABELS[c], width=16)
                        for c in BAR_ORDER], fontsize=8.5)
    top = max(m + s for m, s in zip(means, sds))
    ax.set_ylim(0, top * 1.22)
    ax.set_ylabel('Mean pNK1 firing rate (Hz)')
    ax.grid(axis='y', alpha=0.3)
    ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)


def main():
    parser = argparse.ArgumentParser(
        description='Bar-chart view of the disease-state sweep.')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'data/condition_sweep',
                        help='Sweep directory holding the trial JSONs.')
    parser.add_argument('--trials', type=int, default=3,
                        help='Trials per condition/force point.')
    parser.add_argument('--forces', type=int, nargs='+', default=[20, 200],
                        help='Forces to render as panels (default 20 200 mN).')
    args = parser.parse_args()

    forces = tuple(sorted(args.forces))
    plots_dir = args.output.parent / 'plots' / args.output.name
    plots_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(forces),
                             figsize=(5.6 * len(forces), 4.8), squeeze=False)
    for ax, force in zip(axes.flat, forces):
        plot_panel(ax, args.output, force, args.trials)
    fig.suptitle(
        'Disease states of the spinal dorsal horn: pNK1 projection-neuron output\n'
        f'{args.trials} paired afferent input seeds per condition (5 s) — '
        'dots = individual trials, label = mean ± SD',
        fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    stem = plots_dir / 'disease_state_bars'
    fig.savefig(stem.with_suffix('.png'), dpi=200)
    fig.savefig(stem.with_suffix('.svg'))
    print(f'Wrote {stem.with_suffix(".png")}')
    print(f'Wrote {stem.with_suffix(".svg")}')


if __name__ == '__main__':
    main()