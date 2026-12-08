"""Rescue bar charts — does each idealized drug rescue the iPV-ablation state?

One figure per drug (eDOR, ePKC-gamma, both), written to
``data/plots/drug_sweep/rescue_bars_{edor,pkcg,both}.png/.svg``.  Each
figure has a 20 mN (allodynia) and a 200 mN (hyperalgesia) panel.  Bars in
every panel, left to right:

    Healthy (baseline)   - the healthy reference state
    Untreated iPV abl.   - the disease state (no drug)
    25% / 50% / 75% inhibition - that drug removing 25/50/75% of its group's
                            output, layered on top of iPV ablation

Bar height = mean pNK1 firing rate across the 3 paired trials; the dots are
the individual trial rates; the label above each bar is mean +/- SD.  Inhibition
bars use the drug's family colour ramp (light -> dark as inhibition increases), so
a descending, darkening staircase reads as "stronger inhibition -> more rescue".

    .venv/bin/python plot_rescue_bars.py
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import disease_states as ds
from force_sweep import ROOT
from plot_disease_bars import collect

DRUGS = ('edor', 'pkcg', 'both')
DRUG_TITLES = {
    'edor': 'eDOR drug',
    'pkcg': 'ePKC-gamma drug',
    'both': 'both drugs (eDOR + ePKC-gamma)',
}
INHIBITIONS = (25, 50, 75)
PANEL_NOTE = {20: 'Low-force input - allodynia zone',
              200: 'High-force input - hyperalgesia zone'}

# Reference bars (identical across the three figures):
HEALTHY_COLOR = '#3d5a80'     # calm steel blue - healthy reference
UNTREATED_COLOR = '#7a1f2b'   # dark red - untreated disease state


def bar_plan(drug):
    """(condition, x-label, color) for the five bars of this drug's figure."""
    prefix = f'pvabl_drug_{drug}'
    return [
        ('baseline', 'Healthy\n(baseline)', HEALTHY_COLOR),
        ('ipv_ablation', 'Untreated\niPV ablation', UNTREATED_COLOR),
    ] + [
        (f'{prefix}_{inhibition}', f'{inhibition}%\ninhibition', ds.DRUG_INHIBITION_COLORS[drug][inhibition])
        for inhibition in INHIBITIONS
    ]


def plot_panel(ax, output, force, drug, trials):
    plan = bar_plan(drug)
    positions = np.arange(len(plan))
    means, sds, dot_sets = [], [], []
    for condition, _, _ in plan:
        values, mean, sd = collect(output, condition, force, trials)
        means.append(mean)
        sds.append(sd)
        dot_sets.append(values)
    ax.bar(positions, means, width=0.62, color=[c for _, _, c in plan],
           edgecolor='#444444', linewidth=0.7, zorder=2)
    rng = np.random.default_rng(7)          # fixed jitter -> stable output
    for pos, values, (_, _, color) in zip(positions, dot_sets, plan):
        jitter = rng.uniform(-0.15, 0.15, len(values))
        ax.scatter(pos + jitter, values, s=28, color=color,
                   edgecolor='white', linewidth=0.7, zorder=3)
    for pos, mean, sd in zip(positions, means, sds):
        ax.annotate(f'{mean:.2f}\n+/- {sd:.2f}', (pos, mean + sd + 1.2),
                    ha='center', va='bottom', fontsize=9)
    note = PANEL_NOTE.get(force, 'Mechanical input')
    ax.set_title(f'{force} mN\n({note})', fontsize=11)
    ax.set_xticks(positions)
    ax.set_xticklabels([label for _, label, _ in plan], fontsize=8.5)
    top = max(m + s for m, s in zip(means, sds))
    ax.set_ylim(0, top * 1.22)
    ax.set_ylabel('Mean pNK1 firing rate (Hz)')
    ax.grid(axis='y', alpha=0.3)
    ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)


def main():
    parser = argparse.ArgumentParser(
        description='Rescue bar charts for the idealized drug candidates.')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'data/drug_sweep',
                        help='Sweep directory holding the trial JSONs.')
    parser.add_argument('--plots-dir', type=Path, default=None,
                        help='Override the output directory for figures.')
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--forces', type=int, nargs='+', default=[20, 200])
    args = parser.parse_args()

    forces = tuple(sorted(args.forces))
    plots_dir = args.plots_dir or (
        args.output.parent / 'plots' / args.output.name)
    plots_dir.mkdir(parents=True, exist_ok=True)

    for drug in DRUGS:
        fig, axes = plt.subplots(1, len(forces),
                                 figsize=(6.0 * len(forces), 4.8),
                                 squeeze=False)
        for ax, force in zip(axes.flat, forces):
            plot_panel(ax, args.output, force, drug, args.trials)
        fig.suptitle(
            f'{DRUG_TITLES[drug]} - rescue of iPV-ablation '
            f'allodynia/hyperalgesia\n'
            f'{args.trials} paired afferent input seeds per bar (5 s) - '
            'dots = individual trials, label = mean +/- SD',
            fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.91))
        stem = plots_dir / f'rescue_bars_{drug}'
        fig.savefig(stem.with_suffix('.png'), dpi=200)
        fig.savefig(stem.with_suffix('.svg'))
        print(f'Wrote {stem.with_suffix(".png")}')
        print(f'Wrote {stem.with_suffix(".svg")}')


if __name__ == '__main__':
    main()