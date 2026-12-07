"""Rescue + dose-response plots for the idealized drug candidates.

Run after the drug sweep (``condition_sweep.py --output data/drug_sweep``):

    .venv/bin/python plot_drug_results.py

Each drug condition layers an idealized output-gain drug on top of iPV
ablation (see ``disease_states.DRUG_CONDITIONS``): the *eDOR drug* scales all
four eDOR output synapses, the *ePKC-gamma drug* scales all five ePKC-gamma
output synapses, and *both drugs* scales each at the same dose (synergy
test).  Dose % = fraction of group output removed (dose 50 => weights x0.5).

Plots are written to ``data/plots/<sweep>/`` (``data/plots/drug_sweep/`` by
default) so figures never mix with the trial JSONs:

    drug_rescue_force_response.png/.svg   force -> pNK1 rate for baseline,
        iPV ablation (dashed reference), and the three 50%-dose drug
        conditions: does each drug rescue the allodynic state, and does the
        combination rescue more?
    drug_dose_{edor,pkcg,both}.png/.svg   one plot per drug mechanism: pNK1
        rate vs dose with one line per representative force (default 20,
        100, 200 mN).  Dose 0 = the iPV-ablation (no-drug) rate.
    drug_synergy.png/.svg                 all three mechanisms' dose curves
        together at the synergy forces (default 20 and 200 mN): does *both*
        drugs together sit below either drug alone?

The summary table goes into the sweep directory next to the trial JSONs:

    drug_synergy_summary.csv              per-force mean rates, rescue in Hz
        and percent, and the additivity verdict at matched doses
        (superadditive / additive / subadditive).

All plots use direct end-of-line labels instead of legends.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

import disease_states as ds
from condition_sweep import DEFAULT_FORCES_MN, duration_ms_from_file, validate_trial
from force_sweep import ROOT

DOSES = (25, 50, 75)          # drug doses actually simulated
DRUGS = ('edor', 'pkcg', 'both')
RESCUE_CONDITIONS = ('baseline', 'ipv_ablation',
                     'pvabl_drug_edor_50', 'pvabl_drug_pkcg_50',
                     'pvabl_drug_both_50')

# Severity-ordered inferno samples (same ramp as disease_states.INFERNO_RAMP),
# assigned in observed pNK1-rate order — baseline < both-drugs < ePKCγ-drug <
# eDOR-drug < iPV ablation — so the color gradient reads as the severity
# gradient instead of looking arbitrary.
RESCUE_COLORS = {
    'baseline': ds.INFERNO_RAMP[0],
    'pvabl_drug_both_50': ds.INFERNO_RAMP[1],
    'pvabl_drug_pkcg_50': ds.INFERNO_RAMP[2],
    'pvabl_drug_edor_50': ds.INFERNO_RAMP[3],
    'ipv_ablation': ds.INFERNO_RAMP[4],
}

# Short end-of-line labels for the rescue plot (legends removed).
RESCUE_LABELS = {
    'baseline': 'Baseline (healthy)',
    'ipv_ablation': 'iPV ablation',
    'pvabl_drug_edor_50': 'eDOR drug 50%',
    'pvabl_drug_pkcg_50': 'ePKC\u03b3 drug 50%',
    'pvabl_drug_both_50': 'both drugs 50%',
}

# Force-line colors for the per-mechanism dose-sweep plots: inferno samples,
# dark purple (innocuous) -> orange (noxious), so color = mechanical
# intensity.  Forces outside this map fall back to gray.
MECH_FORCE_COLORS = {20: ds.INFERNO_RAMP[1], 100: ds.INFERNO_RAMP[2],
                     200: ds.INFERNO_RAMP[3]}


def _label_line_ends(ax, entries, pad_units):
    """Annotate each plotted line's last point with its label (no legend).

    ``entries`` = [(label, x_last, y_last, color), ...].  ``pad_units``
    extends the x-limit so the labels fit beside the axes.
    """
    for label, x, y, color in entries:
        ax.annotate(label, xy=(x, y), xytext=(6, 0), textcoords='offset points',
                    va='center', fontsize=8, color=color)
    left, right = ax.get_xlim()
    ax.set_xlim(left, right + pad_units)


def _mean_sd(output, condition, force, trials):
    values = [validate_trial(output, condition, force, t,
                             duration_ms_from_file(output, condition, force, t))[
                      'mean_rate_hz']
              for t in range(1, trials + 1)]
    return float(np.mean(values)), (float(np.std(values, ddof=1)) if trials > 1 else 0.0)


def load_table(output, conditions, forces, trials):
    """(condition, force) -> (mean pNK1 rate Hz, SD across trials)."""
    return {(c, f): _mean_sd(output, c, f, trials) for c in conditions for f in forces}


def plot_rescue(table, forces, plots_dir):
    """Force-response: baseline vs iPV ablation vs the three 50%-dose drugs.

    Direct end-of-line labels (severity-ordered inferno colors) instead of a
    legend.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    xs = sorted(forces)
    fig, ax = plt.subplots(figsize=(8.6, 5.2), layout='constrained')
    entries = []
    for cond in RESCUE_CONDITIONS:
        ys = [table[(cond, f)][0] for f in xs]
        sds = [table[(cond, f)][1] for f in xs]
        color = RESCUE_COLORS[cond]
        ax.errorbar(xs, ys, yerr=sds,
                    fmt='o--' if cond == 'ipv_ablation' else 'o-',
                    color=color, linewidth=2, markersize=5,
                    capsize=3, zorder=3)
        entries.append((RESCUE_LABELS[cond], xs[-1], ys[-1], color))
    _label_line_ends(ax, entries, pad_units=42)
    ax.axvline(20, color='#888888', linestyle=':', linewidth=1, zorder=1)
    ax.text(20, ax.get_ylim()[1] * 0.98, ' ~20 mN allodynia', va='top', ha='left',
            fontsize=7, color='#666666')
    ax.set(xlabel='Mechanical force (mN)', ylabel='Mean pNK1 firing rate (Hz)',
           ylim=(0, None), xticks=xs)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=0.2)
    ax.set_title('Idealized drug rescue of iPV-ablation allodynia (50% dose)\n'
                 'eDOR drug: DOR outputs x0.5 | ePKC\u03b3 drug: PKC outputs x0.5 | '
                 'both: x0.5 each')
    for ext in ('png', 'svg'):
        fig.savefig(plots_dir / f'drug_rescue_force_response.{ext}', dpi=200)
    plt.close(fig)


def plot_mechanism_dose_sweep(table, drug, forces, plots_dir):
    """Dose sweep for ONE drug mechanism: pNK1 rate vs dose, one line per force.

    Direct end-of-line force labels instead of a legend.  The dose-0 point of
    every line is the iPV-ablation (no-drug) rate at that force.  Each force
    also gets two dotted reference lines in its own color — its no-drug
    iPV-ablation rate and its healthy-baseline rate — so the rescue gap to
    healthy is visible for every force.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    xs = [0, *DOSES]
    fig, ax = plt.subplots(figsize=(6.8, 4.8), layout='constrained')
    entries = []
    for force in forces:
        mean0, sd0 = table[('ipv_ablation', force)]
        ys, sds = [mean0], [sd0]
        for dose in DOSES:
            mean, sd = table[(f'pvabl_drug_{drug}_{dose}', force)]
            ys.append(mean)
            sds.append(sd)
        color = MECH_FORCE_COLORS.get(force, '#888888')
        ax.errorbar(xs, ys, yerr=sds, fmt='o-', color=color, linewidth=2,
                    markersize=5, capsize=3, zorder=3)
        entries.append((f'{force:g} mN', xs[-1], ys[-1], color))
        # Per-force reference lines (same idea as the synergy plot): the
        # force's no-drug iPV-ablation rate and its healthy-baseline rate,
        # drawn in the force's own color so the rescue gap to healthy reads
        # off directly.
        base = table[('baseline', force)][0]
        ax.axhline(mean0, color=color, linestyle=':', linewidth=0.9,
                   alpha=0.55, zorder=1)
        ax.axhline(base, color=color, linestyle=':', linewidth=0.9,
                   alpha=0.55, zorder=1)
        ax.annotate(f'{force:g} mN iPV ablation: {mean0:.1f} Hz',
                    xy=(0.99, mean0), xycoords=('axes fraction', 'data'),
                    ha='right', va='bottom', fontsize=6.5, color=color)
        ax.annotate(f'{force:g} mN healthy: {base:.1f} Hz',
                    xy=(0.01, base), xycoords=('axes fraction', 'data'),
                    ha='left', va='bottom', fontsize=6.5, color=color)
    _label_line_ends(ax, entries, pad_units=16)
    ax.set(xlabel='Dose: fraction of group output removed (%)',
           ylabel='Mean pNK1 firing rate (Hz)', xticks=xs, ylim=(0, None))
    force_list = ', '.join(f'{f:g} mN' for f in forces)
    ax.set_title(f'{ds.DRUG_DISPLAY_NAMES[drug]} dose sweep \u2014 one line per force '
                 f'({force_list})\n'
                 'dose 0 = iPV ablation (no drug); dose % = output weight '
                 '\u00d7(1 \u2212 dose/100)\n'
                 'dotted per-force references: no-drug iPV-ablation rate and '
                 'healthy-baseline rate', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=0.2)
    for ext in ('png', 'svg'):
        fig.savefig(plots_dir / f'drug_dose_{drug}.{ext}', dpi=200)
    plt.close(fig)


def plot_synergy(table, forces, plots_dir):
    """Synergy plot: all three mechanisms' dose curves together (2 panels).

    Direct end-of-line drug labels instead of a legend; each curve is
    anchored at the no-drug iPV-ablation rate (dose 0).  Two horizontal
    reference lines are drawn: the no-drug iPV-ablation rate (yellow, top)
    and the healthy baseline rate (dark, bottom) — the gap between a drug
    curve and the healthy line is how far the rescue falls short.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n = len(forces)
    fig, axes = plt.subplots(1, n, figsize=(5.8 * n, 4.8), layout='constrained',
                             squeeze=False)
    for ax, force in zip(axes.flat, forces):
        abl = table[('ipv_ablation', force)][0]
        ax.axhline(abl, color=RESCUE_COLORS['ipv_ablation'],
                   linestyle=':', linewidth=1, zorder=1)
        ax.annotate(f'iPV ablation, no drug: {abl:.1f} Hz',
                    xy=(0.99, abl), xycoords=('axes fraction', 'data'),
                    ha='right', va='bottom', fontsize=7,
                    color=RESCUE_COLORS['ipv_ablation'])
        base = table[('baseline', force)][0]
        ax.axhline(base, color=RESCUE_COLORS['baseline'],
                   linestyle=':', linewidth=1, zorder=1)
        ax.annotate(f'Baseline (healthy), no ablation: {base:.1f} Hz',
                    xy=(0.01, base), xycoords=('axes fraction', 'data'),
                    ha='left', va='bottom', fontsize=7,
                    color=RESCUE_COLORS['baseline'])
        entries = []
        for drug in DRUGS:
            xs, ys, sds = [0, *DOSES], [abl], [0.0]
            for dose in DOSES:
                mean, sd = table[(f'pvabl_drug_{drug}_{dose}', force)]
                ys.append(mean)
                sds.append(sd)
            color = ds.DRUG_FAMILY_BASE[drug]
            ax.errorbar(xs, ys, yerr=sds, fmt='o-', color=color, linewidth=2,
                        markersize=5, capsize=3, zorder=3)
            entries.append((ds.DRUG_DISPLAY_NAMES[drug], xs[-1], ys[-1], color))
        _label_line_ends(ax, entries, pad_units=16)
        ax.set(xlabel='Dose: fraction of group output removed (%)',
               ylabel='Mean pNK1 firing rate (Hz)', xticks=[0, *DOSES], ylim=(0, None))
        ax.set_title(f'{force:g} mN', fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=0.2)
    fig.suptitle('Synergy test: pNK1 output vs drug dose (each curve layered on '
                 'iPV ablation)\nlower = stronger rescue; dotted references = '
                 'no-drug iPV-ablation rate (top) vs healthy baseline (bottom)',
                 fontsize=11)
    for ext in ('png', 'svg'):
        fig.savefig(plots_dir / f'drug_synergy.{ext}', dpi=200)
    plt.close(fig)


def _additivity_verdict(both_hz, sum_hz):
    tol = max(0.5, 0.05 * abs(sum_hz))
    if both_hz > sum_hz + tol:
        return 'superadditive'
    if both_hz < sum_hz - tol:
        return 'subadditive'
    return 'additive'


def write_synergy_summary(table, forces, output):
    """Per-force CSV: rates, rescue vs iPV ablation, additivity verdicts."""
    rows = []
    for force in sorted(forces):
        abl, _ = table[('ipv_ablation', force)]
        row = {'force_mN': force, 'pvabl_rate_hz': abl}
        for drug in DRUGS:
            for dose in DOSES:
                mean, _ = table[(f'pvabl_drug_{drug}_{dose}', force)]
                rescue = abl - mean
                row[f'{drug}{dose}_rate_hz'] = mean
                row[f'{drug}{dose}_rescue_hz'] = rescue
                row[f'{drug}{dose}_rescue_pct'] = (100.0 * rescue / abl) if abl else float('nan')
        for dose in DOSES:
            d_both = abl - table[(f'pvabl_drug_both_{dose}', force)][0]
            d_sum = (abl - table[(f'pvabl_drug_edor_{dose}', force)][0]) + \
                    (abl - table[(f'pvabl_drug_pkcg_{dose}', force)][0])
            row[f'both{dose}_sum_alone_hz'] = d_sum
            row[f'both{dose}_additivity'] = _additivity_verdict(d_both, d_sum)
        rows.append(row)

    fieldnames = list(rows[0])
    with (output / 'drug_synergy_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def print_summary(rows, synergy_forces):
    by_force = {r['force_mN']: r for r in rows}
    for force in synergy_forces:
        row = by_force.get(force)
        if row is None:
            continue
        abl = row['pvabl_rate_hz']
        print(f'\n=== Synergy at {force:g} mN (iPV ablation alone: {abl:.1f} Hz) ===')
        for drug in DRUGS:
            parts = []
            for dose in DOSES:
                rescue = row[f'{drug}{dose}_rescue_hz']
                pct = row[f'{drug}{dose}_rescue_pct']
                parts.append(f'{dose}%: -{rescue:.1f} Hz ({pct:.0f}%)')
            print(f'  {ds.DRUG_DISPLAY_NAMES[drug]:<14} ' + ' | '.join(parts))
        for dose in DOSES:
            print(f'  both@{dose}%: rescue {row[f"both{dose}_rescue_hz"]:.1f} Hz vs '
                  f'single-drug sum {row[f"both{dose}_sum_alone_hz"]:.1f} Hz -> '
                  f'{row[f"both{dose}_additivity"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=ROOT / 'data' / 'drug_sweep')
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--forces', type=int, nargs='+', default=list(DEFAULT_FORCES_MN))
    parser.add_argument('--synergy-forces', type=int, nargs='+', default=[20, 200],
                        help='Forces drawn as dose-response panels')
    parser.add_argument('--dose-plot-forces', type=int, nargs='+', default=[20, 100, 200],
                        help='Force lines drawn in the per-mechanism dose-sweep plots')
    args = parser.parse_args()

    output = args.output.resolve()
    forces = tuple(sorted(set(args.forces)))
    conditions = ['baseline', 'ipv_ablation', *ds.DRUG_CONDITION_KEYS]
    table = load_table(output, conditions, forces, args.trials)

    # Plots live in their own directory (data/plots/<sweep>/), separate from
    # the trial JSONs and the summary CSV in `output`.
    plots_dir = output.parent / 'plots' / output.name
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_rescue(table, forces, plots_dir)
    for drug in DRUGS:
        plot_mechanism_dose_sweep(table, drug,
                                  tuple(sorted(set(args.dose_plot_forces))), plots_dir)
    plot_synergy(table, tuple(sorted(set(args.synergy_forces))), plots_dir)
    rows = write_synergy_summary(table, forces, output)
    print_summary(rows, tuple(sorted(set(args.synergy_forces))))
    print(f'\nPlots: {plots_dir}/drug_rescue_force_response.png, '
          + ', '.join(f'{plots_dir}/drug_dose_{d}.png' for d in DRUGS)
          + f', {plots_dir}/drug_synergy.png')
    print(f'Table: {output}/drug_synergy_summary.csv')


if __name__ == '__main__':
    main()