"""Rescue + inhibition-response plots for the idealized drug candidates.

Run after the drug sweep (``condition_sweep.py --output data/drug_sweep``):

    .venv/bin/python plot_drug_results.py

Each drug condition layers an idealized output-gain drug on top of iPV
ablation (see ``disease_states.DRUG_CONDITIONS``): the *eDOR drug* scales all
four eDOR output synapses, the *ePKC-gamma drug* scales all five ePKC-gamma
output synapses, and *both drugs* scales each at the same inhibition (synergy
test).  Inhibition % = fraction of group output removed (inhibition 50 => weights x0.5).

Plots are written to ``data/plots/<sweep>/`` (``data/plots/drug_sweep/`` by
default) so figures never mix with the trial JSONs:

    drug_rescue_force_response.png/.svg   force -> pNK1 rate, drawn as one
        panel per inhibition level (25 / 50 / 75 %): each panel shows the
        baseline + iPV ablation (dashed reference) and the three drugs at that
        level.  Does each drug rescue the allodynic state, how does rescue
        scale with inhibition, and does the combination rescue more?
    drug_inhibition_response.png/.svg   one plot, one column per drug mechanism
        (eDOR / ePKC-gamma / both): pNK1 rate vs inhibition with one line per
        representative force (default 20, 100, 200 mN).  Inhibition 0 = the
        iPV-ablation (no-drug) rate.
    drug_synergy.png/.svg                 all three mechanisms' inhibition curves
        together at the synergy forces (default 20 and 200 mN): does *both*
        drugs together sit below either drug alone?

The summary table goes into the sweep directory next to the trial JSONs:

    drug_synergy_summary.csv              per-force mean rates, rescue in Hz
        and percent, and the additivity verdict at matched inhibition levels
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

INHIBITIONS = (25, 50, 75)          # drug inhibition levels actually simulated
DRUGS = ('edor', 'pkcg', 'both')
# The rescue force plot is drawn as one panel per inhibition level
# (INHIBITIONS = 25 / 50 / 75 %).  Each panel shows the baseline and untreated
# iPV-ablation references plus the three drugs at that level, so the dose
# response reads across columns.  Drug colors/labels come from disease_states
# (DRUG_FAMILY_BASE / DRUG_DISPLAY_NAMES), the same mapping the synergy plot
# uses.

# Severity-ordered inferno samples (same ramp as disease_states.INFERNO_RAMP),
# assigned in observed pNK1-rate order — baseline < both-drugs < ePKCγ-drug <
# eDOR-drug < iPV ablation — so the color gradient reads as the severity
# gradient instead of looking arbitrary.
RESCUE_COLORS = {                 # reference lines — same color in every panel
    'baseline': ds.INFERNO_RAMP[0],
    'ipv_ablation': ds.INFERNO_RAMP[4],
}

# Reference-line labels for the rescue plot; drug labels come from
# disease_states.DRUG_DISPLAY_NAMES.
RESCUE_REF_LABELS = {'baseline': 'Baseline (healthy)',
                     'ipv_ablation': 'iPV ablation'}

# Force-line colors for the per-mechanism inhibition-sweep plots: inferno samples,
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
    """Force-response rescue, one panel per inhibition level (25 / 50 / 75 %).

    Each panel draws the baseline + untreated-iPV-ablation references and the
    three drugs (eDOR, ePKC-gamma, both) at that panel's inhibition level, so
    the dose response reads across columns as stronger inhibition -> deeper
    rescue.  Direct end-of-line labels (severity-ordered inferno colors), the
    same drug colors/labels the synergy plot uses.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    xs = sorted(forces)
    n = len(INHIBITIONS)
    fig, axes = plt.subplots(1, n, figsize=(5.7 * n, 5.2), layout='constrained')
    for ax, level in zip(axes, INHIBITIONS):
        entries = []
        for cond in ('baseline', 'ipv_ablation'):
            ys = [table[(cond, f)][0] for f in xs]
            sds = [table[(cond, f)][1] for f in xs]
            color = RESCUE_COLORS[cond]
            ax.errorbar(xs, ys, yerr=sds,
                        fmt='o--' if cond == 'ipv_ablation' else 'o-',
                        color=color, linewidth=2, markersize=5,
                        capsize=3, zorder=3)
            entries.append((RESCUE_REF_LABELS[cond], xs[-1], ys[-1], color))
        for drug in DRUGS:
            cond = f'pvabl_drug_{drug}_{level}'
            ys = [table[(cond, f)][0] for f in xs]
            sds = [table[(cond, f)][1] for f in xs]
            color = ds.DRUG_FAMILY_BASE[drug]
            ax.errorbar(xs, ys, yerr=sds, fmt='o-', color=color,
                        linewidth=2, markersize=5, capsize=3, zorder=3)
            entries.append((ds.DRUG_DISPLAY_NAMES[drug], xs[-1], ys[-1], color))
        _label_line_ends(ax, entries, pad_units=40)
        ax.axvline(20, color='#888888', linestyle=':', linewidth=1, zorder=1)
        ax.text(20, ax.get_ylim()[1] * 0.98, ' ~20 mN allodynia', va='top',
                ha='left', fontsize=7, color='#666666')
        ax.set(xlabel='Mechanical force (mN)', ylabel='Mean pNK1 firing rate (Hz)',
               ylim=(0, None), xticks=xs)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=0.2)
        ax.set_title(f'{level}% inhibition', fontsize=12)
    fig.suptitle('Idealized drug rescue of iPV-ablation allodynia / hyperalgesia\n'
                 'each column = one inhibition level; drug curves sitting below the '
                 'dashed iPV-ablation line = rescue (baseline = healthy reference)',
                 fontsize=11)
    for ext in ('png', 'svg'):
        fig.savefig(plots_dir / f'drug_rescue_force_response.{ext}', dpi=200)
    plt.close(fig)


def plot_mechanism_inhibition_sweep(table, forces, plots_dir):
    """Inhibition dose-response, one column per drug mechanism (eDOR / ePKC-gamma / both).

    Each column plots pNK1 rate vs inhibition for one drug, with one line per
    representative force (direct end-of-line force labels, no legend).  The
    inhibition-0 point of every line is the iPV-ablation (no-drug) rate at that
    force, so a line dipping below its left endpoint shows rescue.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    xs = [0, *INHIBITIONS]
    n = len(DRUGS)
    fig, axes = plt.subplots(1, n, figsize=(6.2 * n, 4.8), layout='constrained')
    for ax, drug in zip(axes, DRUGS):
        entries = []
        for force in forces:
            mean0, sd0 = table[('ipv_ablation', force)]
            ys, sds = [mean0], [sd0]
            for inhibition in INHIBITIONS:
                mean, sd = table[(f'pvabl_drug_{drug}_{inhibition}', force)]
                ys.append(mean)
                sds.append(sd)
            color = MECH_FORCE_COLORS.get(force, '#888888')
            ax.errorbar(xs, ys, yerr=sds, fmt='o-', color=color, linewidth=2,
                        markersize=5, capsize=3, zorder=3)
            entries.append((f'{force:g} mN', xs[-1], ys[-1], color))
        _label_line_ends(ax, entries, pad_units=16)
        ax.set(xlabel='Inhibition: fraction of group output removed (%)',
               ylabel='Mean pNK1 firing rate (Hz)', xticks=xs, ylim=(0, None))
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=0.2)
        ax.set_title(ds.DRUG_DISPLAY_NAMES[drug], fontsize=12)
    force_list = ', '.join(f'{f:g} mN' for f in forces)
    fig.suptitle('Inhibition dose-response by drug mechanism (each column = one drug)\n'
                 f'one line per force ({force_list}); inhibition 0 = iPV ablation '
                 '(no drug), so a curve dipping below its left endpoint = rescue',
                 fontsize=11)
    for ext in ('png', 'svg'):
        fig.savefig(plots_dir / f'drug_inhibition_response.{ext}', dpi=200)
    plt.close(fig)


def plot_synergy(table, forces, plots_dir):
    """Synergy plot: all three mechanisms' inhibition curves together (2 panels).

    Direct end-of-line drug labels instead of a legend; each curve is
    anchored at the no-drug iPV-ablation rate (inhibition 0).  Two horizontal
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
            xs, ys, sds = [0, *INHIBITIONS], [abl], [0.0]
            for inhibition in INHIBITIONS:
                mean, sd = table[(f'pvabl_drug_{drug}_{inhibition}', force)]
                ys.append(mean)
                sds.append(sd)
            color = ds.DRUG_FAMILY_BASE[drug]
            ax.errorbar(xs, ys, yerr=sds, fmt='o-', color=color, linewidth=2,
                        markersize=5, capsize=3, zorder=3)
            entries.append((ds.DRUG_DISPLAY_NAMES[drug], xs[-1], ys[-1], color))
        _label_line_ends(ax, entries, pad_units=16)
        ax.set(xlabel='Inhibition: fraction of group output removed (%)',
               ylabel='Mean pNK1 firing rate (Hz)', xticks=[0, *INHIBITIONS], ylim=(0, None))
        ax.set_title(f'{force:g} mN', fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=0.2)
    fig.suptitle('Synergy test: pNK1 output vs drug inhibition (each curve layered on '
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
            for inhibition in INHIBITIONS:
                mean, _ = table[(f'pvabl_drug_{drug}_{inhibition}', force)]
                rescue = abl - mean
                row[f'{drug}{inhibition}_rate_hz'] = mean
                row[f'{drug}{inhibition}_rescue_hz'] = rescue
                row[f'{drug}{inhibition}_rescue_pct'] = (100.0 * rescue / abl) if abl else float('nan')
        for inhibition in INHIBITIONS:
            d_both = abl - table[(f'pvabl_drug_both_{inhibition}', force)][0]
            d_sum = (abl - table[(f'pvabl_drug_edor_{inhibition}', force)][0]) + \
                    (abl - table[(f'pvabl_drug_pkcg_{inhibition}', force)][0])
            row[f'both{inhibition}_sum_alone_hz'] = d_sum
            row[f'both{inhibition}_additivity'] = _additivity_verdict(d_both, d_sum)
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
            for inhibition in INHIBITIONS:
                rescue = row[f'{drug}{inhibition}_rescue_hz']
                pct = row[f'{drug}{inhibition}_rescue_pct']
                parts.append(f'{inhibition}%: -{rescue:.1f} Hz ({pct:.0f}%)')
            print(f'  {ds.DRUG_DISPLAY_NAMES[drug]:<14} ' + ' | '.join(parts))
        for inhibition in INHIBITIONS:
            print(f'  both@{inhibition}%: rescue {row[f"both{inhibition}_rescue_hz"]:.1f} Hz vs '
                  f'single-drug sum {row[f"both{inhibition}_sum_alone_hz"]:.1f} Hz -> '
                  f'{row[f"both{inhibition}_additivity"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=ROOT / 'data' / 'drug_sweep')
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--forces', type=int, nargs='+', default=list(DEFAULT_FORCES_MN))
    parser.add_argument('--synergy-forces', type=int, nargs='+', default=[20, 200],
                        help='Forces drawn as inhibition-response panels')
    parser.add_argument('--inhibition-plot-forces', type=int, nargs='+', default=[20, 100, 200],
                        help='Force lines drawn in the per-mechanism inhibition-sweep plots')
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
    plot_mechanism_inhibition_sweep(table,
                              tuple(sorted(set(args.inhibition_plot_forces))), plots_dir)
    plot_synergy(table, tuple(sorted(set(args.synergy_forces))), plots_dir)
    rows = write_synergy_summary(table, forces, output)
    print_summary(rows, tuple(sorted(set(args.synergy_forces))))
    print(f'\nPlots: {plots_dir}/drug_rescue_force_response.png, '
          f'{plots_dir}/drug_inhibition_response.png, {plots_dir}/drug_synergy.png')
    print(f'Table: {output}/drug_synergy_summary.csv')


if __name__ == '__main__':
    main()