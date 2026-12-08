"""Mechanical-force response of the healthy and four diseased SDH states.

Run from the repository's environment:
    .venv/bin/python condition_sweep.py

Each (condition, force, trial) runs in its own process.  Within a trial the
*same* afferent Poisson seed is used for every condition and every force
(seed = BASE_SEED + trial - 1), so at a given (force, trial) all conditions
receive *identical* sensory input and any difference in pNK1 output is caused
purely by the network perturbation (the disease state), not by the stimulus.
This is the same paired design as force_sweep.py, extended across conditions.

Conditions (see disease_states.py; validated in Medlock et al. 2022 Figs 4,6):
    baseline                 healthy network (no perturbation)
    complete_irb             all GABA + GLY weights -> 0        (100% IRB)
    partial_irb              all GABA + GLY weights -> 10%      (90% IRB)
    chloride_dysregulation   anion E_inh -70 -> -45 mV          (KCC2)
    ipv_ablation             PV interneuron count -> 0

Drug-candidate conditions (branch ipv-ablation-drug-candidates) layer an
idealized output-gain drug on top of iPV ablation; the nine keys are in
ds.DRUG_CONDITION_KEYS, e.g.:
    --conditions baseline ipv_ablation pvabl_drug_edor_50 ... \
        --reuse-from data/condition_sweep --output data/drug_sweep

Outputs (default data/condition_sweep/):
    {condition}_{force}mN_trial{n}.json           per-trial pNK1 + all spikes
    {condition}_{force}mN_trial{n}_inputs.json    the afferent spike trains
    condition_response_summary.csv                mean +/- SD per (condition,force)
    condition_response_trials.csv                 per-trial means
    metadata.json

Plots go to their own directory - data/plots/<sweep>/ (default
data/plots/condition_sweep/) - so figures never mix with the trial JSONs:
    condition_force_response.png / .svg           force-response curves (main plot)
    pnk1_raster.png / .svg                        pNK1 rasters: one column per
                                                  force (20 mN | 200 mN), one
                                                  stacked panel per condition
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
import shlex
import shutil
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from force_sweep import BASE_SEED, ROOT, poisson_train, projection_rates
import disease_states as ds

DEFAULT_FORCES_MN = (10, 20, 30, 50, 100, 200)
CONDITIONS = list(ds.CONDITION_KEYS)  # baseline first, then the four disease states


# ---------------------------------------------------------------------------
# Worker: run one (condition, force, trial)
# ---------------------------------------------------------------------------

def build_inputs(duration_ms, seed, force):
    """Fresh seeded inhomogeneous-Poisson afferents (identical to force_sweep)."""
    import spkt_gen
    inputs = {}
    for fiber_index, (fiber, count, rate_fn) in enumerate([
        ('SAI', 10, spkt_gen.rate_SAI),
        ('SAII', 10, spkt_gen.rate_SAII),
        ('Ad', 20, spkt_gen.rate_Ad),
        ('C', 80, spkt_gen.rate_C),
    ]):
        rates, times = rate_fn()
        if force == 0:
            rates = np.zeros_like(rates)  # no stimulus, including A-beta
        inputs[fiber] = [
            poisson_train(rates, times, duration_ms,
                          np.random.SeedSequence([seed, fiber_index, cell]))
            for cell in range(count)
        ]
    return inputs


def run_trial(condition, force, trial, duration_ms, output):
    # Each trial runs in its own process, avoiding retained NEURON state.
    os.chdir(ROOT)
    from cfg_mechanical import cfg
    from netpyne import sim
    import spkt_gen  # noqa: F401  (rate functions used inside build_inputs)

    # Import a fresh healthy network (bundled 100 mN inputs are only a
    # template; every afferent train is replaced below before simulation).
    from netParams_mechanical import netParams

    cfg.stim_ratios = force / 400.0
    cfg.freq = f'{force}mN'
    cfg.duration = duration_ms
    cfg.recordTraces = {}
    cfg.analysis = {}
    cfg.verbose = False
    cfg.printPopAvgRates = False
    cfg.printRunTime = 1.0
    cfg.saveJson = False
    cfg.savePickle = False
    cfg.simLabel = f'{condition}_{force}mN_trial{trial}'
    cfg.saveFolder = str(output)
    # Preserve the reference network realization across all trials.
    cfg.seeds = {'cell': 1, 'conn': 1, 'loc': 1, 'stim': 1}

    # Paired design: the same afferent seed for every condition and force,
    # so differences across conditions come only from the perturbation.
    seed = BASE_SEED + trial - 1
    inputs = build_inputs(duration_ms, seed, force)
    for population, fiber in [
        ('Ab_SAI', 'SAI'), ('Ab_SAII', 'SAII'), ('Ad', 'Ad'),
        ('C_PEP', 'C'), ('C_NP', 'C'),
    ]:
        netParams.popParams[population]['spkTimes'] = inputs[fiber]

    # Apply the disease-state perturbation to this fresh netParams.
    condition_tag = ds.apply_condition(netParams, condition)

    start = time.monotonic()
    sim.createSimulate(netParams=netParams, simConfig=cfg)
    gids = list(sim.net.pops['NK1'].cellGids)
    spike_times = list(sim.allSimData['spkt'])
    spike_gids = list(sim.allSimData['spkid'])
    cell_rates = projection_rates(gids, spike_gids, spike_times, duration_ms)
    if len(cell_rates) != 10:
        raise RuntimeError(f'Expected 10 pNK1 cells, found {len(cell_rates)}')
    gid_set = set(gids)
    gid_to_population = {int(gid): pop for pop, population in sim.net.pops.items()
                         for gid in population.cellGids}
    population_spike_counts = dict.fromkeys(sim.net.pops, 0)
    for gid, t in zip(spike_gids, spike_times):
        if 0 <= t < duration_ms:
            population_spike_counts[gid_to_population[int(gid)]] += 1
    result = {
        'condition': condition,
        'condition_label': ds.CONDITION_LABELS[condition],
        'condition_applied': condition_tag,
        'force_mN': force, 'trial': trial, 'input_seed': seed,
        'network_seeds': dict(cfg.seeds), 'duration_ms': duration_ms,
        'dt_ms': cfg.dt, 'stim_ratio': cfg.stim_ratios,
        'model_condition': condition,
        'input_condition': 'no_mechanical_input' if force == 0 else 'reference_force_mapping',
        'population_spike_counts': population_spike_counts,
        'n_pnk1': len(gids), 'cells': cell_rates,
        'mean_rate_hz': float(np.mean([c['rate_hz'] for c in cell_rates])),
        'pnk1_spikes': [
            {'gid': int(gid), 'time_ms': float(t)}
            for gid, t in zip(spike_gids, spike_times)
            if int(gid) in gid_set and 0 <= t < duration_ms
        ],
        'elapsed_seconds': time.monotonic() - start,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / f'{cfg.simLabel}_inputs.json').write_text(json.dumps(inputs))
    (output / f'{cfg.simLabel}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f'RESULT {condition} {force} mN trial {trial}: '
          f'{result["mean_rate_hz"]:.3f} Hz', flush=True)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_trial(output, condition, force, trial, duration_ms):
    """Reject incompatible cached trials before reuse or plotting."""
    path = output / f'{condition}_{force}mN_trial{trial}.json'
    result = json.loads(path.read_text())
    expected = {
        'condition': condition, 'force_mN': force, 'trial': trial,
        'input_seed': BASE_SEED + trial - 1, 'duration_ms': duration_ms,
        'dt_ms': 0.025, 'n_pnk1': 10, 'stim_ratio': force / 400.0,
        'network_seeds': {'cell': 1, 'conn': 1, 'loc': 1, 'stim': 1},
    }
    for key, value in expected.items():
        if result.get(key) != value:
            raise ValueError(f'{path}: incompatible {key}: '
                             f'{result.get(key)!r} != {value!r}')
    if result.get('model_condition') != condition:
        raise ValueError(f'{path}: model_condition {result.get("model_condition")!r} '
                         f'!= {condition!r}')
    spikes = result['pnk1_spikes']
    if len(result['cells']) != 10 or not np.isclose(
            result['mean_rate_hz'], len(spikes) * 1000 / (10 * duration_ms)):
        raise ValueError(f'{path}: inconsistent projection rate')
    expected_cells = projection_rates([c['gid'] for c in result['cells']],
                                      [s['gid'] for s in spikes],
                                      [s['time_ms'] for s in spikes], duration_ms)
    if expected_cells != result['cells']:
        raise ValueError(f'{path}: inconsistent per-cell spike counts or rates')
    inputs = json.loads((output / f'{condition}_{force}mN_trial{trial}_inputs.json')
                        .read_text())
    if {k: len(v) for k, v in inputs.items()} != {'SAI': 10, 'SAII': 10, 'Ad': 20, 'C': 80}:
        raise ValueError(f'{path}: unexpected afferent population sizes')
    if any(train != sorted(train) or any(not 0 <= t < duration_ms for t in train)
           for trains in inputs.values() for train in trains):
        raise ValueError(f'{path}: invalid afferent spike times')
    return result


# ---------------------------------------------------------------------------
# Summary + plots
# ---------------------------------------------------------------------------

def _load_results(output, conditions, forces, trials):
    results = []
    for condition in conditions:
        for force in forces:
            for trial in range(1, trials + 1):
                results.append(validate_trial(output, condition, force, trial,
                                              duration_ms_from_file(output,
                                                                    condition, force, trial)))
    return results


def duration_ms_from_file(output, condition, force, trial):
    path = output / f'{condition}_{force}mN_trial{trial}.json'
    return json.loads(path.read_text())['duration_ms']


def summarize(output, trials, duration_ms, forces=DEFAULT_FORCES_MN,
              conditions=CONDITIONS, raster_forces=(20, 200)):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Plots live in their own directory (data/plots/<sweep>/), separate from
    # the trial JSONs / CSVs / metadata in `output`.
    plots_dir = output.parent / 'plots' / output.name
    plots_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for condition in conditions:
        for force in forces:
            for trial in range(1, trials + 1):
                results.append(validate_trial(output, condition, force, trial, duration_ms))

    # ---- per-(condition, force) table ------------------------------------
    rows = []
    for condition in conditions:
        for force in forces:
            values = [r['mean_rate_hz'] for r in results
                      if r['condition'] == condition and r['force_mN'] == force]
            if not values:
                continue
            rows.append({
                'condition': condition,
                'condition_label': ds.CONDITION_LABELS[condition],
                'force_mN': force, 'trials': trials,
                'mean_pnk1_rate_hz': float(np.mean(values)),
                'sd_across_trials_hz': float(np.std(values, ddof=1)) if trials > 1 else 0.0,
            })
    fieldnames = ['condition', 'condition_label', 'force_mN', 'trials',
                  'mean_pnk1_rate_hz', 'sd_across_trials_hz']
    with (output / 'condition_response_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    trial_fields = ['condition', 'force_mN', 'trial', 'input_seed',
                    'duration_ms', 'n_pnk1', 'mean_rate_hz']
    with (output / 'condition_response_trials.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=trial_fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)

    # ---- main plot: force-response curves, one line per condition --------
    show_zoom = any(0 < force < 60 for force in forces)
    fig, axes = plt.subplots(1, 2 if show_zoom else 1,
                             figsize=(12.5, 5.0) if show_zoom else (7.4, 5.0),
                             layout='constrained', squeeze=False)
    for ax, zoom in zip(axes.flat, [False, True]):
        for condition in conditions:
            pts = [r for r in rows if r['condition'] == condition]
            if zoom:
                pts = [r for r in pts if r['force_mN'] <= 60]
            if not pts:
                continue
            pts = sorted(pts, key=lambda r: r['force_mN'])
            ax.errorbar(
                [r['force_mN'] for r in pts],
                [r['mean_pnk1_rate_hz'] for r in pts],
                yerr=[r['sd_across_trials_hz'] for r in pts] if trials > 1 else None,
                fmt='o-', color=ds.CONDITION_COLORS[condition], linewidth=2,
                markersize=5, capsize=3,
                label=ds.CONDITION_LABELS[condition], zorder=3,
            )
            for r in pts:
                others = [q['mean_rate_hz'] for q in results
                          if q['condition'] == condition and q['force_mN'] == r['force_mN']]
                offsets = np.linspace(-3, 3, trials) if trials > 1 else np.zeros(trials)
                ax.scatter([r['force_mN']] * trials, others, s=16,
                           color=ds.CONDITION_COLORS[condition], alpha=0.4, zorder=2)
        ax.axvline(20, color='#888888', linestyle=':', linewidth=1, zorder=1)
        ax.text(20, ax.get_ylim()[1] * 0.98, ' ~20 mN allodynia',
                va='top', ha='left', fontsize=7, color='#666666')
        ax.set(xlabel='Mechanical force (mN)',
               ylabel='Mean pNK1 firing rate (Hz)',
               title='Low-force detail (allodynia)' if zoom else 'Full force range',
               xticks=[f for f in (sorted(set(r['force_mN'] for r in rows))) if
                       (zoom and f <= 60) or not zoom])
        ax.set_ylim(bottom=0)
        if zoom:
            ax.set_xlim(-2, 62)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=0.2)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle('Mechanical force - pNK1 response across healthy and diseased SDH states\n'
                 f'{trials} trials/force-point - 10 pNK1 neurons - 0-{duration_ms/1000:g} s '
                 f'(same afferent input paired across conditions)', fontsize=12)
    for ext in ('png', 'svg'):
        fig.savefig(plots_dir / f'condition_force_response.{ext}', dpi=200)
    plt.close(fig)

    # ---- raster: pNK1 spike activity, one column per force -----------------
    raster_forces_present = [f for f in raster_forces if f in forces]
    if raster_forces_present:
        _plot_raster(plots_dir, results, conditions, raster_forces_present,
                     duration_ms, trials)

    metadata = {
        'conditions': list(conditions),
        'condition_labels': {c: ds.CONDITION_LABELS[c] for c in conditions},
        'forces_mN': list(forces), 'trials_per_condition_force': trials,
        'duration_ms': duration_ms, 'base_seed': BASE_SEED,
        'allodynia_threshold_mN': 20,
        'rate_definition': 'All pNK1 spikes in [0, duration) / 10 cells / duration_seconds',
        'error_bars': 'Sample standard deviation of trial population means (not SEM)',
        'inputs': 'Fresh seeded inhomogeneous Poisson trains (spkt_gen.py rate equations)',
        'force_mapping': 'A-delta/C rates scale by force_mN/400; A-beta unchanged; force 0 = all off',
        'paired_design': 'Same afferent seed across every condition and force within a trial '
                         '(seed = BASE_SEED + trial - 1); condition differences are due only '
                         'to the network perturbation',
        'perturbations': {c: ds.CONDITION_PERTURBATIONS[c] for c in conditions
                          if c in ds.CONDITION_PERTURBATIONS},
        'reference': 'Medlock et al. 2022, bioRxiv 10.1101/2021.06.09.447785, Figs 4 & 6',
        'reproduce_command': shlex.join([
            '.venv/bin/python', 'condition_sweep.py', '--trials', str(trials),
            '--duration-ms', f'{duration_ms:g}', '--forces', *map(str, forces),
            '--output', str(output),
        ]),
    }
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(rows, indent=2), flush=True)
    print(f'Main plot: {plots_dir / "condition_force_response.png"}', flush=True)


def _plot_raster(plot_dir, results, conditions, forces, duration_ms, trials):
    """One combined figure: a column per force, one stacked panel per condition.

    Each panel shows the 10 pNK1 projection neurons (gid rows) of the FIRST
    available trial for that (condition, force), colored by condition.  Column
    headers name the force; rows are the conditions in registry order.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Use the first available trial per (condition, force) for a clean raster.
    per_force = {}
    for force in forces:
        per_condition = {}
        for condition in conditions:
            matches = [r for r in results if r['condition'] == condition
                       and r['force_mN'] == force]
            if matches:
                per_condition[condition] = min(matches, key=lambda r: r['trial'])
        if per_condition:
            per_force[force] = per_condition
    if not per_force:
        return

    row_conditions = [c for c in conditions
                      if any(c in pf for pf in per_force.values())]
    force_order = [f for f in forces if f in per_force]
    n_rows, n_cols = len(row_conditions), len(force_order)

    fig_h = 0.95 * n_rows + 2.6
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(9.5 * n_cols, fig_h),
                             squeeze=False)
    for r_i, condition in enumerate(row_conditions):
        for c_i, force in enumerate(force_order):
            ax = axes[r_i][c_i]
            res = per_force[force].get(condition)
            if res is None:
                ax.set_visible(False)
                continue
            gids = [cell['gid'] for cell in res['cells']]
            for y_i, gid in enumerate(gids):
                times = [s['time_ms'] for s in res['pnk1_spikes'] if s['gid'] == gid]
                if times:
                    ax.plot(times, [y_i] * len(times), '|',
                            color=ds.CONDITION_COLORS[condition], markersize=4,
                            markeredgewidth=0.8, zorder=3)
            rate = res['mean_rate_hz']
            ax.set(yticks=[], xlim=(0, duration_ms), ylim=(-0.6, len(gids) - 0.4))
            ax.set_yticks(range(len(gids)))
            ax.set_yticklabels([f'#{g}' for g in gids], fontsize=6)
            ax.set_title(f'{ds.CONDITION_LABELS[condition]}  -  mean {rate:.2f} Hz '
                         f'(trial {res["trial"]})', loc='left',
                         color=ds.CONDITION_COLORS[condition], fontsize=10)
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='x', alpha=0.15)
            ax.set_ylabel('pNK1\n#gid', fontsize=7)

    for ax in axes[-1]:
        ax.set_xlabel('Time (ms)')

    # Reserve explicit top margin for the suptitle + per-column force headers.
    fig.subplots_adjust(left=0.06, right=0.985,
                        top=max(0.5, 1 - 1.0 / fig_h),
                        bottom=min(0.9, 0.9 / fig_h),
                        hspace=0.55, wspace=0.08)
    fig.canvas.draw()
    header_y = 1 - 0.55 / fig_h
    for c_i, force in enumerate(force_order):
        pos = axes[0][c_i].get_position()
        fig.text(pos.x0 + pos.width / 2, header_y, f'{force:g} mN',
                 ha='center', va='center', fontsize=13, fontweight='bold')
    fig.text(0.5, 0.997,
             'Spinal dorsal horn output: pNK1 projection-neuron activity\n'
             '(columns = mechanical force; rows = condition; | = a spike)',
             ha='center', va='top', fontsize=12)
    for ext in ('png', 'svg'):
        fig.savefig(plot_dir / f'pnk1_raster.{ext}', dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--duration-ms', type=float, default=5000.0)
    parser.add_argument('--output', type=Path, default=ROOT / 'data' / 'condition_sweep')
    parser.add_argument('--forces', type=int, nargs='+', default=list(DEFAULT_FORCES_MN),
                        help='Force levels in mN (0 to 400); default: '
                             + ' '.join(map(str, DEFAULT_FORCES_MN)))
    parser.add_argument('--conditions', type=str, nargs='+', default=CONDITIONS,
                        help='Subset/order of conditions; default: all five')
    parser.add_argument('--raster-forces', type=int, nargs='+', default=[20, 200],
                        help='Forces at which to draw pNK1 rasters')
    parser.add_argument('--reuse-from', type=Path,
                        help='Reuse compatible completed trials from this directory')
    parser.add_argument('--plot-only', action='store_true',
                        help='Validate existing trials and regenerate tables/plots only')
    parser.add_argument('--worker-condition', type=str, help=argparse.SUPPRESS)
    parser.add_argument('--worker-force', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--worker-trial', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.trials < 1 or args.workers < 1 or not 0 < args.duration_ms <= 5000:
        parser.error('Need positive trials/workers and 0 < duration-ms <= 5000')
    forces = tuple(sorted(args.forces))
    if len(set(forces)) != len(forces) or any(not 0 <= force <= 400 for force in forces):
        parser.error('Forces must be unique integers from 0 to 400 mN')
    conditions = args.conditions
    for c in conditions:
        if c not in ds.CONDITION_FUNCTIONS:
            parser.error(f'Unknown condition {c!r}; choose from {sorted(ds.CONDITION_FUNCTIONS)}')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    if args.worker_condition is not None:
        if args.worker_trial is None or args.worker_trial < 1 or \
           not 0 <= args.worker_force <= 400:
            parser.error('Worker needs positive --worker-trial and force from 0 to 400')
        run_trial(args.worker_condition, args.worker_force, args.worker_trial,
                  args.duration_ms, output)
        return
    if args.plot_only:
        summarize(output, args.trials, args.duration_ms, forces, conditions,
                  tuple(args.raster_forces))
        return

    pending, reused = [], []
    for condition in conditions:
        for force in forces:
            for trial in range(1, args.trials + 1):
                stem = f'{condition}_{force}mN_trial{trial}'
                source = args.reuse_from.resolve() if args.reuse_from else None
                if source and (source / f'{stem}.json').exists():
                    validate_trial(source, condition, force, trial, args.duration_ms)
                    for suffix in ('.json', '_inputs.json', '.log'):
                        src, dst = source / f'{stem}{suffix}', output / f'{stem}{suffix}'
                        if src != dst and src.exists():
                            shutil.copy2(src, dst)
                    reused.append({'condition': condition, 'force_mN': force, 'trial': trial})
                    print(f'Reused {condition} {force} mN trial {trial}', flush=True)
                else:
                    pending.append((condition, force, trial))
    (output / 'reuse_manifest.json').write_text(json.dumps(reused, indent=2) + '\n')
    n_total = len(conditions) * len(forces) * args.trials
    print(f'{len(reused)} reused; {len(pending)} new simulations '
          f'of {n_total} total '
          f'({len(conditions)} conditions x {len(forces)} forces x {args.trials} trials)',
          flush=True)

    def launch(condition, force, trial):
        log = output / f'{condition}_{force}mN_trial{trial}.log'
        env = dict(os.environ, MPLBACKEND='Agg', OMP_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1')
        with log.open('w') as stream:
            subprocess.run([
                sys.executable, '-u', str(Path(__file__).resolve()),
                '--worker-condition', condition,
                '--worker-force', str(force), '--worker-trial', str(trial),
                '--duration-ms', str(args.duration_ms), '--output', str(output),
            ], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        print(f'Completed {condition} {force} mN trial {trial} (log: {log.name})',
              flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(launch, c, f, t) for c, f, t in pending]
        for job in as_completed(jobs):
            job.result()
    summarize(output, args.trials, args.duration_ms, forces, conditions,
              tuple(args.raster_forces))


if __name__ == '__main__':
    main()
