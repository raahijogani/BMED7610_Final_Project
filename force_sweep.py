"""Reproducible mechanical-force sweep of the unmodified SDH network.

Run from the repository's environment: .venv/bin/python force_sweep.py
Each trial uses fresh inhomogeneous Poisson afferents from spkt_gen.py's
rate equations. Connectivity and all biophysical parameters stay fixed.
The same trial seed is paired across forces; A-beta input is force-independent,
while A-delta and C rates scale by force_mN / 400, as in cfg_mechanical.py.
At exactly 0 mN all afferents are silenced (an explicit no-stimulus control).
Use --forces to specify an extended baseline sweep; forces below 50 mN are
an extrapolation of the supplied positive-force mapping, not a pain threshold.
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

ROOT = Path(__file__).resolve().parent
FORCES_MN = (50, 100, 200, 400)
BASE_SEED = 12345


def poisson_train(rate, times_ms, duration_ms, seed):
    """Seeded thinning of a homogeneous Poisson process (times in ms)."""
    rate = np.asarray(rate, dtype=float)
    times_ms = np.asarray(times_ms, dtype=float)
    if rate.shape != times_ms.shape or np.any(~np.isfinite(rate)):
        raise ValueError('Rates must be finite and match the time grid')
    if duration_ms <= 0 or times_ms[0] != 0 or duration_ms > times_ms[-1]:
        raise ValueError('Duration must lie within the rate grid starting at zero')
    # The fitted A-beta polynomial becomes negative after the reference 5 s
    # interval; do not use its unused tail to set or validate the envelope.
    active_rate = rate[times_ms < duration_ms]
    if np.any(active_rate < 0):
        raise ValueError('Rates must be nonnegative during the simulated interval')
    rmax = float(active_rate.max())
    if rmax == 0:
        return []
    rng = np.random.default_rng(seed)
    spikes = []
    t = 0.0
    while True:
        t += float(rng.exponential(1000.0 / rmax))
        if t >= duration_ms:
            break
        index = np.searchsorted(times_ms, t, side='right') - 1
        if rng.random() < rate[index] / rmax:
            spikes.append(t)
    return spikes


def projection_rates(gids, spike_gids, spike_times, duration_ms):
    """Include silent cells; count spikes in the half-open interval [0, T)."""
    counts = dict.fromkeys(map(int, gids), 0)
    for gid, t in zip(spike_gids, spike_times):
        if int(gid) in counts and 0 <= t < duration_ms:
            counts[int(gid)] += 1
    return [
        {'gid': gid, 'spike_count': n, 'rate_hz': n * 1000.0 / duration_ms}
        for gid, n in counts.items()
    ]


def run_trial(force, trial, duration_ms, output):
    # Each trial runs in its own process, avoiding retained NEURON state.
    os.chdir(ROOT)
    from cfg_mechanical import cfg
    from netpyne import sim
    import spkt_gen

    # Import the original network using its bundled 100 mN input files as a
    # template. Every afferent spike train is replaced below before simulation;
    # the template inputs are never used to compute sweep results.
    from netParams_mechanical import netParams

    cfg.stim_ratios = force / 400.0
    cfg.freq = f'{force}mN'
    cfg.duration = duration_ms
    cfg.recordTraces = {}
    cfg.analysis = {}
    cfg.verbose = False
    cfg.printPopAvgRates = False
    cfg.printRunTime = 1.0  # report each simulated second to the worker log
    cfg.saveJson = False
    cfg.savePickle = False
    cfg.simLabel = f'{force}mN_trial{trial}'
    cfg.saveFolder = str(output)
    # Preserve the reference network realization across all forces/trials.
    cfg.seeds = {'cell': 1, 'conn': 1, 'loc': 1, 'stim': 1}

    seed = BASE_SEED + trial - 1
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
    for population, fiber in [
        ('Ab_SAI', 'SAI'), ('Ab_SAII', 'SAII'), ('Ad', 'Ad'),
        ('C_PEP', 'C'), ('C_NP', 'C'),
    ]:
        # C_PEP and C_NP share trains in the reference network as well.
        netParams.popParams[population]['spkTimes'] = inputs[fiber]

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
    if force == 0 and any(population_spike_counts[pop] for pop in
                          ('Ab_SAI', 'Ab_SAII', 'Ad', 'C_PEP', 'C_NP')):
        raise RuntimeError('No-input control unexpectedly contains afferent spikes')
    result = {
        'force_mN': force, 'trial': trial, 'input_seed': seed,
        'network_seeds': dict(cfg.seeds), 'duration_ms': duration_ms,
        'dt_ms': cfg.dt, 'stim_ratio': cfg.stim_ratios,
        'model_condition': 'baseline',
        'input_condition': 'no_mechanical_input' if force == 0 else 'reference_force_mapping',
        'population_spike_counts': population_spike_counts,
        'n_pnk1': len(gids), 'cells': cell_rates,
        'mean_rate_hz': float(np.mean([cell['rate_hz'] for cell in cell_rates])),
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
    print(f'RESULT {force} mN trial {trial}: {result["mean_rate_hz"]:.3f} Hz', flush=True)


def validate_trial(output, force, trial, duration_ms):
    """Reject incompatible cached trials before reuse or inclusion in a plot."""
    path = output / f'{force}mN_trial{trial}.json'
    result = json.loads(path.read_text())
    expected = {
        'force_mN': force, 'trial': trial, 'input_seed': BASE_SEED + trial - 1,
        'duration_ms': duration_ms, 'dt_ms': 0.025, 'n_pnk1': 10,
        'stim_ratio': force / 400.0,
        'network_seeds': {'cell': 1, 'conn': 1, 'loc': 1, 'stim': 1},
    }
    for key, value in expected.items():
        if result.get(key) != value:
            raise ValueError(f'{path}: incompatible {key}: {result.get(key)!r} != {value!r}')
    if result.get('model_condition', 'baseline') != 'baseline':
        raise ValueError(f'{path}: not a baseline-model trial')
    spikes = result['pnk1_spikes']
    if len(result['cells']) != 10 or not np.isclose(
            result['mean_rate_hz'], len(spikes) * 1000 / (10 * duration_ms)):
        raise ValueError(f'{path}: inconsistent projection rate')
    expected_cells = projection_rates([c['gid'] for c in result['cells']],
                                     [s['gid'] for s in spikes],
                                     [s['time_ms'] for s in spikes], duration_ms)
    if expected_cells != result['cells']:
        raise ValueError(f'{path}: inconsistent per-cell spike counts or rates')
    inputs = json.loads((output / f'{force}mN_trial{trial}_inputs.json').read_text())
    if {k: len(v) for k, v in inputs.items()} != {'SAI': 10, 'SAII': 10, 'Ad': 20, 'C': 80}:
        raise ValueError(f'{path}: unexpected afferent population sizes')
    if any(train != sorted(train) or any(not 0 <= t < duration_ms for t in train)
           for trains in inputs.values() for train in trains):
        raise ValueError(f'{path}: invalid afferent spike times')
    if force == 0 and (result.get('input_condition') != 'no_mechanical_input' or
                       any(train for trains in inputs.values() for train in trains)):
        raise ValueError(f'{path}: not a verified no-input control')
    return result


def summarize(output, trials, duration_ms, forces=FORCES_MN):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    results = [
        validate_trial(output, force, trial, duration_ms)
        for force in forces for trial in range(1, trials + 1)
    ]
    rows = []
    for force in forces:
        values = [r['mean_rate_hz'] for r in results if r['force_mN'] == force]
        rows.append({
            'force_mN': force, 'trials': trials,
            'mean_pnk1_rate_hz': float(np.mean(values)),
            'sd_across_trials_hz': float(np.std(values, ddof=1)) if trials > 1 else 0.0,
        })
    with (output / 'force_response_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / 'force_response_trials.csv').open('w', newline='') as f:
        fields = ['force_mN', 'trial', 'input_seed', 'duration_ms', 'n_pnk1', 'mean_rate_hz']
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)

    show_zoom = any(0 < force < 50 for force in forces)
    fig, axes = plt.subplots(1, 2 if show_zoom else 1,
                             figsize=(12, 4.8) if show_zoom else (7.2, 4.8),
                             layout='constrained', squeeze=False)
    positive_forces = [force for force in forces if force > 0]
    min_gap = min(np.diff(positive_forces)) if len(positive_forces) > 1 else 5
    jitter = min(5, min_gap * 0.12)
    for ax, zoom in zip(axes.flat, [False, True]):
        selected = [r for r in rows if not zoom or r['force_mN'] <= 50]
        positive = [r for r in selected if r['force_mN'] > 0]
        if positive:
            ax.errorbar(
                [r['force_mN'] for r in positive],
                [r['mean_pnk1_rate_hz'] for r in positive],
                yerr=[r['sd_across_trials_hz'] for r in positive] if trials > 1 else None,
                fmt='o-', color='#1769aa', linewidth=2, markersize=6, capsize=4,
                label='Trial mean ± SD' if trials > 1 else 'Population mean', zorder=3,
            )
        # Do not connect the no-input control to the positive-force curve:
        # A-beta recruitment has a deliberate discontinuity at zero.
        zero = next((r for r in selected if r['force_mN'] == 0), None)
        if zero:
            ax.errorbar(0, zero['mean_pnk1_rate_hz'],
                        yerr=zero['sd_across_trials_hz'] if trials > 1 else None,
                        fmt='D', color='#a04a00', markersize=6, capsize=4,
                        label='0 mN: all afferents off', zorder=4)
        for index, row in enumerate(selected):
            force = row['force_mN']
            values = [r['mean_rate_hz'] for r in results if r['force_mN'] == force]
            offsets = np.linspace(-jitter, jitter, trials) if trials > 1 and force else np.zeros(trials)
            ax.scatter(force + offsets, values, s=18, color='#707070', alpha=0.55,
                       label='Individual trials' if index == 0 else None, zorder=2)
        ticks = ([r['force_mN'] for r in selected] if zoom or not show_zoom
                 else [f for f in forces if f in (0, 50, 100, 200, 400)])
        ax.set(xlabel='Mechanical force (mN)', ylabel='Mean pNK1 firing rate (Hz)',
               title='Low-force detail (0–50 mN)' if zoom else 'Full force range', xticks=ticks)
        ax.set_ylim(bottom=0)
        if zoom:
            ax.set_xlim(-2, 52)
            ax.axvline(20, color='#888888', linestyle=':', linewidth=1, zorder=1)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=0.2)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f'Baseline mechanical force–pNK1 response\n'
                 f'{trials} trials per force · 10 neurons · 0–{duration_ms / 1000:g} s',
                 fontsize=12)
    for extension in ('png', 'svg'):
        fig.savefig(output / f'force_vs_mean_pnk1_rate.{extension}', dpi=200)
    plt.close(fig)
    metadata = {
        'forces_mN': list(forces), 'trials_per_force': trials,
        'model_condition': 'baseline',
        'zero_force_definition': 'All afferents silent; separate no-input control',
        'low_force_caveat': 'Positive forces below 50 mN extrapolate the supplied mapping',
        'duration_ms': duration_ms, 'base_seed': BASE_SEED,
        'rate_definition': 'All pNK1 spikes in [0, duration) / 10 cells / duration_seconds',
        'error_bars': 'Sample standard deviation of trial population means (not SEM)',
        'inputs': 'Fresh seeded inhomogeneous Poisson trains using spkt_gen.py rate equations',
        'force_mapping': 'At positive force, A-delta/C rates scale by force_mN/400 and A-beta rates are unchanged; at zero, all afferents are off',
        'trial_variation': 'Afferent spike realization only; network seeds fixed at 1',
        'paired_design': 'The same input seed is used across forces within a trial',
        'C_inputs': 'C_PEP and C_NP share spike trains, matching the reference model',
        'reproduce_command': shlex.join([
            '.venv/bin/python', 'force_sweep.py', '--trials', str(trials),
            '--duration-ms', f'{duration_ms:g}', '--forces', *map(str, forces),
            '--output', str(output),
        ]),
    }
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(rows, indent=2), flush=True)
    print(f'Plot: {output / "force_vs_mean_pnk1_rate.png"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--duration-ms', type=float, default=5000.0)
    parser.add_argument('--output', type=Path, default=ROOT / 'data' / 'force_sweep')
    parser.add_argument('--forces', type=int, nargs='+', default=list(FORCES_MN),
                        help='Force levels in mN (0 to 400); default: 50 100 200 400')
    parser.add_argument('--reuse-from', type=Path,
                        help='Reuse compatible completed trials from this directory')
    parser.add_argument('--plot-only', action='store_true',
                        help='Validate existing trial files and regenerate tables/plots only')
    parser.add_argument('--worker-force', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--worker-trial', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.trials < 1 or args.workers < 1 or not 0 < args.duration_ms <= 5000:
        parser.error('Need positive trials/workers and 0 < duration-ms <= 5000')
    forces = tuple(sorted(args.forces))
    if len(set(forces)) != len(forces) or any(not 0 <= force <= 400 for force in forces):
        parser.error('Forces must be unique integers from 0 to 400 mN')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.worker_force is not None:
        if args.worker_trial is None or args.worker_trial < 1 or not 0 <= args.worker_force <= 400:
            parser.error('Worker needs a positive --worker-trial and force from 0 to 400')
        run_trial(args.worker_force, args.worker_trial, args.duration_ms, output)
        return
    if args.plot_only:
        summarize(output, args.trials, args.duration_ms, forces)
        return

    pending, reused = [], []
    for force in forces:
        for trial in range(1, args.trials + 1):
            stem = f'{force}mN_trial{trial}'
            source = args.reuse_from.resolve() if args.reuse_from else None
            if source and (source / f'{stem}.json').exists():
                validate_trial(source, force, trial, args.duration_ms)
                for suffix in ('.json', '_inputs.json', '.log'):
                    src, dst = source / f'{stem}{suffix}', output / f'{stem}{suffix}'
                    if src != dst and src.exists():
                        shutil.copy2(src, dst)
                reused.append({'force_mN': force, 'trial': trial,
                               'source': str(source / f'{stem}.json')})
                print(f'Reused {force} mN, trial {trial}', flush=True)
            else:
                pending.append((force, trial))
    (output / 'reuse_manifest.json').write_text(json.dumps(reused, indent=2) + '\n')
    print(f'{len(reused)} reused trials; {len(pending)} new simulations', flush=True)

    def launch(force, trial):
        log = output / f'{force}mN_trial{trial}.log'
        env = dict(os.environ, MPLBACKEND='Agg', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        with log.open('w') as stream:
            subprocess.run([
                sys.executable, '-u', str(Path(__file__).resolve()),
                '--worker-force', str(force), '--worker-trial', str(trial),
                '--duration-ms', str(args.duration_ms), '--output', str(output),
            ], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        print(f'Completed {force} mN, trial {trial} (log: {log.name})', flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(launch, force, trial) for force, trial in pending]
        for job in as_completed(jobs):
            job.result()
    summarize(output, args.trials, args.duration_ms, forces)


if __name__ == '__main__':
    main()
