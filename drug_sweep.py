"""KCC2-enhancer (chloride-extrusion) dose-response on the diseased SDH network.

Pharmacological rationale
-------------------------
In the chloride-dysregulation disease state the anion reversal potential of the
GABA_A and glycine receptors is depolarized from -70 to -45 mV (KCC2
downregulation; Medlock et al. 2022, Fig 6B).  A KCC2 enhancer (CLP257 /
CLP290, kenpaullone) restores neuronal chloride extrusion, which repolarizes
E_inh back toward -70 mV.  The drug "dose" here is therefore the restored
E_inh, and rescue fraction is defined as

    rescue = (E_inh - E_DISEASE) / (E_HEALTHY - E_DISEASE)

so 0.0 = untreated disease (-45 mV) and 1.0 = full rescue (-70 mV).

Arms
----
    cd       chloride dysregulation + drug      (the treatment arm)
    irb      complete IRB + drug                (NEGATIVE CONTROL: all
             GABA/GLY weights are 0, so no restored driving force can
             produce current -- this arm must stay flat)
    healthy  unperturbed network                (reference line)

Design notes
------------
Network seeds are fixed (cell/conn/loc/stim = 1) so every arm uses the same
network realization, and the afferent Poisson seed depends only on the trial,
so within a (force, trial) every dose receives *identical* sensory input.
Differences in pNK1 output are caused purely by the drug parameter.
"""

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from force_sweep import BASE_SEED, ROOT, projection_rates
from condition_sweep import build_inputs
import disease_states as ds

E_DISEASE_MV = ds.E_INH_CD_MV        # -45.0
E_HEALTHY_MV = ds.E_INH_HEALTHY_MV   # -70.0

DEFAULT_DOSES_MV = (-45.0, -50.0, -55.0, -60.0, -65.0, -70.0)
CONTROL_DOSES_MV = (-45.0, -55.0, -70.0)
DEFAULT_FORCES_MN = (20, 200)

ARM_LABELS = {
    'cd': 'Chloride dysregulation alone',
    'cd_pirb': 'Chloride dysregulation\n+ partial IRB (90%)',
    'cd_ipv': 'Chloride dysregulation\n+ iPV ablation',
    'irb': 'Complete IRB\n(negative control)',
    'healthy': 'Healthy (no disease, no drug)',
}
ARM_COLORS = {'cd': '#5b2c8d', 'cd_pirb': '#c0395e', 'cd_ipv': '#e8842a',
              'irb': '#8a8a8a', 'healthy': '#1769aa'}

# Arms that receive the drug across the full dose ladder.  Each is the
# chloride-dysregulation lesion PLUS a second, untouched lesion, so the drug
# cannot fully rescue -- which is the realistic case.
TREATMENT_ARMS = ('cd', 'cd_pirb', 'cd_ipv')


def rescue_fraction(e_inh_mv):
    return (e_inh_mv - E_DISEASE_MV) / (E_HEALTHY_MV - E_DISEASE_MV)


def apply_arm(netParams, arm, e_inh_mv):
    """Apply the disease background, then the drug (E_inh), in place."""
    if arm == 'healthy':
        return 'healthy (unmodified, E_inh -70)'
    if arm == 'cd':
        tag = 'chloride_dysregulation'
    elif arm == 'cd_pirb':
        scaled = ds.partial_inhibitory_receptor_blockade(netParams)
        tag = f'chloride_dysregulation + partial_irb (weights scaled: {scaled})'
    elif arm == 'cd_ipv':
        ds.ipv_ablation(netParams)
        tag = 'chloride_dysregulation + ipv_ablation'
    elif arm == 'irb':
        blocked = ds.complete_inhibitory_receptor_blockade(netParams)
        tag = f'complete_irb (weights zeroed: {blocked})'
    else:
        raise KeyError(f'Unknown arm {arm!r}')
    # The drug: set the anion reversal potential to the dosed value.
    for syn in ds.INHIBITORY_SYNMECHS:
        netParams['synMechParams'][syn]['e'] = e_inh_mv
    return f'{tag} + E_inh={e_inh_mv:g} mV (rescue={rescue_fraction(e_inh_mv):.2f})'


def stem(arm, e_inh_mv, force, trial):
    return f'{arm}_e{abs(e_inh_mv):g}_{force}mN_trial{trial}'


def run_trial(arm, e_inh_mv, force, trial, duration_ms, output):
    os.chdir(ROOT)
    from cfg_mechanical import cfg
    from netpyne import sim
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
    cfg.simLabel = stem(arm, e_inh_mv, force, trial)
    cfg.saveFolder = str(output)
    cfg.seeds = {'cell': 1, 'conn': 1, 'loc': 1, 'stim': 1}

    seed = BASE_SEED + trial - 1
    inputs = build_inputs(duration_ms, seed, force)
    for population, fiber in [
        ('Ab_SAI', 'SAI'), ('Ab_SAII', 'SAII'), ('Ad', 'Ad'),
        ('C_PEP', 'C'), ('C_NP', 'C'),
    ]:
        netParams.popParams[population]['spkTimes'] = inputs[fiber]

    arm_tag = apply_arm(netParams, arm, e_inh_mv)

    # Record what the network actually ended up with, so the JSON is auditable.
    applied = {
        'e_GABA_mV': netParams['synMechParams']['GABA']['e'],
        'e_GLY_mV': netParams['synMechParams']['GLY']['e'],
        'n_inhibitory_connParams': ds.count_inhibitory_conn_params(netParams),
        'inhibitory_weight_sum': float(sum(
            c['weight'] for _, c in ds._iter_inhibitory_conn_params(netParams))),
        'PV_numCells': netParams['popParams']['PV']['numCells'],
    }

    start = time.monotonic()
    sim.createSimulate(netParams=netParams, simConfig=cfg)
    gids = list(sim.net.pops['NK1'].cellGids)
    spike_times = list(sim.allSimData['spkt'])
    spike_gids = list(sim.allSimData['spkid'])
    cell_rates = projection_rates(gids, spike_gids, spike_times, duration_ms)
    if len(cell_rates) != 10:
        raise RuntimeError(f'Expected 10 pNK1 cells, found {len(cell_rates)}')
    gid_set = set(gids)
    result = {
        'arm': arm, 'arm_label': ARM_LABELS[arm], 'arm_applied': arm_tag,
        'e_inh_mV': e_inh_mv, 'rescue_fraction': rescue_fraction(e_inh_mv),
        'applied_params': applied,
        'force_mN': force, 'trial': trial, 'input_seed': seed,
        'network_seeds': dict(cfg.seeds), 'duration_ms': duration_ms,
        'dt_ms': cfg.dt, 'stim_ratio': cfg.stim_ratios,
        'n_pnk1': len(gids), 'cells': cell_rates,
        'mean_rate_hz': float(np.mean([c['rate_hz'] for c in cell_rates])),
        'pnk1_spikes': [
            {'gid': int(g), 'time_ms': float(t)}
            for g, t in zip(spike_gids, spike_times)
            if int(g) in gid_set and 0 <= t < duration_ms
        ],
        'elapsed_seconds': time.monotonic() - start,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / f'{cfg.simLabel}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f'RESULT {arm} E_inh={e_inh_mv:g} {force} mN trial {trial}: '
          f'{result["mean_rate_hz"]:.3f} Hz', flush=True)


def validate_trial(output, arm, e_inh_mv, force, trial, duration_ms):
    path = output / f'{stem(arm, e_inh_mv, force, trial)}.json'
    r = json.loads(path.read_text())
    expected = {
        'arm': arm, 'e_inh_mV': e_inh_mv, 'force_mN': force, 'trial': trial,
        'input_seed': BASE_SEED + trial - 1, 'duration_ms': duration_ms,
        'dt_ms': 0.025, 'n_pnk1': 10, 'stim_ratio': force / 400.0,
        'network_seeds': {'cell': 1, 'conn': 1, 'loc': 1, 'stim': 1},
    }
    for key, value in expected.items():
        if r.get(key) != value:
            raise ValueError(f'{path}: incompatible {key}: {r.get(key)!r} != {value!r}')
    # The drug must actually be in the network that ran.
    ap = r['applied_params']
    if arm != 'healthy' and not (ap['e_GABA_mV'] == ap['e_GLY_mV'] == e_inh_mv):
        raise ValueError(f'{path}: E_inh not applied: {ap}')
    if arm == 'irb' and ap['inhibitory_weight_sum'] != 0.0:
        raise ValueError(f'{path}: control arm has non-zero inhibitory weight')
    if arm in TREATMENT_ARMS and ap['inhibitory_weight_sum'] <= 0.0:
        raise ValueError(f'{path}: treatment arm lost its inhibitory weights')
    if arm == 'cd_ipv' and ap['PV_numCells'] != 0:
        raise ValueError(f'{path}: iPV ablation not applied (PV={ap["PV_numCells"]})')
    if arm == 'cd_pirb' and ap['inhibitory_weight_sum'] >= 1.0:
        raise ValueError(f'{path}: partial IRB not applied '
                         f'(weight sum {ap["inhibitory_weight_sum"]})')
    spikes = r['pnk1_spikes']
    if not np.isclose(r['mean_rate_hz'], len(spikes) * 1000 / (10 * duration_ms)):
        raise ValueError(f'{path}: inconsistent projection rate')
    if projection_rates([c['gid'] for c in r['cells']],
                        [s['gid'] for s in spikes],
                        [s['time_ms'] for s in spikes], duration_ms) != r['cells']:
        raise ValueError(f'{path}: inconsistent per-cell counts')
    return r


def jobs_for(doses, control_doses, forces, trials):
    out = []
    for force in forces:
        for trial in range(1, trials + 1):
            for arm in TREATMENT_ARMS:
                for e in doses:
                    out.append((arm, e, force, trial))
            for e in control_doses:
                out.append(('irb', e, force, trial))
            out.append(('healthy', E_HEALTHY_MV, force, trial))
    return out


def summarize(output, doses, control_doses, forces, trials, duration_ms):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    results = [validate_trial(output, a, e, f, t, duration_ms)
               for a, e, f, t in jobs_for(doses, control_doses, forces, trials)]

    rows = []
    arm_dose_map = [(a, doses) for a in TREATMENT_ARMS]
    arm_dose_map += [('irb', control_doses), ('healthy', (E_HEALTHY_MV,))]
    for arm, arm_doses in arm_dose_map:
        for force in forces:
            for e in arm_doses:
                vals = [r['mean_rate_hz'] for r in results if r['arm'] == arm
                        and r['e_inh_mV'] == e and r['force_mN'] == force]
                if not vals:
                    continue
                rows.append({
                    'arm': arm, 'arm_label': ARM_LABELS[arm],
                    'e_inh_mV': e, 'rescue_fraction': round(rescue_fraction(e), 3),
                    'force_mN': force, 'trials': len(vals),
                    'mean_pnk1_rate_hz': float(np.mean(vals)),
                    'sd_across_trials_hz': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                })

    fields = ['arm', 'arm_label', 'e_inh_mV', 'rescue_fraction', 'force_mN',
              'trials', 'mean_pnk1_rate_hz', 'sd_across_trials_hz']
    with (output / 'kcc2_dose_response_summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    tf = ['arm', 'e_inh_mV', 'rescue_fraction', 'force_mN', 'trial',
          'input_seed', 'duration_ms', 'mean_rate_hz']
    with (output / 'kcc2_dose_response_trials.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=tf, extrasaction='ignore')
        w.writeheader(); w.writerows(results)

    # ---- figure: direct-labelled curves with dotted reference lines ------
    PALETTE = ARM_COLORS
    CURVES = tuple((a, ARM_LABELS[a]) for a in TREATMENT_ARMS + ('irb',))
    REF_DISEASE, REF_HEALTHY = '#c9a227', '#555555'

    fig, axes = plt.subplots(1, len(forces), figsize=(9.0 * len(forces), 6.4),
                             layout='constrained', squeeze=False)
    for ax, force in zip(axes.flat, forces):
        healthy = next((r['mean_pnk1_rate_hz'] for r in rows
                        if r['arm'] == 'healthy' and r['force_mN'] == force), None)

        for arm, label in CURVES:
            pts = sorted((r for r in rows if r['arm'] == arm and r['force_mN'] == force),
                         key=lambda r: r['rescue_fraction'])
            if not pts:
                continue
            x = [100 * r['rescue_fraction'] for r in pts]
            y = [r['mean_pnk1_rate_hz'] for r in pts]
            ax.errorbar(x, y, yerr=[r['sd_across_trials_hz'] for r in pts]
                        if trials > 1 else None,
                        fmt='o-', color=PALETTE[arm], linewidth=2.6, markersize=7,
                        elinewidth=1.0, capsize=0, zorder=3, solid_capstyle='round')
            ax.annotate(label, (x[-1], y[-1]), xytext=(10, 0),
                        textcoords='offset points', va='center', ha='left',
                        fontsize=10, color=PALETTE[arm], zorder=4)

        if healthy is not None:
            ax.hlines(healthy, -5, 102, color=REF_HEALTHY, linestyle=':',
                      linewidth=1.3, zorder=1)
            ax.annotate(f'Healthy baseline, no disease: {healthy:.1f} Hz',
                        xy=(-5, healthy),
                        xytext=(0, 3), textcoords='offset points',
                        ha='left', va='bottom', fontsize=8.5, color=REF_HEALTHY)

        ax.set_title(f'{force} mN', fontsize=13, pad=10)
        ax.set_xlabel('Dose: fraction of chloride gradient restored (%)', fontsize=11)
        ax.set_ylabel('Mean pNK1 firing rate (Hz)', fontsize=11)
        ax.set_xticks([round(100 * rescue_fraction(e)) for e in doses])
        ax.set_xlim(-6, 152)
        ax.set_ylim(bottom=0)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=0.25, linewidth=0.8)
        ax.tick_params(labelsize=10)

    fig.suptitle(
        'KCC2 enhancer dose-response: pNK1 output vs drug dose '
        '(each curve layered on a different disease background)\n'
        'lower = stronger rescue; dotted line = healthy baseline; '
        'a second untreated lesion caps how far the drug can rescue', fontsize=13)
    for ext in ('png', 'svg'):
        fig.savefig(output / f'kcc2_dose_response.{ext}', dpi=200)
    plt.close(fig)

    (output / 'metadata.json').write_text(json.dumps({
        'drug': 'KCC2 / chloride-extrusion enhancer (CLP257, CLP290, kenpaullone)',
        'drug_parameter': "synMechParams['GABA'/'GLY']['e'] (anion reversal potential, mV)",
        'dose_definition': f'rescue = (E_inh - {E_DISEASE_MV}) / ({E_HEALTHY_MV} - {E_DISEASE_MV})',
        'arms': ARM_LABELS,
        'negative_control_logic': 'Complete IRB sets all GABA+GLY weights to 0, so no '
                                  'restored driving force can generate inhibitory current; '
                                  'this arm is expected to be flat across dose.',
        'doses_mV': list(doses), 'control_doses_mV': list(control_doses),
        'forces_mN': list(forces), 'trials': trials, 'duration_ms': duration_ms,
        'base_seed': BASE_SEED,
        'rate_definition': 'All pNK1 spikes in [0, duration) / 10 cells / duration_seconds',
        'error_bars': 'Sample SD of trial population means (not SEM)',
        'reference': 'Medlock et al. 2022 (bioRxiv 10.1101/2021.06.09.447785) Fig 6B; '
                     'Gagnon et al. 2013 Nat Med (CLP257/CLP290)',
        'reproduce_command': shlex.join([
            '.venv/bin/python', 'drug_sweep.py', '--trials', str(trials),
            '--duration-ms', f'{duration_ms:g}', '--output', str(output)]),
    }, indent=2) + '\n')
    print(json.dumps(rows, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--trials', type=int, default=2)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--duration-ms', type=float, default=2000.0)
    p.add_argument('--forces', type=int, nargs='+', default=list(DEFAULT_FORCES_MN))
    p.add_argument('--doses', type=float, nargs='+', default=list(DEFAULT_DOSES_MV))
    p.add_argument('--control-doses', type=float, nargs='+', default=list(CONTROL_DOSES_MV))
    p.add_argument('--output', type=Path, default=ROOT / 'data' / 'kcc2_sweep')
    p.add_argument('--plot-only', action='store_true')
    p.add_argument('--worker-arm', type=str, help=argparse.SUPPRESS)
    p.add_argument('--worker-e', type=float, help=argparse.SUPPRESS)
    p.add_argument('--worker-force', type=int, help=argparse.SUPPRESS)
    p.add_argument('--worker-trial', type=int, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.trials < 1 or a.workers < 1 or not 0 < a.duration_ms <= 5000:
        p.error('Need positive trials/workers and 0 < duration-ms <= 5000')
    for e in list(a.doses) + list(a.control_doses):
        if not -90.0 <= e <= -30.0:
            p.error(f'E_inh dose {e} mV outside the plausible -90..-30 mV range')
    forces = tuple(sorted(set(a.forces)))
    if any(not 0 <= f <= 400 for f in forces):
        p.error('Forces must be 0..400 mN')
    doses = tuple(a.doses); control = tuple(a.control_doses)
    output = a.output.resolve(); output.mkdir(parents=True, exist_ok=True)

    if a.worker_arm is not None:
        run_trial(a.worker_arm, a.worker_e, a.worker_force, a.worker_trial,
                  a.duration_ms, output)
        return
    if a.plot_only:
        summarize(output, doses, control, forces, a.trials, a.duration_ms)
        return

    pending = [j for j in jobs_for(doses, control, forces, a.trials)
               if not (output / f'{stem(*j)}.json').exists()]
    print(f'{len(pending)} simulations to run '
          f'(of {len(jobs_for(doses, control, forces, a.trials))} total)', flush=True)

    def launch(arm, e, force, trial):
        log = output / f'{stem(arm, e, force, trial)}.log'
        env = dict(os.environ, MPLBACKEND='Agg', OMP_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1')
        with log.open('w') as s:
            subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                            '--worker-arm', arm, '--worker-e', str(e),
                            '--worker-force', str(force), '--worker-trial', str(trial),
                            '--duration-ms', str(a.duration_ms), '--output', str(output)],
                           cwd=ROOT, env=env, stdout=s, stderr=subprocess.STDOUT, check=True)
        print(f'Completed {arm} E_inh={e:g} {force} mN trial {trial}', flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(launch, *j) for j in pending]
        for fut in as_completed(futures):
            fut.result()
    summarize(output, doses, control, forces, a.trials, a.duration_ms)


if __name__ == '__main__':
    main()
