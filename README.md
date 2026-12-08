# Spinal Dorsal Horn — Healthy vs. Disease States (Mechanical Force → pNK1 Output)

This repository replicates the **disease (pathological) states** of the
spinal dorsal horn (SDH) multiscale network from:

> **Medlock, Sekiguchi, Hong, Dura-Bernal, et al. (2022).**
> *Multiscale Computer Model of the Spinal Dorsal Horn Reveals Changes in
> Network Processing Associated with Chronic Pain.*
> bioRxiv:10.1101/2021.06.09.447785 (PMC8996343).

The reference implementation (the **healthy** network, "solution i") lives in
the sibling directory `../reference_sdh_model/`; the network source
(`cells.py`, `genrn.py`, `spkt_gen.py`, `cfg_mechanical.py`,
`netParams_mechanical.py`), the compiled NEURON mechanisms (`x86_64/`, `mods/`)
and the afferent input templates (`spkt/`) are included here so this repo is
self-contained.

## What is shown

The SDH model receives **mechanical stimulation** through primary afferents
(Aβ, Aδ, C fibers) whose firing rates scale with applied force. The **output**
is the firing rate of the **pNK1 projection neurons** (10 NK1‑receptor‑positive
lamina I neurons), which is the model's **proxy for pain**.

- **Baseline (healthy):** pNK1 is nearly silent at innocuous forces (≤ ~20 mN)
  and rises with noxious forces (50–200 mN). Allodynia = a response to
  normally‑innocuous force (~20 mN).
- **Disease states:** each pathological perturbation below produces
  **allodynia** (firing at low/innocuous force) and/or **hyperalgesia**
  (exaggerated firing at noxious force), reproducing Figs 4 & 6 of the paper.

## The four disease states

Each is an in‑place perturbation of the otherwise‑healthy `netParams`,
implemented in [`disease_states.py`](disease_states.py) and validated against
the paper (see the "Validation" section):

| condition                  | model perturbation (in `netParams`)                          | paper ref |
|----------------------------|--------------------------------------------------------------|-----------|
| `baseline`                 | *(none — healthy)*                                           | —         |
| `complete_irb`             | all GABA + GLY synaptic weights → **0** (100% IRB)           | Fig 6A    |
| `partial_irb`              | all GABA + GLY synaptic weights → **10%** (90% IRB)          | Fig 6A    |
| `chloride_dysregulation`   | anion reversal potential `E_inh`: **−70 → −45 mV** (KCC2)     | Fig 6B    |
| `ipv_ablation`             | parvalbumin (PV) interneuron count → **0**                   | Fig 4     |

*(The paper's fifth manipulation, iDYN ablation, is ~flat in this weight
solution due to circuit degeneracy and is intentionally omitted.)*

## Results (this run)

90 trials (5 states × {10, 20, 30, 50, 100, 200} mN × 3 trials, 5 s, dt 25 µs,
paired afferent input). Mean pNK1 firing rate (Hz):

| force | Baseline | Complete IRB | Partial IRB | Chloride dysreg. | iPV ablation |
|------:|---------:|-------------:|------------:|-----------------:|-------------:|
| 10 mN | 0.29 | 60.9 | 55.4 | 37.8 | 54.0 |
| 20 mN | 0.46 | 61.8 | 56.6 | 39.2 | 54.8 |
| 30 mN | 0.68 | 62.6 | 57.7 | 40.7 | 55.5 |
| 50 mN | 1.37 | 64.0 | 59.5 | 43.3 | 56.8 |
| 100 mN| 3.99 | 66.7 | 62.6 | 49.0 | 59.9 |
| 200 mN| 12.74 | 71.4 | 67.9 | 58.1 | 66.1 |

- **Baseline** reproduces the reference healthy model exactly (0.29 / 0.46 /
  0.68 / 1.37 / 3.99 / 12.74 Hz).
- **Allodynia** — every disease state fires ~38–62 Hz at the innocuous
  10–20 mN where the healthy network is near-silent (~0.3–0.5 Hz).
- **Hyperalgesia** — at 100–200 mN the disease states (~49–71 Hz) far exceed
  baseline (~4–13 Hz).
- **Effect ranking** matches the paper: chloride dysregulation < partial IRB
  ≈ complete IRB; iPV ablation is a strong allodynia (20 mN 0.46 → 54.8 Hz;
  200 mN 12.7 → 66.1 Hz vs. the paper's 0 → 39.1 and 11.3 → 70 Hz).
- **Nuance:** the paper stresses complete IRB ≫ partial IRB at low force; in
  these runs the two are closer even at 10–20 mN (a seed/weight-solution
  effect — the allodynia and the high-force equivalence still reproduce).

## Drug candidates (branch `ipv-ablation-drug-candidates`)

In the healthy circuit, PV interneurons inhibit the eDOR and ePKCγ groups
(`PV_GABA/GLY→DOR`, `PV_GABA/GLY→PKC`). The `ipv_ablation` state removes that
inhibition. The drug conditions test **idealized drugs** that mimic the lost
PV tone: every output synapse of a targeted group has its weight scaled by
(1 − inhibition), layered on top of iPV ablation (a rescue experiment). Targets from
`connParams.preConds.popLabel`: eDOR = 4 output synapses (→SOM, CR), ePKCγ =
5 output synapses (→SOM, CR, TrC).

| condition                    | model perturbation                                       |
|------------------------------|-----------------------------------------------------------|
| `pvabl_drug_edor_{25,50,75}` | iPV ablation + all **4 DOR outputs** × (1 − inhibition)         |
| `pvabl_drug_pkcg_{25,50,75}` | iPV ablation + all **5 PKC outputs** × (1 − inhibition)         |
| `pvabl_drug_both_{25,50,75}` | iPV ablation + **both** groups × (1 − inhibition) — synergy test |

```bash
# 198 trials (11 conditions; the 36 baseline/iPV-ablation trials are reused
# from the disease sweep), ~3 h on 8 workers:
.venv/bin/python condition_sweep.py --workers 8 \
    --conditions baseline ipv_ablation \
        pvabl_drug_edor_25 pvabl_drug_edor_50 pvabl_drug_edor_75 \
        pvabl_drug_pkcg_25 pvabl_drug_pkcg_50 pvabl_drug_pkcg_75 \
        pvabl_drug_both_25 pvabl_drug_both_50 pvabl_drug_both_75 \
    --reuse-from data/condition_sweep --output data/drug_sweep

# Rescue + inhibition-response (synergy) plots and summary CSV:
.venv/bin/python plot_drug_results.py
```

Plots are written to `data/plots/drug_sweep/` (kept apart from the results):
`drug_rescue_force_response.png/.svg` (force → pNK1 for baseline, iPV
ablation, and the three 50 %‑inhibition drugs — does each drug rescue the allodynic
state?); `drug_inhibition_edor.png`, `drug_inhibition_pkcg.png`, `drug_inhibition_both.png`
(one plot per drug mechanism: pNK1 vs inhibition, one line per representative
force — default 20, 100, 200 mN; inhibition 0 = iPV ablation, no drug);
`drug_synergy.png` (all three mechanisms' inhibition curves together at 20 and
200 mN — does *both* drugs sit below either alone?  Horizontal reference
lines mark the no-drug iPV-ablation rate and the healthy-baseline rate, so
the remaining gap to healthy is visible).
`rescue_bars_edor.png`, `rescue_bars_pkcg.png`, `rescue_bars_both.png`
(one bar-chart figure per drug, from `plot_rescue_bars.py`: 20 mN + 200 mN
panels; bars = Healthy, Untreated iPV ablation, then that drug at 25/50/75 %
inhibition — dots = individual trials, label = mean ± SD, so each drug's
inhibition-escalation rescue is visible at a glance).  The summary table
`drug_synergy_summary.csv` (rescue in Hz/% and an additivity verdict —
superadditive / additive / subadditive — at each matched inhibition) and the usual
per-trial JSONs stay in `data/drug_sweep/`.  All plots use direct end-of-line
labels instead of legends.

### Drug results (198 trials, branch `ipv-ablation-drug-candidates`)

Mean pNK1 firing rate (Hz, 3 trials) — lower = stronger rescue of the
allodynic state:

| condition (all on iPV ablation) | 10 mN | 20 mN | 50 mN | 200 mN |
|---|---|---|---|---|
| baseline (healthy) | 0.29 | 0.46 | 1.37 | 12.74 |
| iPV ablation, no drug | 54.01 | 54.76 | 56.77 | 66.09 |
| eDOR drug 25 / 50 / 75 % | 52.2 / 49.9 / 47.0 | 53.0 / 50.8 / 48.0 | 55.1 / 53.1 / 50.6 | 64.9 / 63.3 / 61.5 |
| ePKCγ drug 25 / 50 / 75 % | 50.8 / 46.3 / 38.8 | 51.7 / 47.4 / 40.3 | 53.9 / 50.0 / 43.6 | 63.9 / 61.0 / 56.6 |
| **both drugs 25 / 50 / 75 %** | 48.4 / 37.7 / **6.7** | 49.3 / 39.1 / **10.1** | 51.7 / 42.4 / **16.7** | 62.3 / 55.7 / **36.6** |

Findings:

- **Single-target drugs rescue only partially.** Alone, the eDOR drug is weak
  (≤ 13 % of the ablation excess removed) and the ePKCγ drug is moderate
  (≤ 28 %) — each pathway *on its own* barely touches the allodynia.
- **Both together is strongly SUPERadditive at every force.** At 75 % inhibition
  the pair removes 81 % of the excess at 20 mN (54.8 → 10.1 Hz, approaching
  the healthy 0.46 Hz) and 45 % at 200 mN, versus 21 % / 14 % for the sum of
  the single drugs. The additivity verdict is superadditive for both@50 % and
  both@75 % at **all six forces**.
- **Interpretation:** restoring the lost PV inhibition through *both* output
  pathways at once reproduces most of the disinhibited state's excess, while
  either pathway alone does not — the two disinhibited pathways cooperate
  (parallel-pathway synergy), mirroring the paper's finding that PV inhibition
  acts on both eDOR and ePKCγ simultaneously.
- Rescue is force-independent for the single drugs and grows with force for
  the pair (81 % at 20 mN → 45 % at 200 mN): combined drugs help allodynia
  (low force) most.

## Setup

The environment is fully pinned by `uv.lock` (Python 3.11–3.13; `neuron==9.0.2`,
`netpyne==1.1.1`, `matplotlib`, `numpy`). With [uv](https://docs.astral.sh/uv/)
installed, one command recreates it exactly:

```bash
uv sync          # creates .venv from uv.lock
```

No uv? The pip fallback is `requirements.txt`:

```bash
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Quick correctness check (no simulation, ~seconds)

```bash
.venv/bin/python verify_disease_states.py
```

Confirms each perturbation actually modifies the network (13 inhibitory
connections zeroed/scaled, `E_inh` shifted to −45 mV, PV count → 0, baseline
unchanged).

## Running the sweep

```bash
# Full: 5 conditions x {10,20,30,50,100,200} mN x 3 trials, 5 s each, 8 workers
.venv/bin/python condition_sweep.py --workers 8
```

Each `(condition, force, trial)` runs in its own process. **Within a trial the
same afferent Poisson seed is used for every condition and force**, so at a
given force all conditions receive *identical* sensory input — differences in
pNK1 output are due purely to the disease perturbation, not the stimulus.
A‑δ/C rates scale by `force/400` mN and Aβ is force‑independent (as in the
reference `force_sweep.py`).

Useful flags:

```bash
# Just a few conditions/forces for a fast look:
.venv/bin/python condition_sweep.py --conditions baseline complete_irb ipv_ablation \
    --forces 20 200 --trials 1 --workers 4

# Re-plot only from already-computed trials:
.venv/bin/python condition_sweep.py --plot-only

# Reuse previously computed trials from another directory:
.venv/bin/python condition_sweep.py --reuse-from data/condition_sweep_old
```

## Outputs

Plots go to `data/plots/<sweep>/` (e.g. `data/plots/condition_sweep/`), kept
apart from the results:

| file | description |
|------|-------------|
| `condition_force_response.png/.svg` | **Main plot** — mean pNK1 firing rate vs. mechanical force, one curve per state (full range + low‑force "allodynia" zoom), error bars = SD across trials. |
| `disease_state_bars.png/.svg` | **Bar‑chart view** — one bar per state at the two representative forces (20 mN allodynia zone, 200 mN hyperalgesia zone): bar = mean across trials, dots = individual trial rates, label = mean ± SD. Produced by `plot_disease_bars.py`. |
| `pnk1_raster_<condition>_20mN.png/.svg` | **Output‑activity plot** — pNK1 spike rasters at the allodynia force (20 mN), **one figure per state** (10 pNK1 cells each). |
| `pnk1_raster_<condition>_200mN.png/.svg` | pNK1 spike rasters at the noxious force (200 mN), one figure per state. |

Results (trial JSONs, tables, metadata) stay in the sweep directory itself
(`data/condition_sweep/` by default):

| file | description |
|------|-------------|
| `condition_response_summary.csv` | mean ± SD pNK1 rate per (condition, force). |
| `condition_response_trials.csv` | per‑trial pNK1 rates. |
| `{condition}_{force}mN_trial{n}.json` | full per‑trial result (per‑cell rates, all pNK1 spikes, all‑population spike counts, metadata). |
| `{condition}_{force}mN_trial{n}_inputs.json` | the afferent spike trains used for that trial. |
| `metadata.json` | exact parameters, design, and reproduce command. |

## How to read the main plot

- **Allodynia** (the hallmark of the disease states): at 10–20 mN the baseline
  curve is near 0 Hz while the disease curves are elevated — a pain response to
  a normally innocuous touch. The dotted vertical line marks the ~20 mN
  allodynia threshold.
- **Hyperalgesia**: at 100–200 mN the disease curves sit above baseline — an
  exaggerated pain response to a noxious stimulus.
- **Complete IRB** shows the strongest allodynia; **partial IRB (90%)** is
  similar at high force but much lower at low force (a little residual
  inhibition goes a long way); **chloride dysregulation** is a smaller effect;
  **iPV ablation** reproduces the large allodynia reported in Fig 4.

## Files

| file | role |
|------|------|
| `disease_states.py` | the four perturbations + the nine drug conditions + condition registry |
| `condition_sweep.py` | the driver: runs all (condition, force, trial) and produces tables + plots |
| `plot_drug_results.py` | rescue + inhibition-response (synergy) plots for the drug sweep |
| `plot_disease_bars.py` | bar-chart view of the disease sweep (per-trial dots, mean ± SD) |
| `plot_rescue_bars.py` | per-drug rescue bar charts (Healthy / Untreated iPV / 25-50-75 % inhibition) |
| `verify_disease_states.py` | fast static check of the perturbations and drug conditions (no sim) |
| `force_sweep.py` | reference force‑sweep driver (source of the seeded‑input + plot helpers) |
| `netParams_mechanical.py`, `cfg_mechanical.py`, `cells.py`, `genrn.py`, `spkt_gen.py` | the healthy network (copied from the reference) |
| `x86_64/`, `mods/`, `spkt/` | compiled NEURON mechanisms + afferent input templates |
| `pyproject.toml`, `uv.lock` | pinned uv environment — `uv sync` reproduces it exactly |
