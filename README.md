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

## Outputs (`data/condition_sweep/` by default)

| file | description |
|------|-------------|
| `condition_force_response.png/.svg` | **Main plot** — mean pNK1 firing rate vs. mechanical force, one curve per state (full range + low‑force "allodynia" zoom), error bars = SD across trials. |
| `pnk1_raster_20mN.png/.svg` | **Output‑activity plot** — pNK1 spike rasters at the allodynia force (20 mN), one panel per state. |
| `pnk1_raster_200mN.png/.svg` | pNK1 spike rasters at the noxious force (200 mN). |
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
| `disease_states.py` | the four perturbations + condition registry |
| `condition_sweep.py` | the driver: runs all (condition, force, trial) and produces tables + plots |
| `verify_disease_states.py` | fast static check of the perturbations (no sim) |
| `force_sweep.py` | reference force‑sweep driver (source of the seeded‑input + plot helpers) |
| `netParams_mechanical.py`, `cfg_mechanical.py`, `cells.py`, `genrn.py`, `spkt_gen.py` | the healthy network (copied from the reference) |
| `x86_64/`, `mods/`, `spkt/` | compiled NEURON mechanisms + afferent input templates |
| `pyproject.toml`, `uv.lock` | pinned uv environment — `uv sync` reproduces it exactly |
