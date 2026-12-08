"""Pathological ("disease") states of the SDH network (Medlock et al. 2022).

The reference model in this repository is the *healthy* spinal dorsal horn
(network solution "i").  Each function below takes the freshly built
``netParams`` and mutates it *in place* so the resulting network exhibits one
of the specific manipulations the authors validated in Figures 4 and 6 of
"Multiscale Computer Model of the Spinal Dorsal Horn Reveals Changes in
Network Processing Associated with Chronic Pain" (bioRxiv
10.1101/2021.06.09.447785):

    name                    perturbation                              figure
    ----------------------  ---------------------------------------  ------
    complete_inhibitory_    every GABAergic + glycinergic synapse     Fig 6A
    receptor_blockade       weight -> 0 (100% IRB)
    partial_inhibitory_     every GABAergic + glycinergic synapse     Fig 6A
    receptor_blockade       weight -> 10% of original (90% IRB)
    chloride_dysregulation  anion (GABA/GLY) reversal potential       Fig 6B
                            E_inh: -70 -> -45 mV (KCC2 downreg.)
    ipv_ablation            parvalbumin (PV) interneuron count -> 0   Fig 4

Applying any of these to the *unmodified* (healthy) ``netParams`` reproduces
the corresponding disease state.  Every perturbation is applied to a fresh
``netParams`` inside its own worker process, so trials never share mutated
state.  The identity perturbation (``baseline``) leaves the network healthy.

Drug-candidate conditions (branch ``ipv-ablation-drug-candidates``) compose
on top of ``ipv_ablation``: an *idealized drug* scales every output synapse
of the eDOR group (``'DOR'``) and/or the ePKC\u03b3 group (``'PKC'``) by
(1 - inhibition), mimicking the inhibitory tone the ablated PV neurons used to
provide onto those groups.  Each drug is tested alone at 25/50/75% inhibition levels,
and both together at the same inhibition levels (synergy test); see ``DRUG_CONDITIONS``
below and ``plot_drug_results.py``.
"""

# Synaptic mechanisms that carry fast inhibitory (anion-gated) current.
INHIBITORY_SYNMECHS = ('GABA', 'GLY')

# Reversal potential (mV) of the anion-gated current, healthy vs. dysregulated.
E_INH_HEALTHY_MV = -70.0
E_INH_CD_MV = -45.0


def _iter_inhibitory_conn_params(netParams):
    """Yield (name, connParams) for every GABAergic/glycinergic connection.

    ``netParams['connParams']`` is a NetPyNE ODict mapping a connection name
    (e.g. 'PV_GABA->PKC') to its parameter dict; the values are the live dicts,
    so mutating ``conn['weight']`` below edits the network in place.
    """
    for name, conn in netParams['connParams'].items():
        if isinstance(conn, dict) and conn.get('synMech') in INHIBITORY_SYNMECHS:
            yield name, conn


def count_inhibitory_conn_params(netParams):
    return sum(1 for _ in _iter_inhibitory_conn_params(netParams))


def complete_inhibitory_receptor_blockade(netParams):
    """Inhibitory receptor blockade, 100%: all GABA + GLY weights -> 0.

    Paper (Fig 6A): "IRB was simulated by setting all GABAergic and
    glycinergic synaptic weights to ... 0% of their original values."
    """
    blocked = 0
    for _, conn in _iter_inhibitory_conn_params(netParams):
        conn['weight'] = 0.0
        blocked += 1
    if blocked == 0:
        raise ValueError('No inhibitory (GABA/GLY) connParams found to block')
    return blocked


def partial_inhibitory_receptor_blockade(netParams, residual_fraction=0.1):
    """Inhibitory receptor blockade, 90%: GABA + GLY weights -> 10% of original.

    Paper (Fig 6A): "setting all GABAergic and glycinergic synaptic weights to
    10% ... of their original values."
    """
    scaled = 0
    for _, conn in _iter_inhibitory_conn_params(netParams):
        conn['weight'] = conn['weight'] * residual_fraction
        scaled += 1
    if scaled == 0:
        raise ValueError('No inhibitory (GABA/GLY) connParams found to scale')
    return scaled


def chloride_dysregulation(netParams, e_inh_mv=E_INH_CD_MV):
    """Chloride dysregulation: shift the anion reversal potential to -45 mV.

    Paper (Fig 6B): KCC2 downregulation depolarizes E_inh; "we investigated
    the effect of shifting E_inh from -70 to -45 mV."  Applied to both the
    GABA and glycine mechanisms (both are anion-gated at the same E).
    """
    for syn in INHIBITORY_SYNMECHS:
        netParams['synMechParams'][syn]['e'] = e_inh_mv


def ipv_ablation(netParams):
    """iPV ablation: remove all parvalbumin (PV) interneurons.

    Paper (Fig 4): "we set the number of iPV neurons to zero while leaving all
    other aspects of the model unchanged."
    """
    if netParams['popParams']['PV']['numCells'] == 0:
        raise ValueError('PV population is already empty')
    netParams['popParams']['PV']['numCells'] = 0


# ---------------------------------------------------------------------------
# Idealized drug candidates (branch: ipv-ablation-drug-candidates)
# ---------------------------------------------------------------------------
# In the healthy circuit, PV interneurons inhibit the eDOR and ePKC\u03b3 groups
# (connParams 'PV_GABA/GLY->DOR' and 'PV_GABA/GLY->PKC').  The iPV-ablation
# disease state removes that inhibition; the idealized drugs below mimic the
# lost PV tone by directly suppressing the target groups: every output
# synapse from a targeted population has its weight scaled by (1 - inhibition) --
# the same weight-manipulation idiom the paper uses for IRB and ablations.
#
# Targets (from netParams.connParams preConds.popLabel):
#   'DOR' -> 4 output connParams (DOR_AMPA/NMDA -> SOM, CR)
#   'PKC' -> 5 output connParams (PKC_AMPA/NMDA -> SOM, CR; PKC_AMPA -> TrC)

# Each drug condition: (target, inhibition %).  Conditions layer on iPV ablation,
# testing the drug as a candidate rescue for the ablation phenotype.
DRUG_CONDITIONS = {
    'pvabl_drug_edor_25': ('edor', 25),
    'pvabl_drug_edor_50': ('edor', 50),
    'pvabl_drug_edor_75': ('edor', 75),
    'pvabl_drug_pkcg_25': ('pkcg', 25),
    'pvabl_drug_pkcg_50': ('pkcg', 50),
    'pvabl_drug_pkcg_75': ('pkcg', 75),
    'pvabl_drug_both_25': ('both', 25),
    'pvabl_drug_both_50': ('both', 50),
    'pvabl_drug_both_75': ('both', 75),
}

DRUG_TARGET_POPS = {'edor': ('DOR',), 'pkcg': ('PKC',), 'both': ('DOR', 'PKC')}
DRUG_DISPLAY_NAMES = {'edor': 'eDOR drug', 'pkcg': 'ePKC\u03b3 drug',
                      'both': 'both drugs'}


def drug_inhibition(netParams, pop_label, inhibition_pct):
    """Idealized drug against one population: scale all of its output synapses.

    Multiplies the ``weight`` of every connParams whose ``preConds.popLabel``
    equals ``pop_label`` by (1 - inhibition_pct/100).  Returns the number of output
    synapses scaled.
    """
    if not 0 <= inhibition_pct < 100:
        raise ValueError(f'inhibition_pct must be in [0, 100), got {inhibition_pct}')
    gain = 1.0 - inhibition_pct / 100.0
    scaled = 0
    for name, conn in netParams['connParams'].items():
        pre = conn.get('preConds') if isinstance(conn, dict) else None
        if isinstance(pre, dict) and pre.get('popLabel') == pop_label:
            conn['weight'] = conn['weight'] * gain
            scaled += 1
    if scaled == 0:
        raise ValueError(f'No output connParams found for population {pop_label!r}')
    return scaled


def drug_edor(netParams, inhibition_pct):
    """eDOR-selective drug: all DOR output weights multiplied by (1 - inhibition)."""
    return drug_inhibition(netParams, 'DOR', inhibition_pct)


def drug_pkcg(netParams, inhibition_pct):
    """ePKC\u03b3-selective drug: all PKC output weights multiplied by (1 - inhibition)."""
    return drug_inhibition(netParams, 'PKC', inhibition_pct)


def _make_drug_condition(target, inhibition_pct):
    """Build a composable condition: iPV ablation, then drug(s) on target(s)."""
    def apply(netParams):
        ipv_ablation(netParams)
        return '+'.join(str(drug_inhibition(netParams, pop, inhibition_pct))
                        for pop in DRUG_TARGET_POPS[target])
    return apply


# ---------------------------------------------------------------------------
# Registry used by condition_sweep.py
# ---------------------------------------------------------------------------

# order here is the plotting / sweep order
CONDITION_KEYS = (
    'baseline',
    'complete_irb',
    'partial_irb',
    'chloride_dysregulation',
    'ipv_ablation',
)

CONDITION_FUNCTIONS = {
    'baseline': None,
    'complete_irb': complete_inhibitory_receptor_blockade,
    'partial_irb': partial_inhibitory_receptor_blockade,
    'chloride_dysregulation': chloride_dysregulation,
    'ipv_ablation': ipv_ablation,
}

CONDITION_LABELS = {
    'baseline': 'Baseline (healthy)',
    'complete_irb': 'Complete IRB (100%)',
    'partial_irb': 'Partial IRB (90%)',
    'chloride_dysregulation': 'Chloride dysregulation',
    'ipv_ablation': 'iPV ablation',
}

# Severity colormap: five samples of matplotlib's perceptually uniform
# 'inferno' (t = 0.10 ... 0.90), calmest (dark) -> most disinhibited (bright).
# Figures assign them in observed pNK1-rate order, so the color order reads
# as the severity order instead of looking arbitrary.
INFERNO_RAMP = (
    '#160b39',  # inferno(0.10) - calmest / healthiest
    '#6a176e',  # inferno(0.30)
    '#bc3754',  # inferno(0.50)
    '#f37819',  # inferno(0.70)
    '#f6d746',  # inferno(0.90) - hottest / most disinhibited
)


def _blend_toward_white(hex_color, fraction):
    """Mix ``hex_color`` toward white by ``fraction`` (0..1)."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return '#%02x%02x%02x' % tuple(
        int(round(c + (255 - c) * fraction)) for c in (r, g, b))


# Main disease-state plot: severity order = observed pNK1-rate order at every
# force (baseline < chloride < iPV < partial IRB < complete IRB).
CONDITION_COLORS = {
    'baseline': INFERNO_RAMP[0],
    'chloride_dysregulation': INFERNO_RAMP[1],
    'ipv_ablation': INFERNO_RAMP[2],
    'partial_irb': INFERNO_RAMP[3],
    'complete_irb': INFERNO_RAMP[4],
}

# --- Drug-candidate conditions ---------------------------------------------
# Sweep order: drug_edor inhibition sweep, then drug_pkcg inhibition sweep, then the
# both-drug synergy conditions at matched inhibition levels.
DRUG_CONDITION_KEYS = tuple(DRUG_CONDITIONS)

CONDITION_FUNCTIONS.update({
    cond: _make_drug_condition(target, inhibition)
    for cond, (target, inhibition) in DRUG_CONDITIONS.items()
})

CONDITION_LABELS.update({
    cond: f'iPV abl + {DRUG_DISPLAY_NAMES[target]} ({inhibition}% inhibition)'
    for cond, (target, inhibition) in DRUG_CONDITIONS.items()
})

# Each drug family keeps one inferno hue (base = full color at the 75% inhibition);
# lower inhibition levels blend toward white, so darker = stronger inhibition within a family.
# The bases match the rescue plot's drug colors (same ramp, severity order).
DRUG_FAMILY_BASE = {
    'edor': INFERNO_RAMP[3],   # orange - strongest single-target effect
    'pkcg': INFERNO_RAMP[2],   # red
    'both': INFERNO_RAMP[1],   # purple - strongest combined rescue
}
DRUG_INHIBITION_COLORS = {
    drug: {25: _blend_toward_white(base, 0.65),
           50: _blend_toward_white(base, 0.35),
           75: base}
    for drug, base in DRUG_FAMILY_BASE.items()
}
CONDITION_COLORS.update({
    cond: DRUG_INHIBITION_COLORS[target][inhibition]
    for cond, (target, inhibition) in DRUG_CONDITIONS.items()
})

# One-line description of each perturbation (written to metadata.json).
CONDITION_PERTURBATIONS = {
    'complete_irb': 'All GABA+GLY connParams weight -> 0',
    'partial_irb': 'All GABA+GLY connParams weight -> 10%',
    'chloride_dysregulation': "synMechParams['GABA'/'GLY']['e'] -70 -> -45 mV",
    'ipv_ablation': "popParams['PV']['numCells'] -> 0",
}
CONDITION_PERTURBATIONS.update({
    cond: (f"iPV ablation + {'+'.join(DRUG_TARGET_POPS[target])} outputs "
           f'x{1 - inhibition / 100:g} ({inhibition}% inhibition)')
    for cond, (target, inhibition) in DRUG_CONDITIONS.items()
})


def apply_condition(netParams, condition):
    """Apply one named condition to a fresh netParams; return a short tag.

    ``baseline`` is the identity (no perturbation).  The returned string
    records what was changed so trial metadata is self-describing.
    """
    if condition == 'baseline':
        return 'baseline (unmodified)'
    if condition not in CONDITION_FUNCTIONS:
        raise KeyError(f'Unknown condition {condition!r}; '
                       f'choose from {sorted(CONDITION_FUNCTIONS)}')
    func = CONDITION_FUNCTIONS[condition]
    result = func(netParams)
    if isinstance(result, str):
        return f'{condition}: {result}'
    return f'{condition}: inhibited={result}' if isinstance(result, int) \
        else f'{condition}: applied'
