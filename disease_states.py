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

# Distinct colors for the five condition curves.
CONDITION_COLORS = {
    'baseline': '#1769aa',
    'complete_irb': '#c8202e',
    'partial_irb': '#e8743b',
    'chloride_dysregulation': '#5b9b3f',
    'ipv_ablation': '#7b4fa0',
}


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
    return f'{condition}: inhibited={result}' if isinstance(result, int) \
        else f'{condition}: applied'
