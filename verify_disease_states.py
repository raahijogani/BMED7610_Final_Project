"""Fast static check (no simulation) that each disease-state perturbation is
applied correctly to a fresh copy of netParams.

Run:  .venv/bin/python verify_disease_states.py
Prints a PASS/FAIL table and exits non-zero if any check fails.
"""

import copy
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

import disease_states as ds
from netParams_mechanical import netParams as BASE

INH = ds.INHIBITORY_SYNMECHS


def inh_weights(netParams):
    """name -> (synMech, weight) for every GABA/GLY connection."""
    return {name: (c['synMech'], c['weight'])
            for name, c in netParams['connParams'].items()
            if isinstance(c, dict) and c.get('synMech') in INH}


def main():
    base = inh_weights(BASE)
    n_inh = len(base)
    assert n_inh > 0, 'No inhibitory connParams found in baseline netParams'
    base_e = {s: BASE['synMechParams'][s]['e'] for s in INH}
    base_pv = BASE['popParams']['PV']['numCells']
    print(f'Baseline: {n_inh} inhibitory (GABA/GLY) connParams, '
          f'E_inh={base_e}, PV numCells={base_pv}')
    print('-' * 72)

    failures = []

    def check(name, cond, detail=''):
        status = 'PASS' if cond else 'FAIL'
        print(f'[{status}] {name:<28} {detail}')
        if not cond:
            failures.append(name)

    # ---- complete IRB: all inhibitory weights -> 0 ----------------------
    np_ = copy.deepcopy(BASE)
    n = ds.complete_inhibitory_receptor_blockade(np_)
    w = inh_weights(np_)
    check('complete_irb zeroes all', all(v[1] == 0.0 for v in w.values()),
          f'n_blocked={n}, max|w|={max(abs(v[1]) for v in w.values())}')
    check('complete_irb count matches', n == n_inh, f'{n} == {n_inh}')

    # ---- partial IRB: all inhibitory weights -> 10% --------------------
    np_ = copy.deepcopy(BASE)
    n = ds.partial_inhibitory_receptor_blockade(np_)
    w = inh_weights(np_)
    ok = all(abs(v[1] - base[i][1] * 0.1) < 1e-15 for i, v in w.items())
    first = next(iter(base))
    check('partial_irb scales to 10%', ok and n == n_inh,
          f'e.g. {first!r} {base[first][1]:.4g} -> {w[first][1]:.4g}')

    # ---- chloride dysregulation: E_inh -> -45 --------------------------
    np_ = copy.deepcopy(BASE)
    ds.chloride_dysregulation(np_)
    e = {s: np_['synMechParams'][s]['e'] for s in INH}
    check('chloride_dysregulation E_inh', all(abs(e[s] - (-45.0)) < 1e-9 for s in INH),
          f'{base_e} -> {e}')
    # weights must be untouched by CD
    w = inh_weights(np_)
    check('chloride_dysregulation leaves weights',
          all(abs(w[i][1] - base[i][1]) < 1e-15 for i in w))

    # ---- iPV ablation: PV count -> 0 -----------------------------------
    np_ = copy.deepcopy(BASE)
    ds.ipv_ablation(np_)
    check('ipv_ablation PV->0', np_['popParams']['PV']['numCells'] == 0,
          f'{base_pv} -> {np_["popParams"]["PV"]["numCells"]}')
    # other populations untouched
    check('ipv_ablation leaves DYN',
          np_['popParams']['DYN']['numCells'] == BASE['popParams']['DYN']['numCells'])
    check('ipv_ablation leaves NK1',
          np_['popParams']['NK1']['numCells'] == BASE['popParams']['NK1']['numCells'])
    w = inh_weights(np_)
    check('ipv_ablation leaves weights',
          all(abs(w[i][1] - base[i][1]) < 1e-15 for i in w))

    # ---- baseline is the identity --------------------------------------
    np_ = copy.deepcopy(BASE)
    tag = ds.apply_condition(np_, 'baseline')
    w = inh_weights(np_)
    check('baseline is identity',
          all(abs(w[i][1] - base[i][1]) < 1e-15 for i in w) and
          np_['popParams']['PV']['numCells'] == base_pv and
          all(abs(np_['synMechParams'][s]['e'] - base_e[s]) < 1e-15 for s in INH),
          tag)

    print('-' * 72)
    if failures:
        print(f'FAILED: {failures}')
        sys.exit(1)
    print(f'ALL {5} condition checks PASSED')


if __name__ == '__main__':
    main()
