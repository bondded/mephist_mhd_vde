"""Regression checks against approved optical, sensitivity and synchronization files."""

import argparse
import json
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]

import numpy as np
import pandas as pd

from .campaign import LEGACY_SHOTS, VISIBLE_COLUMNS


def compare_tables(approved, current, *, shot, product):
    """Require original columns/rows; report numerical changes, never overwrite sources."""
    missing = set(approved)-set(current)
    if missing:
        raise AssertionError(f'{shot} {product}: missing {missing}')
    current = current[list(approved)]
    pd.testing.assert_frame_equal(approved.reset_index(drop=True), current.reset_index(drop=True),
                                  check_exact=True, check_dtype=False)
    return dict(shot=shot, product=product, n_rows=len(approved),
                n_columns=len(approved.columns), unchanged=True, maximum_numeric_difference=0.)


def verify_original_results(campaign, multishot, synchronization, sensitivity, *, write_report=True):
    campaign, multishot, synchronization = map(Path, (campaign, multishot, synchronization))
    old_sensitivity = pd.read_csv(sensitivity)
    checks = []
    for shot in LEGACY_SHOTS:
        folder = campaign/'shots'/str(shot)
        for configuration in ('main', 'S1', 'S2', 'S3'):
            approved = pd.read_csv(multishot/str(shot)/configuration/'observables.csv')
            current = pd.read_csv(folder/f'observables_{configuration}.csv')
            checks.append(compare_tables(approved, current, shot=shot, product=configuration))
        approved = pd.read_csv(synchronization/str(shot)/'observables_synchronized.csv').rename(columns=VISIBLE_COLUMNS)
        current = pd.read_csv(folder/'observables.csv')
        checks.append(compare_tables(approved, current, shot=shot, product='synchronized_observables'))
        old_metrics = json.loads((synchronization/str(shot)/'synchronization_metadata.json').read_text(encoding='utf-8'))['synchronization']
        new_metrics = json.loads((folder/'metadata.json').read_text(encoding='utf-8'))['synchronization']
        # Historical runner adds these two provenance flags after the fit;
        # the campaign stores them in its hash-bound annotation record instead.
        numeric = [k for k,v in old_metrics.items() if isinstance(v,(int,float,bool))
                   and k not in ('shot','annotation_interval_confirmed')]
        for key in numeric:
            if not np.array_equal(np.asarray(old_metrics[key]),np.asarray(new_metrics[key]),equal_nan=True):
                raise AssertionError(f'{shot}: changed synchronization metric {key}')
        checks.append(dict(shot=shot,product='synchronization_metrics',n_rows=1,
                           n_columns=len(numeric),unchanged=True,maximum_numeric_difference=0.))
        approved = old_sensitivity.loc[old_sensitivity.shot==shot]
        current = pd.read_csv(folder/'sensitivity.csv')
        checks.append(compare_tables(approved,current,shot=shot,product='sensitivity'))
    table = pd.DataFrame(checks)
    if write_report:
        table.to_csv(campaign/'original_invariance_checks.csv',index=False)
    return table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,default=_REPO_ROOT / 'resultados/vde/campaign')
    args = parser.parse_args()
    checks=verify_original_results(args.campaign,_REPO_ROOT / 'resultados/vde/multishot',
        _REPO_ROOT / 'resultados/vde/synchronization',
        _REPO_ROOT / 'resultados/vde/sensitivity/sensitivity_summary.csv')
    print(f'{len(checks)} exact regression checks passed for {len(LEGACY_SHOTS)} original shots')
