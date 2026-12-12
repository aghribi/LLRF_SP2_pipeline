"""Report numbers of the closed L-D precursor line (R-0035 to R-0038).

Reads the committed L_D1c, L_D1d and L_D2 manifests and writes the
values the report cites that their `metrics` blocks do not hold (they
sit in `meta`) to L_D_summary.yaml. Nothing is recomputed from data.

Run: python pipeline/00_scripts/summarise_precursor_l_d.py
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from utilities.reporting.manifest import (  # noqa: E402 (path set above)
    MANIFEST_DIR,
    save_manifest,
)

INPUTS = ('L_D1c_local_reference', 'L_D1d_onsets', 'L_D2_precursor_score')
CATEGORY = {
    'Absence autorisation RF': 'rf_auth_absent',
    'Claquage ou quench cavité': 'quench',
    'Coupure externe rapide': 'fast_ext_cutoff',
    'Dép seuil de sécurité RF': 'rf_safety',
    'Rég signal RF hors tolérance': 'rf_regulation',
    'Seuil de vide': 'vacuum',
    'Seuil pick-up': 'pickup',
}
D1D_ALPHA = '0.05'  # design alpha of D1d, as a manifest key


def metric(value, fmt, label):
    return {'value': value, 'fmt': fmt, 'label': label}


def main():
    paths = {n: MANIFEST_DIR / f'{n}.yaml' for n in INPUTS}
    meta = {n: yaml.safe_load(p.read_text())['meta']
            for n, p in paths.items()}
    m = {}

    d1c = meta['L_D1c_local_reference']['summary']
    for arm in ('filtered', 'unfiltered'):
        m[f'd1c_positive_control_{arm}'] = metric(
            d1c[arm]['positive_control'], '.2f',
            f'D1c detector: share of fault onset windows flagged, {arm}')

    a = meta['L_D1d_onsets']['per_alpha'][D1D_ALPHA]
    for cat, slug in CATEGORY.items():
        m[f'd1d_moved_{slug}'] = metric(
            a['moved_per_category'][cat], '.0%',
            f'D1d alpha 5 %: share of {cat} events with the onset moved')
    q = a['shift_ms_quantiles_moved_fault']
    m['d1d_shift_ms_median'] = metric(
        q['0.5'], '.0f', 'D1d alpha 5 %: median onset shift, moved faults')

    d2 = meta['L_D2_precursor_score']['summary']
    ev = d2['event_filtered']
    n_splits = len(ev['rows'])
    m['d2_n_splits'] = metric(n_splits, 'd', 'D2: splits, event split')
    m['d2_positive_control_n_positive'] = metric(
        ev['gates']['positive_control']['n_positive'], 'd',
        'D2 gate 1: splits with bootstrap lower bound above 0')
    for cat, slug in CATEGORY.items():
        m[f'd2_det_near_{slug}'] = metric(
            float(np.mean([r['det_near_per_category'][cat]
                           for r in ev['rows']])), '.2f',
            f'D2 S2 detection 34-100 ms, {cat}, mean over splits')
    x = ev['explanation']
    m['d2_explanation_stability'] = metric(
        x['stability'], '.2f',
        'D2 S1 group excess: Spearman between splits, median')
    m['d2_explanation_null_min'] = metric(
        min(x['null_stability']), '.2f', 'D2 random partitions: lowest')
    m['d2_explanation_null_max'] = metric(
        max(x['null_stability']), '.2f', 'D2 random partitions: highest')
    for arm in ('event_unfiltered', 'cavity_filtered'):
        g = d2[arm]['gates']['positive_control']
        m[f'd2_{arm}_positive_control_median_diff'] = metric(
            g['median_diff'], '.3f', f'D2 gate 1, {arm}: median difference')
        m[f'd2_{arm}_positive_control_median_lower'] = metric(
            g['median_lower'], '.3f', f'D2 gate 1, {arm}: median lower')
    for s in ('S0', 'S2'):
        m[f'd2_unfiltered_det_{s}_far'] = metric(
            float(np.mean([r[f'det_{s}']['far']
                           for r in d2['event_unfiltered']['rows']])),
            '.3f', f'D2 {s} detection > 300 ms, unfiltered, mean over splits')

    save_manifest(
        phase='L_D_summary', metrics=m,
        pipeline_run={
            'dataset_version': 'V8',
            'dataset_path': str(paths['L_D2_precursor_score']),
            'script': 'pipeline/00_scripts/summarise_precursor_l_d.py'},
        meta={'inputs': {
            n: hashlib.sha256(p.read_bytes()).hexdigest()
            for n, p in paths.items()}})


if __name__ == '__main__':
    main()
