#!/usr/bin/env python3
"""
Precursor lead time per fault category, with a normal-event control.

Question: per fault category, does the step 05 fault score fall as the
34 ms precursor window moves away from the informatic trigger?

Every fault test event that step 05 scores as a fault at offset 0 (true
positive) and every normal test event: the step 05 feature set is
recomputed with the trigger index shifted earlier by each offset of a grid
(fine near the trigger, then geometric) until the file's pre-trigger
buffer ends, with pre-trigger normalization as in the V8 extraction, and
scored with the step 05 RF and scaler.

Metrics, overall and per category: median score per offset; hold, the
largest offset up to which the median score stays >= 0.5; median Spearman
rho between offset and score (events with >= 5 offsets); lead time and
censoring per event. Reading: a drop within one segment (0.2 window,
~6.8 ms) puts the signature in the window's last segment, at the trip; a
hold beyond it with negative rho is a pre-trigger signature; a flat high
curve is a constant per-file difference (operating state), not a
precursor. Normal events at the same offsets check that shifted windows
alone do not raise the score.

RF regulation events are also split by whether the AMPT onset differs
from the informatic trigger (y_alignment_refined of the AMPT-onset
dataset, <dataset>_ampt).
"""
import importlib
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

LLRF_PROGRAMMES = os.environ['LLRF_PROGRAMMES']
LLRF_STORE = os.environ['LLRF_STORE']

sys.path.insert(0, f'{LLRF_PROGRAMMES}/PyPostMortem/src')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utilities.reporting.manifest import save_manifest

COOKED_DIR = Path(os.environ['SPIRAL2_COOKED_DIR'])
VERSION_SUFFIX = COOKED_DIR.name.replace('cooked_data', '').lstrip('_')

sys.path.insert(0, str(Path(__file__).parent))
_extraction = importlib.import_module('prepare_data_cluster_v8')
from fault_names import FAULT_NAMES_EN, slug

preprocess_signals = _extraction.preprocess_signals
engineer_features = _extraction.engineer_features
scale_samples = _extraction.scale_samples
WINDOW_MS = _extraction.PRECURSOR_WINDOW_MS
NORM_WINDOW = 'pretrigger'
RF_REGULATION = 'Rég signal RF hors tolérance'

# Offsets in units of the precursor window (scale_samples(3000, dt_us),
# WINDOW_MS for every file). 0.05 to 0.2 resolve the last segment (0.2);
# the geometric part is walked until the pre-trigger buffer runs out
# (probe_offset() returns None), so censoring comes from the buffer,
# never from the end of the grid.
OFFSET_MULTIPLES = ([0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5]
                    + [2.0 ** (k / 2) for k in range(2, 61)])


def get_signals_and_zero_idx(path):
    from PyPostmortem.utils.PyPostMortem import Read_Signals
    with open(path, 'rb') as f:
        content = f.read()
    parameters, time_arr, df_signals, _, _, _ = Read_Signals(
        content, compute_defauts=False, compute_etats=False, plot_signaux=False, show_header=False
    )
    metadata = {}
    for key, val_dict in parameters.items():
        if isinstance(val_dict, dict) and 'Valeur' in val_dict:
            metadata[key] = val_dict['Valeur']
        else:
            metadata[key] = val_dict
    signals = {col: df_signals[col].values for col in df_signals.columns}
    time_arr = np.asarray(time_arr)
    zero_idx = int(np.argmin(np.abs(time_arr)))
    dt_us = float(np.median(np.diff(time_arr))) if len(time_arr) > 1 else 1.0
    return signals, metadata, zero_idx, dt_us


def probe_offset(signals, metadata, probe_zero_idx, dt_us, feature_cols,
                 norm_window):
    """Recompute the trained feature set with zero_idx shifted to probe_zero_idx."""
    if probe_zero_idx <= 0:
        return None
    processed = preprocess_signals(signals, metadata, probe_zero_idx, dt_us,
                                   norm_window=norm_window)
    features = engineer_features(processed, metadata, probe_zero_idx, dt_us)
    row = {c: features.get(c, np.nan) for c in feature_cols}
    x = np.array([row[c] for c in feature_cols], dtype=float)
    if np.any(np.isnan(x)):
        return None  # window too short at this offset for this file (guarded features absent)
    return x


def probe_event(path, scaler, rf_model, feature_cols,
                norm_window=NORM_WINDOW):
    """Fault probability at each offset until the pre-trigger buffer ends.

    Returns (probes, buffer_ms): probes lists (offset multiple, offset in
    ms, probability); buffer_ms is the file's pre-trigger buffer length.
    """
    signals, metadata, zero_idx, dt_us = get_signals_and_zero_idx(path)
    delta_pre = scale_samples(3000, dt_us)
    probes = []
    for mult in OFFSET_MULTIPLES:
        offset = round(mult * delta_pre)
        x = probe_offset(signals, metadata, zero_idx - offset, dt_us,
                         feature_cols, norm_window)
        if x is None:
            break
        p = rf_model.predict_proba(scaler.transform(x.reshape(1, -1)))[0, 1]
        probes.append((mult, offset * dt_us / 1000.0, float(p)))
    return probes, zero_idx * dt_us / 1000.0


def lead_time(probes):
    """Largest offset (ms) still >= 0.5 before the first drop, and whether
    a drop below 0.5 was observed inside the buffer."""
    last = None
    for _, ms, p in probes:
        if p < 0.5:
            return last, True
        last = ms
    return last, False


def summary_curve(events):
    """Median and quartiles of the probability per offset multiple, over
    the events whose buffer reaches that offset."""
    curve = []
    for k, mult in enumerate(OFFSET_MULTIPLES):
        vals = [e['probes'][k][2] for e in events if len(e['probes']) > k]
        if len(vals) < 5:
            break
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        curve.append({'offset_multiple': float(mult), 'n_events': len(vals),
                      'median': float(med), 'q1': float(q1), 'q3': float(q3),
                      'fraction_ge_0p5': float(np.mean(np.array(vals) >= 0.5))})
    return curve


def step05_model():
    """The trained step 05 RF, its scaler, feature columns and test split."""
    with open(COOKED_DIR / f'step_05_{VERSION_SUFFIX}' / 'precursor_detection.pkl', 'rb') as f:
        precursor = pickle.load(f)
    splits = precursor['data_splits']
    return (precursor['random_forest']['model'], splits['scaler'], splits['feature_cols'],
            splits['idx_test'], splits['y_test'], precursor['random_forest']['predictions'])


def hold_ms(curve):
    """Largest offset (ms) up to which the median score stays >= 0.5."""
    last = None
    for point in curve:
        if point['median'] < 0.5:
            break
        last = point['offset_multiple'] * WINDOW_MS
    return last


def median_rho(events):
    """Median Spearman rho between offset and score, events with >= 5
    probed offsets. A precursor building toward the trip gives a negative
    rho; a constant per-file difference gives rho near zero."""
    rhos = [spearmanr([q[1] for q in e['probes']],
                      [q[2] for q in e['probes']])[0]
            for e in events if len(e['probes']) >= 5]
    rhos = [r for r in rhos if np.isfinite(r)]
    return rhos


def group_summary(events):
    """Curve, hold, trend and censoring of a group of fault events."""
    curve = summary_curve(events)
    rhos = median_rho(events)
    leads = [lead_time(e['probes']) for e in events]
    # An event below 0.5 at offset 0 (a normal event) has no lead time.
    bounded = [lt for lt, dropped in leads if dropped and lt is not None]
    return {
        'n_events': len(events),
        'curve': curve,
        'hold_ms': hold_ms(curve),
        'n_trend': len(rhos),
        'spearman_rho_median': float(np.median(rhos)) if rhos else None,
        'n_censored': len(leads) - len(bounded),
        'lead_time_ms_median_bounded': (float(np.median(bounded))
                                        if bounded else None),
    }


def importance_summary(rf_model, feature_cols, n_top=20):
    """Top features and importance share per family and per signal."""
    imp = pd.Series(rf_model.feature_importances_, index=feature_cols).sort_values(ascending=False)

    def family(c):
        if '_segment_' in c:
            return 'segment_' + c.rsplit('_', 1)[-1]
        return 'window_trend'
    return {
        'top': [{'feature': c, 'importance': float(v)} for c, v in imp.head(n_top).items()],
        'by_family': {k: float(v) for k, v in imp.groupby(family).sum().sort_values(ascending=False).items()},
        'by_signal': {k: float(v) for k, v in imp.groupby(
            lambda c: c.split('_segment_')[0] if '_segment_' in c else c.rsplit('_', 2)[0]
        ).sum().sort_values(ascending=False).head(10).items()},
    }


def ampt_differs(paths):
    """Per event of this dataset, whether the AMPT onset differs from the
    informatic trigger, from the AMPT-onset dataset (matched by path)."""
    ampt_dir = COOKED_DIR.with_name(COOKED_DIR.name + '_ampt')
    with open(ampt_dir / 'processed_file_paths.pkl', 'rb') as f:
        ampt_paths = pickle.load(f)
    with open(ampt_dir / 'features_engineered.pkl', 'rb') as f:
        refined = pickle.load(f)['y_alignment_refined']
    by_path = {str(q): bool(r) for q, r in zip(ampt_paths, refined)}
    return np.array([by_path.get(str(q)) for q in paths], dtype=object)


def test_events():
    """Model, scaler, columns, raw paths, categories and test indices."""
    with open(COOKED_DIR / 'processed_file_paths.pkl', 'rb') as f:
        paths = pickle.load(f)
    with open(COOKED_DIR / 'features_engineered.pkl', 'rb') as f:
        defaut = np.asarray(pickle.load(f)['y_defaut'], dtype=object)
    rf_model, scaler, feature_cols, idx_test, y_test, y_pred = step05_model()
    return {
        'rf_model': rf_model, 'scaler': scaler, 'feature_cols': feature_cols,
        'paths': paths, 'defaut': defaut,
        'fault': idx_test[(y_test == 1) & (y_pred == 1)],
        'normal': idx_test[y_test == 0],
    }


def main():
    ev = test_events()
    paths, defaut = ev['paths'], ev['defaut']
    differs = ampt_differs(paths)

    events = {'fault': [], 'normal': []}
    n_failed = 0
    for g in events:
        for i in ev[g]:
            try:
                probes, buffer_ms = probe_event(
                    paths[i], ev['scaler'], ev['rf_model'],
                    ev['feature_cols'])
            # An unreadable raw file is counted and reported, not fatal.
            except Exception as e:  # noqa: BLE001
                print(f"  FAILED to read {paths[i]}: {e}")
                n_failed += 1
                continue
            events[g].append({'idx': int(i), 'path': str(paths[i]),
                              'probes': probes, 'buffer_ms': buffer_ms})

    faults = [e for e in events['fault']
              if e['probes'] and e['probes'][0][2] >= 0.5]
    overall = group_summary(faults)
    by_category = {cat: group_summary([e for e in faults
                                       if defaut[e['idx']] == cat])
                   for cat in sorted({defaut[e['idx']] for e in faults})}
    rf_regulation = {
        name: group_summary([e for e in faults
                             if defaut[e['idx']] == RF_REGULATION
                             and differs[e['idx']] is flag])
        for name, flag in (('ampt_differs', True), ('ampt_same', False))}
    normal_fp = [np.mean([q[2] >= 0.5 for q in e['probes']])
                 for e in events['normal'] if e['probes']]
    buffers = np.array([e['buffer_ms'] for e in faults])

    metrics = {
        'n_events_total': {'value': overall['n_events'], 'fmt': None,
                           'label': 'True-positive fault events evaluated'},
        'n_censored': {'value': overall['n_censored'], 'fmt': None,
                       'label': 'Fault events still >= 0.5 at the start '
                                'of their pre-trigger buffer'},
        'buffer_ms_median': {'value': float(np.median(buffers)),
                             'fmt': '.0f',
                             'label': 'Median pre-trigger buffer of the '
                                      'evaluated fault events (ms)'},
        'n_normal_total': {'value': len(normal_fp), 'fmt': None,
                           'label': 'Normal control events evaluated'},
        'normal_fraction_offsets_ge_0p5_mean': {
            'value': float(np.mean(normal_fp)), 'fmt': '.1%',
            'label': 'Normal events: mean fraction of probed offsets '
                     'scored >= 0.5'},
        'fault_spearman_rho_median': {
            'value': overall['spearman_rho_median'], 'fmt': '.2f',
            'label': 'Median Spearman rho, offset vs fault probability'},
        'n_failed_reads': {'value': n_failed, 'fmt': None,
                           'label': 'Raw files that failed to read'},
    }
    groups = {slug(c): (FAULT_NAMES_EN[c], g) for c, g in by_category.items()}
    groups.update({f'{slug(RF_REGULATION)}_{k}': (
        f'{FAULT_NAMES_EN[RF_REGULATION]}, {k.replace("_", " ")}', g)
        for k, g in rf_regulation.items()})
    for key_prefix, (name, g) in groups.items():
        for key, fmt, label in (
                ('n_events', None, 'events'),
                ('hold_ms', '.1f', 'median score >= 0.5 up to (ms)'),
                ('spearman_rho_median', '.2f', 'median Spearman rho')):
            if g[key] is not None:
                metrics[f'{key_prefix}_{key}'] = {
                    'value': g[key], 'fmt': fmt,
                    'label': f'{name}: {label}'}
    for k, v in metrics.items():
        print(f"{k}: {v['value']}")

    phase = '05_precursor_lead_time'
    save_manifest(
        phase=phase,
        metrics=metrics,
        pipeline_run={
            'dataset_version': VERSION_SUFFIX.upper(),
            'dataset_path': str(COOKED_DIR / 'features_engineered.pkl'),
            'script': 'pipeline/00_scripts/investigate_precursor_lead_time.py',
        },
        meta={
            'method': __doc__.strip(),
            'offset_multiples': OFFSET_MULTIPLES,
            'window_ms': WINDOW_MS,
            'importance': importance_summary(ev['rf_model'],
                                             ev['feature_cols']),
            'overall': overall,
            'by_category': by_category,
            'rf_regulation_by_ampt_onset': rf_regulation,
            'normal_curve': summary_curve(events['normal']),
            'caveat': (
                'Offsets are measured from the acquisition trigger '
                '(zero_idx), which can lag the physical onset.'),
        },
    )
    print(f"\nSaved manifest: {phase}.yaml")


if __name__ == '__main__':
    main()
