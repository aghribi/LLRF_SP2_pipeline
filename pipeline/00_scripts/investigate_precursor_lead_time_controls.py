#!/usr/bin/env python3
"""
Matched normalization window, control for the precursor lead-time probe.

Same fault and normal test events as investigate_precursor_lead_time.py.
At each offset the trigger stays at the true zero_idx and the record start
is cut by the same offset, so the pre-trigger normalization reference has
the length it has at that offset in the probe while the feature window
stays at the trigger. A score drift reproduced here comes from the
reference length, not from moving the window away from the trip.
"""
import importlib
import sys
from pathlib import Path

import numpy as np

# Sibling script and repo root on the path, as in the probe itself.
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
probe = importlib.import_module('investigate_precursor_lead_time')
save_manifest = importlib.import_module(
    'utilities.reporting.manifest').save_manifest


def truncated_probes(path, scaler, rf_model, feature_cols):
    """Fault probability with the trigger fixed and the record start cut
    by each offset of the probe grid, until the reference runs out."""
    signals, metadata, zero_idx, dt_us = probe.get_signals_and_zero_idx(path)
    delta_pre = probe.scale_samples(3000, dt_us)
    probes = []
    for mult in probe.OFFSET_MULTIPLES:
        offset = round(mult * delta_pre)
        cut = {k: np.asarray(v)[offset:] for k, v in signals.items()}
        x = probe.probe_offset(cut, metadata, zero_idx - offset, dt_us,
                               feature_cols, probe.NORM_WINDOW)
        if x is None:
            break
        p = rf_model.predict_proba(scaler.transform(x.reshape(1, -1)))[0, 1]
        probes.append((mult, offset * dt_us / 1000.0, float(p)))
    return probes


def main():
    ev = probe.test_events()
    paths = ev['paths']
    events = {'fault': [], 'normal': []}
    n_failed = 0
    for g in events:
        for i in ev[g]:
            try:
                probes = truncated_probes(paths[i], ev['scaler'],
                                          ev['rf_model'], ev['feature_cols'])
            # An unreadable raw file is counted, not fatal.
            except Exception as e:  # noqa: BLE001
                print(f"  FAILED {paths[i]}: {e}")
                n_failed += 1
                continue
            events[g].append({'idx': int(i), 'probes': probes})
    faults = [e for e in events['fault']
              if e['probes'] and e['probes'][0][2] >= 0.5]
    summary = {'fault': probe.group_summary(faults),
               'normal': probe.group_summary(events['normal'])}

    metrics = {'n_failed_reads': {'value': n_failed, 'fmt': None,
                                  'label': 'Raw files that failed to read'}}
    for g, s in summary.items():
        metrics[f'{g}_n_events'] = {
            'value': s['n_events'], 'fmt': None,
            'label': f'{g.capitalize()} events, matched-window arm'}
        if s['spearman_rho_median'] is not None:
            metrics[f'{g}_spearman_rho_median'] = {
                'value': s['spearman_rho_median'], 'fmt': '.2f',
                'label': f'Median Spearman rho, {g} events, '
                         'matched-window arm'}
        curve = s['curve']
        for k, tag in ((0, 'offset0'), (len(curve) - 1, 'offset_last')):
            if curve:
                metrics[f'{g}_median_{tag}'] = {
                    'value': curve[k]['median'], 'fmt': '.2f',
                    'label': f'Median score, {g} events, matched-window '
                             f'arm, offset {curve[k]["offset_multiple"]:.3g}'
                             ' windows'}
    for k, v in metrics.items():
        print(f"{k}: {v['value']}")

    phase = '05_precursor_lead_time_controls'
    save_manifest(
        phase=phase,
        metrics=metrics,
        pipeline_run={
            'dataset_version': probe.VERSION_SUFFIX.upper(),
            'dataset_path': str(probe.COOKED_DIR / 'features_engineered.pkl'),
            'script': ('pipeline/00_scripts/'
                       'investigate_precursor_lead_time_controls.py'),
        },
        meta={
            'method': __doc__.strip(),
            'offset_multiples': probe.OFFSET_MULTIPLES,
            'window_ms': probe.WINDOW_MS,
            'matched_window': summary,
        },
    )
    print(f"\nSaved manifest: {phase}.yaml")


if __name__ == '__main__':
    main()
