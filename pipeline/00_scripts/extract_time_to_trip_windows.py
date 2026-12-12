#!/usr/bin/env python3
"""Pre-onset windows with their time to onset, stage 1 of L-D1 and L-D1c.

Designs: anomalies_llrf_local/LLRF_SP2_design_L_D1_time_to_trip_20261207.md
(approved 2026-12-07), and for --reference local
LLRF_SP2_design_L_D1c_local_reference_20261208.md (approved 2026-12-08).

Every fault and normal event of the dataset. Onset: the earlier of the
informatic trigger and the AMPT-refined onset. Per event, one window
ending at the onset and 5 windows ending t before it, t log-uniform in
[window, buffer - settling - reference - window], default_rng(event).
Signals are z-scored with a fixed reference, the 100 ms after the
high-pass filter has settled, the same for all windows of the event.
Two arms: high-pass from the steady state of the first sample
('filtered'), no high-pass ('unfiltered'). Features: the step 05
columns (true_precursor_columns), recomputed on each window.

--reference local (L-D1c, design of 2026-12-08): each window is
z-scored with the 100 ms ending at its start instead; same events,
onsets, windows and t. It also writes, per window and channel, the
ratio of the local to the fixed reference std (filtered or raw,
before z-scoring).

--chunk i --n-chunks n writes part i; --merge joins the parts and
writes the manifest (L_D1_windows, or L_D1c_windows).
"""
import argparse
import importlib
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as sp_signal

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
probe = importlib.import_module('investigate_precursor_lead_time')
from leakage_safe_features import true_precursor_columns  # noqa: E402

from utilities.reporting.manifest import save_manifest  # noqa: E402

REFERENCE_MS = 100.0
N_DRAWS = 5
ARMS = {'filtered': 'steady', 'unfiltered': None}
REFERENCES = {
    'fixed': {'out': f'd1_windows_{probe.VERSION_SUFFIX}',
              'table': 'd1_windows', 'phase': 'L_D1_windows'},
    'local': {'out': f'd1c_windows_{probe.VERSION_SUFFIX}',
              'table': 'd1c_windows', 'phase': 'L_D1c_windows'},
}
STRATA_MS = ((0, 34), (34, 100), (100, 300), (300, np.inf))
# Descriptive cut for the reference std ratio, not a decision rule.
RATIO_HIGH = 2.0
BOOKKEEPING = ['event', 'is_fault', 'category', 'cavity', 'dt_us',
               'buffer_ms', 'onset_lag_ms', 'ampt_fallback', 'settle_ms',
               'arm', 'kind', 't_ms', 'y', 'position_ms', 't_lo_ms',
               't_hi_ms', 'window_samples']


def out_dir(reference):
    """Store folder of one reference."""
    return Path(probe.LLRF_STORE) / REFERENCES[reference]['out']


def settle_samples(tol=1e-3):
    """Samples until the high-pass impulse response stays below tol of
    its peak; the filter is defined on the normalized frequency, so the
    count holds for every dt."""
    sos = sp_signal.butter(4, 0.01, 'highpass', output='sos')
    h = np.abs(sp_signal.sosfilt(sos, np.r_[1.0, np.zeros(99999)]))
    return int(np.nonzero(h >= tol * h.max())[0][-1]) + 1


def events():
    """Indices, paths, category, cavity of the fault and normal events."""
    cooked = probe.COOKED_DIR
    with open(cooked / 'processed_file_paths.pkl', 'rb') as f:
        paths = pickle.load(f)
    with open(cooked / 'features_engineered.pkl', 'rb') as f:
        data = pickle.load(f)
    defaut = np.asarray(data['y_defaut'], dtype=object)
    is_fault = np.asarray(data['y_multilabel']).sum(axis=1) > 0
    keep = is_fault | (defaut == 'Normal')
    cavity = np.array([m['DBNAME'] for m in data['metadata']])
    return [(int(i), paths[i], bool(is_fault[i]), defaut[i], cavity[i])
            for i in np.nonzero(keep)[0]]


def current_onset(signals, metadata, zero_idx):
    """Onset of D1 and D1c: the earlier of the trigger and the
    AMPT-refined onset; also the AMPT index and whether its refinement
    fell back to the trigger."""
    ampt = float(metadata.get('AMPT', 0) or 0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        ampt_idx, _ = probe._extraction.refine_trigger_index(
            signals.get('Ucav'), zero_idx, ampt, 'ampt')
    fallback = any('AMPT refinement failed' in str(c.message)
                   for c in caught)
    return min(zero_idx, ampt_idx), ampt_idx, fallback


def event_rows(event, path, is_fault, category, cavity, n_settle,
               reference):
    """Rows of one event and the reference-std ratios of its windows
    (local reference only); empty lists with the reason if excluded."""
    signals, metadata, zero_idx, dt_us = probe.get_signals_and_zero_idx(
        path)
    onset, ampt_idx, fallback = current_onset(signals, metadata, zero_idx)
    w = probe.scale_samples(3000, dt_us)
    n_ref = round(REFERENCE_MS * 1000 / dt_us)
    ref = (n_settle, n_settle + n_ref)
    if onset - w < ref[1]:
        return [], [], 'buffer shorter than settling, reference and window'
    ms = dt_us / 1000
    ends = [onset]
    t_max = (onset - ref[1] - w) * ms
    if t_max >= w * ms:
        rng = np.random.default_rng(event)
        t = np.exp(rng.uniform(np.log(w * ms), np.log(t_max), N_DRAWS))
        ends += [onset - round(x / ms) for x in t]
    rows, ratios = [], []
    for arm, highpass in ARMS.items():
        for k, end in enumerate(ends):
            norm = ref
            if reference == 'local':
                norm = (end - w - n_ref, end - w)
                assert norm[0] >= n_settle, (event, end)
            proc = probe.preprocess_signals(signals, metadata, end, dt_us,
                                            norm_window=norm,
                                            highpass=highpass)
            feats = probe.engineer_features(proc, metadata, end, dt_us)
            t_ms = (onset - end) * ms
            if reference == 'local':
                for ch, x in proc['signals_unscaled'].items():
                    s_fix = np.std(x[ref[0]:ref[1]])
                    ratios.append({
                        'event': event, 'is_fault': is_fault, 'arm': arm,
                        'kind': 'onset' if k == 0 else 'criterion',
                        't_ms': t_ms, 'channel': ch,
                        'ratio': (np.std(x[norm[0]:norm[1]]) / s_fix
                                  if s_fix > 0 else np.nan)})
            rows.append({
                'event': event, 'is_fault': is_fault,
                'category': category, 'cavity': cavity, 'dt_us': dt_us,
                'buffer_ms': onset * ms,
                'onset_lag_ms': (ampt_idx - zero_idx) * ms,
                'ampt_fallback': fallback,
                'settle_ms': n_settle * ms, 'arm': arm,
                'kind': 'onset' if k == 0 else 'criterion',
                't_ms': t_ms, 'y': float(np.log10(t_ms + 1)),
                'position_ms': (end - ref[1]) * ms,
                't_lo_ms': w * ms, 't_hi_ms': t_max,
                'window_samples': w,
                **{c: feats[c] for c in true_precursor_columns(list(feats))}})
    reason = None if len(ends) > 1 else 'no room for a criterion window'
    return rows, ratios, reason


def extract(chunk, n_chunks, smoke, reference):
    """Rows of one chunk of events, written as a Parquet part."""
    ev = events()
    if smoke:
        faults = [e for e in ev if e[2]][:10]
        ev = faults + [e for e in ev if not e[2]][:10]
    ev = ev[chunk::n_chunks]
    n_settle = settle_samples()
    rows, ratios, excluded = [], [], []
    for e in ev:
        try:
            r, q, reason = event_rows(*e, n_settle, reference)
        # An unreadable raw file is counted, not fatal.
        except Exception as err:  # noqa: BLE001
            r, q, reason = [], [], f'read failed: {err}'
        rows += r
        ratios += q
        if reason:
            excluded.append({'event': e[0], 'category': e[3],
                             'reason': reason})
    out = out_dir(reference)
    out.mkdir(parents=True, exist_ok=True)
    tag = 'smoke' if smoke else f'{chunk:03d}'
    pd.DataFrame(rows).to_parquet(out / f'part_{tag}.parquet')
    pd.DataFrame(excluded, columns=['event', 'category', 'reason']) \
        .to_parquet(out / f'excluded_{tag}.parquet')
    if reference == 'local':
        pd.DataFrame(ratios).to_parquet(out / f'refstd_{tag}.parquet')
    print(f'{len(ev)} events, {len(rows)} rows, {len(excluded)} with '
          f'an exclusion, settling {n_settle} samples', flush=True)


def ratio_summary(out, pat):
    """Local / fixed reference std per arm, window kind, population and
    t stratum: per channel, the median and the share of windows above
    RATIO_HIGH; over the analog channels, quantiles of the largest
    ratio per window. A fault under way inside the local reference
    raises the ratio and shrinks the window z-scores."""
    q = pd.concat([pd.read_parquet(p)
                   for p in sorted(out.glob(f'refstd_{pat}.parquet'))],
                  ignore_index=True)
    q['stratum'] = pd.cut(q.t_ms, [lo for lo, _ in STRATA_MS] + [np.inf],
                          right=False, labels=[str(lo) for lo, _ in
                                               STRATA_MS])
    q['population'] = np.where(q.is_fault, 'fault', 'normal')
    by = ['arm', 'kind', 'population', 'stratum']
    per_channel = q.groupby(by + ['channel'], observed=True).ratio.agg(
        median='median', share_high=lambda r: (r > RATIO_HIGH).mean())
    analog = q[~q.channel.str.endswith(' binary')]
    window_max = analog.groupby(by + ['event', 't_ms'],
                                observed=True).ratio.max()
    summary = {}
    for key, g in per_channel.groupby(level=by):
        summary['/'.join(map(str, key))] = {
            'per_channel': g.droplevel(by).round(4).to_dict('index'),
            'analog_max_quantiles': {
                str(p): round(float(v), 4) for p, v in
                window_max.loc[key].quantile([0.5, 0.95, 0.99]).items()}}
    return summary


def merge(smoke, reference):
    """Join the parts, check the columns, write the manifest."""
    out = out_dir(reference)
    pat = 'smoke' if smoke else '[0-9]*'
    df = pd.concat([pd.read_parquet(p)
                    for p in sorted(out.glob(f'part_{pat}.parquet'))],
                   ignore_index=True)
    ex = pd.concat([pd.read_parquet(p)
                    for p in sorted(out.glob(f'excluded_{pat}.parquet'))],
                   ignore_index=True)
    features = [c for c in df.columns if c not in BOOKKEEPING]
    if set(features) & set(BOOKKEEPING):
        sys.exit('bookkeeping column among the features')
    table = REFERENCES[reference]['table']
    if reference == 'local' and not smoke:
        key = ['event', 'arm', 'kind', 't_ms']
        fixed = pd.read_parquet(out_dir('fixed') / 'd1_windows.parquet',
                                columns=key)
        if not df[key].reset_index(drop=True).equals(fixed):
            sys.exit('rows differ from the fixed-reference table')
    name = f'{table}_smoke.parquet' if smoke else f'{table}.parquet'
    df.attrs = {'units': 't_ms, buffer_ms, onset_lag_ms, settle_ms, '
                         'position_ms, t_lo_ms, t_hi_ms (range of the '
                         'criterion draws): ms; dt_us: us; '
                         'window_samples: samples; y: log10(t_ms + 1)',
                'dataset': probe.VERSION_SUFFIX,
                'reference': reference,
                'design': ('LLRF_SP2_design_L_D1_time_to_trip_20261207.md'
                           if reference == 'fixed' else
                           'LLRF_SP2_design_L_D1c_local_reference_'
                           '20261208.md')}
    df.to_parquet(out / name)
    faults = df[df.is_fault & (df.arm == 'filtered')]
    per_event = faults.groupby('event').first()
    lag = df.groupby('event').onset_lag_ms.first()
    metrics = {
        'n_rows': {'value': len(df), 'fmt': 'd', 'label': 'Window rows'},
        'n_features': {'value': len(features), 'fmt': 'd',
                       'label': 'Feature columns per row'},
        'n_fault_events': {'value': int(df[df.is_fault].event.nunique()),
                           'fmt': 'd', 'label': 'Fault events kept'},
        'n_normal_events': {'value': int(df[~df.is_fault].event.nunique()),
                            'fmt': 'd', 'label': 'Normal events kept'},
        'n_excluded': {'value': len(ex), 'fmt': 'd',
                       'label': 'Events excluded or without a criterion '
                                'window'},
        'n_onset_ampt_earlier': {'value': int((lag < 0).sum()), 'fmt': 'd',
                                 'label': 'Events with the AMPT onset '
                                          'before the trigger'},
        'n_onset_ampt_later': {'value': int((lag > 0).sum()), 'fmt': 'd',
                               'label': 'Events with the AMPT onset after '
                                        'the trigger'},
        'settle_ms_max': {'value': float(df.settle_ms.max()), 'fmt': '.1f',
                          'label': 'High-pass settling time, largest dt '
                                   '(ms)'},
        'n_nan_cells': {'value': int(df[features].isna().sum().sum()),
                        'fmt': 'd', 'label': 'Feature cells that are NaN'},
        'n_ampt_fallback': {
            'value': int(df.groupby('event').ampt_fallback.first().sum()),
            'fmt': 'd', 'label': 'Events whose AMPT refinement failed '
                                 '(trigger kept)'},
    }
    lag_by_pop = (df.groupby('event')[['is_fault', 'onset_lag_ms']].first()
                  .assign(moved=lambda e: e.onset_lag_ms != 0)
                  .groupby('is_fault').moved.agg(['sum', 'count']))
    meta = {
        'method': __doc__.strip(),
        'feature_columns': features,
        'bookkeeping_columns': BOOKKEEPING,
        'events_per_category': per_event.category.value_counts().to_dict(),
        'excluded_per_reason': ex.groupby(['category', 'reason']).size()
        .rename('n').reset_index().to_dict('records'),
        'onset_lag_ms_quantiles': {
            str(q): float(v) for q, v in
            lag[lag != 0].quantile([0, 0.05, 0.5, 0.95, 1]).items()}
        if (lag != 0).any() else {},
        'settle_ms_per_dt_us': df.groupby('dt_us').settle_ms.first()
        .to_dict(),
        'onset_moved_by_ampt': {
            ('fault' if f else 'normal'): {
                'n_moved': int(r['sum']), 'n_events': int(r['count'])}
            for f, r in lag_by_pop.iterrows()},
        'output': str(out / name),
    }
    if reference == 'local':
        meta['refstd_ratio'] = ratio_summary(out, pat)
        meta['refstd_ratio_high'] = RATIO_HIGH
    print(metrics, meta['events_per_category'], sep='\n')
    if smoke:
        return
    save_manifest(
        phase=REFERENCES[reference]['phase'], metrics=metrics,
        pipeline_run={'dataset_version': probe.VERSION_SUFFIX.upper(),
                      'dataset_path': str(probe.COOKED_DIR),
                      'script': f'pipeline/00_scripts/{Path(__file__).name}'},
        meta=meta)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--chunk', type=int, default=0)
    ap.add_argument('--n-chunks', type=int, default=1)
    ap.add_argument('--merge', action='store_true')
    ap.add_argument('--smoke', action='store_true',
                    help='10 fault and 10 normal events, no manifest')
    ap.add_argument('--reference', choices=REFERENCES, default='fixed',
                    help='z-score reference: 100 ms after filter '
                         'settling (fixed) or before each window (local)')
    args = ap.parse_args()
    if args.merge:
        merge(args.smoke, args.reference)
    else:
        extract(args.chunk, args.n_chunks, args.smoke, args.reference)


if __name__ == '__main__':
    main()
