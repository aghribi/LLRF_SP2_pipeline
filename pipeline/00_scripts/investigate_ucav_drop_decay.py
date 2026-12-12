#!/usr/bin/env python3
"""
Ucav field drop of the cavity quench/breakdown events and free decays
after RF drive off, from the raw post-mortem traces.

Rules fixed before the first run (anomalies_llrf_local/reviews/
quench_vote_20261203.md, Design b and c):

Quench drop (manifest 09c_quench_drop), cavity quench/breakdown events:
steepest dUcav/dt over the whole record, relative to the median
pre-trigger Ucav. One-sample collapse: one sample interval loses at
least 50 % of the pre-trigger field (|relative drop| x dt >= 0.5);
counts at 25 % and 75 % and 2-means on log|drop| as sensitivity. A Ucr
and A Uamp change across the steepest drop (median of the 5 samples
after minus the 5 before, dB) are descriptive.

Free decay (manifest free_decay_ql), every event: drive off at the
first sample where A Uamp (forward) is at least 20 dB below its
pre-trigger median; fit_exponential_decay() on |Ucav| from the next
sample over the extraction decay window (5.68 ms). Accepted: fit
converged, R^2 >= 0.99, sigma_tau / tau <= 5 %. Q_L = pi f0 tau, tau
the field amplitude decay time. The thresholds are choices; the
sensitivity grid reports 10 and 30 dB and R^2 0.98 and 0.995.

Second instrument (Design d): after the cut the reflected wave is the
field emitted through the coupler, so A Ucr (dBm) falls on a straight
line of slope -20 / (ln 10 tau). One point per A Ucr update (the
channel holds each value 22 samples), from 0.5 ms after the cut to the
end of the window; accepted with at least 10 updates, R^2 >= 0.99 and
a negative slope. Agreement: median tau_ucr / tau within 1 +- 0.02,
every cavity with at least 5 pairs within 1 +- 0.05.
"""
import importlib
import json
import os
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

warnings.filterwarnings('ignore')

LLRF_PROGRAMMES = os.environ['LLRF_PROGRAMMES']
sys.path.insert(0, f'{LLRF_PROGRAMMES}/PyPostMortem/src')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).parent))
from utilities.reporting.manifest import save_manifest  # noqa: E402

probe = importlib.import_module('investigate_precursor_lead_time')
_extraction = importlib.import_module('prepare_data_cluster_v8')
fit_exponential_decay = _extraction.fit_exponential_decay
scale_samples = _extraction.scale_samples

COOKED_DIR = probe.COOKED_DIR
QUENCH = 'Claquage ou quench cavité'
# SPIRAL2 cavity frequency, heat-load thesis fork
# (LLRF_HEATLOAD_FORK, exemple.ipynb).
F0_HZ = 88.05e6
DECAY_WINDOW_REF = 500  # extraction decay window, reference samples
COLLAPSE_FRACTIONS = (0.25, 0.5, 0.75)
STEP_SAMPLES = 5
DRIVE_OFF_DB = (10.0, 20.0, 30.0)
R2_MIN = (0.98, 0.99, 0.995)
SIGMA_REL_MAX = 0.05
UCR_SKIP_MS = 0.5  # A Ucr lags Ucav: pre-cut values up to 0.33 ms after
UCR_MIN_UPDATES = 10
UCR_R2_MIN = 0.99
RATIO_TOL_ALL = 0.02
RATIO_TOL_CAVITY = 0.05
MIN_PAIRS_CAVITY = 5


def cavity(path):
    """Cavity name: the folder holding the post-mortem file."""
    return Path(path).parent.name


def step_db(x, k):
    """Median of the samples after k minus the samples up to k (dB)."""
    if x is None or k < STEP_SAMPLES or k + 1 + STEP_SAMPLES > len(x):
        return np.nan
    return float(np.median(x[k + 1:k + 1 + STEP_SAMPLES])
                 - np.median(x[k + 1 - STEP_SAMPLES:k + 1]))


def drop_event(signals, zero_idx, dt_us):
    """Steepest Ucav drop of one record."""
    u = np.asarray(signals['Ucav'], dtype=float)
    d = np.diff(u)
    k = int(np.argmin(d))
    pre = float(np.median(u[:zero_idx])) if zero_idx > 0 else np.nan
    return {
        'pre_ucav': pre,
        'drop_fraction': -d[k] / pre,
        'rel_drop_per_s': d[k] / pre / (dt_us * 1e-6),
        'abs_drop_per_s': d[k] / (dt_us * 1e-6),
        't_steepest_ms': (k - zero_idx) * dt_us * 1e-3,
        'ucr_step_db': step_db(signals.get('A Ucr_dbm'), k),
        'uamp_step_db': step_db(signals.get('A Uamp'), k),
    }


def ucr_decay(ucr_db, k, n, dt_us):
    """tau from the slope of A Ucr (dBm) after the cut at sample k."""
    if ucr_db is None:
        return {}
    k0 = k + round(UCR_SKIP_MS * 1e3 / dt_us)
    x = np.asarray(ucr_db[k0:k + n], dtype=float)
    first = np.flatnonzero(np.r_[True, np.diff(x) != 0])
    if len(first) < UCR_MIN_UPDATES:
        return {}
    t, y = first * dt_us * 1e-6, x[first]
    slope, icpt = np.polyfit(t, y, 1)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = (1 - np.sum((y - (slope * t + icpt)) ** 2) / ss_tot
          if ss_tot > 0 else 0.0)
    return {'tau_ucr': (-20 / (np.log(10) * slope) if slope < 0
                        else np.nan),
            'r2_ucr': r2, 'n_ucr': len(first)}


def free_decays(signals, zero_idx, dt_us):
    """One fit per drive-off threshold: tau, its sigma and R^2."""
    u = np.abs(np.asarray(signals['Ucav'], dtype=float))
    amp = signals.get('A Uamp')
    n = scale_samples(DECAY_WINDOW_REF, dt_us)
    out = {}
    if amp is None or zero_idx < 1:
        return out
    amp = np.asarray(amp, dtype=float)
    ref = np.median(amp[:zero_idx])
    for db in DRIVE_OFF_DB:
        off = np.flatnonzero(amp < ref - db)
        if not len(off) or off[0] + 1 + n > len(u):
            continue
        k = off[0] + 1
        fit = fit_exponential_decay(u[k:k + n], 1e6 / dt_us)
        if fit is not None:
            out[db] = {'t_off_ms': (k - 1 - zero_idx) * dt_us * 1e-3,
                       **fit,
                       **ucr_decay(signals.get('A Ucr_dbm'), k, n, dt_us)}
    return out


def read(path):
    signals, _, zero_idx, dt_us = probe.get_signals_and_zero_idx(path)
    # A Ucr in dBm, as in the extraction (to_physical_units).
    if 'A Ucr' in signals:
        signals['A Ucr_dbm'] = _extraction.to_physical_units(
            {'A Ucr': signals['A Ucr']})['A Ucr']
    return signals, zero_idx, dt_us


def quench_manifest(rows):
    q = pd.DataFrame(rows)
    metrics = {'n_events': {'value': len(q), 'fmt': None,
                            'label': 'Cavity quench/breakdown events'}}
    for f in COLLAPSE_FRACTIONS:
        key = f'n_collapse_{int(f * 100)}pct'
        metrics[key] = {
            'value': int((q.drop_fraction >= f).sum()), 'fmt': None,
            'label': f'Events losing >= {f:.0%} of the pre-trigger field '
                     'in one sample'}
    collapse = q.drop_fraction >= 0.5
    for key, col in (('relative', 'rel_drop_per_s'),
                     ('absolute', 'abs_drop_per_s')):
        lx = np.log10(np.abs(q[col].to_numpy())).reshape(-1, 1)
        g = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(lx)
        fast = g == g[np.argmin(q[col].to_numpy())]
        metrics[f'n_fast_2means_{key}'] = {
            'value': int(fast.sum()), 'fmt': None,
            'label': f'Fast group size, 2-means on log10 |{key} drop|'}
    for name, m in (('collapse', collapse), ('decay', ~collapse)):
        for c in ('ucr_step_db', 'uamp_step_db'):
            metrics[f'{name}_{c}_median'] = {
                'value': float(np.nanmedian(q.loc[m, c])), 'fmt': '.1f',
                'label': f'{name} events: median {c} across the steepest '
                         'drop (dB)'}
    per_cavity = (q.assign(collapse=collapse).groupby('cavity')
                  .collapse.agg(['size', 'sum']))
    metrics['n_cavities'] = {'value': len(per_cavity), 'fmt': None,
                             'label': 'Cavities with quench events'}
    metrics['max_events_one_cavity'] = {
        'value': int(per_cavity['size'].max()), 'fmt': None,
        'label': 'Largest number of quench events on one cavity'}
    return metrics, {
        'per_cavity': {k: {'n': int(v['size']), 'n_collapse': int(v['sum'])}
                       for k, v in per_cavity.iterrows()},
        'events': json.loads(q.drop(columns='path').to_json(
            orient='records', double_precision=6))}


def ql_manifest(fits):
    f = pd.DataFrame(fits)
    metrics = {'n_events': {'value': int(f.event.nunique()), 'fmt': None,
                            'label': 'Events read'}}
    grid = {}
    for db in DRIVE_OFF_DB:
        for r2 in R2_MIN:
            ok = f[(f.db == db) & (f.r2 >= r2)
                   & (f.tau_sigma / f.tau <= SIGMA_REL_MAX)]
            grid[f'{db:g}dB_r2_{r2:g}'] = {
                'n': len(ok), 'n_cavities': int(ok.cavity.nunique()),
                'ql_median': float(ok.ql.median()) if len(ok) else None}
    ok = f[(f.db == 20.0) & (f.r2 >= 0.99)
           & (f.tau_sigma / f.tau <= SIGMA_REL_MAX)]
    metrics['n_drive_off'] = {
        'value': int(f.loc[f.db == 20.0, 'event'].nunique()), 'fmt': None,
        'label': 'Events with A Uamp >= 20 dB below pre-trigger and a '
                 'converged fit'}
    metrics['n_accepted'] = {'value': len(ok), 'fmt': None,
                             'label': 'Accepted free decays'}
    metrics['n_cavities'] = {'value': int(ok.cavity.nunique()), 'fmt': None,
                             'label': 'Cavities with an accepted decay'}
    per_cavity = {}
    for cav, g in ok.groupby('cavity'):
        q1, q2, q3 = np.percentile(g.ql, (25, 50, 75))
        per_cavity[cav] = {'n': len(g), 'ql_median': float(q2),
                           'ql_q1': float(q1), 'ql_q3': float(q3),
                           'tau_ms_median': float(g.tau.median() * 1e3)}
    if len(ok):
        metrics['ql_median_all'] = {
            'value': float(ok.ql.median()), 'fmt': '.3g',
            'label': 'Median Q_L over accepted free decays'}
    metrics.update(ucr_metrics(ok, per_cavity))
    return metrics, {'f0_hz': F0_HZ, 'per_cavity': per_cavity,
                     'sensitivity': grid}


def ucr_metrics(ok, per_cavity):
    """Second instrument: A Ucr tau against Ucav tau (Design d)."""
    if 'tau_ucr' not in ok:
        return {}
    pair = ok[(ok.n_ucr >= UCR_MIN_UPDATES) & (ok.r2_ucr >= UCR_R2_MIN)
              & np.isfinite(ok.tau_ucr)]
    ratio = pair.tau_ucr / pair.tau
    q1, q2, q3 = (np.percentile(ratio, (25, 50, 75)) if len(pair)
                  else (np.nan,) * 3)
    n_tested = n_within = 0
    for cav, g in pair.assign(ratio=ratio).groupby('cavity'):
        r = float(g.ratio.median())
        per_cavity[cav].update({
            'n_ucr': len(g), 'ratio_ucr_median': r,
            'ql_ucr_median': float(np.pi * F0_HZ * g.tau_ucr.median())})
        if len(g) >= MIN_PAIRS_CAVITY:
            n_tested += 1
            n_within += abs(r - 1) <= RATIO_TOL_CAVITY
    agree = (abs(q2 - 1) <= RATIO_TOL_ALL and n_tested > 0
             and n_within == n_tested)
    return {
        'n_ucr_paired': {'value': len(pair), 'fmt': None,
                         'label': 'Accepted decays with an accepted A Ucr '
                                  'slope'},
        'ratio_ucr_median': {'value': float(q2), 'fmt': '.3f',
                             'label': 'Median tau_ucr / tau_ucav'},
        'ratio_ucr_q1': {'value': float(q1), 'fmt': '.3f',
                         'label': 'First quartile of tau_ucr / tau_ucav'},
        'ratio_ucr_q3': {'value': float(q3), 'fmt': '.3f',
                         'label': 'Third quartile of tau_ucr / tau_ucav'},
        'n_cavities_ucr_tested': {
            'value': n_tested, 'fmt': None,
            'label': f'Cavities with at least {MIN_PAIRS_CAVITY} pairs'},
        'n_cavities_ucr_within': {
            'value': int(n_within), 'fmt': None,
            'label': 'Of those, median ratio within '
                     f'1 +- {RATIO_TOL_CAVITY}'},
        'ucr_agreement': {'value': bool(agree), 'fmt': None,
                          'label': 'Agreement criterion of Design d met'},
    }


def main():
    with open(COOKED_DIR / 'processed_file_paths.pkl', 'rb') as f:
        paths = [str(p) for p in pickle.load(f)]
    with open(COOKED_DIR / 'features_engineered.pkl', 'rb') as f:
        defaut = np.asarray(pickle.load(f)['y_defaut'], dtype=object)

    quench, fits, n_failed = [], [], 0
    for i, path in enumerate(paths):
        try:
            signals, zero_idx, dt_us = read(path)
        # An unreadable raw file is counted and reported, not fatal.
        except Exception as e:  # noqa: BLE001
            print(f'  FAILED to read {path}: {e}')
            n_failed += 1
            continue
        if defaut[i] == QUENCH:
            quench.append({'event': i, 'path': path, 'cavity': cavity(path),
                           'dt_us': dt_us,
                           **drop_event(signals, zero_idx, dt_us)})
        for db, fit in free_decays(signals, zero_idx, dt_us).items():
            fits.append({'event': i, 'cavity': cavity(path),
                         'category': defaut[i], 'db': db,
                         'ql': np.pi * F0_HZ * fit['tau'], **fit})
    print(f'read {len(paths) - n_failed} of {len(paths)} files')

    run = {'dataset_version': probe.VERSION_SUFFIX.upper(),
           'dataset_path': str(COOKED_DIR / 'features_engineered.pkl'),
           'script': 'pipeline/00_scripts/investigate_ucav_drop_decay.py'}
    for phase, (metrics, meta) in (
            ('09c_quench_drop', quench_manifest(quench)),
            ('free_decay_ql', ql_manifest(fits))):
        for k, v in metrics.items():
            print(f"{phase} {k}: {v['value']}")
        save_manifest(phase=phase, metrics=metrics, pipeline_run=run,
                      meta={'method': __doc__.strip(),
                            'n_unreadable': n_failed, **meta})


if __name__ == '__main__':
    main()
