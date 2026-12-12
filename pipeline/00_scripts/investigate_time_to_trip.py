#!/usr/bin/env python3
"""Time to onset with a predictive distribution, stage 2 of L-D1.

Design: anomalies_llrf_local/LLRF_SP2_design_L_D1_time_to_trip_20261207.md
(approved 2026-12-07). Input: the stage 1 table d1_windows.parquet.

Target y = log10(t / 1 ms + 1). Models: EpICL, Kumo-Tabular-L
(KumoEpiRegressor), TabPFN-3.5 regressor, LightGBM quantile (21
levels, sorted per row), the marginal of the training targets and the
design baseline (each test event's own log-uniform sampling law).
Configurations: main (fault criterion windows, split by event), cavity
(split by cavity, filtered arm), placebo (normal events matched to the
faults on buffer length), position (target: distance from the
reference end to the window end), detection (all fault windows in
training, onset windows in test, filtered arm). Arms: filtered and
unfiltered for main, placebo and position.

Metrics on test rows: exact CRPS from the CDF on a grid (CDF models
and baselines), 19-quantile score (all), 90 % coverage and width per
t stratum, 0.01 and 0.99 exceedance, PIT, Brier of P(t < T),
log-density with floor 1e-6 (from the grid CDF), CRPS per category
and per t stratum. Explanations: recorded signals (analog and binary
channel of one quantity together) permuted as blocks on the quantile
score, on 600 test rows per split, main filtered.

--phase d1b (design addendum of 2026-12-08): main and placebo, both
arms, EpICL, TabPFN-3.5 and the two baselines; per-stratum test of
the short-range precursor hypothesis against the design baseline.

--phase d1c (design LLRF_SP2_design_L_D1c_local_reference_20261208.md):
input d1c_windows.parquet (reference before each window); main and a
placebo matched on dt then t_hi; EpICL, TabPFN-3.5, the baselines and
EpICL on the design variables (t_hi, dt) as comparator. Primary score
threshold-weighted CRPS below 100 ms (Gneiting and Ranjan 2011); rule:
fault minus placebo feature contribution on 9 of 10 splits with an
event-level bootstrap interval above 0, on all windows (A) and on the
windows a cusum and variance detector does not flag (B), for both
models.
"""
import argparse
import gc
import os
import re
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utilities.reporting.manifest import save_manifest  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
STORE = Path(os.environ['LLRF_STORE'])
MANIFESTS = REPO / 'analysis' / 'results_manifest'
N_SPLITS, TEST_SIZE, N_WIN = 10, 0.3, 9
QUANTS = np.r_[0.01, np.round(np.arange(0.05, 0.951, 0.05), 2), 0.99]
CENTRAL = slice(1, -1)
N_GRID = 201
FLOOR = 1e-6
T_BRIER_MS = (50, 100, 300)
STRATA_MS = ((34, 100), (100, 300), (300, np.inf))
MODELS = ('epicl', 'kumo', 'tabpfn35', 'lgbm', 'marginal', 'design')
CDF_MODELS = ('epicl', 'kumo', 'tabpfn35', 'marginal', 'design')
LEARNERS = ('epicl', 'kumo', 'tabpfn35', 'lgbm')
BASELINES = ('marginal', 'design')
N_PERM = 3
N_EXPLAIN_ROWS = 600
SMOKE_EVERY = 8
D1_TABLE = 'd1_windows_v8/d1_windows.parquet'
PHASES = {
    'd1': {'manifest': 'L_D1_time_to_trip', 'models': MODELS,
           'table': D1_TABLE, 'windows': 'L_D1_windows.yaml',
           'match': 'buffer',
           'configs': ('main', 'placebo', 'position', 'cavity',
                       'detection'),
           'explain': ('epicl', 'kumo', 'tabpfn35'),
           'explain_arms': ('filtered',)},
    'd1b': {'manifest': 'L_D1b_strata_signals',
            'models': ('epicl', 'tabpfn35', 'marginal', 'design'),
            'table': D1_TABLE, 'windows': 'L_D1_windows.yaml',
            'match': 'buffer', 'configs': ('main', 'placebo'),
            'explain': ('epicl', 'tabpfn35'),
            'explain_arms': ('filtered',)},
    'd1c': {'manifest': 'L_D1c_local_reference',
            'models': ('epicl', 'tabpfn35', 'marginal', 'design',
                       'epicl_design'),
            'table': 'd1c_windows_v8/d1c_windows.parquet',
            'windows': 'L_D1c_windows.yaml', 'match': 'dt_thi',
            'configs': ('main', 'placebo'),
            'explain': ('epicl', 'tabpfn35'),
            'explain_arms': ('filtered', 'unfiltered')},
}
# D1c: comparator inputs, primary score, detector and rule settings.
DESIGN_VARS = ['t_hi_ms', 'dt_us']
Y_100 = float(np.log10(101.0))
DETECTOR_Q = 0.99
MIN_DT_CLASS = 100
MIN_POSITIVE_CONTROL = 0.5
MIN_UNDETECTED = 300
N_BOOT = 2000
# The 22 window features computed on each recorded channel.
WINDOW_FEATURE = re.compile(r'_(cusum_(max|min)|early_late_(diff|ratio)'
                            r'|segment_\w+|trend_\w+|var_ratio_late_early)$')


def y_of(t_ms):
    """Target scale."""
    return np.log10(np.asarray(t_ms) + 1.0)


def signal_of(column):
    """Recorded quantity of a step 05 column, analog and binary
    channel together."""
    return WINDOW_FEATURE.sub('', column).removesuffix(' binary')


def fit_predict(name, xtr, ytr, xte, grid, test):
    """Quantiles (n, 21) and CDF on the grid (n, G) or None."""
    if name in ('epicl', 'kumo'):
        from epicl import EpICLRegressor, KumoEpiRegressor
        # kv_cache: same predictions to 1e-5 (CRIANN 3447770), the
        # network pass on the training rows done once at fit.
        m = (EpICLRegressor(kv_cache=True) if name == 'epicl'
             else KumoEpiRegressor(kv_cache=True)).fit(xtr, ytr)
        q = m.predict_quantiles(xte, QUANTS)
        cdf = np.stack([m.predict_cdf(xte, np.full(len(xte), g))
                        for g in grid], axis=1)
        return np.sort(q, axis=1), cdf, m
    if name == 'tabpfn35':
        import torch
        from tabpfn import TabPFNRegressor
        m = TabPFNRegressor().fit(xtr, ytr)
        out = m.predict(xte, output_type='full', quantiles=list(QUANTS))
        q = np.stack(out['quantiles'], axis=1)
        crit, logits = out['criterion'], out['logits']
        cdf = crit.cdf(logits, torch.as_tensor(
            grid, dtype=logits.dtype, device=logits.device)).cpu().numpy()
        # The criterion's CDF at the model's own median, per row and
        # off the grid: 0.5 if the criterion is in target units.
        f_med = crit.cdf(logits, torch.as_tensor(
            q[:, 10:11], dtype=logits.dtype,
            device=logits.device)).cpu().numpy()[:, 0]
        if np.max(np.abs(f_med - 0.5)) > 0.05:
            sys.exit('TabPFN criterion CDF does not match its quantiles: '
                     f'max |F(median) - 0.5| {np.abs(f_med - 0.5).max()}')
        return np.sort(q, axis=1), cdf, m
    if name == 'lgbm':
        from lightgbm import LGBMRegressor
        q = np.stack([LGBMRegressor(objective='quantile', alpha=a,
                                    verbose=-1).fit(xtr, ytr).predict(xte)
                      for a in QUANTS], axis=1)
        return np.sort(q, axis=1), None, None
    if name == 'marginal':
        q = np.tile(np.quantile(ytr, QUANTS), (len(xte), 1))
        cdf = np.tile(np.searchsorted(np.sort(ytr), grid, side='right')
                      / len(ytr), (len(xte), 1))
        return q, cdf, None
    if name == 'design':
        lo, hi = test['t_lo_ms'].to_numpy(), test['t_hi_ms'].to_numpy()
        q = y_of(lo[:, None] * (hi / lo)[:, None] ** QUANTS[None, :])
        t = np.clip(10.0 ** grid - 1, 1e-12, None)[None, :]
        cdf = np.clip(np.log(t / lo[:, None]) / np.log(hi / lo)[:, None],
                      0, 1)
        return q, cdf, None
    raise ValueError(name)


def score(test, y, q, cdf, grid, density=True):
    """Metrics of one model on one test fold; density=False for a step
    CDF, whose log-density is not defined."""
    r = {}
    pin = np.mean([np.mean(np.maximum(a * (y - q[:, k]),
                                      (a - 1) * (y - q[:, k])))
                   for k, a in enumerate(QUANTS) if 0.01 < a < 0.99])
    r['qscore'] = float(2 * pin)
    inside = (q[:, 1] <= y) & (y <= q[:, -2])
    r['coverage90'] = float(inside.mean())
    r['width90'] = float(np.mean(q[:, -2] - q[:, 1]))
    t = test['t_ms'].to_numpy()
    for lo, hi in STRATA_MS:
        sel = (t >= lo) & (t < hi)
        r[f'coverage90_{lo}'] = float(inside[sel].mean()) if sel.any() \
            else None
    r['exceed01'] = float(np.mean(y < q[:, 0]))
    r['exceed99'] = float(np.mean(y > q[:, -1]))
    if cdf is None:
        p_t = {T: np.array([np.interp(y_of(T), q[i], QUANTS)
                            for i in range(len(q))]) for T in T_BRIER_MS}
    else:
        step = (grid[None, :] >= y[:, None]).astype(float)
        dg = grid[1] - grid[0]
        r['crps'] = float(np.mean(np.sum((cdf - step) ** 2, axis=1) * dg))
        r['cdf_low_edge'] = float(cdf[:, 0].mean())
        r['cdf_high_edge'] = float(1 - cdf[:, -1].mean())
        pit = np.array([np.interp(y[i], grid, cdf[i])
                        for i in range(len(y))])
        r['pit_hist'] = np.histogram(pit, bins=10, range=(0, 1))[0] \
            .tolist()
        if density:
            dens = np.gradient(cdf, dg, axis=1)
            d_y = np.array([np.interp(y[i], grid, dens[i])
                            for i in range(len(y))])
            r['loglik'] = float(np.mean(np.log(np.maximum(d_y, FLOOR))))
        p_t = {T: np.array([np.interp(y_of(T), grid, cdf[i])
                            for i in range(len(y))]) for T in T_BRIER_MS}
        per = np.sum((cdf - step) ** 2, axis=1) * dg
        for lo, hi in STRATA_MS:
            sel = (t >= lo) & (t < hi)
            r[f'crps_{lo}'] = float(per[sel].mean()) if sel.any() else None
        r['crps_per_category'] = {
            str(c): float(per[test['category'].to_numpy() == c].mean())
            for c in sorted(test['category'].unique())}
        tw = np.sum(((cdf - step) ** 2)[:, grid <= Y_100], axis=1) * dg
        r['twcrps_100'] = float(tw.mean())
        for col in ('category', 'dt_us'):
            v = test[col].to_numpy()
            r[f'twcrps_100_per_{col}'] = {
                str(c): float(tw[v == c].mean()) for c in np.unique(v)}
        # Per-row values for the event-level tests, not stored.
        r['_per_row'] = {'twcrps_100': tw,
                         'brier_100': (p_t[100] - (t < 100)) ** 2}
    for T, p in p_t.items():
        r[f'brier_{T}'] = float(np.mean((p - (t < T)) ** 2))
    return r


def matched_pairs(df, match='buffer'):
    """Fault event -> matched normal event, nearest first, without
    replacement: on buffer length ('buffer'), or on the same dt then
    the nearest t_hi ('dt_thi'; a fault with no normal event of its dt
    left stays unmatched)."""
    ev = df.groupby('event').agg(buffer=('buffer_ms', 'first'),
                                 t_hi=('t_hi_ms', 'first'),
                                 dt=('dt_us', 'first'),
                                 fault=('is_fault', 'first'))
    key = 'buffer' if match == 'buffer' else 't_hi'
    free = ev[~ev.fault].sort_values(key)
    pairs = {}
    for fe, f in ev[ev.fault].sort_values(key).iterrows():
        pool = free if match == 'buffer' else free[free['dt'] == f['dt']]
        if pool.empty:
            continue
        e = (pool[key] - f[key]).abs().idxmin()
        pairs[fe] = e
        free = free.drop(e)
    return pairs


def matched_normals(df, match='buffer'):
    """Normal events matched to the fault events (see matched_pairs)."""
    return list(matched_pairs(df, match).values())


def tables(df, features, match='buffer'):
    """Training tables of the configurations, per arm."""
    out = {}
    for arm in ('filtered', 'unfiltered'):
        a = df[df.arm == arm]
        crit = a[a.kind == 'criterion']
        faults = crit[crit.is_fault]
        out[('main', arm)] = (faults, 'y', 'event')
        out[('placebo', arm)] = (
            crit[crit.event.isin(matched_normals(a, match))], 'y', 'event')
        out[('position', arm)] = (faults.assign(
            y_position=y_of(faults.position_ms)), 'y_position', 'event')
        if arm == 'filtered':
            out[('cavity', arm)] = (faults, 'y', 'cavity')
            out[('detection', arm)] = (a[a.is_fault], 'y', 'event')
    return out


def prepare(train, test, features):
    """Train-fold median imputation and scaling of both folds."""
    x_tr = train[features].to_numpy(float)
    med = np.nanmedian(x_tr, axis=0)
    x_tr = np.where(np.isnan(x_tr), med, x_tr)
    sc = StandardScaler().fit(x_tr)
    x_te = test[features].to_numpy(float)
    return sc.transform(x_tr), sc.transform(np.where(np.isnan(x_te), med,
                                                     x_te))


def permutation(model, name, xte, yte, test, grid, columns, split):
    """Quantile-score loss per recorded signal permuted as a block, on
    a fixed subsample of the test rows."""
    rng = np.random.default_rng(split)
    rows = np.sort(rng.choice(len(xte), min(N_EXPLAIN_ROWS, len(xte)),
                              replace=False))
    xte, yte, test = xte[rows], yte[rows], test.iloc[rows]

    def qs(x):
        if name in ('epicl', 'kumo'):
            q = np.sort(model.predict_quantiles(x, QUANTS), axis=1)
        elif name == 'tabpfn35':
            q = np.sort(np.stack(model.predict(
                x, output_type='quantiles', quantiles=list(QUANTS)),
                axis=1), axis=1)
        return score(test, yte, q, None, grid)['qscore']
    base = qs(xte)
    groups = pd.Series([signal_of(c) for c in columns])
    loss = {}
    for g in sorted(groups.unique()):
        cols = np.nonzero((groups == g).to_numpy())[0]
        vals = []
        for _ in range(N_PERM):
            x = xte.copy()
            x[:, cols] = x[rng.permutation(len(x))][:, cols]
            vals.append(qs(x) - base)
        loss[str(g)] = {'mean': float(np.mean(vals)),
                        'n_columns': len(cols)}
    return loss


def rule(per_a, per_b):
    """R-0027 rule on a lower-is-better metric, a against b, with the
    paired-difference std beside it."""
    gain = np.asarray(per_b) - np.asarray(per_a)
    n = int(np.sum(gain > 0))
    return {'n_lower': n, 'mean_diff': float(gain.mean()),
            'ref_std': float(np.std(per_b)),
            'paired_std': float(gain.std()),
            'holds': bool(n >= N_WIN and gain.mean() > np.std(per_b))}


def per_split(rows, model, config, arm, metric):
    """Metric per split, in split order."""
    return [r[metric] for r in sorted(
        (r for r in rows if r['model'] == model and r['config'] == config
         and r['arm'] == arm), key=lambda r: r['split'])]


def verdicts(rows, n_splits):
    """Tests of the success criterion, per learner and arm."""
    out = {}
    for arm in ('filtered', 'unfiltered'):
        for m in LEARNERS:
            metric = 'qscore' if m == 'lgbm' else 'crps'
            t = {}
            for b in BASELINES:
                t[f'main_vs_{b}'] = rule(
                    per_split(rows, m, 'main', arm, metric),
                    per_split(rows, b, 'main', arm, metric))
                t[f'placebo_vs_{b}'] = rule(
                    per_split(rows, m, 'placebo', arm, metric),
                    per_split(rows, b, 'placebo', arm, metric))
            cov = {f'{lo}': float(np.mean([v for v in per_split(
                rows, m, 'main', arm, f'coverage90_{lo}') if v is not None]))
                for lo, _ in STRATA_MS}
            gain_f = (np.array(per_split(rows, 'marginal', 'main', arm,
                                         metric))
                      - per_split(rows, m, 'main', arm, metric))
            gain_p = (np.array(per_split(rows, 'marginal', 'placebo', arm,
                                         metric))
                      - per_split(rows, m, 'placebo', arm, metric))
            skill_t = 1 - (np.array(per_split(rows, m, 'main', arm, metric))
                           / per_split(rows, 'marginal', 'main', arm,
                                       metric))
            skill_p = 1 - (np.array(per_split(rows, m, 'position', arm,
                                              metric))
                           / per_split(rows, 'marginal', 'position', arm,
                                       metric))
            need = min(N_WIN, n_splits)
            c1 = all(t[f'main_vs_{b}']['holds'] for b in BASELINES)
            c2 = all(0.85 <= v <= 0.95 for v in cov.values())
            c3 = (not any(t[f'placebo_vs_{b}']['holds'] for b in BASELINES)
                  and int(np.sum(gain_f > gain_p)) >= need)
            c4 = int(np.sum(skill_t > skill_p)) >= need
            out[f'{m}_{arm}'] = {
                'tests': t, 'coverage90_per_stratum': cov,
                'n_fault_gain_above_placebo': int(np.sum(gain_f > gain_p)),
                'n_t_skill_above_position': int(np.sum(skill_t > skill_p)),
                'criteria': {'beats_baselines': c1, 'coverage': c2,
                             'placebo': c3, 'not_position': c4},
                'precursor': bool(c1 and c2 and c3 and c4)}
    return out


def strata_verdicts(rows, n_splits):
    """D1b: short-range precursor hypothesis per learner and arm,
    CRPS gain over the design baseline per t stratum."""
    need = min(N_WIN, n_splits)
    out = {}
    for arm in ('filtered', 'unfiltered'):
        for m in PHASES['d1b']['explain']:
            g = {}
            for config in ('main', 'placebo'):
                for lo, _ in STRATA_MS:
                    k = f'crps_{lo}'
                    g[config, lo] = (
                        np.array(per_split(rows, 'design', config, arm, k),
                                 float)
                        - np.array(per_split(rows, m, config, arm, k),
                                   float))
            near, far = STRATA_MS[0][0], STRATA_MS[-1][0]
            design_near = per_split(rows, 'design', 'main', arm,
                                    f'crps_{near}')
            n_pos = int(np.sum(g['main', near] > 0))
            h1 = {
                'near_beats_design': bool(
                    n_pos >= need
                    and g['main', near].mean() > np.std(design_near)),
                'near_above_far': int(np.sum(g['main', near]
                                             > g['main', far])) >= need,
                'near_above_placebo': int(np.sum(
                    g['main', near] > g['placebo', near])) >= need}
            out[f'{m}_{arm}'] = {
                'gain_vs_design': {
                    f'{c}_{lo}': {'mean': float(v.mean()),
                                  'std': float(v.std()),
                                  'n_positive': int(np.sum(v > 0))}
                    for (c, lo), v in g.items()},
                'design_std_near': float(np.std(design_near)),
                'n_near_above_far': int(np.sum(g['main', near]
                                               > g['main', far])),
                'n_near_above_placebo': int(np.sum(
                    g['main', near] > g['placebo', near])),
                'criteria': h1, 'h1_supported': all(h1.values())}
    return out


def detector_parts(frame, features):
    """Per window, largest over the analog channels of the mean-shift
    size |cusum| / window samples, and of the segment stds (both in
    reference-std units)."""
    analog = [c for c in features
              if not WINDOW_FEATURE.sub('', c).endswith(' binary')]
    cus = [c for c in analog if c.endswith(('_cusum_max', '_cusum_min'))]
    std = [c for c in analog if re.search(r'_segment_\w+_std$', c)]
    shift = (frame[cus].abs().max(axis=1).to_numpy()
             / frame['window_samples'].to_numpy())
    return shift, frame[std].max(axis=1).to_numpy()


def dt_class(frame, small):
    """Detector dt class: the dt, or -1 for the pooled small classes."""
    dt = frame['dt_us'].to_numpy(float)
    return np.where(np.isin(dt, list(small)), -1.0, dt)


def detector_fit(frame, features):
    """Thresholds at DETECTOR_Q per dt class on training windows of
    normal events; classes under MIN_DT_CLASS windows pooled."""
    shift, var = detector_parts(frame, features)
    n = frame['dt_us'].value_counts()
    small = set(n[n < MIN_DT_CLASS].index)
    cls = dt_class(frame, small)
    thr = {c: (np.nanquantile(shift[cls == c], DETECTOR_Q),
               np.nanquantile(var[cls == c], DETECTOR_Q))
           for c in np.unique(cls)}
    thr['all'] = (np.nanquantile(shift, DETECTOR_Q),
                  np.nanquantile(var, DETECTOR_Q))
    return thr, small


def detected(frame, features, fit):
    """Windows where either detector part exceeds its threshold."""
    thr, small = fit
    shift, var = detector_parts(frame, features)
    lim = np.array([thr.get(c, thr['all'])
                    for c in dt_class(frame, small)]).reshape(-1, 2)
    return (shift > lim[:, 0]) | (var > lim[:, 1])


def contrast(store, model, arm, n_splits, key, mask=None):
    """Fault minus placebo feature contribution (comparator minus
    model score) per split, and its event-level bootstrap interval."""
    per_split, per_event = [], {}
    for cfg in ('main', 'placebo'):
        ev = []
        for i in range(n_splits):
            a = store[cfg, arm, 'epicl_design', i]
            b = store[cfg, arm, model, i]
            sel = np.ones(len(a), bool) if mask is None else mask(a)
            d = (a[key] - b[key])[sel]
            per_split.append((cfg, i, float(d.mean()) if sel.any()
                              else np.nan))
            ev.append(pd.DataFrame({'event': a.event[sel], 'd': d}))
        per_event[cfg] = pd.concat(ev).groupby('event').d.mean().to_numpy()
    f = {i: v for c, i, v in per_split if c == 'main'}
    pl = {i: v for c, i, v in per_split if c == 'placebo'}
    c = np.array([f[i] - pl[i] for i in range(n_splits)])
    rng = np.random.default_rng(0)
    boot = [rng.choice(per_event['main'], len(per_event['main'])).mean()
            - rng.choice(per_event['placebo'],
                         len(per_event['placebo'])).mean()
            for _ in range(N_BOOT)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {'per_split': c.round(6).tolist(),
            'n_positive': int(np.sum(c > 0)), 'mean': float(np.mean(c)),
            'fault_mean': float(np.mean(list(f.values()))),
            'placebo_mean': float(np.mean(list(pl.values()))),
            'ci95': [float(lo), float(hi)]}


def d1c_verdicts(store, control, n_splits):
    """D1c rule per arm: A on all windows, B on undetected windows,
    for EpICL and TabPFN-3.5; a claim needs both."""
    need = min(N_WIN, n_splits)
    d1b = pd.DataFrame(yaml.safe_load(
        (MANIFESTS / 'L_D1b_strata_signals.yaml').read_text())
        ['meta']['rows'])
    out = {}
    for arm in ('filtered', 'unfiltered'):
        n_undet = [int(((~store['main', arm, 'epicl', i].detected)
                        & (store['main', arm, 'epicl', i].t_ms < 100))
                       .sum()) for i in range(n_splits)]
        ctrl = float(np.mean([control[arm, i] for i in range(n_splits)]))
        undecidable = (ctrl < MIN_POSITIVE_CONTROL
                       or min(n_undet) < MIN_UNDETECTED)
        res = {}
        for m in PHASES['d1c']['explain']:
            a = contrast(store, m, arm, n_splits, 'twcrps_100')
            b = contrast(store, m, arm, n_splits, 'twcrps_100',
                         lambda f: ~f.detected.to_numpy())
            a2 = contrast(store, m, arm, n_splits, 'brier_100')
            # Paired D1b to D1c fault contribution over the marginal,
            # Brier at 100 ms (D1b has no twCRPS and no comparator).
            ref = d1b[(d1b.model.isin([m, 'marginal']))
                      & (d1b.config == 'main') & (d1b.arm == arm)] \
                .pivot(index='split', columns='model', values='brier_100')
            d1b_gain = (ref['marginal'] - ref[m]).to_numpy()[:n_splits]
            d1c_gain = np.array([
                (store['main', arm, 'marginal', i].brier_100
                 - store['main', arm, m, i].brier_100).mean()
                for i in range(n_splits)])
            res[m] = {
                'A': a, 'B': b, 'A_brier_100': a2,
                'A_met': bool(a['n_positive'] >= need and a['ci95'][0] > 0),
                'B_met': bool(b['n_positive'] >= need and b['ci95'][0] > 0),
                'd1b_fault_gain_brier_100': float(d1b_gain.mean()),
                'd1c_fault_gain_brier_100': float(d1c_gain.mean()),
                'partly_fixed_reference': bool(
                    d1c_gain.mean() < 0.5 * d1b_gain.mean())}
        a_ok = all(r['A_met'] for r in res.values())
        b_ok = all(r['B_met'] for r in res.values())
        reading = ('not A: depends on the fixed reference' if not a_ok
                   else 'A, B undecidable' if undecidable
                   else 'A and B: below detection level' if b_ok
                   else 'A, not B: early detection')
        out[arm] = {'models': res, 'positive_control': ctrl,
                    'undetected_fault_rows_t_below_100': n_undet,
                    'A_both': a_ok, 'B_both': b_ok,
                    'B_undecidable': bool(undecidable), 'reading': reading}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--phase', choices=PHASES, default='d1')
    ap.add_argument('--smoke', action='store_true',
                    help='split 0 of every configuration on one event in '
                         'SMOKE_EVERY, no manifest')
    args = ap.parse_args()
    import torch
    if not torch.cuda.is_available():
        sys.exit('no CUDA device: fit times would not be GPU times')

    phase = PHASES[args.phase]
    table = STORE / phase['table']
    df = pd.read_parquet(table)
    if args.smoke:
        df = df[df.event % SMOKE_EVERY == 0]
    want = yaml.safe_load((MANIFESTS / phase['windows']).read_text())['meta']
    features = want['feature_columns']
    if sorted(features) != sorted(c for c in df.columns
                                  if c not in want['bookkeeping_columns']):
        sys.exit('feature columns differ from the stage 1 manifest')
    n_splits = 1 if args.smoke else N_SPLITS
    rows, explain, timing = [], {}, {}
    store, control, fits = {}, {}, {}

    def splits(tab, group):
        return GroupShuffleSplit(n_splits=n_splits, test_size=TEST_SIZE,
                                 random_state=0).split(tab, groups=tab[group])

    configs = tables(df, features, phase['match'])
    if args.phase == 'd1c':
        for arm in ('filtered', 'unfiltered'):
            plac = configs['placebo', arm][0]
            for i, (tr, _) in enumerate(splits(plac, 'event')):
                fits[arm, i] = detector_fit(plac.iloc[tr], features)
    for (config, arm), (tab, target, group) in configs.items():
        if config not in phase['configs']:
            continue
        for i, (tr, te) in enumerate(splits(tab, group)):
            train, test = tab.iloc[tr], tab.iloc[te]
            if config == 'detection':
                test = test[test.kind == 'onset']
            xtr, xte = prepare(train, test, features)
            ytr, yte = train[target].to_numpy(), test[target].to_numpy()
            grid = np.linspace(ytr.min() - 0.5, ytr.max() + 0.5, N_GRID)
            if args.phase == 'd1c':
                flag = detected(test, features, fits[arm, i])
                if config == 'main':
                    onset = df[(df.arm == arm) & (df.kind == 'onset')
                               & df.event.isin(test.event)]
                    control[arm, i] = float(detected(
                        onset, features, fits[arm, i]).mean())
            for m in phase['models']:
                if m == 'design' and config in ('position', 'detection'):
                    continue
                t0 = time.time()
                if m == 'epicl_design':
                    dtr, dte = prepare(train, test, DESIGN_VARS)
                    q, cdf, model = fit_predict('epicl', dtr, ytr, dte,
                                                grid, test)
                else:
                    q, cdf, model = fit_predict(m, xtr, ytr, xte, grid,
                                                test)
                dt = time.time() - t0
                r = {'model': m, 'config': config, 'arm': arm, 'split': i,
                     'n_train': len(train), 'n_test': len(test),
                     'seconds': dt, **score(test, yte, q, cdf, grid,
                                            density=m != 'marginal')}
                per_row = r.pop('_per_row', None)
                if args.phase == 'd1c':
                    r['n_detected'] = int(flag.sum())
                    store[config, arm, m, i] = pd.DataFrame({
                        'event': test.event.to_numpy(),
                        't_ms': test.t_ms.to_numpy(), 'detected': flag,
                        **per_row})
                rows.append(r)
                timing.setdefault(m, []).append(dt)
                print(f"{m} {config} {arm} split {i}: CRPS "
                      f"{r.get('crps', float('nan')):.4f}, qscore "
                      f"{r['qscore']:.4f}, cov90 {r['coverage90']:.2f}, "
                      f"{dt:.0f} s", flush=True)
                if config == 'main' and arm in phase['explain_arms'] and \
                        m in phase['explain']:
                    explain.setdefault(f'{m}_{arm}', []).append(
                        permutation(model, m, xte, yte, test, grid,
                                    features, i))
                # A kv_cache model holds its training rows on the GPU:
                # free it before the next model is fitted.
                del model
                gc.collect()
                torch.cuda.empty_cache()

    summary = (verdicts(rows, n_splits) if args.phase == 'd1'
               else strata_verdicts(rows, n_splits) if args.phase == 'd1b'
               else d1c_verdicts(store, control, n_splits))
    packages = {p: version(p) for p in ('epicl', 'torch', 'tabpfn',
                                        'lightgbm', 'scikit-learn',
                                        'numpy')}
    if args.smoke:
        print(packages, yaml.safe_dump(summary), sep='\n')
        return
    metrics = {}
    if args.phase == 'd1c':
        for arm, s in summary.items():
            for k in ('A_both', 'B_both', 'B_undecidable'):
                metrics[f'{arm}_{k}'] = {'value': s[k], 'fmt': None,
                                         'label': f'{arm}: {k}'}
            for m, v in s['models'].items():
                for k in ('A', 'B'):
                    metrics[f'{m}_{arm}_{k}_mean'] = {
                        'value': v[k]['mean'], 'fmt': '.4f',
                        'label': f'{m}, {arm}: fault minus placebo '
                                 f'contribution, twCRPS < 100 ms ({k})'}
    else:
        verdict = 'precursor' if args.phase == 'd1' else 'h1_supported'
        for key, s in summary.items():
            metrics[f'{key}_{verdict}'] = {
                'value': s[verdict], 'fmt': None,
                'label': f'{key}: all {args.phase.upper()} criteria met'}
            for c, v in s['criteria'].items():
                metrics[f'{key}_{c}'] = {'value': v, 'fmt': None,
                                         'label': f'{key}: criterion {c}'}
    for m in phase['models']:
        for (config, arm) in {(r['config'], r['arm']) for r in rows}:
            sel = [r for r in rows if r['model'] == m
                   and r['config'] == config and r['arm'] == arm]
            for k in ('crps', 'qscore', 'coverage90', 'twcrps_100',
                      'brier_100',
                      *(f'crps_{lo}' for lo, _ in STRATA_MS)):
                v = [r[k] for r in sel if r.get(k) is not None]
                if v:
                    metrics[f'{m}_{config}_{arm}_{k}_mean'] = {
                        'value': float(np.mean(v)), 'fmt': '.4f',
                        'label': f'{m}, {config}, {arm}: {k} mean'}
    save_manifest(
        phase=phase['manifest'], metrics=metrics,
        pipeline_run={'dataset_version': 'V8', 'dataset_path': str(table),
                      'script': f'pipeline/00_scripts/{Path(__file__).name}'},
        meta={'method': __doc__.strip(), 'quantiles': QUANTS.tolist(),
              'packages': packages,
              'device': torch.cuda.get_device_name(0),
              'timing_s_mean': {m: float(np.mean(v))
                                for m, v in timing.items()},
              'summary': summary, 'explanations': explain, 'rows': rows,
              'placebo_events': {
                  arm: int(configs['placebo', arm][0].event.nunique())
                  for arm in ('filtered', 'unfiltered')}})


if __name__ == '__main__':
    main()
