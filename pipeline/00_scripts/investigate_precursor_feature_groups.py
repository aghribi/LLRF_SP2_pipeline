#!/usr/bin/env python3
"""
Which part of the step 05 precursor feature set separates fault from
normal events.

The step 05 RF scores fault files near 1 at every offset across the
pre-trigger buffer (05_precursor_lead_time). Three explanations compete:
a slow precursor, an operating-state difference between fault and normal
captures, and a normalization leak: the pre-trigger segments are cut from
a trace z-scored with the mean and std of the whole file, post-trigger
included. The high-pass filter removes the level first, so the segment
means carry no offset (checked below); a post-trigger collapse can still
inflate the whole-file std and so shrink every pre-trigger segment of a
fault file by a common factor.

The RF is retrained, with step 05's hyperparameters and split helper, on
each group of the precursor columns: segment means, segment stds, segment
slopes, the window trend features (trend, CUSUM, early/late), and the
scale-free ones among them (late/early ratios of one signal, unchanged by
the whole-file std). Test ROC AUC over 10 repeated stratified splits per
group. Per signal, the median segment mean and segment std of faults and
normals are the direct checks of an offset and of a scale.

Usage: python investigate_precursor_feature_groups.py
(dataset: SPIRAL2_COOKED_DIR, default cooked_data_v7)
"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utilities.reporting.manifest import save_manifest

sys.path.insert(0, str(Path(__file__).parent))
from leakage_safe_features import (
    GENUINE_PRECURSOR_SUFFIXES,
    leakage_safe_split,
    true_precursor_columns,
)

LLRF_STORE = os.environ['LLRF_STORE']
COOKED_DIR = Path(os.environ['SPIRAL2_COOKED_DIR'])
VERSION_SUFFIX = COOKED_DIR.name.replace('cooked_data', '').lstrip('_')
N_REPEATS = 10
# Ratios of one signal's late and early window: a common scale cancels.
SCALE_FREE_SUFFIXES = ('_early_late_ratio', '_var_ratio_late_early')


def groups(precursor_cols):
    """Precursor columns by feature family."""
    seg = [c for c in precursor_cols if '_segment_' in c]
    return {
        'all': list(precursor_cols),
        'segment_mean': [c for c in seg if c.endswith('_mean')],
        'segment_std': [c for c in seg if c.endswith('_std')],
        'segment_slope': [c for c in seg if c.endswith('_slope')],
        'window_trend': [c for c in precursor_cols
                         if any(c.endswith(s)
                                for s in GENUINE_PRECURSOR_SUFFIXES)],
        'scale_free': [c for c in precursor_cols
                       if c.endswith(SCALE_FREE_SUFFIXES)],
    }


def repeated_auc(data, y, cols):
    """Test ROC AUC over N_REPEATS stratified splits, RF as in step 05."""
    aucs = []
    for seed in range(N_REPEATS):
        split = leakage_safe_split({**data, 'feature_cols': cols}, y,
                                   test_size=0.3, random_state=seed)
        rf = RandomForestClassifier(n_estimators=100, max_depth=10,
                                    random_state=42, n_jobs=-1)
        rf.fit(split['X_train'], split['y_train'])
        proba = rf.predict_proba(split['X_test'])[:, 1]
        aucs.append(roc_auc_score(split['y_test'], proba))
    return np.array(aucs)


def main():
    with open(COOKED_DIR / 'features_engineered.pkl', 'rb') as f:
        data = pickle.load(f)
    y = np.asarray(data['y_binary'])
    precursor_cols = true_precursor_columns(data['feature_cols'])
    feats = data['features_all']

    metrics, meta = {}, {'groups': {}}
    for name, cols in groups(precursor_cols).items():
        aucs = repeated_auc(data, y, cols)
        print(f"{name:14s} n_cols={len(cols):4d} "
              f"AUC={aucs.mean():.4f} +- {aucs.std():.4f}")
        metrics[f'{name}_n_cols'] = {
            'value': len(cols), 'fmt': None,
            'label': f'Precursor columns in group {name}'}
        metrics[f'{name}_auc_mean'] = {
            'value': float(aucs.mean()), 'fmt': '.4f',
            'label': f'RF test ROC AUC, group {name}, mean of '
                     f'{N_REPEATS} splits'}
        metrics[f'{name}_auc_std'] = {
            'value': float(aucs.std()), 'fmt': '.4f',
            'label': f'RF test ROC AUC, group {name}, std over '
                     f'{N_REPEATS} splits'}
        meta['groups'][name] = {'auc_values': [float(a) for a in aucs]}

    # Direct check of the offset: per signal, median of the segment means
    # (z-scored units) for fault and normal events.
    seg_means = groups(precursor_cols)['segment_mean']
    signals = sorted({c.split('_segment_')[0] for c in seg_means})
    offsets = {}
    for sig in signals:
        cols = [c for c in seg_means if c.startswith(f'{sig}_segment_')]
        v = feats[cols].mean(axis=1).to_numpy()
        offsets[sig] = {'fault_median': float(np.nanmedian(v[y == 1])),
                        'normal_median': float(np.nanmedian(v[y == 0]))}
        print(f"  {sig:28s} fault {offsets[sig]['fault_median']:+.3f}  "
              f"normal {offsets[sig]['normal_median']:+.3f}")
    meta['segment_mean_offsets'] = offsets

    # Direct check of a scale: per signal, median segment std of fault
    # and normal events, and their ratio.
    seg_stds = groups(precursor_cols)['segment_std']
    scales = {}
    for sig in sorted({c.split('_segment_')[0] for c in seg_stds}):
        cols = [c for c in seg_stds if c.startswith(f'{sig}_segment_')]
        v = feats[cols].mean(axis=1).to_numpy()
        f_med = float(np.nanmedian(v[y == 1]))
        n_med = float(np.nanmedian(v[y == 0]))
        scales[sig] = {'fault_median': f_med, 'normal_median': n_med,
                       'ratio': f_med / n_med if n_med else float('nan')}
        print(f"  {sig:28s} std fault {f_med:.3f}  normal {n_med:.3f}")
    meta['segment_std_scales'] = scales
    ratios = [s['ratio'] for s in scales.values() if np.isfinite(s['ratio'])]
    metrics['segment_std_ratio_median'] = {
        'value': float(np.median(ratios)), 'fmt': '.2f',
        'label': 'Median over signals of fault/normal median segment std'}
    gaps = [abs(o['fault_median'] - o['normal_median'])
            for o in offsets.values()]
    metrics['segment_mean_gap_median'] = {
        'value': float(np.median(gaps)), 'fmt': '.2f',
        'label': 'Median over signals of |fault - normal| median segment '
                 'mean (z-scored units)'}

    save_manifest(
        phase='05_precursor_feature_groups',
        metrics=metrics,
        pipeline_run={
            'dataset_version': VERSION_SUFFIX.upper(),
            'dataset_path': str(COOKED_DIR / 'features_engineered.pkl'),
            'script': 'pipeline/00_scripts/'
                      'investigate_precursor_feature_groups.py',
        },
        meta=meta,
    )
    print("Saved manifest: analysis/results_manifest/"
          "05_precursor_feature_groups.yaml")


if __name__ == '__main__':
    main()
