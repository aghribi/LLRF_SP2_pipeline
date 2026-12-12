#!/usr/bin/env python3
"""
Precursor RF with pre-trigger-only normalization.

The step 05 precursor columns are computed on traces z-scored with the
mean and std of the whole record, post-trigger included. Their
separation of fault from normal events sits in scale-dependent features
(05_precursor_feature_groups). This script separates a normalization
leak from a genuine pre-trigger difference: for every event of the
dataset, the precursor columns are recomputed twice from the raw file,
with whole-record normalization (must reproduce the stored features) and
with normalization from pre-trigger samples only, and the step 05 RF is
retrained on each.

A leak predicts a large AUC drop with pre-trigger normalization; a real
pre-trigger difference (operating state or precursor) predicts little
change.

Usage: python investigate_precursor_pretrigger_norm.py
(dataset: SPIRAL2_COOKED_DIR, default cooked_data_v7; workers:
SLURM_CPUS_PER_TASK)
"""
import importlib
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utilities.reporting.manifest import save_manifest, write_run_record

sys.path.insert(0, str(Path(__file__).parent))
from investigate_precursor_lead_time import get_signals_and_zero_idx
from leakage_safe_features import leakage_safe_split, true_precursor_columns

LLRF_STORE = os.environ['LLRF_STORE']
COOKED_DIR = Path(os.environ.get('SPIRAL2_COOKED_DIR',
                                 f'{LLRF_STORE}/cooked_data_v7'))
VERSION_SUFFIX = (COOKED_DIR.name.replace('cooked_data', '').lstrip('_')
                  or 'v7')
OUT_DIR = COOKED_DIR / 'step_05_pretrigger_norm'
NORMS = ('whole', 'pretrigger')
N_REPEATS = 10

# preprocess_signals and engineer_features are unchanged from V7.
_extraction = importlib.import_module('prepare_data_cluster_v8')


def extract(args):
    """Precursor columns of one file under each normalization."""
    path, cols = args
    try:
        signals, metadata, zero_idx, dt_us = get_signals_and_zero_idx(path)
    except Exception as e:  # noqa: BLE001 - unreadable file, reported
        return path, None, f'{type(e).__name__}: {e}'
    rows = {}
    for norm in NORMS:
        processed = _extraction.preprocess_signals(
            signals, metadata, zero_idx, dt_us, norm_window=norm)
        feats = _extraction.engineer_features(
            processed, metadata, zero_idx, dt_us)
        rows[norm] = [feats.get(c, np.nan) for c in cols]
    return path, rows, None


def repeated_auc(features, y):
    """Test ROC AUC over N_REPEATS stratified splits, RF as in step 05."""
    data = {'features_all': features, 'feature_cols': list(features)}
    aucs = []
    for seed in range(N_REPEATS):
        split = leakage_safe_split(data, y, test_size=0.3, random_state=seed)
        rf = RandomForestClassifier(n_estimators=100, max_depth=10,
                                    random_state=42, n_jobs=-1)
        rf.fit(split['X_train'], split['y_train'])
        proba = rf.predict_proba(split['X_test'])[:, 1]
        aucs.append(roc_auc_score(split['y_test'], proba))
    return np.array(aucs)


def main():
    with open(COOKED_DIR / 'features_engineered.pkl', 'rb') as f:
        data = pickle.load(f)
    with open(COOKED_DIR / 'processed_file_paths.pkl', 'rb') as f:
        paths = [str(p) for p in pickle.load(f)]
    y = np.asarray(data['y_binary'])
    cols = true_precursor_columns(data['feature_cols'])
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(extract, [(p, cols) for p in paths],
                                chunksize=8))
    failed = [(p, err) for p, rows, err in results if rows is None]
    keep = np.array([rows is not None for _, rows, _ in results])
    print(f"Extracted {keep.sum()} of {len(paths)} files; "
          f"{len(failed)} failed")
    for p, err in failed:
        print(f"  FAILED {p}: {err}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = {}
    for norm in NORMS:
        frames[norm] = pd.DataFrame(
            [rows[norm] for _, rows, _ in results if rows is not None],
            columns=cols, index=np.flatnonzero(keep)).fillna(0)
        frames[norm].assign(y_binary=y[keep]).to_parquet(
            OUT_DIR / f'precursor_features_{norm}.parquet')
    y_keep = y[keep]

    # Instrument check: whole-record features recomputed from the raw
    # files against the stored V7 features.
    stored = data['features_all'].loc[:, cols].iloc[np.flatnonzero(keep)]
    stored = stored.fillna(0).to_numpy()
    recomputed = frames['whole'].to_numpy()
    close = np.isclose(recomputed, stored, rtol=1e-6, atol=1e-9)
    print(f"Whole-record recompute matches stored values: "
          f"{close.mean():.4%} of cells")

    metrics = {
        'n_events': {'value': int(keep.sum()), 'fmt': None,
                     'label': 'Events re-extracted from raw files'},
        'n_failed': {'value': len(failed), 'fmt': None,
                     'label': 'Raw files that failed to re-extract'},
        'n_cols': {'value': len(cols), 'fmt': None,
                   'label': 'Precursor columns'},
        'whole_recompute_match_fraction': {
            'value': float(close.mean()), 'fmt': '.4%',
            'label': 'Cells of the whole-record recompute equal to the '
                     'stored V7 features'},
    }
    meta = {'auc_values': {}, 'failed': [p for p, _ in failed]}
    for norm in NORMS:
        aucs = repeated_auc(frames[norm], y_keep)
        print(f"{norm:10s} AUC={aucs.mean():.4f} +- {aucs.std():.4f}")
        metrics[f'{norm}_auc_mean'] = {
            'value': float(aucs.mean()), 'fmt': '.4f',
            'label': f'RF test ROC AUC, {norm} normalization, mean of '
                     f'{N_REPEATS} splits'}
        metrics[f'{norm}_auc_std'] = {
            'value': float(aucs.std()), 'fmt': '.4f',
            'label': f'RF test ROC AUC, {norm} normalization, std over '
                     f'{N_REPEATS} splits'}
        meta['auc_values'][norm] = [float(a) for a in aucs]

    save_manifest(
        phase='05_precursor_pretrigger_norm',
        metrics=metrics,
        pipeline_run={
            'dataset_version': VERSION_SUFFIX.upper(),
            'dataset_path': str(COOKED_DIR / 'features_engineered.pkl'),
            'script': 'pipeline/00_scripts/'
                      'investigate_precursor_pretrigger_norm.py',
        },
        meta=meta,
    )
    write_run_record(OUT_DIR, [COOKED_DIR / 'features_engineered.pkl',
                               COOKED_DIR / 'processed_file_paths.pkl'])
    print("Saved manifest: analysis/results_manifest/"
          "05_precursor_pretrigger_norm.yaml")


if __name__ == '__main__':
    main()
