#!/usr/bin/env python3
"""
Inference-latency benchmark.

Times single-event, single-threaded inference (no batching: one new
postmortem file arrives) for the trained step 06 binary RF, step 08
root-cause RF and step 05 precursor RF. For each, times scaler.transform()
followed by the model's predict per row over that model's own test set,
and reports mean/median/p95 wall-clock ms/event. Feature extraction is
not timed.
"""
import os
# One thread for every numeric library, set before numpy loads.
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import platform
import sys
import time
from pathlib import Path
import pickle
import warnings
warnings.filterwarnings('ignore')

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utilities.reporting.manifest import save_manifest

sys.path.insert(0, str(Path(__file__).parent))
from leakage_safe_features import raw_feature_matrix

COOKED_DIR = Path(os.environ['SPIRAL2_COOKED_DIR'])
VERSION_SUFFIX = COOKED_DIR.name.replace('cooked_data', '').lstrip('_')
N_TIMED = 200  # events timed per model (single-event calls; test sets are 313-633 events)


N_WARMUP = 10  # untimed calls before timing (first-call caches)


def single_thread(model):
    """Set every n_jobs parameter of the model, nested ones included, to 1.

    The RFs were trained with n_jobs=-1; left as is, each single-row
    predict starts a thread pool over all cores of the node.
    """
    keys = [k for k in model.get_params(deep=True) if k.split('__')[-1] == 'n_jobs']
    if keys:
        model.set_params(**{k: 1 for k in keys})
    return model


def cpu_model():
    """CPU model name of the node, from /proc/cpuinfo."""
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or 'unknown'


def time_single_event_inference(scaler, predict_fn, X_raw_rows, n_timed):
    """Time scaler.transform + predict_fn, one row at a time. Returns array of ms."""
    for i in range(min(N_WARMUP, X_raw_rows.shape[0])):
        predict_fn(scaler.transform(X_raw_rows[i:i+1]))
    n = min(n_timed, X_raw_rows.shape[0])
    times_ms = np.empty(n)
    for i in range(n):
        row = X_raw_rows[i:i+1]
        t0 = time.perf_counter()
        row_scaled = scaler.transform(row)
        _ = predict_fn(row_scaled)
        t1 = time.perf_counter()
        times_ms[i] = (t1 - t0) * 1000.0
    return times_ms


def summarize(name, times_ms):
    print(f"\n{name}: n={len(times_ms)}")
    print(f"  mean={times_ms.mean():.3f}ms  median={np.median(times_ms):.3f}ms  "
          f"p95={np.percentile(times_ms, 95):.3f}ms  max={times_ms.max():.3f}ms")
    return {
        'mean_ms': float(times_ms.mean()),
        'median_ms': float(np.median(times_ms)),
        'p95_ms': float(np.percentile(times_ms, 95)),
        'max_ms': float(times_ms.max()),
        'n_timed': int(len(times_ms)),
    }


def main():
    with open(COOKED_DIR / 'features_engineered.pkl', 'rb') as f:
        data = pickle.load(f)

    summary = {}

    # --- Step 06: binary RF ---
    with open(COOKED_DIR / f'step_06_phase1_{VERSION_SUFFIX}' / 'binary_classification.pkl', 'rb') as f:
        d6 = pickle.load(f)
    splits6 = d6['data_splits']
    X_raw6, _ = raw_feature_matrix({'features_all': data['features_all'], 'feature_cols': splits6['feature_cols']})
    X_test_raw6 = X_raw6[splits6['idx_test']]
    rf6 = single_thread(d6['random_forest']['model'])
    times6 = time_single_event_inference(
        splits6['scaler'], lambda r: rf6.predict(r), X_test_raw6, N_TIMED
    )
    summary['step06_binary_rf'] = summarize('Step 06 binary RF', times6)

    # --- Step 08: root-cause RF, trained on the fault events only ---
    with open(COOKED_DIR / f'step_08_phase3a_{VERSION_SUFFIX}' / 'root_cause.pkl', 'rb') as f:
        d8 = pickle.load(f)
    splits8 = d8['data_splits']
    has_fault = data['y_multilabel'].sum(axis=1) > 0
    X_raw8, _ = raw_feature_matrix({
        'features_all': data['features_all'].loc[has_fault].reset_index(drop=True),
        'feature_cols': splits8['feature_cols']})
    X_test_raw8 = X_raw8[splits8['idx_test']]
    rf8 = single_thread(d8['model'])
    times8 = time_single_event_inference(
        splits8['scaler'], lambda r: rf8.predict(r), X_test_raw8, N_TIMED
    )
    summary['step08_rootcause_rf'] = summarize('Step 08 root-cause RF', times8)

    # --- Step 05: precursor RF (pre-trigger columns) ---
    with open(COOKED_DIR / f'step_05_{VERSION_SUFFIX}' / 'precursor_detection.pkl', 'rb') as f:
        d5 = pickle.load(f)
    splits5 = d5['data_splits']
    X_raw5, _ = raw_feature_matrix({'features_all': data['features_all'], 'feature_cols': splits5['feature_cols']})
    X_test_raw5 = X_raw5[splits5['idx_test']]
    rf5 = single_thread(d5['random_forest']['model'])
    times5 = time_single_event_inference(
        splits5['scaler'], lambda r: rf5.predict_proba(r), X_test_raw5, N_TIMED
    )
    summary['step05_precursor_rf'] = summarize('Step 05 precursor RF', times5)

    metrics = {
        'cpu_model': {'value': cpu_model(), 'fmt': None,
                      'label': 'CPU model of the benchmark node'},
    }
    for model_key, s in summary.items():
        metrics[f'{model_key}_mean_ms'] = {'value': s['mean_ms'], 'fmt': '.3f',
                                            'label': f'{model_key}: mean inference latency (ms/event)'}
        metrics[f'{model_key}_p95_ms'] = {'value': s['p95_ms'], 'fmt': '.3f',
                                           'label': f'{model_key}: p95 inference latency (ms/event)'}

    save_manifest(
        phase='inference_latency_benchmark',
        metrics=metrics,
        pipeline_run={
            'dataset_version': VERSION_SUFFIX.upper(),
            'dataset_path': str(COOKED_DIR / 'features_engineered.pkl'),
            'script': 'pipeline/00_scripts/benchmark_inference_latency.py',
        },
        meta={
            'method': (
                'Single-event, single-threaded (n_jobs=1, BLAS/OpenMP threads=1) wall-clock timing on 2 cores reserved for the job (Slurm cgroup; the node may run other jobs) (scaler.transform + predict, one row '
                f'at a time, no batching) over each model\'s own {VERSION_SUFFIX.upper()} test set -- the realistic '
                '"one new postmortem file arrives" deployment scenario. Replaces the unverified '
                '"45ms/event"/"<100ms" claims, which predate this session\'s leakage fixes and V6, '
                'with a real, reproducible number. Feature engineering time (reading the raw postmortem '
                'file, computing the ~766/382 features) is NOT included -- this times model inference '
                'only, given per-file feature engineering already runs as part of the existing offline '
                'pipeline, not per-event online in this benchmark\'s scope.'
            ),
            'full_summary': summary,
            'node': platform.node(),
            'threads': 1,
            'n_warmup': N_WARMUP,
        },
    )
    print("\nSaved manifest: analysis/results_manifest/inference_latency_benchmark.yaml")


if __name__ == '__main__':
    main()
