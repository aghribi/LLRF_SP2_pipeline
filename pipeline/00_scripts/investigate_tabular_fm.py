#!/usr/bin/env python3
"""Tabular foundation models against the step 08 random forest.

Workstream L-B, design fixed before the run in
anomalies_llrf_local/LLRF_SP2_design_L_tabular_fm_20261204.md. Root
cause of the fault events (one category per event), on the filtered
feature columns of step 08. Models, all without tuning: the step 08 RF
(reference), XGBoost with the step 06 settings, TabICL v2, TabPFN-2 and
TabPFN-3.5.

Configurations: main (the 10 random splits of step 08); training-size
curve (train fold subsampled, stratified, to 100 and 300 events,
5 draws per split); feature cap (top 100 columns by RF importance on
the train fold); grouped split by cavity (DBNAME, 10 draws, 30 % of
the cavities in test); label permutation (main split 0, shuffled train
labels). Metrics: macro-F1 (primary), accuracy, per-category F1,
multiclass Brier score, expected calibration error (10 bins, top-class
confidence), fit and predict time.

TabPFN-2 runs with ignore_pretraining_limits=True (pre-trained up to
500 columns, user decision 2026-12-05); TabICL (up to 100) needs no
flag. Above those widths both are outside their pretraining range;
the top-100 configuration is the in-range check.

A model beats the RF when its macro-F1 is higher on at least 9 of the
10 paired main splits (sign test, p = 0.011) and the mean paired gain
exceeds the RF split std; same rule for the Brier score (lower). The
RF of the main configuration must reproduce the per-split macro-F1 of
the step 08 manifest, or the run stops before the other models.
"""
import argparse
import os
import pickle
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utilities.reporting.manifest import save_manifest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakage_safe_features as lsf  # noqa: E402

COOKED_DIR = Path(os.environ['SPIRAL2_COOKED_DIR'])
STEP08 = (Path(__file__).resolve().parents[2] / 'analysis' /
          'results_manifest' / '08_phase3a_rootcause_stability.yaml')
MODELS = ('rf', 'xgb', 'tabicl', 'tabpfn2', 'tabpfn35')
N_SPLITS = 10
TEST_SIZE = 0.3
SIZES = (100, 300)
N_DRAWS = 5
N_TOP = 100
N_BINS = 10
N_WIN = 9


def make(name, seed=None):
    """A fresh, untuned estimator.

    seed sets random_state of the foundation models; None keeps the
    package default (TabICL 42, TabPFN 0).
    """
    if name == 'rf':
        return RandomForestClassifier(n_estimators=100, random_state=42,
                                      class_weight='balanced', n_jobs=-1)
    if name == 'xgb':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=100, max_depth=5,
                             learning_rate=0.1, random_state=42, n_jobs=-1)
    kw = {} if seed is None else {'random_state': seed}
    if name == 'tabicl':
        from tabicl import TabICLClassifier
        return TabICLClassifier(**kw)
    from tabpfn import TabPFNClassifier
    if name == 'tabpfn2':
        from tabpfn.constants import ModelVersion
        return TabPFNClassifier.create_default_for_version(
            ModelVersion.V2, ignore_pretraining_limits=True, **kw)
    return TabPFNClassifier(**kw)


def fit_predict(name, x_tr, y_tr, x_te, n_classes, seed=None):
    """Class probabilities over all categories, fit and predict time,
    the fitted model and the categories it was trained on.

    Labels are re-encoded on the train fold, since a rare category can
    be absent from it; absent categories get probability 0.
    """
    enc = LabelEncoder().fit(y_tr)
    model = make(name, seed)
    t0 = time.perf_counter()
    model.fit(x_tr, enc.transform(y_tr))
    t1 = time.perf_counter()
    p = model.predict_proba(x_te)
    t2 = time.perf_counter()
    return (expand(p, enc.classes_, n_classes), t1 - t0, t2 - t1, model,
            enc.classes_)


def expand(p, classes, n_classes):
    """Probabilities over the train-fold categories, spread over all."""
    proba = np.zeros((len(p), n_classes))
    proba[:, classes] = p
    return proba


def scores(y, proba):
    """Macro-F1, accuracy, per-category F1, Brier score, ECE."""
    labels = list(range(proba.shape[1]))
    pred = proba.argmax(1)
    conf = proba.max(1)
    hit = pred == y
    b = np.minimum((conf * N_BINS).astype(int), N_BINS - 1)
    ece = sum(abs(hit[b == k].mean() - conf[b == k].mean()) * np.mean(b == k)
              for k in range(N_BINS) if np.any(b == k))
    return {'macro_f1': f1_score(y, pred, labels=labels, average='macro',
                                 zero_division=0),
            'accuracy': accuracy_score(y, pred),
            'brier': float(np.mean(np.sum((proba - np.eye(len(labels))[y])
                                          ** 2, axis=1))),
            'ece': float(ece),
            'per_label_f1': f1_score(y, pred, labels=labels, average=None,
                                     zero_division=0).tolist()}


def run(name, x_tr, y_tr, x_te, y_te, n_classes, seed=None, **tags):
    proba, t_fit, t_pred, model, _ = fit_predict(name, x_tr, y_tr, x_te,
                                                 n_classes, seed)
    row = {'model': name, **tags, 'n_train': len(y_tr),
           'n_features': x_tr.shape[1], 't_fit_s': t_fit,
           't_predict_s': t_pred, **scores(y_te, proba)}
    print(f"{name} {tags} macro_f1 {row['macro_f1']:.4f} "
          f"brier {row['brier']:.4f} fit {t_fit:.1f} s", flush=True)
    return row, model


def load_faults():
    """Fault events of the dataset: features, root cause, category
    names, cavity (DBNAME)."""
    with open(COOKED_DIR / 'features_engineered.pkl', 'rb') as f:
        data = pickle.load(f)
    onehot = np.asarray(data['y_multilabel'])
    has_fault = onehot.sum(axis=1) > 0
    faults = {'features_all': data['features_all'].loc[has_fault]
              .reset_index(drop=True),
              'feature_cols': data['feature_cols']}
    return (faults, np.argmax(onehot, axis=1)[has_fault],
            list(data['fault_column_names']),
            np.array([m['DBNAME'] for m in data['metadata']])[has_fault])


def check_reference(rows):
    """Stop unless the RF reproduces the step 08 per-split macro-F1."""
    ref = yaml.safe_load(STEP08.read_text())
    want = ref['stability']['metrics']['macro_f1']['values']
    got = [r['macro_f1'] for r in rows]
    if not np.allclose(got, want, rtol=0, atol=1e-9):
        sys.exit(f'RF does not reproduce step 08: {got} against {want}')
    print('RF reproduces the step 08 macro-F1 on all splits')


def paired(rows, name, metric, sign):
    """Paired comparison with the RF on the main splits."""
    def per_split(m):
        return np.array([r[metric] for r in sorted(
            (r for r in rows if r['model'] == m and r['config'] == 'main'),
            key=lambda r: r['split'])])
    rf = per_split('rf')
    gain = sign * (per_split(name) - rf)
    n_win = int(np.sum(gain > 0))
    return {'n_better': n_win, 'mean_gain': float(gain.mean()),
            'rf_std': float(rf.std()),
            'beats_rf': bool(n_win >= N_WIN and gain.mean() > rf.std())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--models', nargs='+', default=list(MODELS),
                    choices=MODELS)
    ap.add_argument('--smoke', action='store_true',
                    help='every configuration once (split 0, one '
                    'draw), no reference check, no manifest')
    args = ap.parse_args()
    if 'rf' not in args.models:
        ap.error('the RF reference is required')
    import torch
    if not torch.cuda.is_available():
        sys.exit('no CUDA device: fit times would not be GPU times')

    faults, y, names, cavity = load_faults()
    n_classes = len(names)
    x_raw, cols = lsf.raw_feature_matrix(faults)
    print(f'{len(y)} faults, {n_classes} categories, {len(cols)} columns, '
          f'{len(set(cavity))} cavities', flush=True)

    others = [m for m in args.models if m != 'rf']
    n_splits, n_draws = (1, 1) if args.smoke else (N_SPLITS, N_DRAWS)
    splits = range(n_splits)
    rows = []
    main_splits = []
    for i in splits:
        s = lsf.leakage_safe_split(faults, y, test_size=TEST_SIZE,
                                   random_state=i, stratify=False)
        row, rf = run('rf', s['X_train'], s['y_train'], s['X_test'],
                      s['y_test'], n_classes, config='main', split=i)
        rows.append(row)
        main_splits.append((s, np.argsort(rf.feature_importances_)[::-1]))
    if not args.smoke:
        check_reference([r for r in rows if r['config'] == 'main'])

    for i, (s, order) in zip(splits, main_splits):
        xtr, ytr, xte, yte = (s['X_train'], s['y_train'], s['X_test'],
                              s['y_test'])
        for m in others:
            rows.append(run(m, xtr, ytr, xte, yte, n_classes,
                            config='main', split=i)[0])
        top = order[:N_TOP]
        for m in args.models:
            rows.append(run(m, xtr[:, top], ytr, xte[:, top], yte,
                            n_classes, config='top100', split=i)[0])
        for n in SIZES:
            for d in range(n_draws):
                sub, _ = train_test_split(np.arange(len(ytr)), train_size=n,
                                          stratify=ytr,
                                          random_state=100 * i + d)
                for m in args.models:
                    rows.append(run(m, xtr[sub], ytr[sub], xte, yte,
                                    n_classes, config=f'n{n}', split=i,
                                    draw=d)[0])
    gss = GroupShuffleSplit(n_splits=n_splits, test_size=TEST_SIZE,
                            random_state=0)
    for i, (tr, te) in enumerate(gss.split(x_raw, y, groups=cavity)):
        sc = StandardScaler().fit(x_raw[tr])
        for m in args.models:
            rows.append(run(m, sc.transform(x_raw[tr]), y[tr],
                            sc.transform(x_raw[te]), y[te], n_classes,
                            config='cavity', split=i)[0])

    s = main_splits[0][0]
    perm = np.random.default_rng(0).permutation(s['y_train'])
    for m in args.models:
        rows.append(run(m, s['X_train'], perm, s['X_test'], s['y_test'],
                        n_classes, config='permuted', split=0)[0])

    metrics, summary = {}, {}
    for m in args.models:
        for cfg in sorted({r['config'] for r in rows}):
            sel = [r for r in rows if r['model'] == m and r['config'] == cfg]
            summary[f'{m}_{cfg}'] = {
                k: {'mean': float(np.mean([r[k] for r in sel])),
                    'std': float(np.std([r[k] for r in sel]))}
                for k in ('macro_f1', 'accuracy', 'brier', 'ece', 't_fit_s',
                          't_predict_s')}
        main_s = summary[f'{m}_main']
        for k, fmt in (('macro_f1', '.3f'), ('brier', '.3f'),
                       ('ece', '.3f')):
            for stat in ('mean', 'std'):
                metrics[f'{m}_main_{k}_{stat}'] = {
                    'value': main_s[k][stat], 'fmt': fmt,
                    'label': f'{m}, main splits, {k} {stat}'}
        metrics[f'{m}_cavity_macro_f1_mean'] = {
            'value': summary[f'{m}_cavity']['macro_f1']['mean'],
            'fmt': '.3f', 'label': f'{m}, split by cavity, macro-F1 mean'}
        metrics[f'{m}_permuted_macro_f1'] = {
            'value': summary[f'{m}_permuted']['macro_f1']['mean'],
            'fmt': '.3f', 'label': f'{m}, permuted labels, macro-F1'}
        if m == 'rf':
            continue
        for k, sign in (('macro_f1', 1), ('brier', -1)):
            p = paired(rows, m, k, sign)
            summary[f'{m}_vs_rf_{k}'] = p
            metrics[f'{m}_vs_rf_{k}_n_better'] = {
                'value': p['n_better'], 'fmt': None,
                'label': f'{m} better than RF on {k}, of {N_SPLITS} splits'}
            metrics[f'{m}_vs_rf_{k}_beats'] = {
                'value': p['beats_rf'], 'fmt': None,
                'label': f'{m} beats RF on {k} (design criterion)'}

    packages = {p: version(p) for p in ('scikit-learn', 'numpy', 'xgboost',
                                        'torch', 'tabpfn', 'tabicl')}
    if args.smoke:
        print(packages, metrics.keys(), sep='\n')
        return
    save_manifest(
        phase='L_tabular_fm', metrics=metrics,
        pipeline_run={'dataset_version': COOKED_DIR.name.split('_', 2)[-1]
                      .upper(),
                      'dataset_path': str(COOKED_DIR /
                                          'features_engineered.pkl'),
                      'script': f'pipeline/00_scripts/{Path(__file__).name}'},
        meta={'method': __doc__.strip(), 'categories': names,
              'packages': packages,
              'device': (torch.cuda.get_device_name(0)
                         if torch.cuda.is_available() else 'cpu'),
              'summary': summary, 'rows': rows})


if __name__ == '__main__':
    main()
