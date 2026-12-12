#!/usr/bin/env python3
"""Explanations and seed spread of the tabular foundation models.

Workstream L-B2, design fixed before the run in
anomalies_llrf_local/LLRF_SP2_design_L_tabular_fm_explain_20261205.md.
Data, splits and model settings of investigate_tabular_fm.py (R-0027).

A. Grouped permutation importance, all five models, 10 main splits.
Each physics group (physics_groups.py) is shuffled as a block over the
rows of the test fold, 5 repeats (row permutation default_rng(100 *
split + repeat), shared by groups and models). Loss of performance:
macro-F1 (primary), log loss and per-category F1. Instrument check:
per category, Spearman of the RF loss in F1 against the step 10
TreeSHAP group-sum share (a block permutation removes the whole group,
so its counterpart is the group sum). Comparison: Spearman of the
macro-F1 group ranking, each model against the RF, per split.

B. SHAP on the top 100 columns of split 0 (RF importance, train fold):
RF, TabICL and TabPFN-3.5 with shap.PermutationExplainer on the class
probabilities (shap default max_evals, seed 0); background 50 train
events, stratified; explained: all test events of fast external
cutoff and RF safety threshold, plus 60 others, stratified. The RF is
also explained with TreeSHAP on the same events (instrument check).

C. Seed spread: TabICL, TabPFN-2 and TabPFN-3.5 with random_state 0, 1
and 2 on the main splits. The R-0027 verdict holds for a model if
every seed meets its rule (macro-F1 higher than the RF on at least 9
of the 10 splits, mean gain above the RF split std).
"""
import argparse
import sys
import time
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utilities.reporting.manifest import save_manifest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import investigate_tabular_fm as fm  # noqa: E402
import leakage_safe_features as lsf  # noqa: E402
from fault_names import FAULT_NAMES_EN, slug  # noqa: E402
from physics_groups import get_physics_group  # noqa: E402

STEP10 = fm.STEP08.with_name('10_physics_group_shap.yaml')
R0027 = fm.STEP08.with_name('L_tabular_fm.yaml')
FMS = ('tabicl', 'tabpfn2', 'tabpfn35')
SEEDS = (0, 1, 2)
N_REPEATS = 5
SHAP_MODELS = ('rf', 'tabicl', 'tabpfn35')
GAIN = ('Coupure externe rapide', 'Dép seuil de sécurité RF')
N_BACKGROUND = 50
N_OTHERS = 60
N_TOP_COLS = 10


def evaluate(y, proba):
    """Macro-F1, log loss and per-category F1."""
    labels = list(range(proba.shape[1]))
    pred = proba.argmax(1)
    return (f1_score(y, pred, labels=labels, average='macro',
                     zero_division=0),
            log_loss(y, proba, labels=labels),
            f1_score(y, pred, labels=labels, average=None, zero_division=0))


def rho(a, b):
    """Spearman rank correlation, None when a ranking is constant."""
    r = spearmanr(a, b).statistic
    return None if np.isnan(r) else float(r)


def permutation_part(i, s, groups, n_classes, n_repeats):
    """Loss of performance per model and physics group on one split."""
    xtr, ytr, xte, yte = s['X_train'], s['y_train'], s['X_test'], s['y_test']
    perms = [np.random.default_rng(100 * i + r).permutation(len(yte))
             for r in range(n_repeats)]
    rows, base_rows = [], []
    for m in fm.MODELS:
        proba, _, _, model, classes = fm.fit_predict(m, xtr, ytr, xte,
                                                     n_classes)
        f1, ll, per = evaluate(yte, proba)
        base_rows.append({'model': m, 'split': i, 'macro_f1': f1})
        t0 = time.perf_counter()
        for g, idx in groups.items():
            for r, perm in enumerate(perms):
                xp = xte.copy()
                xp[:, idx] = xte[np.ix_(perm, idx)]
                pf1, pll, pper = evaluate(yte, fm.expand(
                    model.predict_proba(xp), classes, n_classes))
                rows.append({'model': m, 'split': i, 'group': g,
                             'repeat': r, 'loss_macro_f1': f1 - pf1,
                             'loss_log_loss': pll - ll,
                             'loss_f1': (per - pper).tolist()})
        print(f'A split {i} {m}: macro-F1 {f1:.4f}, '
              f'{len(groups) * n_repeats} permuted predictions in '
              f'{time.perf_counter() - t0:.0f} s', flush=True)
        del model
    return rows, base_rows


def seed_part(i, s, n_classes, seeds):
    """Macro-F1 of the foundation models per seed on one split."""
    rows = []
    for m in FMS:
        for k in seeds:
            proba = fm.fit_predict(m, s['X_train'], s['y_train'],
                                   s['X_test'], n_classes, seed=k)[0]
            f1 = evaluate(s['y_test'], proba)[0]
            rows.append({'model': f'{m}_seed{k}', 'config': 'main',
                         'split': i, 'macro_f1': f1})
            print(f'C split {i} {m} seed {k}: macro-F1 {f1:.4f}',
                  flush=True)
    return rows


def probabilities(model, classes, n_classes, x):
    """Class probabilities over all categories (SHAP model function)."""
    return fm.expand(model.predict_proba(x), classes, n_classes)


def shap_part(s, order, names, n_events):
    """SHAP values of the RF, TabICL and TabPFN-3.5 on the top columns."""
    import shap
    n_classes = len(names)
    top = order[:fm.N_TOP]
    xtr, ytr = s['X_train'][:, top], s['y_train']
    xte, yte = s['X_test'][:, top], s['y_test']
    cols = [s['feature_cols'][j] for j in top]
    bg = train_test_split(np.arange(len(ytr)), train_size=N_BACKGROUND,
                          stratify=ytr, random_state=0)[0]
    gain = np.isin(yte, [names.index(c) for c in GAIN])
    rest = np.flatnonzero(~gain)
    others = train_test_split(rest, train_size=N_OTHERS, stratify=yte[rest],
                              random_state=0)[0]
    ev = np.concatenate([np.flatnonzero(gain), np.sort(others)])[:n_events]
    values, seconds, tree = {}, {}, None
    for m in SHAP_MODELS:
        model, classes = fm.fit_predict(m, xtr, ytr, xte, n_classes)[3:]
        explainer = shap.PermutationExplainer(
            partial(probabilities, model, classes, n_classes),
            shap.maskers.Independent(xtr[bg], max_samples=N_BACKGROUND),
            seed=0)
        t0 = time.perf_counter()
        values[m] = explainer(xte[ev], silent=True).values
        seconds[m] = (time.perf_counter() - t0) / len(ev)
        print(f'B {m}: {seconds[m]:.1f} s per event, {len(ev)} events',
              flush=True)
        if m == 'rf':
            t = shap.TreeExplainer(model).shap_values(xte[ev])
            t = np.stack(t, axis=2) if isinstance(t, list) else t
            tree = np.zeros(values[m].shape)
            tree[:, :, classes] = t
        del model, explainer

    y_ev = yte[ev]
    group_names = [get_physics_group(c) for c in cols]
    group_of = np.array(group_names)
    out = {'columns': cols, 'n_events': len(ev),
           'events_per_category': {FAULT_NAMES_EN[n]: int(np.sum(y_ev == k))
                                   for k, n in enumerate(names)},
           'seconds_per_event': seconds}
    mean_abs = {m: np.abs(v).mean(axis=0) for m, v in values.items()}
    tree_abs = np.abs(tree).mean(axis=0)
    cat = [FAULT_NAMES_EN[n] for n in names]
    out['mean_abs'] = {m: {cat[k]: a[:, k].tolist() for k in range(n_classes)}
                       for m, a in mean_abs.items()}
    out['mean_abs']['rf_treeshap'] = {cat[k]: tree_abs[:, k].tolist()
                                      for k in range(n_classes)}
    out['group_pct'] = {
        m: {cat[k]: {g: float(100 * a[group_of == g, k].sum()
                              / a[:, k].sum())
                     for g in sorted(set(group_names))}
            for k in range(n_classes) if a[:, k].sum() > 0}
        for m, a in mean_abs.items()}
    out['spearman_vs_rf'] = {
        m: {cat[k]: rho(mean_abs[m][:, k], mean_abs['rf'][:, k])
            for k in range(n_classes)} for m in SHAP_MODELS if m != 'rf'}
    out['rf_permutation_vs_treeshap'] = {
        cat[k]: rho(mean_abs['rf'][:, k], tree_abs[:, k])
        for k in range(n_classes)}
    out['top_columns_on_class'] = {}
    for m, v in values.items():
        out['top_columns_on_class'][m] = {}
        for c in GAIN:
            k = names.index(c)
            on = v[y_ev == k, :, k].mean(axis=0)
            best = np.argsort(np.abs(on))[::-1][:N_TOP_COLS]
            out['top_columns_on_class'][m][FAULT_NAMES_EN[c]] = [
                {'column': cols[j], 'group': group_names[j],
                 'mean_shap': float(on[j])} for j in best]
    return out


def summarise_permutation(rows, groups, names):
    """Group ranking per model, agreement with the RF and step 10."""
    split_ids = sorted({r['split'] for r in rows})

    def loss(m, i, g, key='loss_macro_f1', k=None):
        sel = [r[key] if k is None else r[key][k] for r in rows
               if r['model'] == m and r['split'] == i and r['group'] == g]
        return float(np.mean(sel))

    out = {}
    for m in fm.MODELS:
        per_split = np.array([[loss(m, i, g) for g in groups]
                              for i in split_ids])
        out[m] = {'loss_macro_f1': {g: {'mean': float(per_split[:, j].mean()),
                                        'std': float(per_split[:, j].std())}
                                    for j, g in enumerate(groups)},
                  'loss_log_loss': {g: float(np.mean(
                      [loss(m, i, g, 'loss_log_loss') for i in split_ids]))
                      for g in groups}}
        if m != 'rf':
            r = [rho(per_split[n], [loss('rf', i, g) for g in groups])
                 for n, i in enumerate(split_ids)]
            ok = [x for x in r if x is not None]
            out[m]['spearman_vs_rf'] = {
                'per_split': r, 'mean': float(np.mean(ok)) if ok else None,
                'std': float(np.std(ok)) if ok else None}
    step10 = yaml.safe_load(STEP10.read_text())['meta']['full_sum_table_pct']
    out['rf_vs_step10_treeshap'] = {}
    for k, n in enumerate(names):
        en = FAULT_NAMES_EN[n]
        rf_loss = [np.mean([loss('rf', i, g, 'loss_f1', k)
                            for i in split_ids]) for g in groups]
        out['rf_vs_step10_treeshap'][en] = rho(
            rf_loss, [step10[en][g] for g in groups])
    for m in fm.MODELS:
        out[m]['loss_f1_gain_categories'] = {
            FAULT_NAMES_EN[c]: {g: float(np.mean(
                [loss(m, i, g, 'loss_f1', names.index(c))
                 for i in split_ids])) for g in groups} for c in GAIN}
    return out


def summarise_seeds(seed_rows, rf_rows, base_rows, seeds):
    """Design rule per model and seed, spread over seeds."""
    rows = seed_rows + rf_rows
    out = {}
    for m in FMS:
        rules = {k: fm.paired(rows, f'{m}_seed{k}', 'macro_f1', 1)
                 for k in seeds}
        f1 = np.array([[r['macro_f1'] for r in sorted(
            (r for r in seed_rows if r['model'] == f'{m}_seed{k}'),
            key=lambda r: r['split'])] for k in seeds])
        default = np.array([r['macro_f1'] for r in sorted(
            (r for r in base_rows if r['model'] == m),
            key=lambda r: r['split'])])
        out[m] = {'per_seed': rules,
                  'macro_f1_mean': {k: float(f1[n].mean())
                                    for n, k in enumerate(seeds)},
                  'holds_all_seeds': all(p['beats_rf']
                                         for p in rules.values()),
                  'seed_std_mean': float(f1.std(axis=0).mean()),
                  'split_std': float(f1.mean(axis=0).std()),
                  'default_seed_macro_f1_mean': float(default.mean())}
    return out


def r0027_difference(base_rows):
    """Largest per-split macro-F1 difference with the R-0027 run."""
    ref = [r for r in yaml.safe_load(R0027.read_text())['meta']['rows']
           if r['config'] == 'main']
    out = {}
    for m in fm.MODELS:
        want = {r['split']: r['macro_f1'] for r in ref if r['model'] == m}
        out[m] = float(max(abs(r['macro_f1'] - want[r['split']])
                           for r in base_rows if r['model'] == m))
    return out


def metrics_of(perm, seeds, shp, r0027):
    """Manifest metrics (the full tables go to meta)."""
    metrics = {}
    for m in fm.MODELS:
        lm = perm[m]['loss_macro_f1']
        g = max(lm, key=lambda g: lm[g]['mean'])
        metrics[f'{m}_top_group'] = {
            'value': g, 'fmt': None,
            'label': f'{m}, physics group with the largest macro-F1 loss '
                     'when permuted'}
        metrics[f'{m}_top_group_loss'] = {
            'value': lm[g]['mean'], 'fmt': '.3f',
            'label': f'{m}, macro-F1 loss when its top group is permuted'}
        metrics[f'{m}_r0027_max_abs_diff'] = {
            'value': r0027[m], 'fmt': '.1e',
            'label': f'{m}, largest per-split macro-F1 difference with '
                     'R-0027'}
        if m != 'rf':
            for stat in ('mean', 'std'):
                metrics[f'{m}_vs_rf_group_spearman_{stat}'] = {
                    'value': perm[m]['spearman_vs_rf'][stat], 'fmt': '.2f',
                    'label': f'{m}, Spearman of the group ranking with the '
                             f'RF over splits, {stat}'}
    for en, r in perm['rf_vs_step10_treeshap'].items():
        metrics[f'rf_perm_vs_step10_treeshap_{slug(en)}'] = {
            'value': r, 'fmt': '.2f',
            'label': f'{en}: Spearman, RF permutation loss in F1 against '
                     'step 10 TreeSHAP group sum'}
    for m, s in seeds.items():
        metrics[f'{m}_holds_all_seeds'] = {
            'value': s['holds_all_seeds'], 'fmt': None,
            'label': f'{m} beats the RF on macro-F1 for every seed'}
        metrics[f'{m}_seed_std_mean'] = {
            'value': s['seed_std_mean'], 'fmt': '.3f',
            'label': f'{m}, macro-F1 std over seeds, mean over splits'}
        for k, p in s['per_seed'].items():
            metrics[f'{m}_seed{k}_n_better'] = {
                'value': p['n_better'], 'fmt': None,
                'label': f'{m} seed {k}, splits better than the RF'}
            metrics[f'{m}_seed{k}_macro_f1_mean'] = {
                'value': s['macro_f1_mean'][k], 'fmt': '.3f',
                'label': f'{m} seed {k}, macro-F1 mean over splits'}
    ok = [r for r in shp['rf_permutation_vs_treeshap'].values()
          if r is not None]
    metrics['rf_permshap_vs_treeshap_spearman_mean'] = {
        'value': float(np.mean(ok)) if ok else None, 'fmt': '.2f',
        'label': 'RF, Spearman of PermutationExplainer against TreeSHAP '
                 'mean |SHAP|, mean over categories'}
    for c in GAIN:
        en = FAULT_NAMES_EN[c]
        for m in SHAP_MODELS:
            metrics[f'{m}_shap_top_column_{slug(en)}'] = {
                'value': shp['top_columns_on_class'][m][en][0]['column'],
                'fmt': None,
                'label': f'{m}, {en}: column with the largest mean SHAP '
                         'on its events'}
            if m != 'rf':
                metrics[f'{m}_shap_vs_rf_spearman_{slug(en)}'] = {
                    'value': shp['spearman_vs_rf'][m][en], 'fmt': '.2f',
                    'label': f'{m}, {en}: Spearman of mean |SHAP| with '
                             'the RF'}
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--smoke', action='store_true',
                    help='every part once (split 0, one repeat, seeds 0 '
                    'and 1, 5 SHAP events), no reference check, no '
                    'manifest')
    args = ap.parse_args()
    import torch
    if not torch.cuda.is_available():
        sys.exit('no CUDA device: fit times would not be GPU times')

    faults, y, names, _ = fm.load_faults()
    n_classes = len(names)
    n_splits, n_repeats, seeds, n_events = (
        (1, 1, SEEDS[:2], 5) if args.smoke
        else (fm.N_SPLITS, N_REPEATS, SEEDS, None))

    main_splits, rf_rows = [], []
    for i in range(n_splits):
        s = lsf.leakage_safe_split(faults, y, test_size=fm.TEST_SIZE,
                                   random_state=i, stratify=False)
        row, rf = fm.run('rf', s['X_train'], s['y_train'], s['X_test'],
                         s['y_test'], n_classes, config='main', split=i)
        rf_rows.append(row)
        main_splits.append((s, np.argsort(rf.feature_importances_)[::-1]))
    if not args.smoke:
        fm.check_reference(rf_rows)

    cols = main_splits[0][0]['feature_cols']
    group_names = [get_physics_group(c) for c in cols]
    group_of = np.array(group_names)
    groups = {g: np.flatnonzero(group_of == g)
              for g in sorted(set(group_names))}
    print({g: len(idx) for g, idx in groups.items()}, flush=True)

    perm_rows, base_rows, seed_rows = [], [], []
    for i, (s, _) in enumerate(main_splits):
        rows, base = permutation_part(i, s, groups, n_classes, n_repeats)
        perm_rows += rows
        base_rows += base
        seed_rows += seed_part(i, s, n_classes, seeds)
    shp = shap_part(*main_splits[0], names, n_events)

    perm = summarise_permutation(perm_rows, list(groups), names)
    seed_summary = summarise_seeds(seed_rows, rf_rows, base_rows, seeds)
    r0027 = r0027_difference(base_rows)
    metrics = metrics_of(perm, seed_summary, shp, r0027)
    packages = {p: version(p) for p in ('scikit-learn', 'numpy', 'scipy',
                                        'torch', 'tabpfn', 'tabicl',
                                        'xgboost', 'shap', 'numba')}
    if args.smoke:
        n_ev = N_OTHERS + sum(np.isin(main_splits[0][0]['y_test'],
                                      [names.index(c) for c in GAIN]))
        print(packages, metrics.keys(), sep='\n')
        print('B projection:', {m: f'{t * n_ev / 3600:.2f} h'
                                for m, t in shp['seconds_per_event'].items()},
              f'for {n_ev} events')
        return
    save_manifest(
        phase='L_tabular_fm_explain', metrics=metrics,
        pipeline_run={'dataset_version': fm.COOKED_DIR.name.split('_', 2)[-1]
                      .upper(),
                      'dataset_path': str(fm.COOKED_DIR /
                                          'features_engineered.pkl'),
                      'script': f'pipeline/00_scripts/{Path(__file__).name}'},
        meta={'method': __doc__.strip(), 'categories': names,
              'groups': {g: len(idx) for g, idx in groups.items()},
              'packages': packages,
              'device': torch.cuda.get_device_name(0),
              'permutation': perm, 'seeds': seed_summary, 'shap': shp,
              'r0027_max_abs_diff': r0027, 'base_rows': base_rows,
              'seed_rows': seed_rows, 'permutation_rows': perm_rows})


if __name__ == '__main__':
    main()
