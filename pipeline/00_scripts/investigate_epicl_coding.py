#!/usr/bin/env python3
"""EpICL regression on the root-cause codes against a classifier.

Workstream L-D0, design fixed before the run in
anomalies_llrf_local/LLRF_SP2_design_L_D0_epicl_coding_20261206.md.
Data, splits and columns of investigate_tabular_fm.py (R-0027).

EpICL (epicl EpICLRegressor, defaults) is fit on the category code as
a number, in two code orders: A, the dataset's column order; B, the
permutation default_rng(0).permutation(7) of A. Category probabilities
come from the predictive CDF F: P(k) = F(k + 0.5) - F(k - 0.5), the end
codes taking the tails. Reference: the TabPFN-3.5 classifier.
Configurations: main (all columns) and top 100 columns by RF
importance on the train fold. Metrics: log loss (primary), macro-F1,
Brier score; total variation distance between the two orders.

Rule of R-0027 on log loss (at least 9 of the 10 paired splits in one
direction and mean paired difference above the reference split std):
order A against order B (order dependence), each order against
TabPFN-3.5 (usefulness).

L-D0b (design LLRF_SP2_design_L_D0b_epicl_floors_20261207.md): the
true-category probability floored at 1e-15, 1e-6 and 1e-4 in the log
loss, counts of true-category probabilities at 0 and below 1e-6, ECE;
the rule on each floor and on ECE.
"""
import argparse
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utilities.reporting.manifest import save_manifest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import investigate_tabular_fm as fm  # noqa: E402
import leakage_safe_features as lsf  # noqa: E402

CONFIGS = ('main', 'top100')
FLOORS = (1e-15, 1e-6, 1e-4)
TAIL = 1e-6


def coded_probabilities(x_tr, y_tr, x_te, order):
    """Category probabilities of EpICL fit on the codes of an order.

    order[c] is the code given to category c.
    """
    from epicl import EpICLRegressor
    n = len(order)
    model = EpICLRegressor().fit(x_tr, order[y_tr].astype(float))
    edges = np.arange(n - 1) + 0.5
    cdf = np.stack([model.predict_cdf(x_te, np.full(len(x_te), e))
                    for e in edges], axis=1)
    cdf = np.hstack([np.zeros((len(x_te), 1)), cdf,
                     np.ones((len(x_te), 1))])
    by_code = np.diff(cdf, axis=1)
    return by_code[:, order]


def floor_key(floor):
    """Row key of the log loss at a floor; 1e-15 keeps the D0 name."""
    return 'log_loss' if floor == FLOORS[0] else f'log_loss_{floor:.0e}'


def evaluate(y, proba):
    """Floored log losses, tail counts, macro-F1, Brier and ECE."""
    s = fm.scores(y, proba)
    p_true = proba[np.arange(len(y)), y]
    return {**{floor_key(f): float(-np.log(np.maximum(p_true, f)).mean())
               for f in FLOORS},
            'n_true_zero': int(np.sum(p_true == 0)),
            'n_true_tail': int(np.sum(p_true < TAIL)),
            'min_true': float(p_true.min()),
            'macro_f1': s['macro_f1'], 'brier': s['brier'],
            'ece': s['ece']}


def rule(rows, a, b, config, metric='log_loss'):
    """R-0027 rule on a lower-is-better metric: is a lower than b?"""
    def per_split(m):
        return np.array([r[metric] for r in sorted(
            (r for r in rows if r['model'] == m and r['config'] == config),
            key=lambda r: r['split'])])
    ref = per_split(b)
    gain = ref - per_split(a)
    n_win = int(np.sum(gain > 0))
    return {'n_lower': n_win, 'mean_diff': float(gain.mean()),
            'ref_std': float(ref.std()),
            'holds': bool(n_win >= fm.N_WIN and gain.mean() > ref.std())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--smoke', action='store_true',
                    help='split 0 only, no reference check, no manifest')
    args = ap.parse_args()
    import torch
    if not torch.cuda.is_available():
        sys.exit('no CUDA device: fit times would not be GPU times')

    faults, y, names, _ = fm.load_faults()
    n_classes = len(names)
    orders = {'A': np.arange(n_classes),
              'B': np.random.default_rng(0).permutation(n_classes)}
    if np.array_equal(orders['A'], orders['B']):
        sys.exit('order B is the identity')
    n_splits = 1 if args.smoke else fm.N_SPLITS

    rows, rf_rows = [], []
    tv, p_min = {c: [] for c in CONFIGS}, {c: [] for c in CONFIGS}
    for i in range(n_splits):
        s = lsf.leakage_safe_split(faults, y, test_size=fm.TEST_SIZE,
                                   random_state=i, stratify=False)
        row, rf = fm.run('rf', s['X_train'], s['y_train'], s['X_test'],
                         s['y_test'], n_classes, config='main', split=i)
        rf_rows.append(row)
        top = np.argsort(rf.feature_importances_)[::-1][:fm.N_TOP]
        for config in CONFIGS:
            cols = slice(None) if config == 'main' else top
            xtr, xte = s['X_train'][:, cols], s['X_test'][:, cols]
            proba = {'tabpfn35': fm.fit_predict(
                'tabpfn35', xtr, s['y_train'], xte, n_classes)[0]}
            for o, order in orders.items():
                proba[f'epicl_{o}'] = coded_probabilities(
                    xtr, s['y_train'], xte, order)
            tv[config].append(float(0.5 * np.abs(
                proba['epicl_A'] - proba['epicl_B']).sum(axis=1).mean()))
            # Negative masses would mean a non-monotone predictive CDF.
            p_min[config].append(float(min(proba['epicl_A'].min(),
                                           proba['epicl_B'].min())))
            for m, p in proba.items():
                r = {'model': m, 'config': config, 'split': i,
                     **evaluate(s['y_test'], p)}
                rows.append(r)
                print(f"{m} {config} split {i}: log loss "
                      f"{r['log_loss']:.3f}, macro-F1 {r['macro_f1']:.3f}, "
                      f"true-category zeros {r['n_true_zero']}, "
                      f"min {r['min_true']:.1e}", flush=True)
    if not args.smoke:
        fm.check_reference(rf_rows)

    metrics, summary = {}, {}
    for config in CONFIGS:
        tests = {'order_A_vs_B': rule(rows, 'epicl_A', 'epicl_B', config),
                 'order_B_vs_A': rule(rows, 'epicl_B', 'epicl_A', config),
                 'tabpfn35_vs_order_A': rule(rows, 'tabpfn35', 'epicl_A',
                                             config),
                 'tabpfn35_vs_order_B': rule(rows, 'tabpfn35', 'epicl_B',
                                             config)}
        for metric in [floor_key(f) for f in FLOORS[1:]] + ['ece']:
            for a, b in (('tabpfn35', 'epicl_A'), ('tabpfn35', 'epicl_B'),
                         ('epicl_A', 'tabpfn35'), ('epicl_B', 'tabpfn35')):
                tests[f'{a}_vs_{b}_{metric}'] = rule(rows, a, b, config,
                                                     metric)
        summary[config] = {'tests': tests, 'tv_per_split': tv[config],
                           'epicl_min_probability_per_split': p_min[config]}
        for m in ('tabpfn35', 'epicl_A', 'epicl_B'):
            sel = [r for r in rows if r['model'] == m
                   and r['config'] == config]
            for k in [floor_key(f) for f in FLOORS] + ['macro_f1', 'brier',
                                                       'ece']:
                metrics[f'{m}_{config}_{k}_mean'] = {
                    'value': float(np.mean([r[k] for r in sel])),
                    'fmt': '.3f', 'label': f'{m}, {config}, {k} mean'}
            for k in ('n_true_zero', 'n_true_tail'):
                metrics[f'{m}_{config}_{k}_total'] = {
                    'value': int(sum(r[k] for r in sel)), 'fmt': 'd',
                    'label': f'{m}, {config}, {k}, sum over splits'}
            metrics[f'{m}_{config}_splits_with_tail'] = {
                'value': int(sum(r['n_true_tail'] > 0 for r in sel)),
                'fmt': 'd', 'label': f'{m}, {config}: splits with a '
                                     f'true-category probability below '
                                     f'{TAIL:.0e}'}
        metrics[f'{config}_tv_mean'] = {
            'value': float(np.mean(tv[config])), 'fmt': '.3f',
            'label': f'{config}: total variation between the two code '
                     'orders, mean over events and splits'}
        metrics[f'{config}_epicl_min_probability'] = {
            'value': min(p_min[config]), 'fmt': '.2e',
            'label': f'{config}: smallest EpICL category probability '
                     'before clipping, both orders, all splits'}
        for t, res in tests.items():
            metrics[f'{config}_{t}_holds'] = {
                'value': res['holds'], 'fmt': None,
                'label': f'{config}: {t}, R-0027 rule (log loss at '
                         'floor 1e-15 unless named)'}
        metrics[f'{config}_order_dependent'] = {
            'value': tests['order_A_vs_B']['holds']
            or tests['order_B_vs_A']['holds'], 'fmt': None,
            'label': f'{config}: EpICL probabilities depend on the code '
                     'order'}

    packages = {p: version(p) for p in ('epicl', 'torch', 'tabpfn',
                                        'scikit-learn', 'numpy')}
    if args.smoke:
        print(packages, summary, sep='\n')
        return
    save_manifest(
        phase='L_D0b_epicl_floors', metrics=metrics,
        pipeline_run={'dataset_version': fm.COOKED_DIR.name.split('_', 2)[-1]
                      .upper(),
                      'dataset_path': str(fm.COOKED_DIR /
                                          'features_engineered.pkl'),
                      'script': f'pipeline/00_scripts/{Path(__file__).name}'},
        meta={'method': __doc__.strip(), 'categories': names,
              'orders': {o: v.tolist() for o, v in orders.items()},
              'packages': packages,
              'device': torch.cuda.get_device_name(0),
              'summary': summary, 'rows': rows})


if __name__ == '__main__':
    main()
