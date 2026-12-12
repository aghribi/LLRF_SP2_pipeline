#!/usr/bin/env python3
"""
SHAP explanation of a trained Random Forest of record, per fault category.

--step 08: the root-cause multi-class RF; one SHAP matrix per category
(class) over the whole test split.
--step 05, 06, 06b: the fault/normal RFs (precursor, full record,
pre-trigger columns); SHAP of the fault class, grouped by the
ground-truth category of each test event (Normal included).

TreeSHAP (shap.TreeExplainer). Outputs per category: mean |SHAP| per
feature, physics-group importance (group sum, per-feature mean and
median, taxonomy in physics_groups.py) and summary plots, in step_10_shap_<step>/.
"""
import argparse

import json
import os
import pickle
import sys
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent))
from fault_names import FAULT_NAMES_EN
from physics_groups import GROUP_NAMES, get_physics_group
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utilities.reporting.manifest import write_run_record

COOKED = Path(os.environ['SPIRAL2_COOKED_DIR'])
VERSION_SUFFIX = COOKED.name.replace('cooked_data', '').lstrip('_')
# Step -> pickle written by that step.
MODEL_PKL = {
    '05': COOKED / f'step_05_{VERSION_SUFFIX}' / 'precursor_detection.pkl',
    '06': COOKED / f'step_06_phase1_{VERSION_SUFFIX}' / 'binary_classification.pkl',
    '06b': (COOKED / f'step_06b_pretrigger_{VERSION_SUFFIX}'
            / 'binary_classification_pretrigger.pkl'),
    '08': COOKED / f'step_08_phase3a_{VERSION_SUFFIX}' / 'root_cause.pkl',
}


def output_dir(step):
    return COOKED / f'step_10_shap_{step}'


def load_model(step):
    """Model, train/test matrices, test labels, feature names and the
    category groups to explain: {name: (class column, test-row mask)}."""
    with open(MODEL_PKL[step], 'rb') as f:
        d = pickle.load(f)
    splits = d['data_splits']
    if step == '08':
        model = d['model']
        n_test = len(splits['y_test'])
        groups = {FAULT_NAMES_EN[d['fault_names'][k]]: (j, np.ones(n_test, bool))
                  for j, k in enumerate(model.classes_)}
    else:
        model = d['random_forest']['model']
        with open(COOKED / 'features_engineered.pkl', 'rb') as f:
            defaut = np.asarray(pickle.load(f)['y_defaut'], dtype=object)
        test_cat = defaut[splits['idx_test']]
        fault_col = list(model.classes_).index(1)
        groups = {FAULT_NAMES_EN.get(c, c): (fault_col, test_cat == c)
                  for c in sorted(set(test_cat))}
    return {'model': model, 'X_train': splits['X_train'],
            'X_test': splits['X_test'], 'y_test': splits['y_test'],
            'feature_names': list(splits['feature_cols']),
            'groups': groups, 'pkl': MODEL_PKL[step]}


def shap_per_category(model, X):
    """One SHAP matrix (events x features) per class of the model."""
    values = shap.TreeExplainer(model).shap_values(X)
    if isinstance(values, list):
        return values
    return [values[:, :, k] for k in range(values.shape[2])]


def create_physics_group_summary(shap_results, feature_names, output_dir):
    """Summarize physics-group importance for each fault type, from REAL SHAP values.

    V6 FIX (round 2 of paper review): this function previously received
    `results` (per-label RandomForestClassifier.feature_importances_, i.e.
    Gini impurity importance) and reported it under every "SHAP" label in the
    report -- the manifest phase name, every \\Metric...PhysicsGroupShap...
    macro, the table caption, and the abstract's headline claim -- despite
    `compute_shap_values()` computing genuine SHAP values elsewhere in this
    script that were never wired into this function. Found by an independent
    ML-methodology review pass; fixed by taking `shap_results` (real
    shap.TreeExplainer output) instead, and using mean(|SHAP value|) per
    feature -- the standard SHAP importance statistic -- as `importance`.

    Also reports both the group SUM (% of total importance) and the
    per-feature MEAN within each group (the physics-informed families total
    only \\Metric...TotalPhysicsFeatures{} features combined, versus 256
    Statistical and 466 Temporal -- a group-sum comparison alone structurally
    favors whichever group has more member features). A second review pass
    found the per-feature MEAN itself can be dominated by a single outlier
    feature in the small (4-8 feature) physics families (up to ~95% of a
    group's own sum from one feature in some categories) -- so this also
    reports the per-feature MEDIAN, which is far more robust to that failure
    mode, alongside the mean, rather than presenting the mean alone as if it
    were bias-free.
    """

    print("\nCreating physics group summary (from real SHAP values)...")

    feature_groups = [get_physics_group(name) for name in feature_names]
    group_counts = {g: feature_groups.count(g) for g in GROUP_NAMES}

    group_importance_pct = {}
    group_importance_mean = {}
    group_importance_median = {}

    for fault_name, data in shap_results.items():
        shap_values = np.asarray(data['shap_values'])
        if shap_values.ndim == 3:
            # (n_samples, n_features, n_classes) -- take the positive class.
            shap_values = shap_values[:, :, 1]
        importance = np.abs(shap_values).mean(axis=0)  # mean |SHAP| per feature, standard SHAP importance

        group_sums = {}
        group_means = {}
        group_medians = {}
        for group in GROUP_NAMES:
            group_mask = [g == group for g in feature_groups]
            if any(group_mask):
                vals = importance[group_mask]
                group_sums[group] = vals.sum()
                group_means[group] = vals.mean()
                group_medians[group] = np.median(vals)
            else:
                group_sums[group] = 0.0
                group_means[group] = 0.0
                group_medians[group] = 0.0

        total = sum(group_sums.values())
        if total > 0:
            group_importance_pct[fault_name] = {k: v / total * 100 for k, v in group_sums.items()}
        else:
            group_importance_pct[fault_name] = group_sums
        # Per-feature-mean/median values normalized to percent-of-total, so
        # all tables are on comparable (percentage) scales despite the very
        # different feature counts per group.
        mean_total = sum(group_means.values())
        if mean_total > 0:
            group_importance_mean[fault_name] = {k: v / mean_total * 100 for k, v in group_means.items()}
        else:
            group_importance_mean[fault_name] = group_means
        median_total = sum(group_medians.values())
        if median_total > 0:
            group_importance_median[fault_name] = {k: v / median_total * 100 for k, v in group_medians.items()}
        else:
            group_importance_median[fault_name] = group_medians

    df = pd.DataFrame(group_importance_pct).T[GROUP_NAMES]
    df_mean = pd.DataFrame(group_importance_mean).T[GROUP_NAMES]
    df_median = pd.DataFrame(group_importance_median).T[GROUP_NAMES]

    # Plot heatmap (sum-based, unchanged visualization; per-feature-mean/median saved to CSV only)
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(df, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax,
                cbar_kws={'label': 'SHAP importance (%, group sum)'})
    ax.set_title('SHAP Feature Importance by Physics Group and Fault Type (group sum)', fontsize=14)
    ax.set_xlabel('Physics Feature Group')
    ax.set_ylabel('Fault Type')
    plt.tight_layout()
    plt.savefig(output_dir / 'physics_group_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()

    df.to_csv(output_dir / 'physics_group_importance.csv')
    df_mean.to_csv(output_dir / 'physics_group_importance_per_feature_mean.csv')
    df_median.to_csv(output_dir / 'physics_group_importance_per_feature_median.csv')
    pd.Series(group_counts).to_csv(output_dir / 'physics_group_feature_counts.csv', header=['n_features'])

    return df, df_mean, df_median, group_counts


def create_comparative_analysis(shap_results, feature_names, output_dir):
    """Compare which features are important across multiple fault types.

    V6 FIX (found during the pipeline-bug fix/rerun, 2026-09-07): this
    function previously took `results` and used
    RandomForestClassifier.feature_importances_ (Gini/MDI) as `importance`,
    saved to all_feature_importance.csv and cited in the report's "top
    individual features" example as if it were SHAP -- the same
    Gini-mislabeled-as-SHAP bug already fixed once in
    create_physics_group_summary() (see its own docstring), just missed in
    this second, separate function. Fixed the same way: take `shap_results`
    (real shap.TreeExplainer output) and use mean(|SHAP value|) per feature.
    """

    print("\nCreating comparative analysis (from real SHAP values)...")

    # Get importance for all features across all labels
    all_importance = np.zeros((len(feature_names), len(shap_results)))
    fault_names_ordered = list(shap_results.keys())

    for i, (fault_name, data) in enumerate(shap_results.items()):
        shap_values = np.asarray(data['shap_values'])
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]
        all_importance[:, i] = np.abs(shap_values).mean(axis=0)

    # Find features important for multiple fault types
    # Threshold: top 10% of importance for each label
    thresholds = np.percentile(all_importance, 90, axis=0)
    important_mask = all_importance > thresholds

    # Count how many fault types each feature is important for
    importance_count = important_mask.sum(axis=1)

    # Features important for 3+ fault types
    multi_important_idx = np.where(importance_count >= 3)[0]

    if len(multi_important_idx) > 0:
        print("\n  Features important for 3+ fault types:")
        for idx in multi_important_idx[:10]:  # Top 10
            fname = feature_names[idx] if idx < len(feature_names) else f'Feature_{idx}'
            print(f"    {fname}: {importance_count[idx]} fault types")

    # Create figure: feature importance across fault types
    fig, ax = plt.subplots(figsize=(14, 10))

    # Select top 20 most consistently important features
    mean_importance = all_importance.mean(axis=1)
    top_idx = np.argsort(mean_importance)[-20:][::-1]

    data_plot = all_importance[top_idx, :]
    feature_names_plot = [feature_names[i] if i < len(feature_names) else f'F{i}' for i in top_idx]

    sns.heatmap(data_plot, annot=False, cmap='viridis', ax=ax,
                xticklabels=fault_names_ordered, yticklabels=feature_names_plot,
                cbar_kws={'label': 'Importance'})
    ax.set_title('Top 20 Features: Importance Across Fault Types', fontsize=14)
    ax.set_xlabel('Fault Type')
    ax.set_ylabel('Feature')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_importance_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Save detailed results
    importance_df = pd.DataFrame(
        all_importance,
        index=feature_names,
        columns=fault_names_ordered
    )
    importance_df['mean'] = importance_df.mean(axis=1)
    importance_df['std'] = importance_df.std(axis=1)
    importance_df['n_important'] = importance_count
    importance_df = importance_df.sort_values('mean', ascending=False)
    importance_df.to_csv(output_dir / 'all_feature_importance.csv')

    return importance_df


def create_shap_summary_plots(shap_results, feature_names, output_dir):
    """SHAP summary plot per category."""
    for fault_name, data in shap_results.items():
        shap_values = data['shap_values']
        X_explain = data['X_explain']

        # Create summary plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_explain, feature_names=feature_names,
                         show=False, max_display=15)
        plt.title(f'SHAP Summary: {fault_name}')
        plt.tight_layout()

        # Clean filename
        fname = fault_name.replace('/', '_').replace(' ', '_')
        plt.savefig(output_dir / f'shap_summary_{fname}.png', dpi=150, bbox_inches='tight')
        plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument('--step', choices=sorted(MODEL_PKL), required=True)
    step = parser.parse_args().step
    out = output_dir(step)
    out.mkdir(exist_ok=True)
    print(f"SHAP of {MODEL_PKL[step]} | {datetime.now()}")
    m = load_model(step)
    feature_names = m['feature_names']
    values = shap_per_category(m['model'], m['X_test'])
    shap_results = {name: {'shap_values': values[col][rows],
                           'X_explain': m['X_test'][rows]}
                    for name, (col, rows) in m['groups'].items()}

    importance_df = create_comparative_analysis(shap_results, feature_names,
                                                out)
    physics_df, physics_df_mean, physics_df_median, group_counts = (
        create_physics_group_summary(shap_results, feature_names, out))
    create_shap_summary_plots(shap_results, feature_names, out)

    summary = {
        'timestamp': datetime.now().isoformat(),
        'step': step,
        'model': str(m['pkl']),
        'n_test': int(len(m['y_test'])),
        'categories': list(shap_results),
        'n_explained_per_category': {
            name: int(r['X_explain'].shape[0])
            for name, r in shap_results.items()},
    }
    with open(out / 'analysis_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    write_run_record(out, [COOKED / 'features_engineered.pkl', m['pkl']])

    print(f"Physics-group feature counts:\n{group_counts}")
    print(f"Group sum (%):\n{physics_df.to_string()}")
    print(f"Per-feature mean (%):\n{physics_df_mean.to_string()}")
    print(f"Per-feature median (%):\n{physics_df_median.to_string()}")
    print("Top 10 features, mean |SHAP| over categories:")
    for k, (fname, row) in enumerate(importance_df.head(10).iterrows(), 1):
        print(f"  {k}. {fname}: {row['mean']:.4f} (std={row['std']:.4f})")
    print(f"Results in {out}")


if __name__ == '__main__':
    main()
