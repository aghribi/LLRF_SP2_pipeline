#!/usr/bin/env python3
"""
Manifest of the physics-group SHAP importance per fault category
(prepare_10_enhanced_shap_analysis.py --step output, TreeSHAP of that
step's Random Forest). Phase 10_physics_group_shap for step 08,
10_physics_group_shap_step<step> otherwise. The per-feature mean is the primary metric,
since the group sizes differ by an order of magnitude; the group sum and
the per-feature median are reported alongside it.
"""
import argparse
import sys
from pathlib import Path
import json

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utilities.reporting.manifest import save_manifest
sys.path.insert(0, str(Path(__file__).parent))
from prepare_10_enhanced_shap_analysis import COOKED, MODEL_PKL, output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument('--step', choices=sorted(MODEL_PKL), required=True)
    step = parser.parse_args().step
    OUTPUT_DIR = output_dir(step)
    phase = ('10_physics_group_shap' if step == '08'
             else f'10_physics_group_shap_step{step}')
    df_sum = pd.read_csv(OUTPUT_DIR / 'physics_group_importance.csv', index_col=0)
    df_mean = pd.read_csv(OUTPUT_DIR / 'physics_group_importance_per_feature_mean.csv', index_col=0)
    df_median = pd.read_csv(OUTPUT_DIR / 'physics_group_importance_per_feature_median.csv', index_col=0)
    counts = pd.read_csv(OUTPUT_DIR / 'physics_group_feature_counts.csv', index_col=0)['n_features']
    with open(OUTPUT_DIR / 'analysis_summary.json') as f:
        summary = json.load(f)

    print("Physics-group SHAP importance, per-feature-MEAN (%), per fault category:")
    print(df_mean.round(1).to_string())
    print("\nPhysics-group SHAP importance, per-feature-MEDIAN (%), per fault category:")
    print(df_median.round(1).to_string())
    print("\nPhysics-group SHAP importance, group SUM (%), per fault category:")
    print(df_sum.round(1).to_string())
    print("\nFeature counts per group:")
    print(counts.to_string())

    metrics = {}
    for category, row in df_mean.iterrows():
        slug = category.lower().replace(' ', '_').replace('/', '_')
        top_group = row.idxmax()
        metrics[f'{slug}_top_group'] = {'value': str(top_group), 'fmt': None,
                                          'label': f'{category}: dominant physics-group, per-feature-mean SHAP (%)'}
        metrics[f'{slug}_top_group_mean_pct'] = {'value': float(row[top_group]), 'fmt': '.1f',
                                                   'label': f'{category}: {top_group} share of per-feature-mean SHAP importance (%)'}
        # Also expose the sum-based top group for direct comparison, since it can differ from the mean-based one.
        sum_row = df_sum.loc[category]
        sum_top_group = sum_row.idxmax()
        metrics[f'{slug}_top_group_by_sum'] = {'value': str(sum_top_group), 'fmt': None,
                                                 'label': f'{category}: dominant physics-group, group-sum SHAP (%) -- may differ from the per-feature-mean top group'}
        metrics[f'{slug}_top_group_sum_pct'] = {'value': float(sum_row[sum_top_group]), 'fmt': '.1f',
                                                  'label': f'{category}: {sum_top_group} share of group-sum SHAP importance (%)'}
        # Median top group, exposed for direct comparison -- far more robust
        # to a single outlier feature than the mean, but degenerate (often
        # 0% or 100%) at these small (4-8 feature) group sizes, so reported
        # as a complementary check, not a replacement primary metric.
        median_row = df_median.loc[category]
        median_top_group = median_row.idxmax()
        metrics[f'{slug}_top_group_by_median'] = {'value': str(median_top_group), 'fmt': None,
                                                     'label': f'{category}: dominant physics-group, per-feature-median SHAP (%) -- robust to single-feature outliers but degenerate at small group sizes'}
        metrics[f'{slug}_top_group_median_pct'] = {'value': float(median_row[median_top_group]), 'fmt': '.1f',
                                                      'label': f'{category}: {median_top_group} share of per-feature-median SHAP importance (%)'}

    for group in df_mean.columns:
        metrics[f'n_features_{group.lower().replace(" ", "_").replace("/", "_")}'] = {
            'value': int(counts[group]), 'fmt': None,
            'label': f'Number of features classified into the {group} group',
        }
    metrics['n_features_physics_informed_total'] = {
        'value': int(counts[['Effective Decay', 'Detuning', 'Microphonics', 'RF Mismatch',
                              'Modulator Command', 'Phase Stability', 'RF Power Flow']].sum()),
        'fmt': None,
        'label': 'Total features across the seven named physics-informed families combined',
    }

    save_manifest(
        phase=phase,
        metrics=metrics,
        pipeline_run={
            'dataset_version': (lambda _n: _n.upper() if _n else 'V2')(COOKED.name.replace('cooked_data', '').lstrip('_')),
            'dataset_path': str(COOKED / 'features_engineered.pkl'),
            'script': f'pipeline/00_scripts/prepare_10_enhanced_shap_analysis.py --step {step}',
        },
        meta={
            'grouping_method': (
                "Exact-name / prefix / suffix classification by the actual "
                "engineer_features() code section that produced each feature "
                "(effective decay, detuning, microphonics, RF mismatch, "
                "modulator command, phase stability, RF power flow: the "
                "seven families in Appendix A; plus Statistical, Temporal, "
                "Metadata/Status, Other), with no "
                "'Other' fallback (get_physics_group() in "
                "physics_groups.py)."
            ),
            'primary_metric_is_per_feature_mean': (
                "The seven physics-informed families total only "
                f"{int(counts[['Effective Decay','Detuning','Microphonics','RF Mismatch','Modulator Command','Phase Stability','RF Power Flow']].sum())} "
                f"features combined, versus {int(counts['Statistical'])} Statistical and {int(counts['Temporal'])} Temporal -- "
                "a group-SUM comparison structurally favors the larger groups "
                "regardless of per-feature informativeness, so the per-feature "
                "MEAN (dividing out this count imbalance) is the metric this "
                "manifest treats as primary; the sum-based table is exposed "
                "alongside it for direct comparison, not hidden."
            ),
            'full_mean_table_pct': df_mean.round(2).to_dict(orient='index'),
            'full_sum_table_pct': df_sum.round(2).to_dict(orient='index'),
            'feature_counts_per_group': counts.to_dict(),
            'model': summary['model'],
            'step': summary['step'],
            'n_test': summary['n_test'],
            'n_explained_per_category': summary['n_explained_per_category'],
        },
    )
    print(f"\nSaved manifest: {phase}.yaml")


if __name__ == '__main__':
    main()
