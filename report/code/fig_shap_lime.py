#!/usr/bin/env python3
"""SHAP summary and LIME single-instance explanation figures
(fig:shap_summary, fig:lime_example, 05_explainability.tex).

Both explain the step 08 root-cause Random Forest
(prepare_10_enhanced_shap_analysis.load_model('08')) for one category, RF
regulation out of tolerance: SHAP of that class over the whole test split,
LIME of one test event of that category the model assigns to it with
probability > 0.9.

Must run under env_llrfspiral2 (sklearn/shap/lime versions installed there).
"""
import sys
from pathlib import Path

import numpy as np

PIPELINE_SCRIPTS = str(Path(__file__).resolve().parents[2] / "pipeline" / "00_scripts")
sys.path.insert(0, PIPELINE_SCRIPTS)

from prepare_10_enhanced_shap_analysis import load_model, shap_per_category  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from plot_style import SINGLE_COL_WIDTH, apply_style, savefig_pdf, DIVERGING_CMAP, OKABE_ITO  # noqa: E402

FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
TARGET_CATEGORY = "RF regulation out of tolerance"
TOP_N = 12


def fig_shap_summary(shap_values, X_explain, feature_names, category):
    import matplotlib.pyplot as plt

    mean_abs = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(-mean_abs)[:TOP_N]

    apply_style()
    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH, SINGLE_COL_WIDTH * 1.1))

    rng = np.random.RandomState(0)
    cmap = plt.get_cmap(DIVERGING_CMAP)
    for row, fi in enumerate(top_idx[::-1]):
        vals = shap_values[:, fi]
        fvals = X_explain[:, fi]
        # Normalize feature values to [0, 1] for color, robust to outliers (clip at 5/95 pct).
        lo, hi = np.percentile(fvals, [5, 95])
        norm = np.clip((fvals - lo) / (hi - lo + 1e-12), 0, 1)
        jitter = (rng.rand(len(vals)) - 0.5) * 0.6
        ax.scatter(vals, np.full_like(vals, row) + jitter, c=norm, cmap=cmap,
                   s=4, alpha=0.75, linewidths=0)

    ax.set_yticks(range(len(top_idx)))
    ax.set_yticklabels([feature_names[i] for i in top_idx[::-1]], fontsize=5.5)
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_xlabel("SHAP value (impact on model output)")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.05, pad=0.03)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature value", fontsize=6.5)
    cbar.ax.tick_params(labelsize=6)

    ax.set_title(category, fontsize=7)
    fig.tight_layout()
    out = FIG_DIR / "shap_summary.pdf"
    savefig_pdf(fig, out)
    print(f"Wrote {out}")


def fig_lime_example(model, X_train, X_test, y_test, feature_names,
                     categories, k):
    import matplotlib.pyplot as plt
    from lime.lime_tabular import LimeTabularExplainer

    apply_style()
    category = categories[k]
    explainer = LimeTabularExplainer(
        X_train, feature_names=feature_names, class_names=categories,
        discretize_continuous=True, random_state=42,
    )
    proba = model.predict_proba(X_test)[:, k]
    # A confident true positive, the case an operator would see explained.
    candidates = np.flatnonzero((y_test == model.classes_[k]) & (proba > 0.9))
    if len(candidates) == 0:
        raise SystemExit(f"No {category} test event with probability > 0.9")
    inst_idx = candidates[0]

    exp = explainer.explain_instance(X_test[inst_idx], model.predict_proba,
                                     labels=(k,), num_features=TOP_N)
    pairs = exp.as_list(label=k)
    labels = [p[0] for p in pairs][::-1]
    values = [p[1] for p in pairs][::-1]
    colors = [OKABE_ITO["vermillion"] if v > 0 else OKABE_ITO["blue"] for v in values]

    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH, SINGLE_COL_WIDTH * 0.95))
    ax.barh(range(len(labels)), values, color=colors, height=0.6)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=5.3)
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_xlabel("LIME local contribution")
    ax.set_title(f"{category}\n(model confidence: {proba[inst_idx]:.2f})", fontsize=6.8)
    fig.tight_layout()
    out = FIG_DIR / "lime_example.pdf"
    savefig_pdf(fig, out)
    print(f"Wrote {out}")


def main():
    rc = load_model('08')
    rc['categories'] = list(rc['groups'])
    k = rc['categories'].index(TARGET_CATEGORY)
    shap_values = shap_per_category(rc['model'], rc['X_test'])[k]
    fig_shap_summary(shap_values, rc['X_test'], rc['feature_names'],
                     TARGET_CATEGORY)
    fig_lime_example(rc['model'], rc['X_train'], rc['X_test'], rc['y_test'],
                     rc['feature_names'], rc['categories'], k)


if __name__ == "__main__":
    main()
