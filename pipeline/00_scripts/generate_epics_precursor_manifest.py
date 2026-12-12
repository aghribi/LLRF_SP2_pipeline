"""Consolidate the EPICS-telemetry precursor-validation work (matched-pair
Mahalanobis distance, temporal-block-CV classifier, VAE, LSTM-attention, the
curated 8-channel observer, the heat-load-channel extension, and the
arbitrary-reference-point specificity check) into a results_manifest, so the
new report section cites real, traceable numbers like every other phase.

Source data: the small summary JSON files under analysis/epics_precursor/,
rsynced read-only from cca ($LLRF_STORE/epics_data/
precursor_work/*.json*) -- see pipeline/PIPELINE_DIAGRAM.md-adjacent
epics_data/scripts/*.py and heatload_obs_work/*.py (also on cca) for the
model code itself, not reproduced here. This script only aggregates their
already-computed output; it does not retrain anything.

Run: python pipeline/00_scripts/generate_epics_precursor_manifest.py
"""
import argparse
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utilities.reporting.manifest import save_manifest
import os
LLRF_STORE = os.environ['LLRF_STORE']

DATA_DIR = Path(__file__).resolve().parents[2] / "analysis" / "epics_precursor"

FAULT_TYPES = [
    "Absence autorisation RF", "Claquage ou quench cavité",
    "Dép seuil de sécurité RF", "Rég signal RF hors tolérance",
]

# Same French -> English mapping already established elsewhere in the report
# (e.g. sections/05_explainability.tex's \MetricOneZeroPhysicsGroupShap... macros),
# used here only for metric-key/macro-name slugs -- prose and \meta keep the
# real French category name too, per the report's translation convention
# (English leads, French kept once for traceability).
FAULT_TYPE_EN = {
    "Absence autorisation RF": "RfAuthorizationAbsent",
    "Claquage ou quench cavité": "CavityQuenchBreakdown",
    "Dép seuil de sécurité RF": "RfSafetyThresholdExceeded",
    "Rég signal RF hors tolérance": "RfRegulationOutOfTolerance",
}


def load(name):
    with open(DATA_DIR / name) as f:
        return json.load(f)


def compute(load):
    """Metrics and meta from one set of result files (load(name) -> parsed JSON)."""
    mega = load("heatload_mega_analysis_results.json")
    population = load("full_population.json")
    curated = load("heatload_curated_results.json")
    lstm = load("heatload_lstm_results.json")
    vae = load("heatload_vae_results.json")
    contrastive = load("contrastive_results.json")

    # ---- Cross-slice aggregates over the full mega-analysis (Approach A/B + root-cause) ----
    all_slices = {k: v for k, v in mega.items() if v.get("n_fault") is not None
                  and "approach_b" in v}
    n_slices_total = len(mega)
    n_slices_analyzable = len(all_slices)

    slices_with_sig_channel = 0
    slices_with_sig_heatload_channel = 0
    n_heatload_channel_tests = 0
    n_heatload_channel_sig = 0
    approach_a_aucs = []
    for v in all_slices.values():
        rc = v.get("root_cause") or []
        sig = [r for r in rc if r["bonferroni_significant"]]
        if sig:
            slices_with_sig_channel += 1
        hl = [r for r in rc if r["is_heatload"]]
        hl_sig = [r for r in hl if r["bonferroni_significant"]]
        n_heatload_channel_tests += len(hl)
        n_heatload_channel_sig += len(hl_sig)
        if hl_sig:
            slices_with_sig_heatload_channel += 1
        a = v.get("approach_a", {})
        if a.get("status") == "ok":
            approach_a_aucs.append(a["auc"])

    # ---- Per-fault-type headline numbers, "ALL" scope (best-powered slice per fault type) ----
    def all_scope(fault_type):
        return mega.get(f"{fault_type} | ALL", {})

    approach_a_all_by_type = {ft: all_scope(ft).get("approach_a", {}).get("auc") for ft in FAULT_TYPES}
    approach_b_all_by_type = {
        ft: all_scope(ft).get("approach_b", {}) for ft in FAULT_TYPES
    }

    curated_vs_full = {
        ft: {"full_auc": curated[ft]["full_auc"], "curated_auc": curated[ft]["curated_auc"],
             "delta": curated[ft]["curated_auc"] - curated[ft]["full_auc"],
             "n_curated_channels": len(curated[ft]["curated_channels"])}
        for ft in FAULT_TYPES
    }
    curated_deltas = [v["delta"] for v in curated_vs_full.values()]
    n_curated_matches_or_beats_full = sum(1 for d in curated_deltas if d >= 0)

    lstm_all_by_type = {ft: lstm.get(f"{ft} | ALL", {}) for ft in FAULT_TYPES}

    vae_best_by_type = {}
    for ft in FAULT_TYPES:
        windows = vae.get(f"{ft} | ALL", {}).get("windows", [])
        ok = [w for w in windows if w.get("status") == "ok"]
        best = max(ok, key=lambda w: w["auc"]) if ok else None
        vae_best_by_type[ft] = best

    contrastive_by_type = {}
    for ft in FAULT_TYPES:
        r = contrastive[ft]
        real_fault = np.array(r["real_fault_proba"])
        real_normal = np.array(r["real_normal_proba"])
        arbitrary = np.array(r["arbitrary_proba"])
        contrastive_by_type[ft] = {
            "auc": r["auc"],
            "real_fault_mean": float(real_fault.mean()), "real_fault_median": float(np.median(real_fault)),
            "real_normal_mean": float(real_normal.mean()), "real_normal_median": float(np.median(real_normal)),
            "arbitrary_mean": float(arbitrary.mean()) if len(arbitrary) else None,
            "arbitrary_median": float(np.median(arbitrary)) if len(arbitrary) else None,
            "n_arbitrary": len(arbitrary),
        }

    channels = {r["pattern"] for v in all_slices.values() for r in v.get("root_cause") or []}
    heatload_channels = {r["pattern"] for v in all_slices.values() for r in v.get("root_cause") or [] if r["is_heatload"]}

    # ---- Assemble manifest ----
    metrics = {
        "n_epics_channels_base": {"value": len(channels) - len(heatload_channels), "fmt": None, "label": "Base EPICS channel ensemble size"},
        "n_heatload_channels_added": {"value": len(heatload_channels), "fmt": None, "label": "Heat-load-observer channels added (one per architecture, CMA02-12 only)"},
        "n_fault_events_full_population": {"value": len(population["fault"]), "fmt": None, "label": "Fault events in the full EPICS-matched population"},
        "n_normal_events_full_population": {"value": len(population["normal"]), "fmt": None, "label": "Normal events in the full EPICS-matched population"},
        "n_slices_total": {"value": n_slices_total, "fmt": None, "label": "Fault-type x scope slices attempted"},
        "n_slices_analyzable": {"value": n_slices_analyzable, "fmt": None, "label": "Slices meeting the >=15-event minimum"},
        "n_slices_with_significant_channel": {"value": slices_with_sig_channel, "fmt": None, "label": "Analyzable slices with >=1 Bonferroni-significant root-cause channel"},
        "n_slices_with_significant_heatload_channel": {"value": slices_with_sig_heatload_channel, "fmt": None, "label": "Analyzable slices with >=1 Bonferroni-significant HEATLOAD_* channel"},
        "n_heatload_channel_tests": {"value": n_heatload_channel_tests, "fmt": None, "label": "Total heat-load-channel significance tests across all slices"},
        "n_heatload_channel_significant": {"value": n_heatload_channel_sig, "fmt": None, "label": "Heat-load-channel tests reaching Bonferroni significance"},
        "approach_a_median_auc_all_slices": {"value": float(np.median(approach_a_aucs)), "fmt": ".3f", "label": "Median Approach-A (temporal-block RF classifier) AUC across all analyzable slices"},
        "n_curated_matches_or_beats_full": {"value": n_curated_matches_or_beats_full, "fmt": None, "label": "Fault types where the curated 8-channel LSTM AUC >= the full ensemble AUC"},
        "n_fault_types_curated_comparison": {"value": len(FAULT_TYPES), "fmt": None, "label": "Fault types with a curated-vs-full LSTM comparison"},
    }
    for ft, v in approach_a_all_by_type.items():
        if v is not None:
            slug = FAULT_TYPE_EN[ft]
            metrics[f"approach_a_auc_{slug}"] = {"value": v, "fmt": ".3f",
                                                  "label": f"Approach A (temporal-block RF) AUC, {ft}, all cryomodules"}
    for ft, b in approach_b_all_by_type.items():
        if b.get("status") != "ok":
            continue
        slug = FAULT_TYPE_EN[ft]
        metrics[f"approach_b_near_median_{slug}"] = {"value": b["near_median"], "fmt": ".2f",
                                                       "label": f"Approach B near-trigger matched-pair median Mahalanobis-distance difference, {ft}"}
        metrics[f"approach_b_near_wilcoxon_p_{slug}"] = {"value": b["near_wilcoxon_p"], "fmt": ".2e",
                                                           "label": f"Approach B near-trigger Wilcoxon signed-rank p-value, {ft}"}
        metrics[f"approach_b_near_frac_pos_{slug}"] = {"value": b["near_frac_pos"], "fmt": ".1%",
                                                         "label": f"Approach B fraction of matched pairs with fault more anomalous than control (near-trigger), {ft}"}
        metrics[f"approach_b_n_matched_{slug}"] = {"value": b["n_matched"], "fmt": None,
                                                     "label": f"Approach B matched fault-control pairs, {ft}, all cryomodules"}
    for ft, v in curated_vs_full.items():
        slug = FAULT_TYPE_EN[ft]
        metrics[f"lstm_full_auc_{slug}"] = {"value": v["full_auc"], "fmt": ".3f",
                                             "label": f"Full 23(+6)-channel LSTM-attention AUC, {ft}"}
        metrics[f"lstm_curated_auc_{slug}"] = {"value": v["curated_auc"], "fmt": ".3f",
                                                "label": f"Curated 8-channel LSTM-attention AUC, {ft}"}
    for ft, best in vae_best_by_type.items():
        if best is None:
            continue
        slug = FAULT_TYPE_EN[ft]
        metrics[f"vae_best_window_auc_{slug}"] = {"value": best["auc"], "fmt": ".3f",
                                                    "label": f"VAE best-window AUC, {ft}, all cryomodules"}
    for ft, v in contrastive_by_type.items():
        slug = FAULT_TYPE_EN[ft]
        metrics[f"contrastive_curated_auc_{slug}"] = {"value": v["auc"], "fmt": ".3f",
                                                        "label": f"Approach-C curated-LSTM AUC (real fault vs real normal), {ft}"}
        metrics[f"contrastive_arbitrary_median_{slug}"] = {"value": v["arbitrary_median"], "fmt": ".3f",
                                                             "label": f"Approach-C arbitrary-reference-point median predicted probability, {ft}"}
        metrics[f"contrastive_real_fault_median_{slug}"] = {"value": v["real_fault_median"], "fmt": ".3f",
                                                              "label": f"Approach-C real-fault median predicted probability, {ft}"}

    metrics["n_arbitrary_points"] = {
        "value": len(load("arbitrary_points.json")), "fmt": None,
        "label": "Approach-C arbitrary reference points (no fault, no trip)"}
    metrics["n_curated_channels"] = {
        "value": len(next(iter(curated.values()))["curated_channels"]), "fmt": None,
        "label": "Channels in the curated LSTM-attention model"}

    meta = {
            "approach_b_all_scope_by_fault_type": approach_b_all_by_type,
            "vae_best_window_by_fault_type": vae_best_by_type,
            "lstm_all_scope_confusion_by_fault_type": {
                ft: lstm_all_by_type[ft].get("confusion_matrix") for ft in FAULT_TYPES
            },
            "curated_channels_by_fault_type": {
                ft: curated[ft]["curated_channels"] for ft in FAULT_TYPES
            },
            "notes": (
                "Approach A = temporal-block-CV RandomForest on per-channel summary "
                "features (mean/std/slope/last-value over 16 bins). Approach B = "
                "Ledoit-Wolf Mahalanobis distance + PCA(90% var) reconstruction error, "
                "Hungarian-matched same-module (or same-side-penalized) real-Normal "
                "controls, near-trigger (last 4 bins) vs far-from-trigger (first 4 "
                "bins) Wilcoxon signed-rank test. Root-cause = per-channel "
                "Bonferroni-corrected breakdown of the near-window matched-pair "
                "difference. VAE = 8-dim latent reconstruction, scored separately at "
                "four discrete 1h windows (-4h..-3h .. -1h..0h). LSTM-attention = "
                "16-step/4h sequence classifier with a learned per-timestep attention "
                "weighting; curated = the same architecture retrained on only the "
                "top-8 channels by permutation importance. Approach C = arbitrary "
                "(non-event) reference timestamps scored by the curated LSTM's own "
                "temporal-block fold models, to check the precursor signal is "
                "fault-specific rather than a generic recording-boundary artifact. "
                "Heat-load extension adds 6 heat-load-observer channels (one per "
                "architecture: dense/CNN/LSTM/LSTM-attention/meta-learner/"
                "meta-learner-with-input), available only for cryomodules CMA02-12."
            ),
    }
    return metrics, meta


def sweep_stability(sweep_dir):
    """Mean, std, min, max of every numeric metric over the seed folders
    of a sweep (seed_*/ hold the torch-step outputs; the other result
    files come from DATA_DIR)."""
    values = {}
    seeds = sorted(Path(sweep_dir).glob("seed_*"))
    for seed in seeds:
        def load_seed(name, seed=seed):
            path = seed / name if (seed / name).exists() else DATA_DIR / name
            with open(path) as f:
                return json.load(f)
        for name, m in compute(load_seed)[0].items():
            if isinstance(m["value"], (int, float)) and m["value"] is not None:
                values.setdefault(name, []).append(float(m["value"]))
    stability = {}
    for name, v in values.items():
        if len(v) == len(seeds) and np.ptp(v) > 0:
            a = np.array(v)
            stability[name] = {"mean": float(a.mean()), "std": float(a.std()),
                               "min": float(a.min()), "max": float(a.max()),
                               "values": v}
    return stability, [s.name for s in seeds]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-dir", help="folder of seed_*/ outputs; adds "
                        "mean/std over seeds for every metric that varies")
    args = parser.parse_args()
    metrics, meta = compute(load)
    stability = None
    if args.sweep_dir:
        stability, seeds = sweep_stability(args.sweep_dir)
        meta["seed_sweep"] = {"dir": args.sweep_dir, "seeds": seeds}
    save_manifest(
        phase="epics_precursor_validation",
        metrics=metrics,
        pipeline_run={
            "dataset_version": "V7-derived (EPICS-matched population)",
            "dataset_path": f"cca:{LLRF_STORE}/epics_data/precursor_work/ (rsynced to analysis/epics_precursor/)",
            "slurm_job": "58717110 (Approach C, 2026-09-14), 58827209 (heat-load extension, 2026-09-15)",
            "script": "pipeline/00_scripts/generate_epics_precursor_manifest.py",
        },
        meta=meta,
        stability=stability,
    )
    print(f"Saved manifest: analysis/results_manifest/epics_precursor_validation.yaml "
          f"({len(metrics)} metrics, {len(stability or {})} with seed spread)")


if __name__ == "__main__":
    main()
