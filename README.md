# SPIRAL2 LLRF Anomaly Detection Pipeline

A comprehensive machine learning pipeline for detecting, classifying, and analyzing anomalies in the SPIRAL2 Low-Level Radio Frequency (LLRF) system at GANIL.

## Overview

Fault detection and diagnosis on SPIRAL2 LLRF postmortem records. Labels come from the Classify_PostMortemFile ground truth (one category per event, seven fault categories plus Normal). Results are in `analysis/results_manifest/` (one YAML per step, written by the step itself); the report cites them through generated macros.

## Project Structure

```
anomalies_exploration/
│
├── README.md                    # This file
│
├── pipeline/                    # Production Pipeline (CRITICAL)
│   ├── 00_scripts/             # Core processing scripts (prepare_01 → prepare_10)
│   ├── 01_slurm/               # SLURM job submission scripts
│   ├── 02_config/              # Configuration files (requirements_cluster.txt)
│   └── 03_logs/                # Execution logs
│
├── analysis/                    # Analysis & Results
│   ├── notebooks/              # Jupyter analysis notebooks (01-10)
│   ├── scripts/                # Python analysis scripts (analyze_phase08-10)
│   ├── documentation/          # Technical documentation
│   ├── outputs/                # Generated figures and reports
│   └── templates/              # Notebook templates
│
├── development/                 # Development & Experimentation
│   └── notebooks/              # Development/experimental notebooks
│
├── utilities/                   # Tools & Utilities
│   ├── data_preparation/       # Feature aggregation, data loading
│   ├── diagnostics/            # Debug and diagnostic scripts
│   └── testing/                # Test scripts
│
├── docs/                        # Project Documentation
│   ├── RESTRUCTURE_SUMMARY.md
│   ├── GIT_PREPARATION_CHECKLIST.md
│   ├── PIPELINE_GUIDE.md
│   └── ... (all markdown documentation)
│
├── logs/                        # All log files
│   └── *.log, *.out, *.err
│
├── .claude/                     # Claude Code configuration
│   └── instructions/           # Project instructions
│
├── inputs/                      # Reference papers and documentation
│
├── archive/                     # Archived/Legacy Files (not tracked in git)
│   ├── cluster_scripts/        # Legacy cluster scripts
│   ├── cluster_slurm/          # Legacy SLURM scripts
│   ├── cluster_notebooks/      # Legacy notebooks
│   ├── notebook_builders/      # One-time notebook creation scripts
│   ├── maintenance_scripts/    # Notebook fixers and maintenance
│   ├── setup_scripts/          # Setup and installation scripts
│   └── testing_scripts/        # Old test scripts
│
├── requirements_cluster.txt     # Cluster dependencies
└── environment.yml              # Conda environment specification
```

## Pipeline steps

| Step | Script | Task |
|---|---|---|
| extract | `prepare_data_cluster_v8.py` | Features per event (physics families, statistical, temporal; precursor columns from the 34 ms window before the trigger) |
| 00 | `data_attrition_chain.py` | Raw files to dataset, event counts per stage |
| 04, 04a | `prepare_04_anomaly_baseline*.py`, `prepare_04a_dl_anomaly.py` | Unsupervised anomaly detection |
| 05 | `prepare_05_phase0_precursor.py` | Fault vs normal from the pre-trigger window; lead-time probe and controls (`investigate_precursor_lead_time*.py`) |
| 05a | `prepare_05a_event_sequence_lstm.py` | Event-sequence LSTM |
| 06, 06a, 06b | `prepare_06*_*.py` | Fault vs normal, full record (RF, XGBoost, DL) and pre-trigger columns |
| 08 | `prepare_08_phase3a_rootcause.py` | Fault category, multi-class RF on the fault events |
| 09, 09b, 09c | `prepare_09*_*.py` | Subtype clustering within categories |
| 10 | `prepare_10_enhanced_shap_analysis.py`, `save_physics_group_shap_manifest.py` | SHAP of the step 05, 06, 06b and 08 RFs (`--step`), per fault category, physics-group importance |
| 10 | `phase3_weakness_diagnosis.py` | Imbalance, confusion, learning curves |

## Setup (CC-IN2P3)

Site paths live in one file, `config/paths.env` (data store, Python environment, sibling repositories, dataset of record). Python reads the exported `LLRF_*` variables and fails if they are missing. Submit from inside the clone.
On a new site, copy `config/paths.example.env` to `config/paths.env` and set the paths. The public export (github.com/aghribi/LLRF_SP2_pipeline) carries neither the site configs nor the Slurm scripts.

Feature extraction takes the onset (`informatic` writes `cooked_data_v8`, the dataset of record; `ampt` writes `cooked_data_v8_ampt`). Every step script takes the dataset name and sources `pipeline/01_slurm/dataset.sh`, which sets `SPIRAL2_COOKED_DIR`. Manifests of a dataset other than the one of record go to `analysis/results_manifest_<dataset>/`.

```bash
cd <clone>                    # on CC-IN2P3: $LLRF_CODE
source config/paths.env       # interactive shells; Slurm scripts do it themselves
sbatch pipeline/01_slurm/submit_extract.sh informatic
sbatch pipeline/01_slurm/submit_08_phase3a_rootcause.sh v8
squeue -u $USER
```

Notebooks read the same `LLRF_*` variables, so the kernel must start from a shell that sourced `config/paths.env`:

```bash
source config/paths.env
"$LLRF_ENV/bin/jupyter" nbconvert --to notebook --execute analysis/notebooks/08_rootcause_analysis.ipynb
```

### Running Analysis Scripts

```bash
cd analysis/scripts
python analyze_phase08.py  # Root cause analysis
python analyze_phase09.py  # Clustering analysis
python analyze_phase10.py  # Comprehensive dashboard
```

## Data and versions

Data store on CC-IN2P3: `$LLRF_STORE/`. Each folder carries a `PROVENANCE.md`.

```
raw_data/                     post-mortem files 2019-2025 (14,232 files, manifest in manifests/)
labels/classify_postmortem/   ground-truth labels (Classify_PostMortemFile, fork m4cast/Classify_PostMortemFile)
cooked_data/                  V2 extraction (old label scheme)
cooked_data_v3 ... _v7/       V3 to V7 extractions, step_* = pipeline step outputs
epics_data/                   EPICS archiver extraction, precursor and heat-load observer work
d1_windows_v8/                L-D1 stage 1 windows (time to onset), working copy at CRIANN
tfm_weights/                  foundation-model weights (TabPFN, TabICL, EpICL), owner-only; working copy at CRIANN
criann_runs/                  one folder per CRIANN job: logs and run.<script>.json
legacy/                       earlier outputs and Charly Lassalle's LLRF material
manifests/                    per-file sha256 manifests
run_index.parquet             one row per stored run
```

Run index, rebuilt on CC from this clone:

```bash
python pipeline/00_scripts/build_run_index.py --root "$LLRF_STORE"
python pipeline/00_scripts/build_run_index.py --root "$LLRF_STORE" --dry-run
```

CRIANN (GPU steps). CC holds the primary copy of everything; the CRIANN folder `~/work_space/projects_active/ML@GANIL/` keeps the clone, the environments (`envs/`) and working copies of inputs (`_llrf_data/`, deletable, re-copied from CC with `manifests/`). The home quota is 50 GB; `submit_tabular_fm.sh` warns above 85 %. After a job, its logs go to `criann_runs/<job>/` with a `run.<script>.json` record, through the laptop (no direct CRIANN to CC route), sha256 checked at CC against `manifests/criann_runs.sha256.json`, then are removed from CRIANN; the run index is rebuilt on CC.

Versions. Extraction code is one file per version (`pipeline/00_scripts/prepare_data_cluster_vN.py`) on `main`; a release is an annotated tag. Each results manifest records `code_branch`, `code_version`, `code_commit`, the Slurm job and the sha256 of its dataset.

| Tag | Commit | Dataset | Labels | Notes |
|---|---|---|---|---|
| `v5.0` | `69631a8` | `cooked_data_v3`, `_v4`, `_v5` | `LLRF_result_PRE_feedforward_fix_20260909.csv` | V3 ground-truth labels, V4 trigger alignment, V5 AMPT onset. Runs preceded the commit. |
| `v6.0` | `f68c8b8` | `cooked_data_v6` | `LLRF_result_PRE_feedforward_fix_20260909.csv` | Normalisation-order fix. Run preceded the commit. Branch `v6` = state before V7. |
| `v7.0` | `a604cec` | `cooked_data_v7` | `LLRF_result.csv` | Feed-forward filter fix. Results manifest identical to Zenodo 7.0.0, [doi:10.5281/zenodo.22729653](https://doi.org/10.5281/zenodo.22729653). |
| `v7.1` | `0190f79` | `cooked_data_v7` | `LLRF_result.csv` | EPICS precursor validation, report fixes. |

Archived working copies: branches `archive/mac-2025`, `archive/cca-2026`.

## Key Features

- **Data Loading**: Read binary LLRF files using PyPostMortem
- **Quality Filtering**: Filter events by operational parameters
- **Feature Engineering**: Domain-specific + statistical features
- **Anomaly Detection**: Multiple algorithms (Isolation Forest, DBSCAN, Autoencoders)
- **Classification**: Supervised learning for fault categorization
- **Explainability**: SHAP, LIME, causal inference, physics-informed interpretations
- **Visualization**: Interactive dashboards for monitoring

## Results

Every result is in `analysis/results_manifest/*.yaml`, written by the pipeline through `utilities/reporting/manifest.py`. The report cites them through macros generated by `report/code/generate_macros.py`.

## Documentation

- [PIPELINE_GUIDE.md](docs/PIPELINE_GUIDE.md) - Complete pipeline guide
- [RESTRUCTURE_SUMMARY.md](docs/RESTRUCTURE_SUMMARY.md) - Recent restructuring changes
- [GIT_PREPARATION_CHECKLIST.md](docs/GIT_PREPARATION_CHECKLIST.md) - Git preparation guide
- [ANOMALY_DETECTION_STRATEGY.md](docs/ANOMALY_DETECTION_STRATEGY.md) - Comprehensive methodology
- [DOCUMENTATION_08_Root_Cause_Analysis.md](analysis/documentation/DOCUMENTATION_08_Root_Cause_Analysis.md) - Phase 08 details

## Testing

Validation tests are archived in `archive/testing_scripts/`:
```bash
# Tests have been moved to archive - pipeline validated and working
ls archive/testing_scripts/
```

## Git Workflow

### Files Tracked in Git
- ✅ `README.md` - Main documentation
- ✅ `pipeline/` - Production pipeline scripts
- ✅ `analysis/` - Analysis notebooks and documentation
- ✅ `development/` - Development notebooks
- ✅ `utilities/` - Utility scripts
- ✅ `docs/` - Pure documentation only (filtered, see exclusions below)
- ✅ `requirements_cluster.txt`, `environment.yml`

### Files Excluded (see [.gitignore](.gitignore))
- ❌ `.claude/` - Claude configuration and temporary documents
  - `.claude/docs_archive/` - Working documents (22 files: summaries, plans, status, fixes)
  - `.claude/instructions/` - Project instructions
- ❌ `inputs/` - Reference papers (too large)
- ❌ `logs/` - All log files
- ❌ `archive/` - Archived/legacy files
- ❌ `anomalies_exploration/` - Old symlink
- ❌ `*.pkl`, `*.h5`, `*.npy` - Large data files (stored in $LLRF_STORE)
- ❌ `*.out`, `*.err`, `*.log` - Log files
- ❌ `__pycache__/`, `.ipynb_checkpoints/` - Python cache

## Contact

**Project**: SPIRAL2 LLRF Anomaly Detection
**Institution**: GANIL (Grand Accélérateur National d'Ions Lourds)
**Team**: M4CAST
**Email**: adnan.ghribi@ganil.fr

## License

Code: MIT (`LICENSE`). The `epics/` folder, the Slurm scripts and the site configs stay in the private repository and are not part of the public export. Foundation-model weights (TabPFN, TabICL, EpICL) are not redistributed: each comes under its own licence from its publisher.
