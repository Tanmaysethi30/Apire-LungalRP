# `lungalrp` — Two-Tier Clinical-to-CT Pulmonary Diagnostic System

A TRIPOD+AI and PROBAST+AI compliant two-tier pulmonary diagnostic pipeline combining:
- **Tier 1 (Zero-CT Primary Care Triage):** Availability-masked CatBoost + LightGBM ensemble distilled into a Transformer-based `ClinicalTabularEncoder` (`d=128`, learned `[MASK]` tokens), calibrated with Mask-Conditional Mondrian RAPS conformal prediction sets, GOLD 2027 / GINA 2026 red-flag escalation rules, and 5-Domain Grouped Interventional TreeSHAP explanations.
- **Tier 2 (Selective 3D Chest CT Phenotyping):** Kernel-aware, leak-free continuous 3D airway tree DAG extraction (`AirwayGraphExtractor` + `PulmonaryAirwayGNNv2`) fused via `UnifiedPulmonaryFusionNet` across three deployment modes (Clinical-Only, Opportunistic CT-Only, and Paired Clinical + CT).

## Repository Structure

```text
lungalrp/
├── src/                               # Core reusable Python package
│   ├── config.py                      # Centralized project paths
│   ├── clinical_schema.py             # 5-class taxonomy, feature tiers, CT red-flag rules
│   ├── datasets_clinical.py           # NHANES 2007-2012 ETL & schema mapping
│   ├── tier1_triage.py                # CatBoost + LightGBM ensemble + 5-domain TreeSHAP
│   ├── calibration_conformal.py       # Vector calibration, Mondrian RAPS & DCA
│   ├── extractor.py                   # 3D skeletonization -> airway DAG
│   ├── features.py                    # Morphological features (LA, WA%, Pi10, length, angles)
│   ├── tier2_ct_extractor.py          # Leak-free continuous CT airway graph extractor
│   ├── model.py                       # Baseline PulmonaryAirwayGNN (synthetic benchmark)
│   ├── dataset.py                     # SyntheticPulmonaryCohort & DGL collation
│   ├── fusion_model.py                # PulmonaryAirwayGNNv2, ClinicalTabularEncoder, FusionNet
│   └── two_tier_pipeline.py           # End-to-end TwoTierPulmonarySystem serving wrapper
├── scripts/                           # Reproducible training, evaluation & benchmark scripts
│   ├── prepare_nhanes.py              # Build NHANES 2007-2012 Tier 1 cohort
│   ├── train_tier1.py                 # Train GBDT ensemble & Mondrian RAPS gate
│   ├── train_clinical_encoder.py      # Distill ClinicalTabularEncoder from calibrated GBDT
│   ├── audit_osic_mimic_ood.py        # Zero-shot OSIC IPF OOD mimic audit + 3-mode smoke test
│   ├── prepare_nlst_cohort.py         # NLST IDC-780 T0 manifest & resumable s5cmd/TCIA downloader
│   ├── extract_nlst_graphs.py         # Parallel, checkpoint-resumable 3D airway graph caching
│   ├── train_fusion_nlst.py           # 5-fold patient-grouped CV fusion training & ablations
│   ├── run_paper_benchmark_suite.py   # Master runner for Tables 1-7 & Figures 1-7
│   ├── audit_real_ct_graphs.py        # Continuous real-CT biomarker audit (AeroPath + OSIC)
│   ├── train.py                       # Baseline synthetic GNN training
│   ├── evaluate_aeropath.py           # Legacy AeroPath evaluation
│   ├── evaluate_osic_atm22.py         # Legacy ATM'22 + OSIC evaluation
│   ├── verify_aeropath_results.py     # Legacy AeroPath 27-patient verification
│   ├── verify_kaggle_csv.py           # Legacy blind OSIC CSV verification
│   └── verify_kaggle_csv_eqdiv.py     # Legacy Gaussian-denoised OSIC CSV verification
├── outputs/paper_results/             # Tracked aggregate manuscript artifacts
│   ├── PAPER_RESULTS_SUMMARY.md       # Executive summary of all 7 experiments
│   ├── tables/                        # Tables 1-7 (.csv + LaTeX booktabs .tex)
│   └── figures/                       # Figures 1-7 (300 DPI PNG)
├── pyproject.toml                     # Package metadata & dependencies
├── requirements.txt                   # Pinned dependencies (numpy < 2)
├── .gitattributes                     # Line-ending normalization & binary markers
└── .gitignore                         # Excludes venv/, data/, external/, checkpoints/, raw outputs
```

> **Note:** Raw datasets (`data/`), external cloned repos (`external/`), model weights (`checkpoints/`), virtual environments (`venv/`), and patient-level output CSVs are intentionally excluded from Git.

## Environment Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Verify NumPy `< 2`, PyTorch, and DGL import cleanly:

```powershell
python -c "import numpy, torch, dgl; print(numpy.__version__, torch.__version__, dgl.__version__)"
```

## Reproducing the Full Validation Suite

```powershell
# Tier 1: NHANES 2007-2012 (temporal hold-out: 2011-2012, N=4,001)
python scripts/prepare_nhanes.py
python scripts/train_tier1.py
python scripts/train_clinical_encoder.py
python scripts/audit_osic_mimic_ood.py

# Stage 1: NLST IDC-780 T0 cohort (160 primary + 20 paired soft/sharp kernel scans)
python scripts/prepare_nlst_cohort.py --per-class 32 --paired-per-class 4 --download --backend s5cmd

# Stage 2: Continuous 3D airway graph caching
python scripts/extract_nlst_graphs.py --workers 4 --checkpoint-every 10

# Stage 3: 5-fold patient-grouped CV multimodal fusion & ablations
python scripts/train_fusion_nlst.py

# Stage 4: Export all 7 tables (.csv/.tex), 7 figures (300 DPI), and summary report
python scripts/run_paper_benchmark_suite.py
```

## Headline Results

Full quantitative tables, 95% bootstrap CIs, paired DeLong p-values, and dataset caveats are in [outputs/paper_results/PAPER_RESULTS_SUMMARY.md](outputs/paper_results/PAPER_RESULTS_SUMMARY.md):

| Benchmark | Key Metric | Value |
| --- | --- | --- |
| NHANES 2011-2012 (`A+B+C`, N=4,001) | Hybrid 70/30 Macro AUROC | `0.9458 [0.9383, 0.9528]` |
| NHANES Stress Tests (`30% MAR` / `MNAR`) | Hybrid 70/30 Macro AUROC | `0.9290` / `0.9233` |
| Mondrian RAPS + Red-Flags (`alpha=0.05`) | Sensitivity / Specificity / CTs Avoided | `98.44%` / `95.56%` / `74.53%` |
| Zero-Shot OSIC IPF (`FVC<80%`, n=98, `FEV1=NaN`) | Top-1 Mimic / COPD FP Rate | `100.0%` / `0.0%` |
| NLST T0 Paired 5-Fold OOF (N=160) | Best Fusion (`Naive Concat`) Macro AUROC | `0.6237 [0.5667, 0.6783]` |
| Tier 1 Runtime vs. 3D CT Extraction | Mean Latency | `13.0 ms` vs. `21.75 s` |

## Dataset Disclosures

- **NHANES 2007-2012** (public CDC data): Dev `2007-2010`, locked temporal test `2011-2012`.
- **Kaggle OSIC Pulmonary Fibrosis**: Used strictly as a zero-shot Non-Obstructive Restrictive Mimic OOD test.
- **NLST IDC-780**: Public IDC delivery package using real, cancer-free baseline T0 radiologist-confirmed abnormality labels (`Healthy`, `Emphysema`, `Fibrosis/ILD`, `Emphysema+Fibrosis`, `CVD Mimic`) and `age`/`gender`/`cigsmok`; does **not** include CDAS self-reported `diagasth`/`diagcopd`/`pkyr`/`BMI` questionnaire columns.
- **AeroPath**: Public 3D CT + airway segmentation benchmark cohort.
