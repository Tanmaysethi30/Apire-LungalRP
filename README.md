# `lungalrp` — Two-Tier Clinical-to-CT Pulmonary Diagnostic System (v2)

A TRIPOD+AI and PROBAST+AI compliant two-tier pulmonary diagnostic pipeline tailored for both global primary care and **India / South Asia hospital OPD shadow-mode pilots**:
- **Tier 1 v2 (Zero-CT Primary Care Triage):** 53-feature availability-masked CatBoost + LightGBM ensemble (46 raw + 7 deterministic NaN-preserving physiological interaction features) distilled into a Transformer-based `ClinicalTabularEncoder_v2` (`d=128`, learned `[MASK]` tokens), calibrated with Mask-Conditional Mondrian RAPS conformal prediction sets, Bayes prior-odds presets (including **Indian Rural PHC** and **SWORD India Chest OPD**), GOLD/GINA/PTLD/bronchiectasis red-flag escalation rules, and 5-Domain Grouped Interventional TreeSHAP explanations.
- **India / South Asia Spirometry Reference Calibration:** Selectable **Chhabra et al. (IJCDAS 2014) North Indian adult equations** vs. Western Hankinson (1999) equations (`src/indian_spirometry.py`), preventing height/frame-driven false-restrictive `Non-Obstructive Mimic` flags and unnecessary CT escalations in healthy South Asian adults.
- **Hospital EHR Guardrails & Offline Shadow-Mode App:** Pre-inference unit/plausibility validator (`src/hospital_guardrails.py`), anonymized JSONL audit logger (`ShadowModeLogger`), and 100% offline **ICMR 2023-aligned Streamlit OPD console** (`app/hospital_opd_app.py`).
- **Tier 2 (Selective 3D Chest CT Phenotyping):** Kernel-aware, leak-free continuous 3D airway tree DAG extraction (`src/tier2_ct_extractor.py`) with bounded `log(1+x)` Empirical-Bayes kernel harmonization and compact multimodal fusion (`checkpoints/fusion_v2/`, with `CT-Biomarker + Demo GBDT` and `CompactPulmonaryFusionNet`).

## Repository Structure

```text
lungalrp/
├── app/
│   └── hospital_opd_app.py            # 100% offline ICMR-aligned Streamlit shadow-mode OPD app
├── archive/                           # Deprecated circular-threshold prototype scripts (see archive/README.md)
├── src/                               # Core reusable Python package
│   ├── config.py                      # Centralized project paths
│   ├── clinical_schema.py             # 5-class taxonomy, feature tiers, CT red-flag rules
│   ├── indian_spirometry.py           # Chhabra (2014) vs. Hankinson (1999) + India clinic presets
│   ├── tier1_v2_features.py           # 7 NaN-preserving physiological interaction features (53 total)
│   ├── hospital_guardrails.py         # EHR plausibility/unit validator & JSONL ShadowModeLogger
│   ├── datasets_clinical.py           # NHANES 2007-2012 ETL & schema mapping
│   ├── datasets_nhanes3.py            # External CDC NHANES III (1988-1994) programmatic SAS loader
│   ├── datasets_nhanes_modern.py      # External CDC NHANES 2013-2023 (4 cycles incl. post-COVID)
│   ├── datasets_lasi_india.py         # Plug-and-play LASI Wave 1 (2017-2018) India loader
│   ├── tier1_triage.py                # Tier 1 v1 GBDT ensemble & 5-domain TreeSHAP
│   ├── calibration_conformal.py       # Vector calibration, Mondrian RAPS, DCA & Bayes prior shift
│   ├── tier2_ct_extractor.py          # Leak-free continuous 3D CT airway graph extractor
│   ├── fusion_model.py                # PulmonaryAirwayGNNv2, ClinicalTabularEncoder, FusionNet
│   └── two_tier_pipeline.py           # Production TwoTierPulmonarySystem (default v2, v1 compatible)
├── scripts/                           # Reproducible training, evaluation & audit scripts
│   ├── train_tier1.py / train_tier1_v2.py
│   ├── train_clinical_encoder.py
│   ├── train_fusion_nlst.py / train_fusion_nlst_v2.py
│   ├── run_paper_benchmark_suite.py
│   ├── run_disease_only_verification.py
│   ├── run_full_spectrum_hospital_audit.py
│   ├── test_hospital_guardrails.py
│   ├── run_stage1_india_audit.py      # Chhabra vs. Hankinson Asian audit + 20 Indian vignettes
│   ├── run_stage2_nhanes_modern.py    # Decade-forward NHANES 2013-2023 external validation
│   ├── run_stage3_ct_audits.py        # CT-RATE check & full 27-scan AeroPath structural audit
│   └── test_v2_pipeline_and_app.py    # Headless smoke test for v2 orchestrator & Streamlit app
├── outputs/
│   ├── paper_results/                 # Tables 1-7 (.csv/.tex), Figures 1-7 (300 DPI), summary MD
│   ├── disease_only_audit/            # 5-cohort disease-only verification report & ledger
│   ├── hospital_readiness/            # Full-spectrum Go/No-Go scorecard & dashboard
│   └── external_validation/           # India/South Asia + NHANES 2013-2023 + CT audits & master ledger
├── pyproject.toml
├── requirements.txt                   # Pinned dependencies (numpy < 2)
├── .gitattributes
└── .gitignore                         # Excludes venv/, data/, external/, checkpoints/, raw outputs
```

> **Note:** Raw datasets (`data/`), external cloned repos (`external/`), model weights (`checkpoints/`), virtual environments (`venv/`), and patient-level output CSVs are intentionally excluded from Git. Legacy `v1` checkpoints (`checkpoints/tier1/`, `checkpoints/fusion/unified_fusion_nlst.pt`) are preserved alongside `v2` (`checkpoints/tier1_v2/`, `checkpoints/fusion_v2/`).

## Environment Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install streamlit huggingface_hub pyreadstat "numpy<2"
```

Verify NumPy `< 2`, PyTorch, DGL, and Streamlit import cleanly:

```powershell
$env:DGLBACKEND='pytorch'
python -c "import numpy, torch, dgl, streamlit; print(numpy.__version__, torch.__version__, dgl.__version__, streamlit.__version__)"
```

## Launching the Offline Indian Hospital Shadow-Mode OPD App

Runs 100% locally with zero cloud/API calls and defaults to **Silent Shadow Mode (AI hidden for unbiased IRB/IEC pilot)** and **Indian Adult (Chhabra 2014)** spirometry reference equations:

```powershell
$env:DGLBACKEND='pytorch'
.\venv\Scripts\streamlit.exe run app/hospital_opd_app.py
```

- Encounters and physician adjudications append to `outputs/hospital_shadow_logs/opd_shadow_encounters.jsonl` and can be exported as de-identified CSV directly from Tab 4.
- **Disclaimer:** Shadow-Mode Research Verification Tool (ICMR 2023 AI-in-Healthcare compliant research prototype) — **not** for autonomous diagnosis or treatment.

## LASI Wave 1 (India, 2017–2018) Plug-and-Play Setup

To evaluate zero-shot on real nationally representative Indian adult spirometry from the **Longitudinal Ageing Study in India (LASI Wave 1)**:
1. Register and request access at https://www.iipsindia.ac.in/content/LASI-data.
2. Place the downloaded Individual + Biomarker/Spirometry `.dta` or `.csv` files inside `D:\lungalrp\data\lasi_india\`.
3. Re-run `python scripts/run_stage1_india_audit.py` — `src/datasets_lasi_india.py` auto-detects `.dta`/`.csv` files, applies **Chhabra 2014** predicted spirometry, and evaluates frozen `Tier 1 v2` zero-shot.

## Reproducing the Validation Suites

```powershell
$env:DGLBACKEND='pytorch'

# Stage 1-4 Core Training & Paper Suite
python scripts/prepare_nhanes.py
python scripts/train_tier1.py
python scripts/train_clinical_encoder.py
python scripts/train_tier1_v2.py
python scripts/prepare_nlst_cohort.py --per-class 32 --paired-per-class 4 --download --backend s5cmd
python scripts/extract_nlst_graphs.py --workers 4 --checkpoint-every 10
python scripts/train_fusion_nlst.py
python scripts/train_fusion_nlst_v2.py
python scripts/run_paper_benchmark_suite.py

# External Validation, Hospital Readiness & India/South Asia Suite
python scripts/run_disease_only_verification.py
python scripts/test_hospital_guardrails.py
python scripts/run_full_spectrum_hospital_audit.py
python scripts/run_stage1_india_audit.py
python scripts/run_stage2_nhanes_modern.py
python scripts/run_stage3_ct_audits.py
python scripts/test_v2_pipeline_and_app.py
```

## Headline Results

- **Paper Benchmark Suite (NHANES 2011–2012, OSIC IPF, NLST IDC-780):** [outputs/paper_results/PAPER_RESULTS_SUMMARY.md](outputs/paper_results/PAPER_RESULTS_SUMMARY.md)
- **Zero-Retraining Disease-Only Verification (5 Cohorts, 7,545 patients, 60,766 checks):** [outputs/disease_only_audit/DISEASE_ONLY_VERIFICATION_REPORT.md](outputs/disease_only_audit/DISEASE_ONLY_VERIFICATION_REPORT.md)
- **Hospital Shadow-Deployment Readiness (v1 vs v2, Hard Healthy, Prevalence Shift, 15/15 Guardrails):** [outputs/hospital_readiness/HOSPITAL_READINESS_REPORT.md](outputs/hospital_readiness/HOSPITAL_READINESS_REPORT.md)
- **India / South Asia & Modern-Era External Validation (Chhabra 2014, NHANES 2013–2023, AeroPath 27-Scan, CT-RATE):** [outputs/external_validation/INDIA_SOUTHASIA_AND_EXTERNAL_VALIDATION_REPORT.md](outputs/external_validation/INDIA_SOUTHASIA_AND_EXTERNAL_VALIDATION_REPORT.md)

## Dataset Disclosures

- **NHANES 2007–2012** (public CDC): Dev `2007–2010`, locked temporal hold-out `2011–2012` (incl. `RIDRETH3 == 6` Non-Hispanic Asian oversample).
- **NHANES III (1988–1994)** (public CDC): Zero-shot external validation across 15,183 adjudicated adults.
- **NHANES 2013–2023** (public CDC): Decade-forward external validation across 4 cycles (incl. pre-pandemic `2017–2020` and post-COVID `2021–2023`; spirometry/FeNO uncollected post-2012 and left natively `NaN`).
- **Kaggle COPD (`prakharrathi25/copd-student-dataset`, N=101)** & **Kaggle OSIC IPF (N=176)**: Zero-shot external cohorts.
- **NLST IDC-780**: Real cancer-free baseline T0 radiologist-confirmed abnormality labels (`Healthy`, `Emphysema`, `Fibrosis/ILD`, `Emphysema+Fibrosis`, `CVD Mimic`) and `age`/`gender`/`cigsmok`; does **not** include CDAS self-reported `diagasth`/`diagcopd`/`pkyr`/`BMI`.
- **AeroPath (27 scans)**: Public 3D CT + airway segmentation benchmark cohort.
- **LASI Wave 1 (India)** & **CT-RATE (`ibrahimhamamci/CT-RATE`)**: Automated loaders ready; awaiting user IIPS download and Hugging Face `HF_TOKEN` respectively.
