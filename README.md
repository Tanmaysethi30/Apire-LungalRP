# `lungalrp` — Clinician-Only Two-Tier Clinical-to-CT Pulmonary CDSS (`v2.0`)

A TRIPOD+AI, PROBAST+AI, **ICMR 2023**, **DPDP Act 2023**, and **CDSCO SaMD (2025)** aligned two-tier pulmonary diagnostic research system ready for **JIPMER Puducherry** IEC-approved retrospective and shadow-mode validation:

- **Tier 1 `v2` (Zero-CT Primary Care Triage):** 53-feature availability-masked CatBoost + LightGBM ensemble distilled into `ClinicalTabularEncoder_v2` (`d=128`, learned `[MASK]` tokens), calibrated with Mask-Conditional Mondrian RAPS conformal prediction sets, **bidi + cigarette pack-years**, GOLD/GINA/PTLD/bronchiectasis red flags, Bayes prior-odds presets (**South India JIPMER OPD**, **South/North India Rural PHC**, **SWORD India Chest OPD**), and 5-Domain TreeSHAP.
- **Regional Indian Spirometry Calibration (`src/indian_spirometry.py`):** Supports **South Indian Adult (`CMC Vellore 2023`, *Lung India* / PMC10298811 — Tamil Nadu & Puducherry / JIPMER)**, **North Indian Adult (`Chhabra 2014`, VPCI Delhi)**, and **Western (`Hankinson 1999`)**, computing live **% Predicted, Z-Scores, and ICS-NCCP LLN (`Predicted - 1.645 * RSD`)**.
- **Clinician-Only Offline OPD App (`app/hospital_opd_app.py`):** 100% offline Streamlit console with mandatory Clinician Confirmation + IEC Protocol/Waiver Ref ID gate, Blind Silent Shadow Mode default, Disagreement & Bias/Adverse Feedback flags, and SHA-256 checkpoint & DICOM-path traceability (zero raw PHI/paths logged).
- **Tier 2 (Selective 3D Chest CT Phenotyping):** Kernel-aware continuous 3D airway tree DAG extraction (`src/tier2_ct_extractor.py`, physics-only DICOM tag whitelist `0018|1210`, `0018|0050`, `0018|0060`) with bounded `log(1+x)` Empirical-Bayes kernel harmonization and compact multimodal fusion (`checkpoints/fusion_v2/`).

> **Clinician-Only Research Disclaimer:** Restricted to qualified physicians inside IRB/IEC-approved workflows. **Not** for direct patient use, pediatrics (`< 18 years`), acute ICU emergencies, or autonomous diagnosis.

## Repository Structure

```text
lungalrp/
├── app/
│   └── hospital_opd_app.py                 # 100% offline ICMR/DPDP/CDSCO-hardened OPD CDSS
├── archive/                                # Deprecated prototypes & dropped optional LASI loader
├── src/
│   ├── indian_spirometry.py                # Vellore 2023 + Chhabra 2014 + Hankinson + LLN/Z + Bidi
│   ├── tier1_v2_features.py                # 7 NaN-preserving physiological interaction features
│   ├── hospital_guardrails.py              # EHR unit/plausibility validator & DPDP ShadowModeLogger
│   ├── tier2_ct_extractor.py               # Physics-only DICOM reader & continuous 3D airway DAG
│   ├── two_tier_pipeline.py                # Production TwoTierPulmonarySystem (default v2, v1 compat)
│   ├── datasets_clinical.py / datasets_nhanes3.py / datasets_nhanes_modern.py
│   ├── calibration_conformal.py / fusion_model.py / tier1_triage.py / clinical_schema.py
├── scripts/                                # Reproducible training, validation & audit runners
│   ├── run_regional_india_calibration_audit.py
│   ├── run_open_spirometry_external_audits.py   # AWARE Pre/Post-BD + PulmoPred IPCR Kolkata
│   ├── run_ct_rate_external_audit.py            # CT-RATE 75/75 balanced hospital CT audit
│   ├── test_v2_pipeline_and_app.py              # 8/8 hardened pipeline, LLN, bidi, DPDP & app test
│   └── build_final_pre_jipmer_package.py        # Grand consolidated ledger, report & 300-DPI figure
├── outputs/
│   ├── paper_results/                      # Tables 1-7, Figures 1-7, PAPER_RESULTS_SUMMARY.md
│   ├── disease_only_audit/                 # 5-cohort disease-only verification
│   ├── hospital_readiness/                 # v1 vs v2 Go/No-Go scorecard & dashboard
│   ├── external_validation/                # India/South Asia + NHANES 2013-23 + CT-RATE + AeroPath
│   └── final_pre_jipmer_package/           # Master ledger, Model Card, JIPMER Concept Note & figure
└── data/demo_ct_samples/                   # 3 local CT-RATE demo scans (Normal, Emphysema, Fibrosis)
```

## Quick Start

```powershell
# Verify environment (NumPy pinned < 2)
$env:DGLBACKEND='pytorch'
.\venv\Scripts\python.exe -c "import numpy, torch, dgl, streamlit; print(numpy.__version__, torch.__version__, dgl.__version__, streamlit.__version__)"

# Run 8/8 hardened pipeline, LLN, bidi, DPDP SHA-256 & app smoke tests
.\venv\Scripts\python.exe scripts/test_v2_pipeline_and_app.py

# Launch 100% offline Clinician-Only Shadow-Mode OPD App
.\venv\Scripts\streamlit.exe run app/hospital_opd_app.py
```

## Final Pre-JIPMER Deliverables

- **Grand Consolidated Report:** [PRE_JIPMER_FINAL_REPORT.md](outputs/final_pre_jipmer_package/PRE_JIPMER_FINAL_REPORT.md)
- **Grand All-Cohorts Check-Count Ledger:** [master_all_cohorts_check_ledger.csv](outputs/final_pre_jipmer_package/master_all_cohorts_check_ledger.csv)
- **Clinician Model Card & ICMR/DPDP/CDSCO Governance:** [MODEL_CARD_AND_ICMR_GOVERNANCE.md](outputs/final_pre_jipmer_package/MODEL_CARD_AND_ICMR_GOVERNANCE.md)
- **JIPMER Puducherry Faculty Collaboration Concept Note:** [JIPMER_FACULTY_CONCEPT_NOTE.md](outputs/final_pre_jipmer_package/JIPMER_FACULTY_CONCEPT_NOTE.md)
- **300-DPI Summary Figure:** [fig_south_vs_north_india_and_aware.png](outputs/final_pre_jipmer_package/fig_south_vs_north_india_and_aware.png)
- **Earlier Detailed Audits:** [PAPER_RESULTS_SUMMARY.md](outputs/paper_results/PAPER_RESULTS_SUMMARY.md) · [DISEASE_ONLY_VERIFICATION_REPORT.md](outputs/disease_only_audit/DISEASE_ONLY_VERIFICATION_REPORT.md) · [HOSPITAL_READINESS_REPORT.md](outputs/hospital_readiness/HOSPITAL_READINESS_REPORT.md) · [INDIA_SOUTHASIA_AND_EXTERNAL_VALIDATION_REPORT.md](outputs/external_validation/INDIA_SOUTHASIA_AND_EXTERNAL_VALIDATION_REPORT.md)

## Verified External & Regional Cohorts
- **CDC NHANES:** Dev `2007–2010`, locked temporal test `2011–2012` (`N=4,001`), external `NHANES III` (`N=15,183`), decade-forward `NHANES 2013–2023` (`N=26,958`).
- **Real Indian Hospital PFT (`PulmoPred`, IPCR Kolkata):** `2,605` unique de-identified Indian hospital patients (`PFT_O_NO` + `PFT_Obstructive`).
- **Regional Reference-Equation Audits:** South Indian (`CMC Vellore 2023`) vs. North Indian (`Chhabra 2014`) vs. Western (`Hankinson 1999`), plus NHANES Asian (`N=583`).
- **Open Pre/Post-BD & OOD Cohorts:** `AWARE` (`426` adult records, `136` unique IDs), `Kaggle COPD` (`N=101`), `OSIC IPF` (`N=176`).
- **3D Chest CT Cohorts:** `NLST IDC-780` (`160` primary + `20` paired kernel), `AeroPath` (`27/27`), `CT-RATE valid_fixed` (`75/75`, `43 Philips` / `32 Siemens`; 3 demo scans retained locally in `data/demo_ct_samples/`).
