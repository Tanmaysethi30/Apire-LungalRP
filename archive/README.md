# Archived Legacy & Optional Scripts

These scripts are preserved for historical reference only and **must not** be used for active publication metrics:

- `verify_kaggle_csv.py` — Early OSIC blind CSV prototype using heuristic CT HU threshold rules (superseded by leak-free `scripts/audit_osic_mimic_ood.py` and `scripts/run_full_spectrum_hospital_audit.py`).
- `verify_kaggle_csv_eqdiv.py` — Early Gaussian-denoised OSIC prototype with synthetic threshold-based labeling (superseded by zero-shot OOD evaluation on real clinical FVC labels).
- `evaluate_osic_atm22.py` — Legacy ATM'22 + OSIC evaluation script using the pre-v2 synthetic GNN checkpoint (superseded by `scripts/train_fusion_nlst_v2.py` and `scripts/run_ct_rate_external_audit.py`).
- `datasets_lasi_india.py` — Optional LASI Wave 1 India loader; **permanently dropped** in favor of zero-application open cohorts (`AWARE`, `PulmoPred` IPCR Kolkata, `NHANES 2013–2023`, `CT-RATE`) plus direct IEC-approved JIPMER Puducherry clinical validation.

All active TRIPOD+AI / PROBAST+AI compliant scripts live in `src/` and `scripts/`.
