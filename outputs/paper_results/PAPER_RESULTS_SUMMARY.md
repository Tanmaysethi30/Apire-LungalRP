# Publication Benchmark Results Summary (`lungalrp`)

Generated cleanly in **951.7 s** with strict patient-grouped splitting, fold-fitted scaling/calibration, and zero CT-HU label leakage (TRIPOD+AI & PROBAST+AI compliant).

## Dataset Disclosure & Cohort Integrity
- **NHANES 2007-2012** (Tier 1 temporal validation): Dev `2007-2010` (75% train / 25% conformal calibration), locked external temporal test `2011-2012` (`N=4,001`).
- **Kaggle OSIC Pulmonary Fibrosis** (`N=176`): Strictly zero-shot Non-Obstructive Restrictive Mimic OOD safety test (`FEV1` intentionally `NaN`).
- **NLST TCIA / IDC-780 Public Delivery** (`N=160`, 32/class, 5 mutually exclusive cancer-free T0 radiologist-confirmed groups: `Healthy`, `Emphysema`, `Fibrosis/ILD`, `Emphysema+Fibrosis`, `CVD Mimic`; plus 20 paired within-patient soft+sharp T0 kernel scans). *Limitation:* Public IDC-780 does not contain CDAS self-reported `diagasth`/`diagcopd`/`pkyr`/`BMI` questionnaire variables; clinical covariates used in NLST are strictly real `age`, `gender`, and `cigsmok` with all unmeasured fields left as native `NaN`.
- **AeroPath**: Verified continuous 3D airway benchmark cohort.

## Key Quantitative Tables

### Table 1: Tier 1 Availability & Missingness Stress Tests (NHANES 2011-2012)
| Regime | Model | Macro_AUROC_95CI | Macro_AUPRC_95CI | Macro_F1_95CI | Acc_Pct | LogLoss | ACE | DeLong_p_vs_GBDT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | GBDT_Calibrated | 0.7372 [0.7232, 0.7503] | 0.3541 [0.3373, 0.3744] | 0.3044 [0.2812, 0.3264] | 63.66 | 0.9929 | 0.029 | ref |
| A | Neural_Distilled | 0.7403 [0.7269, 0.7533] | 0.3557 [0.3388, 0.3755] | 0.3106 [0.2913, 0.3311] | 63.11 | 0.9787 | 0.0206 | 0.1630 |
| A | Hybrid_70_30 | 0.7396 [0.7256, 0.7524] | 0.3565 [0.3398, 0.3775] | 0.3101 [0.2876, 0.3326] | 63.68 | 0.985 | 0.0257 | 0.0031 |
| A+CBC | GBDT_Calibrated | 0.7389 [0.7252, 0.7519] | 0.3609 [0.3433, 0.3817] | 0.3061 [0.2835, 0.3273] | 63.78 | 0.9946 | 0.0294 | ref |
| A+CBC | Neural_Distilled | 0.7472 [0.7348, 0.7593] | 0.3624 [0.3460, 0.3825] | 0.3195 [0.2989, 0.3394] | 63.91 | 0.9774 | 0.022 | 0.0010 |
| A+CBC | Hybrid_70_30 | 0.7441 [0.7315, 0.7572] | 0.3638 [0.3462, 0.3843] | 0.3089 [0.2880, 0.3290] | 63.71 | 0.9852 | 0.0262 | <0.0001 |
| A+B | GBDT_Calibrated | 0.8528 [0.8439, 0.8618] | 0.5068 [0.4844, 0.5311] | 0.4444 [0.4202, 0.4685] | 69.01 | 0.8022 | 0.0286 | ref |
| A+B | Neural_Distilled | 0.8570 [0.8480, 0.8659] | 0.5211 [0.4964, 0.5467] | 0.4722 [0.4457, 0.4965] | 69.01 | 0.7844 | 0.0191 | 0.0063 |
| A+B | Hybrid_70_30 | 0.8563 [0.8475, 0.8654] | 0.5147 [0.4920, 0.5401] | 0.4579 [0.4315, 0.4834] | 69.28 | 0.7901 | 0.0254 | <0.0001 |
| A+B+C | GBDT_Calibrated | 0.9435 [0.9361, 0.9507] | 0.7356 [0.7115, 0.7616] | 0.7023 [0.6774, 0.7238] | 88.38 | 0.3538 | 0.0096 | ref |
| A+B+C | Neural_Distilled | 0.9475 [0.9402, 0.9540] | 0.7684 [0.7443, 0.7914] | 0.7289 [0.7035, 0.7508] | 88.45 | 0.3464 | 0.0099 | 0.0006 |
| A+B+C | Hybrid_70_30 | 0.9458 [0.9383, 0.9528] | 0.7486 [0.7236, 0.7741] | 0.7266 [0.7026, 0.7490] | 88.93 | 0.3457 | 0.0088 | <0.0001 |
| 30% MAR | GBDT_Calibrated | 0.9238 [0.9156, 0.9318] | 0.6781 [0.6533, 0.7046] | 0.6420 [0.6175, 0.6672] | 84.15 | 0.4804 | 0.0134 | ref |
| 30% MAR | Neural_Distilled | 0.9333 [0.9259, 0.9401] | 0.7223 [0.6977, 0.7464] | 0.6688 [0.6425, 0.6928] | 84.83 | 0.4497 | 0.012 | <0.0001 |
| 30% MAR | Hybrid_70_30 | 0.9290 [0.9211, 0.9365] | 0.6992 [0.6737, 0.7252] | 0.6549 [0.6285, 0.6791] | 84.53 | 0.4596 | 0.0125 | <0.0001 |
| MNAR | GBDT_Calibrated | 0.9186 [0.9110, 0.9263] | 0.6632 [0.6380, 0.6914] | 0.6271 [0.6002, 0.6512] | 81.1 | 0.563 | 0.0213 | ref |
| MNAR | Neural_Distilled | 0.9258 [0.9183, 0.9333] | 0.7019 [0.6768, 0.7270] | 0.6456 [0.6190, 0.6701] | 81.2 | 0.5239 | 0.0145 | <0.0001 |
| MNAR | Hybrid_70_30 | 0.9233 [0.9156, 0.9309] | 0.6804 [0.6546, 0.7073] | 0.6414 [0.6149, 0.6654] | 81.3 | 0.5368 | 0.0182 | <0.0001 |

### Table 2: Subgroup Fairness Audit (Level A+B+C, Hybrid 70/30)
| Dimension | Subgroup | N | Macro_AUROC | Macro_F1 | Accuracy_Pct | Classes_Present |
| --- | --- | --- | --- | --- | --- | --- |
| Age | <45 yrs | 1917 | 0.9440 [0.9323, 0.9545] | 0.7371 [0.6794, 0.7809] | 90.45 | 5 |
| Age | 45-59 yrs | 1067 | 0.9475 [0.9329, 0.9617] | 0.7220 [0.6754, 0.7701] | 88.94 | 5 |
| Age | >=60 yrs | 1017 | 0.9409 [0.9272, 0.9535] | 0.7045 [0.6583, 0.7440] | 86.04 | 5 |
| Sex | Female | 1991 | 0.9362 [0.9253, 0.9465] | 0.6746 [0.6393, 0.7092] | 86.54 | 5 |
| Sex | Male | 2010 | 0.9529 [0.9429, 0.9619] | 0.7564 [0.7216, 0.7862] | 91.29 | 5 |
| Smoking | Never Smoker | 2297 | 0.9403 [0.9301, 0.9511] | 0.7130 [0.6667, 0.7511] | 90.38 | 5 |
| Smoking | Former Smoker | 852 | 0.9502 [0.9360, 0.9627] | 0.7400 [0.6930, 0.7805] | 88.38 | 5 |
| Smoking | Current Smoker | 846 | 0.9446 [0.9313, 0.9588] | 0.7209 [0.6829, 0.7645] | 85.46 | 5 |
| BMI Quartile | BMI Q1 (Low) | 1019 | 0.9577 [0.9432, 0.9704] | 0.7618 [0.7048, 0.8050] | 92.15 | 5 |
| BMI Quartile | BMI Q2 | 989 | 0.9482 [0.9325, 0.9635] | 0.7200 [0.6667, 0.7712] | 90.9 | 5 |
| BMI Quartile | BMI Q3 | 988 | 0.9343 [0.9157, 0.9513] | 0.7191 [0.6667, 0.7599] | 89.37 | 5 |
| BMI Quartile | BMI Q4 (High) | 976 | 0.9279 [0.9146, 0.9410] | 0.7026 [0.6567, 0.7479] | 83.61 | 5 |

### Table 3: Conformal & Decision Curve Analysis Ablation (alpha=0.05 highlight + baselines)
| Strategy | Alpha_Disease | pt | Sens | Spec | CT_Avoided_Pct | NB_Gate | Net_CTs_Avoided_100 | Emp_Cov_Pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CT-All | NA | 0.1 | 1.0 | 0.0 | 0.0 | 0.1374 | 0.0 | NA |
| CT-All | NA | 0.2 | 1.0 | 0.0 | 0.0 | 0.0296 | 0.0 | NA |
| CT-None | NA | 0.1 | 0.0 | 1.0 | 100.0 | 0.0 | -123.7 | NA |
| CT-None | NA | 0.2 | 0.0 | 1.0 | 100.0 | 0.0 | -11.8 | NA |
| Red-Flags Only | NA | 0.1 | 0.9296 | 1.0 | 79.21 | 0.2079 | 63.5 | NA |
| Red-Flags Only | NA | 0.2 | 0.9296 | 1.0 | 79.21 | 0.2079 | 71.3 | NA |
| Naive Softmax (p_max < 0.70) | NA | 0.1 | 0.2358 | 0.9259 | 88.98 | 0.0463 | -82.0 | NA |
| Naive Softmax (p_max < 0.70) | NA | 0.2 | 0.2358 | 0.9259 | 88.98 | 0.0384 | 3.5 | NA |
| Mondrian RAPS + Red-Flags | 0.05 | 0.1 | 0.9844 | 0.9556 | 74.53 | 0.2164 | 71.0 | 91.75 |
| Mondrian RAPS + Red-Flags | 0.05 | 0.2 | 0.9844 | 0.9556 | 74.53 | 0.2116 | 72.8 | 91.75 |

### Table 4: Zero-Shot OSIC IPF OOD Safety Audit
| Model | Subgroup | N | Mimic_Top1_Pct | COPD_FP_Pct | CT_Escalated_Pct | OOD_Safe_Capture_Pct | Slope_Spearman_rho | Slope_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GBDT_Calibrated | All IPF (N=176) | 176 | 56.25 | 1.7 | 92.61 | 93.18 | -0.043 | 0.5740 |
| GBDT_Calibrated | Impaired FVC<80% (n=98) | 98 | 100.0 | 0.0 | 98.98 | 100.0 | -0.043 | 0.5740 |
| Neural_Distilled | All IPF (N=176) | 176 | 55.68 | 0.57 | 92.61 | 93.18 | -0.021 | 0.7792 |
| Neural_Distilled | Impaired FVC<80% (n=98) | 98 | 100.0 | 0.0 | 98.98 | 100.0 | -0.021 | 0.7792 |
| Hybrid_70_30 | All IPF (N=176) | 176 | 55.68 | 0.57 | 92.61 | 93.18 | -0.036 | 0.6319 |
| Hybrid_70_30 | Impaired FVC<80% (n=98) | 98 | 100.0 | 0.0 | 98.98 | 100.0 | -0.036 | 0.6319 |

### Table 5: Paired NLST Multimodal Fusion Ablation
| Subset | Model | N | Macro_AUROC_95CI | Macro_F1_95CI | Acc_Pct | p_vs_ClinBase | p_vs_GNNTopo |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All OOF (5-Fold) | Mode A: Clinical-Only (Baseline) | 160 | 0.5968 [0.5419, 0.6489] | 0.2305 [0.1650, 0.2935] | 24.38 | ref | 0.0621 |
| All OOF (5-Fold) | Mode A: Clinical-Only (CT-Distilled KD) | 160 | 0.5860 [0.5379, 0.6366] | 0.2155 [0.1600, 0.2675] | 25.0 | 0.7118 | 0.1037 |
| All OOF (5-Fold) | Mode B: CT-Only (Airway DAG Topo) | 160 | 0.5273 [0.4744, 0.5787] | 0.1823 [0.1213, 0.2485] | 20.0 | 0.0621 | ref |
| All OOF (5-Fold) | Mode B: CT-Only (DAG + Parenchyma) | 160 | 0.5483 [0.4900, 0.6063] | 0.2388 [0.1733, 0.3052] | 24.38 | 0.1693 | 0.5187 |
| All OOF (5-Fold) | Mode C: Calibrated Late Ensemble | 160 | 0.5803 [0.5228, 0.6381] | 0.2697 [0.2010, 0.3404] | 27.5 | 0.5039 | 0.1208 |
| All OOF (5-Fold) | Mode C: Naive Feature Concatenation | 160 | 0.6237 [0.5667, 0.6783] | 0.3087 [0.2334, 0.3850] | 31.87 | 0.3655 | 0.0076 |
| All OOF (5-Fold) | Mode C: UnifiedPulmonaryFusionNet (GCA) | 160 | 0.5866 [0.5337, 0.6415] | 0.2693 [0.2081, 0.3343] | 28.12 | 0.7585 | 0.0695 |
| Locked 20% Holdout | Mode A: Clinical-Only (Baseline) | 32 | 0.6338 [0.4911, 0.7588] | 0.2097 [0.0899, 0.3311] | 25.0 | ref | 0.0013 |
| Locked 20% Holdout | Mode A: Clinical-Only (CT-Distilled KD) | 32 | 0.6253 [0.5251, 0.7219] | 0.2330 [0.1067, 0.3516] | 28.12 | 0.8974 | 0.0003 |
| Locked 20% Holdout | Mode B: CT-Only (Airway DAG Topo) | 32 | 0.3686 [0.2380, 0.4963] | 0.0845 [0.0000, 0.1778] | 9.38 | 0.0013 | ref |
| Locked 20% Holdout | Mode B: CT-Only (DAG + Parenchyma) | 32 | 0.5805 [0.4556, 0.7133] | 0.1971 [0.0610, 0.3252] | 18.75 | 0.4779 | 0.0175 |
| Locked 20% Holdout | Mode C: Calibrated Late Ensemble | 32 | 0.5962 [0.4769, 0.7140] | 0.2740 [0.1175, 0.4097] | 28.12 | 0.4510 | 0.0094 |
| Locked 20% Holdout | Mode C: Naive Feature Concatenation | 32 | 0.5992 [0.4659, 0.7224] | 0.2460 [0.1000, 0.3602] | 25.0 | 0.5482 | 0.0089 |
| Locked 20% Holdout | Mode C: UnifiedPulmonaryFusionNet (GCA) | 32 | 0.6127 [0.4811, 0.7258] | 0.2349 [0.0902, 0.3593] | 25.0 | 0.7671 | 0.0026 |
| Tier 1 Ambiguous | Mode A: Clinical-Only (Baseline) | 80 | 0.5674 [0.4916, 0.6423] | 0.1499 [0.0821, 0.2194] | 18.75 | ref | 0.1038 |
| Tier 1 Ambiguous | Mode A: Clinical-Only (CT-Distilled KD) | 80 | 0.5791 [0.4991, 0.6563] | 0.1913 [0.1110, 0.2661] | 22.5 | 0.8155 | 0.0805 |
| Tier 1 Ambiguous | Mode B: CT-Only (Airway DAG Topo) | 80 | 0.4844 [0.4100, 0.5532] | 0.1514 [0.0748, 0.2224] | 17.5 | 0.1038 | ref |
| Tier 1 Ambiguous | Mode B: CT-Only (DAG + Parenchyma) | 80 | 0.5344 [0.4499, 0.6197] | 0.2659 [0.1688, 0.3535] | 27.5 | 0.5384 | 0.2793 |
| Tier 1 Ambiguous | Mode C: Calibrated Late Ensemble | 80 | 0.5505 [0.4601, 0.6289] | 0.2484 [0.1555, 0.3359] | 26.25 | 0.6954 | 0.1676 |
| Tier 1 Ambiguous | Mode C: Naive Feature Concatenation | 80 | 0.6191 [0.5333, 0.7025] | 0.3159 [0.2097, 0.4122] | 32.5 | 0.2471 | 0.0109 |
| Tier 1 Ambiguous | Mode C: UnifiedPulmonaryFusionNet (GCA) | 80 | 0.5768 [0.4874, 0.6578] | 0.2632 [0.1680, 0.3508] | 28.75 | 0.8585 | 0.0539 |

### Table 6: DICOM Kernel Sensitivity & Harmonization Audit
| Cohort | Biomarker | Soft_Mean_SD | Sharp_Raw_Mean_SD | Sharp_Harm_Mean_SD | MAE_Raw | MAE_Harmonized | Wilcoxon_p_Raw | Wilcoxon_p_Harm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NLST Paired T0 (n=20) | %LAA-950 | 1.60 ± 1.26 | 2.00 ± 1.38 | 1.56 ± 1.33 | 0.734 | 0.891 | 0.0859 | 0.3300 |
| NLST Paired T0 (n=20) | Pi10 (mm) | 2.59 ± 0.38 | 2.59 ± 0.36 | 2.58 ± 0.38 | 0.154 | 0.189 | 0.9256 | 0.7562 |
| NLST Paired T0 (n=20) | WA% | 34.83 ± 1.20 | 35.32 ± 0.83 | 34.85 ± 1.37 | 0.948 | 1.087 | 0.0793 | 0.8124 |
| NLST Primary (sharp, n=67) | %LAA-950 / Pi10 / WA% | LAA=5.64±8.98 | Pi10=2.63±0.36 | WA%=34.85±1.27 | NA | NA | NA | NA |
| NLST Primary (soft, n=93) | %LAA-950 / Pi10 / WA% | LAA=1.96±2.41 | Pi10=2.55±0.34 | WA%=34.55±1.47 | NA | NA | NA | NA |
| AeroPath (n=4) | %LAA-950 / Pi10 / WA% | LAA=3.54±3.36 | Pi10=2.28±0.10 | WA%=36.04±0.29 | NA | NA | NA | NA |
| OSIC_IPF_Mimic (n=4) | %LAA-950 / Pi10 / WA% | LAA=12.58±22.14 | Pi10=2.75±0.50 | WA%=34.60±0.46 | NA | NA | NA | NA |

### Table 7: Runtime Efficiency, Footprint & TRIPOD+AI / PROBAST+AI Audit
| Category | Item | Value | Audit_Status |
| --- | --- | --- | --- |
| Latency (a0/a1 Zero-CT) | Tier 1 Hybrid + Conformal Gate | Mean=13.0 ms | P95=13.4 ms | PASS |
| Latency (a2 Tier 2 CT) | 3D CT Extraction (DICOM -> DAG) | Mean=21.75 s | P95=29.75 s | PASS |
| Compute Saved | Tier 2 CT Scans Safely Avoided (Level C) | 74.5% of patients (0 ms CT compute) | PASS |
| Footprint | Tier 1 GBDT Ensemble (joblib) | 5.45 MB | PASS |
| Footprint | ClinicalTabularEncoder (PT) | 150,529 params (0.59 MB) | PASS |
| Footprint | PulmonaryAirwayGNNv2 | 32,920 params (LayerNorm, batch_size=1 safe) | PASS |
| Footprint | UnifiedPulmonaryFusionNet (NLST ckpt) | 503,281 params (2.0 MB) | PASS |
| PROBAST+AI Check | NHANES Dev vs. 2011-2012 Test PID Overlap | 0 overlapping patients | PASS |
| PROBAST+AI Check | NLST Cached Duplicate PIDs | 0 duplicate patients | PASS |
| PROBAST+AI Check | Synthetic CT-HU Label Leakage | 0 rules injected (real labels only) | PASS |
| PROBAST+AI Check | OSIC Role Isolation | Zero-shot OOD Mimic test only | PASS |

## Exported Artifacts
- All 7 CSV + LaTeX booktabs tables: `outputs/paper_results/tables/`
- All 7 300-DPI figures: `outputs/paper_results/figures/`
