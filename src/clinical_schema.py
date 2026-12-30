from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

# 5-Class Tier 1 Clinical Syndrome Taxonomy (GOLD 2027 / GINA 2026)
TIER1_CLASSES: List[str] = [
    "Healthy",
    "COPD",
    "Asthma",
    "Asthma+COPD",
    "Non-Obstructive Mimic",
]
CLASS_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(TIER1_CLASSES)}
IDX_TO_CLASS: Dict[int, str] = {i: name for i, name in enumerate(TIER1_CLASSES)}

# Progressive Clinical Availability Feature Sets (Zero Diagnosis-Label Leakage)
LEVEL_A_FEATURES: List[str] = [
    # Demographics
    "age",
    "sex_male",
    # GETomics & Lifetime Exposures (Tobacco + LMIC Biomass / Occupational / TB)
    "smoking_status",          # 0=Never, 1=Former, 2=Current
    "pack_years",
    "smoking_duration_yrs",
    "biomass_exposure_yrs",    # NaN in NHANES; populated in LMIC / BOLD / clinic intake
    "vgdf_occupational_exp",   # NaN in NHANES; populated in occupational / clinic intake
    "prior_tb_history",        # NaN in NHANES; populated in LMIC / clinic intake
    # Symptoms, Temporality & Atopy
    "chronic_cough_3mo",
    "chronic_phlegm_3mo",
    "wheeze_12m",
    "wheeze_sleep_disturb",
    "wheeze_exercise",
    "dry_nocturnal_cough",
    "dyspnea_exertional",      # NHANES CDQ010 / mMRC >= 1 proxy
    "allergic_rhinitis_atopy",
    "wheeze_er_visits_12m",
    "wheeze_activity_limit",
    # Non-Obstructive Mimic & Comorbidity Signals
    "chf_history",
    "chd_history",
    "gerd_history",
    "daily_purulent_sputum",
    "hemoptysis",
    # Standardized Clinical Scores (optional / populated in OPD intake)
    "mmrc_score",
    "caat_score",
    "acq5_score",
]

LEVEL_B_FEATURES: List[str] = [
    # Physical Anthropometrics & Vitals
    "bmi",
    "resting_spo2",
    "respiratory_rate",
    # Handheld Micro-Spirometry / Peak Flow (COPD-6 / Piko-6 / PEF meter)
    "pef_l_min",
    "fev1_fev6_ratio",
    # Basic CBC / Routine Labs
    "bec_cells_ul",            # Absolute Blood Eosinophil Count (cells/uL)
    "eos_pct",
    "wbc_k_ul",
    "nlr",                     # Neutrophil-to-Lymphocyte Ratio
]

LEVEL_C_FEATURES: List[str] = [
    # Pre- & Post-Bronchodilator Spirometry
    "pre_fev1_l",
    "pre_fvc_l",
    "pre_fev1_fvc",
    "pre_fev1_pct_pred",
    "pre_fvc_pct_pred",
    "pre_fef25_75_l_s",
    "post_fev1_fvc",
    "bdr_pct",                 # % change in FEV1 post-BD
    "bdr_ml",                  # mL change in FEV1 post-BD
    # Airway Inflammation & Gas Exchange
    "feno_ppb",
    "dlco_pct_pred",
]

ALL_TIER1_FEATURES: List[str] = LEVEL_A_FEATURES + LEVEL_B_FEATURES + LEVEL_C_FEATURES

# Availability Regimes used for Synthetic Masking & Mask-Conditional Calibration
AVAILABILITY_REGIMES: Dict[str, List[str]] = {
    "A": LEVEL_A_FEATURES,
    "A+CBC": LEVEL_A_FEATURES + ["bmi", "bec_cells_ul", "eos_pct", "wbc_k_ul", "nlr"],
    "A+B": LEVEL_A_FEATURES + LEVEL_B_FEATURES,
    "A+B+C": ALL_TIER1_FEATURES,
}

# Five Clinical Treatable-Trait Domains for Grouped Interventional TreeSHAP
TREATABLE_TRAIT_DOMAINS: Dict[str, List[str]] = {
    "GETomics & Lifetime Exposures": [
        "age", "sex_male", "smoking_status", "pack_years", "smoking_duration_yrs",
        "biomass_exposure_yrs", "vgdf_occupational_exp", "prior_tb_history",
    ],
    "Symptom Burden & Control": [
        "chronic_cough_3mo", "chronic_phlegm_3mo", "wheeze_12m", "wheeze_sleep_disturb",
        "wheeze_exercise", "dry_nocturnal_cough", "dyspnea_exertional",
        "wheeze_activity_limit", "mmrc_score", "caat_score", "acq5_score",
    ],
    "Airflow & Gas-Exchange Mechanics": [
        "pef_l_min", "fev1_fev6_ratio", "pre_fev1_l", "pre_fvc_l", "pre_fev1_fvc",
        "pre_fev1_pct_pred", "pre_fvc_pct_pred", "pre_fef25_75_l_s",
        "post_fev1_fvc", "bdr_pct", "bdr_ml", "dlco_pct_pred",
    ],
    "Type 2 / Eosinophilic Inflammation": [
        "allergic_rhinitis_atopy", "bec_cells_ul", "eos_pct", "feno_ppb",
    ],
    "Exacerbation Activity & Mimics": [
        "wheeze_er_visits_12m", "chf_history", "chd_history", "gerd_history",
        "daily_purulent_sputum", "hemoptysis", "bmi", "resting_spo2",
        "respiratory_rate", "wbc_k_ul", "nlr",
    ],
}


class PatientClinicalRecord(BaseModel):
    """Pydantic contract for a single patient encounter across Levels A, B, and C."""
    patient_id: str = "unknown"
    age: float = Field(..., ge=18, le=110)
    sex_male: int = Field(..., ge=0, le=1)
    smoking_status: Optional[int] = None
    pack_years: Optional[float] = None
    smoking_duration_yrs: Optional[float] = None
    biomass_exposure_yrs: Optional[float] = None
    vgdf_occupational_exp: Optional[int] = None
    prior_tb_history: Optional[int] = None
    chronic_cough_3mo: Optional[int] = None
    chronic_phlegm_3mo: Optional[int] = None
    wheeze_12m: Optional[int] = None
    wheeze_sleep_disturb: Optional[int] = None
    wheeze_exercise: Optional[int] = None
    dry_nocturnal_cough: Optional[int] = None
    dyspnea_exertional: Optional[int] = None
    allergic_rhinitis_atopy: Optional[int] = None
    wheeze_er_visits_12m: Optional[float] = None
    wheeze_activity_limit: Optional[int] = None
    chf_history: Optional[int] = None
    chd_history: Optional[int] = None
    gerd_history: Optional[int] = None
    daily_purulent_sputum: Optional[int] = None
    hemoptysis: Optional[int] = None
    mmrc_score: Optional[float] = None
    caat_score: Optional[float] = None
    acq5_score: Optional[float] = None
    bmi: Optional[float] = None
    resting_spo2: Optional[float] = None
    respiratory_rate: Optional[float] = None
    pef_l_min: Optional[float] = None
    fev1_fev6_ratio: Optional[float] = None
    bec_cells_ul: Optional[float] = None
    eos_pct: Optional[float] = None
    wbc_k_ul: Optional[float] = None
    nlr: Optional[float] = None
    pre_fev1_l: Optional[float] = None
    pre_fvc_l: Optional[float] = None
    pre_fev1_fvc: Optional[float] = None
    pre_fev1_pct_pred: Optional[float] = None
    pre_fvc_pct_pred: Optional[float] = None
    pre_fef25_75_l_s: Optional[float] = None
    post_fev1_fvc: Optional[float] = None
    bdr_pct: Optional[float] = None
    bdr_ml: Optional[float] = None
    feno_ppb: Optional[float] = None
    dlco_pct_pred: Optional[float] = None


def evaluate_ct_red_flags(row: Dict[str, Optional[float]]) -> Tuple[bool, List[str]]:
    """
    Deterministic GOLD 2027 / GINA 2026 Tier 2 CT Referral Override (Phi_CT).
    Returns (trigger_ct: bool, reasons: List[str]).
    """
    reasons: List[str] = []

    def _val(key: str) -> Optional[float]:
        v = row.get(key)
        if v is None:
            return None
        try:
            fv = float(v)
            return None if fv != fv else fv  # NaN check
        except (TypeError, ValueError):
            return None

    age = _val("age")
    pack_yrs = _val("pack_years")
    smoking = _val("smoking_status")
    mmrc = _val("mmrc_score")
    caat = _val("caat_score")
    dyspnea = _val("dyspnea_exertional")
    cough = _val("chronic_cough_3mo")
    phlegm = _val("chronic_phlegm_3mo")
    er_visits = _val("wheeze_er_visits_12m")
    hemoptysis = _val("hemoptysis")
    purulent = _val("daily_purulent_sputum")
    prior_tb = _val("prior_tb_history")
    ratio = _val("post_fev1_fvc") or _val("pre_fev1_fvc")
    fev1_pct = _val("pre_fev1_pct_pred")
    fvc_pct = _val("pre_fvc_pct_pred")
    dlco = _val("dlco_pct_pred")

    # 1. Symptom-Spirometry Discordance (Preserved ratio with high symptom burden or PRISm)
    high_symptoms = (
        (mmrc is not None and mmrc >= 2)
        or (caat is not None and caat >= 10)
        or (dyspnea == 1 and (cough == 1 or phlegm == 1))
    )
    if ratio is not None and ratio >= 0.70:
        if high_symptoms and ((pack_yrs is not None and pack_yrs >= 10) or (fev1_pct is not None and fev1_pct < 80)):
            reasons.append("Symptom-spirometry discordance / PRISm with exposure burden")

    # Restrictive spirometric defect (preserved or unmeasured ratio with low FVC)
    if fvc_pct is not None and fvc_pct < 75.0 and (ratio is None or ratio >= 0.70):
        reasons.append("Restrictive spirometric defect (FVC < 75% pred) — evaluate ILD/mimic")

    # 2. Disproportionate Gas-Transfer Impairment
    if dlco is not None and dlco < 60.0:
        reasons.append("Low DLCO (< 60% pred) — evaluate emphysema vs. ILD")

    # 3. Structural Mimic Red Flags (Bronchiectasis / Post-TB / Hemoptysis)
    if hemoptysis == 1:
        reasons.append("Hemoptysis — mandatory structural CT evaluation")
    if purulent == 1:
        reasons.append("Daily purulent sputum — evaluate bronchiectasis")
    if prior_tb == 1 and (fev1_pct is not None and fev1_pct < 80.0):
        reasons.append("Prior pulmonary TB with ventilatory impairment — evaluate PTLD")

    # 4. Severe Airflow Obstruction or Refractory Exacerbations (GOLD Group E / Severe Asthma)
    if fev1_pct is not None and fev1_pct < 50.0 and ratio is not None and ratio < 0.70:
        reasons.append("Severe airflow obstruction (FEV1 < 50% pred) — structural phenotyping")
    if er_visits is not None and er_visits >= 2:
        reasons.append("Frequent acute respiratory ER/hospital visits (>= 2/yr)")

    # 5. USPSTF Lung Cancer Screening LDCT Eligibility (Opportunistic Tier 2 Candidate)
    if age is not None and 50 <= age <= 80 and pack_yrs is not None and pack_yrs >= 20 and smoking in (1, 2):
        reasons.append("LDCT lung-cancer screening eligible (age 50-80, >= 20 pack-yrs)")

    return len(reasons) > 0, reasons