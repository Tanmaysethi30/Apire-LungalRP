from typing import Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.datasets_clinical import _compute_predicted_spirometry

# South Asia / India clinic prevalence presets
# Grounded in SWORD India multicenter OPD survey (Lung India 2024, 290 Indian sites)
PREVALENCE_PRESETS: Dict[str, Dict[str, float]] = {
    "nhanes_train_default": {
        "Healthy": 0.6679,
        "COPD": 0.1100,
        "Asthma": 0.0616,
        "Asthma+COPD": 0.0267,
        "Non-Obstructive Mimic": 0.1338,
    },
    "community_screening": {
        "Healthy": 0.85,
        "COPD": 0.0498,
        "Asthma": 0.0279,
        "Asthma+COPD": 0.0121,
        "Non-Obstructive Mimic": 0.0602,
    },
    "general_opd": {
        "Healthy": 0.65,
        "COPD": 0.1160,
        "Asthma": 0.0649,
        "Asthma+COPD": 0.0281,
        "Non-Obstructive Mimic": 0.1410,
    },
    "tertiary_opd": {
        "Healthy": 0.35,
        "COPD": 0.2153,
        "Asthma": 0.1206,
        "Asthma+COPD": 0.0522,
        "Non-Obstructive Mimic": 0.2619,
    },
    "india_rural_phc": {
        "Healthy": 0.68,
        "COPD": 0.12,
        "Asthma": 0.09,
        "Asthma+COPD": 0.03,
        "Non-Obstructive Mimic": 0.08,
    },
    "india_chest_opd_sword": {
        "Healthy": 0.25,
        "COPD": 0.22,
        "Asthma": 0.30,
        "Asthma+COPD": 0.08,
        "Non-Obstructive Mimic": 0.15,
    },
}

PRESET_LABELS = {
    "india_chest_opd_sword": "Indian Chest OPD (SWORD, 75% Disease)",
    "india_rural_phc": "Indian Rural PHC (32% Disease)",
    "general_opd": "General Primary Care OPD (35% Disease)",
    "community_screening": "Community Screening Camp (15% Disease)",
    "tertiary_opd": "Tertiary Chest Clinic (65% Disease)",
}


def compute_chhabra_2014_predicted(
    age: Union[float, np.ndarray, pd.Series],
    sex_male: Union[float, int, np.ndarray, pd.Series],
    ht_cm: Union[float, np.ndarray, pd.Series],
    wt_kg: Optional[Union[float, np.ndarray, pd.Series]] = None,
    bmi: Optional[Union[float, np.ndarray, pd.Series]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    North Indian adult spirometry reference equations (Chhabra et al., IJCDAS 2014).
    Height is safely clamped to [140, 195] cm for quadratic stability.
    If wt_kg is missing, estimates weight from BMI * (ht_cm/100)^2, else sex-specific
    Indian adult median weight (64 kg male, 55 kg female).
    Returns: (pred_fev1_l, pred_fvc_l, pred_fev1_fvc_pct).
    """
    age_a = np.asarray(age, dtype=np.float64)
    sex_a = np.asarray(sex_male, dtype=np.float64)
    ht_a = np.clip(np.asarray(ht_cm, dtype=np.float64), 140.0, 195.0)

    if wt_kg is not None:
        wt_a = np.asarray(wt_kg, dtype=np.float64).copy()
    else:
        wt_a = np.full_like(ht_a, np.nan, dtype=np.float64)

    if bmi is not None:
        bmi_a = np.asarray(bmi, dtype=np.float64)
        wt_from_bmi = bmi_a * ((ht_a / 100.0) ** 2)
        wt_a = np.where(np.isfinite(wt_a), wt_a, wt_from_bmi)

    fallback_wt = np.where(sex_a == 1.0, 64.0, 55.0)
    wt_a = np.where(np.isfinite(wt_a), np.clip(wt_a, 30.0, 160.0), fallback_wt)

    # Males (Chhabra et al., IJCDAS 2014)
    fvc_m = -5.048 - 0.014 * age_a + 0.054 * ht_a + 0.006 * wt_a
    fev1_m = -3.682 - 0.024 * age_a + 0.046 * ht_a
    ratio_m = 102.56 - 0.679 * age_a + 0.00477 * (age_a ** 2) - 0.080 * wt_a

    # Females (Chhabra et al., IJCDAS 2014)
    fvc_f = 20.07 - 0.010 * age_a - 0.261 * ht_a + 0.000972 * (ht_a ** 2)
    fev1_f = -2.267 - 0.019 * age_a + 0.033 * ht_a
    ratio_f = 97.182 - 0.440 * age_a

    pred_fvc = np.where(sex_a == 1.0, fvc_m, np.where(sex_a == 0.0, fvc_f, np.nan))
    pred_fev1 = np.where(sex_a == 1.0, fev1_m, np.where(sex_a == 0.0, fev1_f, np.nan))
    pred_ratio_pct = np.where(sex_a == 1.0, ratio_m, np.where(sex_a == 0.0, ratio_f, np.nan))

    return (
        np.where(np.isfinite(pred_fev1), np.maximum(pred_fev1, 0.5), np.nan),
        np.where(np.isfinite(pred_fvc), np.maximum(pred_fvc, 0.5), np.nan),
        np.where(np.isfinite(pred_ratio_pct), np.clip(pred_ratio_pct, 50.0, 95.0), np.nan),
    )


def compute_spirometry_pct_pred(
    fev1_l: Union[float, np.ndarray, pd.Series],
    fvc_l: Union[float, np.ndarray, pd.Series],
    age: Union[float, np.ndarray, pd.Series],
    sex_male: Union[float, int, np.ndarray, pd.Series],
    ht_cm: Union[float, np.ndarray, pd.Series],
    wt_kg: Optional[Union[float, np.ndarray, pd.Series]] = None,
    bmi: Optional[Union[float, np.ndarray, pd.Series]] = None,
    standard: str = "indian_chhabra_2014",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes (fev1_pct_pred, fvc_pct_pred) under either:
      - 'indian_chhabra_2014': North Indian adult reference (Chhabra et al., IJCDAS 2014)
      - 'western_hankinson': US race-neutral Hankinson (AJRCCM 1999)
    Preserves NaN cleanly whenever raw volumes or anthropometrics are missing.
    """
    fev1_a = np.asarray(fev1_l, dtype=np.float64)
    fvc_a = np.asarray(fvc_l, dtype=np.float64)

    if standard == "indian_chhabra_2014":
        p_fev1, p_fvc, _ = compute_chhabra_2014_predicted(age, sex_male, ht_cm, wt_kg=wt_kg, bmi=bmi)
    elif standard == "western_hankinson":
        s_age = pd.Series(np.asarray(age, dtype=np.float64))
        s_sex = pd.Series(np.asarray(sex_male, dtype=np.float64))
        s_ht = pd.Series(np.asarray(ht_cm, dtype=np.float64))
        pf1, pfvc = _compute_predicted_spirometry(s_age, s_sex, s_ht)
        p_fev1 = pf1.to_numpy(dtype=np.float64)
        p_fvc = pfvc.to_numpy(dtype=np.float64)
    else:
        raise ValueError(f"Unknown spirometry reference standard: {standard}")

    fev1_pct = np.where(np.isfinite(fev1_a) & np.isfinite(p_fev1) & (p_fev1 > 0), (fev1_a / p_fev1) * 100.0, np.nan)
    fvc_pct = np.where(np.isfinite(fvc_a) & np.isfinite(p_fvc) & (p_fvc > 0), (fvc_a / p_fvc) * 100.0, np.nan)
    return np.clip(fev1_pct, 15.0, 180.0), np.clip(fvc_pct, 15.0, 180.0)


def get_prior_vector(preset_key: str, classes: list) -> np.ndarray:
    """Returns normalized prior probability vector aligned to `classes`."""
    if preset_key not in PREVALENCE_PRESETS:
        raise ValueError(f"Unknown prevalence preset '{preset_key}'. Options: {list(PREVALENCE_PRESETS)}")
    d = PREVALENCE_PRESETS[preset_key]
    vec = np.array([d[c] for c in classes], dtype=np.float64)
    return vec / np.sum(vec)
