from typing import Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.datasets_clinical import _compute_predicted_spirometry

# South Asia / India clinic prevalence presets
# South India: JIPMER Puducherry (combined COPD/Asthma + ICMR ILD & Post-TB clinic mix)
# North/All-India: SWORD India multicenter OPD survey (Lung India 2024, 290 Indian sites)
PREVALENCE_PRESETS: Dict[str, Dict[str, float]] = {
    "nhanes_train_default": {
        "Healthy": 0.6679,
        "COPD": 0.1100,
        "Asthma": 0.0616,
        "Asthma+COPD": 0.0267,
        "Non-Obstructive Mimic": 0.1338,
    },
    "south_india_jipmer_opd": {
        "Healthy": 0.25,
        "COPD": 0.20,
        "Asthma": 0.28,
        "Asthma+COPD": 0.07,
        "Non-Obstructive Mimic": 0.20,
    },
    "south_india_rural_phc": {
        "Healthy": 0.68,
        "COPD": 0.12,
        "Asthma": 0.10,
        "Asthma+COPD": 0.03,
        "Non-Obstructive Mimic": 0.07,
    },
    "north_india_chest_opd": {
        "Healthy": 0.25,
        "COPD": 0.22,
        "Asthma": 0.30,
        "Asthma+COPD": 0.08,
        "Non-Obstructive Mimic": 0.15,
    },
    "north_india_rural_phc": {
        "Healthy": 0.68,
        "COPD": 0.12,
        "Asthma": 0.09,
        "Asthma+COPD": 0.03,
        "Non-Obstructive Mimic": 0.08,
    },
    # Backward-compatible aliases
    "india_chest_opd_sword": {
        "Healthy": 0.25,
        "COPD": 0.22,
        "Asthma": 0.30,
        "Asthma+COPD": 0.08,
        "Non-Obstructive Mimic": 0.15,
    },
    "india_rural_phc": {
        "Healthy": 0.68,
        "COPD": 0.12,
        "Asthma": 0.09,
        "Asthma+COPD": 0.03,
        "Non-Obstructive Mimic": 0.08,
    },
    "general_opd": {
        "Healthy": 0.65,
        "COPD": 0.1160,
        "Asthma": 0.0649,
        "Asthma+COPD": 0.0281,
        "Non-Obstructive Mimic": 0.1410,
    },
    "community_screening": {
        "Healthy": 0.85,
        "COPD": 0.0498,
        "Asthma": 0.0279,
        "Asthma+COPD": 0.0121,
        "Non-Obstructive Mimic": 0.0602,
    },
    "tertiary_opd": {
        "Healthy": 0.35,
        "COPD": 0.2153,
        "Asthma": 0.1206,
        "Asthma+COPD": 0.0522,
        "Non-Obstructive Mimic": 0.2619,
    },
}

PRESET_LABELS = {
    "south_india_jipmer_opd": "South India Tertiary Chest OPD (JIPMER/ILD+PTLD Mix, 75% Disease)",
    "south_india_rural_phc": "South India Rural PHC (32% Disease)",
    "north_india_chest_opd": "North/All-India Chest OPD (SWORD, 75% Disease)",
    "north_india_rural_phc": "North/All-India Rural PHC (32% Disease)",
    "general_opd": "General Primary Care OPD (35% Disease)",
    "community_screening": "Community Screening Camp (15% Disease)",
    "tertiary_opd": "Tertiary Chest Clinic (65% Disease)",
}

SPIROMETRY_STANDARD_LABELS = {
    "south_indian_vellore_2023": "South Indian Adult (CMC Vellore 2023 — Tamil Nadu / Puducherry / JIPMER)",
    "north_indian_chhabra_2014": "North Indian Adult (Chhabra 2014 — VPCI Delhi)",
    "western_hankinson": "Western Baseline (Hankinson / NHANES 1999)",
}

# Approximate Hankinson (1999) RSDs used only for Z-score / LLN display when Western standard is selected
_WESTERN_FALLBACK_RSD = {
    "male": {"fev1": 0.49, "fvc": 0.59, "ratio_pct": 6.4},
    "female": {"fev1": 0.37, "fvc": 0.45, "ratio_pct": 6.2},
}


def compute_effective_pack_years(
    cigs_per_day: float = 0.0,
    cig_years: float = 0.0,
    bidis_per_day: float = 0.0,
    bidi_years: float = 0.0,
) -> Dict[str, Union[float, bool]]:
    """
    Computes standard cigarette pack-years (20 cigs/pack) plus bidi pack-years.
    Bidi pack-years are tracked transparently alongside cigarettes because Indian bidis
    typically contain less tobacco by weight (~0.2-0.3 g) yet deliver high tar/CO and
    carry comparable COPD/lung-cancer odds per smoked stick-year. Here we compute:
      cig_pack_years  = (cigs_per_day / 20) * cig_years
      bidi_pack_years = (bidis_per_day / 20) * bidi_years   (stick-equivalent pack-years)
      total_pack_years = cig_pack_years + bidi_pack_years
    """
    cp = max(0.0, float(cigs_per_day or 0.0))
    cy = max(0.0, float(cig_years or 0.0))
    bp = max(0.0, float(bidis_per_day or 0.0))
    by = max(0.0, float(bidi_years or 0.0))

    cig_py = (cp / 20.0) * cy
    bidi_py = (bp / 20.0) * by
    total_py = float(np.clip(cig_py + bidi_py, 0.0, 150.0))
    return {
        "cig_pack_years": round(cig_py, 2),
        "bidi_pack_years": round(bidi_py, 2),
        "total_pack_years": round(total_py, 2),
        "bidi_smoking_flag": bool(bp > 0.0 and by > 0.0),
    }


def _resolve_weight(
    sex_a: np.ndarray,
    ht_a: np.ndarray,
    wt_kg: Optional[Union[float, np.ndarray, pd.Series]],
    bmi: Optional[Union[float, np.ndarray, pd.Series]],
) -> np.ndarray:
    if wt_kg is not None:
        wt_a = np.asarray(wt_kg, dtype=np.float64).copy()
    else:
        wt_a = np.full_like(ht_a, np.nan, dtype=np.float64)

    if bmi is not None:
        bmi_a = np.asarray(bmi, dtype=np.float64)
        wt_from_bmi = bmi_a * ((ht_a / 100.0) ** 2)
        wt_a = np.where(np.isfinite(wt_a), wt_a, wt_from_bmi)

    fallback_wt = np.where(sex_a == 1.0, 63.4, 56.8)
    return np.where(np.isfinite(wt_a), np.clip(wt_a, 30.0, 160.0), fallback_wt)


def compute_vellore_2023_predicted(
    age: Union[float, np.ndarray, pd.Series],
    sex_male: Union[float, int, np.ndarray, pd.Series],
    ht_cm: Union[float, np.ndarray, pd.Series],
    wt_kg: Optional[Union[float, np.ndarray, pd.Series]] = None,
    bmi: Optional[Union[float, np.ndarray, pd.Series]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    South Indian adult spirometry reference equations (Christopher et al., CMC Vellore,
    Lung India 2023 / PMC10298811 — Tamil Nadu & Puducherry / JIPMER catchment).
    Returns: (pred_fev1_l, pred_fvc_l, pred_fev1_fvc_pct, rsd_fev1, rsd_fvc, rsd_ratio_pct).
    """
    age_a = np.asarray(age, dtype=np.float64)
    sex_a = np.asarray(sex_male, dtype=np.float64)
    ht_a = np.clip(np.asarray(ht_cm, dtype=np.float64), 135.0, 195.0)
    wt_a = _resolve_weight(sex_a, ht_a, wt_kg, bmi)

    # Males
    fev1_m = -1.969 + 0.038 * ht_a - 0.026 * age_a - 0.008 * wt_a
    fvc_m = -2.388 + 0.045 * ht_a - 0.027 * age_a - 0.009 * wt_a
    ratio_m = 111.281 - 1.068 * age_a + 0.009 * (age_a ** 2)

    # Females
    fev1_f = -1.287 + 0.025 * ht_a - 0.018 * age_a
    fvc_f = -2.207 + 0.034 * ht_a - 0.017 * age_a
    ratio_f = 90.042 - 0.184 * age_a

    pred_fev1 = np.where(sex_a == 1.0, fev1_m, np.where(sex_a == 0.0, fev1_f, np.nan))
    pred_fvc = np.where(sex_a == 1.0, fvc_m, np.where(sex_a == 0.0, fvc_f, np.nan))
    pred_ratio = np.where(sex_a == 1.0, ratio_m, np.where(sex_a == 0.0, ratio_f, np.nan))

    rsd_fev1 = np.where(sex_a == 1.0, 0.379, np.where(sex_a == 0.0, 0.259, np.nan))
    rsd_fvc = np.where(sex_a == 1.0, 0.435, np.where(sex_a == 0.0, 0.299, np.nan))
    rsd_ratio = np.where(sex_a == 1.0, 5.416, np.where(sex_a == 0.0, 5.626, np.nan))

    return (
        np.where(np.isfinite(pred_fev1), np.maximum(pred_fev1, 0.5), np.nan),
        np.where(np.isfinite(pred_fvc), np.maximum(pred_fvc, 0.5), np.nan),
        np.where(np.isfinite(pred_ratio), np.clip(pred_ratio, 50.0, 95.0), np.nan),
        rsd_fev1,
        rsd_fvc,
        rsd_ratio,
    )


def compute_chhabra_2014_predicted(
    age: Union[float, np.ndarray, pd.Series],
    sex_male: Union[float, int, np.ndarray, pd.Series],
    ht_cm: Union[float, np.ndarray, pd.Series],
    wt_kg: Optional[Union[float, np.ndarray, pd.Series]] = None,
    bmi: Optional[Union[float, np.ndarray, pd.Series]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    North Indian adult spirometry reference equations (Chhabra et al., VPCI Delhi, IJCDAS 2014).
    Returns: (pred_fev1_l, pred_fvc_l, pred_fev1_fvc_pct).
    """
    age_a = np.asarray(age, dtype=np.float64)
    sex_a = np.asarray(sex_male, dtype=np.float64)
    ht_a = np.clip(np.asarray(ht_cm, dtype=np.float64), 140.0, 195.0)
    wt_a = _resolve_weight(sex_a, ht_a, wt_kg, bmi)

    fvc_m = -5.048 - 0.014 * age_a + 0.054 * ht_a + 0.006 * wt_a
    fev1_m = -3.682 - 0.024 * age_a + 0.046 * ht_a
    ratio_m = 102.56 - 0.679 * age_a + 0.00477 * (age_a ** 2) - 0.080 * wt_a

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


def _normalize_standard(standard: str) -> str:
    if standard in ("indian_chhabra_2014", "north_indian_chhabra_2014"):
        return "north_indian_chhabra_2014"
    if standard == "south_indian_vellore_2023":
        return "south_indian_vellore_2023"
    if standard == "western_hankinson":
        return "western_hankinson"
    raise ValueError(
        f"Unknown spirometry reference standard: '{standard}'. "
        "Options: south_indian_vellore_2023, north_indian_chhabra_2014, western_hankinson."
    )


def compute_spirometry_reference_metrics(
    fev1_l: Union[float, np.ndarray, pd.Series],
    fvc_l: Union[float, np.ndarray, pd.Series],
    age: Union[float, np.ndarray, pd.Series],
    sex_male: Union[float, int, np.ndarray, pd.Series],
    ht_cm: Union[float, np.ndarray, pd.Series],
    wt_kg: Optional[Union[float, np.ndarray, pd.Series]] = None,
    bmi: Optional[Union[float, np.ndarray, pd.Series]] = None,
    standard: str = "south_indian_vellore_2023",
) -> Dict[str, np.ndarray]:
    """
    Computes full predicted values, % predicted, Z-scores, and ICS-NCCP Lower Limit of Normal
    (LLN = Predicted - 1.645 * RSD) for FEV1, FVC, and FEV1/FVC (%).
    """
    std_key = _normalize_standard(standard)
    fev1_a = np.asarray(fev1_l, dtype=np.float64)
    fvc_a = np.asarray(fvc_l, dtype=np.float64)
    sex_a = np.asarray(sex_male, dtype=np.float64)
    ratio_obs_pct = np.where(np.isfinite(fev1_a) & np.isfinite(fvc_a) & (fvc_a > 0), (fev1_a / fvc_a) * 100.0, np.nan)

    if std_key == "south_indian_vellore_2023":
        p_fev1, p_fvc, p_ratio, r_fev1, r_fvc, r_ratio = compute_vellore_2023_predicted(
            age, sex_male, ht_cm, wt_kg=wt_kg, bmi=bmi
        )
    elif std_key == "north_indian_chhabra_2014":
        p_fev1, p_fvc, p_ratio = compute_chhabra_2014_predicted(age, sex_male, ht_cm, wt_kg=wt_kg, bmi=bmi)
        r_fev1 = np.where(sex_a == 1.0, 0.402, np.where(sex_a == 0.0, 0.286, np.nan))
        r_fvc = np.where(sex_a == 1.0, 0.479, np.where(sex_a == 0.0, 0.315, np.nan))
        r_ratio = np.where(sex_a == 1.0, 5.79, np.where(sex_a == 0.0, 4.97, np.nan))
    else:
        s_age = pd.Series(np.asarray(age, dtype=np.float64))
        s_sex = pd.Series(sex_a)
        s_ht = pd.Series(np.asarray(ht_cm, dtype=np.float64))
        pf1, pfvc = _compute_predicted_spirometry(s_age, s_sex, s_ht)
        p_fev1 = pf1.to_numpy(dtype=np.float64)
        p_fvc = pfvc.to_numpy(dtype=np.float64)
        p_ratio = np.where(np.isfinite(p_fev1) & np.isfinite(p_fvc) & (p_fvc > 0), (p_fev1 / p_fvc) * 100.0, np.nan)
        r_fev1 = np.where(sex_a == 1.0, _WESTERN_FALLBACK_RSD["male"]["fev1"], np.where(sex_a == 0.0, _WESTERN_FALLBACK_RSD["female"]["fev1"], np.nan))
        r_fvc = np.where(sex_a == 1.0, _WESTERN_FALLBACK_RSD["male"]["fvc"], np.where(sex_a == 0.0, _WESTERN_FALLBACK_RSD["female"]["fvc"], np.nan))
        r_ratio = np.where(sex_a == 1.0, _WESTERN_FALLBACK_RSD["male"]["ratio_pct"], np.where(sex_a == 0.0, _WESTERN_FALLBACK_RSD["female"]["ratio_pct"], np.nan))

    lln_fev1 = np.maximum(p_fev1 - 1.645 * r_fev1, 0.2)
    lln_fvc = np.maximum(p_fvc - 1.645 * r_fvc, 0.2)
    lln_ratio = np.clip(p_ratio - 1.645 * r_ratio, 40.0, 90.0)

    fev1_pct = np.where(np.isfinite(fev1_a) & np.isfinite(p_fev1) & (p_fev1 > 0), (fev1_a / p_fev1) * 100.0, np.nan)
    fvc_pct = np.where(np.isfinite(fvc_a) & np.isfinite(p_fvc) & (p_fvc > 0), (fvc_a / p_fvc) * 100.0, np.nan)

    z_fev1 = np.where(np.isfinite(fev1_a) & np.isfinite(p_fev1) & (r_fev1 > 0), (fev1_a - p_fev1) / r_fev1, np.nan)
    z_fvc = np.where(np.isfinite(fvc_a) & np.isfinite(p_fvc) & (r_fvc > 0), (fvc_a - p_fvc) / r_fvc, np.nan)
    z_ratio = np.where(np.isfinite(ratio_obs_pct) & np.isfinite(p_ratio) & (r_ratio > 0), (ratio_obs_pct - p_ratio) / r_ratio, np.nan)

    return {
        "standard": std_key,
        "pred_fev1_l": p_fev1,
        "pred_fvc_l": p_fvc,
        "pred_fev1_fvc_pct": p_ratio,
        "lln_fev1_l": lln_fev1,
        "lln_fvc_l": lln_fvc,
        "lln_fev1_fvc_pct": lln_ratio,
        "fev1_pct_pred": np.clip(fev1_pct, 15.0, 180.0),
        "fvc_pct_pred": np.clip(fvc_pct, 15.0, 180.0),
        "fev1_z": z_fev1,
        "fvc_z": z_fvc,
        "fev1_fvc_z": z_ratio,
        "below_lln_fev1": fev1_a < lln_fev1,
        "below_lln_fvc": fvc_a < lln_fvc,
        "below_lln_ratio": ratio_obs_pct < lln_ratio,
    }


def compute_spirometry_pct_pred(
    fev1_l: Union[float, np.ndarray, pd.Series],
    fvc_l: Union[float, np.ndarray, pd.Series],
    age: Union[float, np.ndarray, pd.Series],
    sex_male: Union[float, int, np.ndarray, pd.Series],
    ht_cm: Union[float, np.ndarray, pd.Series],
    wt_kg: Optional[Union[float, np.ndarray, pd.Series]] = None,
    bmi: Optional[Union[float, np.ndarray, pd.Series]] = None,
    standard: str = "north_indian_chhabra_2014",
) -> Tuple[np.ndarray, np.ndarray]:
    """Backward-compatible wrapper returning (fev1_pct_pred, fvc_pct_pred)."""
    m = compute_spirometry_reference_metrics(
        fev1_l, fvc_l, age, sex_male, ht_cm, wt_kg=wt_kg, bmi=bmi, standard=standard
    )
    return m["fev1_pct_pred"], m["fvc_pct_pred"]


def get_prior_vector(preset_key: str, classes: list) -> np.ndarray:
    """Returns normalized prior probability vector aligned to `classes`."""
    if preset_key not in PREVALENCE_PRESETS:
        raise ValueError(f"Unknown prevalence preset '{preset_key}'. Options: {list(PREVALENCE_PRESETS)}")
    d = PREVALENCE_PRESETS[preset_key]
    vec = np.array([d[c] for c in classes], dtype=np.float64)
    return vec / np.sum(vec)
