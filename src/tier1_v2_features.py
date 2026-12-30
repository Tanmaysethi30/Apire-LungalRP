from typing import Dict, List
import numpy as np
import pandas as pd

from src.clinical_schema import (
    ALL_TIER1_FEATURES,
    AVAILABILITY_REGIMES,
    LEVEL_A_FEATURES,
    LEVEL_B_FEATURES,
    LEVEL_C_FEATURES,
)

# Deterministic, zero-leakage physiological interaction features (Tier 1 v2).
# Every derived feature preserves NaN whenever its required input operand(s) are NaN.
TIER1_V2_DERIVED_FEATURES: List[str] = [
    "fev1_fvc_margin",           # pre_fev1_fvc - 0.70 (distance to GOLD fixed obstruction cutoff)
    "fvc_fev1_restrictive_gap",  # pre_fev1_pct_pred - pre_fvc_pct_pred (restrictive vs obstructive)
    "symptom_burden_count",      # positive observed Level A symptoms / count observed
    "atopy_wheeze_signal",       # allergic_rhinitis_atopy + wheeze_12m + wheeze_sleep_disturb
    "feno_wheeze_interaction",   # log1p(feno_ppb) * (1 + wheeze_12m)
    "age_x_packyrs",             # age * log1p(pack_years)
    "pef_deficit_flag",          # sex-adjusted PEF ratio (male /350, female /250)
]

ALL_TIER1_V2_FEATURES: List[str] = ALL_TIER1_FEATURES + TIER1_V2_DERIVED_FEATURES

V2_AVAILABILITY_REGIMES: Dict[str, List[str]] = {
    "A": LEVEL_A_FEATURES + ["symptom_burden_count", "atopy_wheeze_signal", "age_x_packyrs"],
    "A+CBC": AVAILABILITY_REGIMES["A+CBC"] + ["symptom_burden_count", "atopy_wheeze_signal", "age_x_packyrs"],
    "A+B": AVAILABILITY_REGIMES["A+B"] + ["symptom_burden_count", "atopy_wheeze_signal", "age_x_packyrs", "pef_deficit_flag"],
    "A+B+C": ALL_TIER1_V2_FEATURES,
}

_SYMPTOM_COLS = [
    "chronic_cough_3mo",
    "chronic_phlegm_3mo",
    "wheeze_12m",
    "wheeze_sleep_disturb",
    "wheeze_exercise",
    "dry_nocturnal_cough",
    "dyspnea_exertional",
]


def add_tier1_v2_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes 7 deterministic physiological interaction features purely from already-observed
    columns. Strictly preserves NaN whenever required input operands are missing (NO imputation).
    """
    out = df.copy()
    for col in ALL_TIER1_FEATURES:
        if col not in out.columns:
            out[col] = np.nan

    # 1. fev1_fvc_margin: distance from GOLD 0.70 obstruction threshold
    out["fev1_fvc_margin"] = out["pre_fev1_fvc"].astype(float) - 0.70

    # 2. fvc_fev1_restrictive_gap: positive favors restrictive mimic, negative favors obstruction
    out["fvc_fev1_restrictive_gap"] = out["pre_fev1_pct_pred"].astype(float) - out["pre_fvc_pct_pred"].astype(float)

    # 3. symptom_burden_count: fraction of observed Level A symptoms that are positive
    sym_mat = out[_SYMPTOM_COLS].to_numpy(dtype=np.float64)
    obs_cnt = np.sum(~np.isnan(sym_mat), axis=1)
    pos_cnt = np.nansum(sym_mat == 1.0, axis=1)
    out["symptom_burden_count"] = np.where(obs_cnt > 0, pos_cnt / np.maximum(obs_cnt, 1), np.nan)

    # 4. atopy_wheeze_signal: sum of atopy + wheeze + sleep disturbance (NaN if ALL 3 missing)
    aw_mat = out[["allergic_rhinitis_atopy", "wheeze_12m", "wheeze_sleep_disturb"]].to_numpy(dtype=np.float64)
    aw_obs = np.sum(~np.isnan(aw_mat), axis=1)
    aw_sum = np.nansum(np.where(np.isnan(aw_mat), 0.0, aw_mat), axis=1)
    out["atopy_wheeze_signal"] = np.where(aw_obs > 0, aw_sum, np.nan)

    # 5. feno_wheeze_interaction: log1p(feno_ppb) * (1 + wheeze_12m) — NaN if either missing
    feno = out["feno_ppb"].to_numpy(dtype=np.float64)
    whz = out["wheeze_12m"].to_numpy(dtype=np.float64)
    valid_fw = (~np.isnan(feno)) & (~np.isnan(whz)) & (feno >= 0.0)
    fw_val = np.full(len(out), np.nan, dtype=np.float64)
    fw_val[valid_fw] = np.log1p(feno[valid_fw]) * (1.0 + whz[valid_fw])
    out["feno_wheeze_interaction"] = fw_val

    # 6. age_x_packyrs: age * log1p(pack_years) — NaN if either missing
    age = out["age"].to_numpy(dtype=np.float64)
    pky = out["pack_years"].to_numpy(dtype=np.float64)
    valid_ap = (~np.isnan(age)) & (~np.isnan(pky)) & (pky >= 0.0)
    ap_val = np.full(len(out), np.nan, dtype=np.float64)
    ap_val[valid_ap] = age[valid_ap] * np.log1p(pky[valid_ap])
    out["age_x_packyrs"] = ap_val

    # 7. pef_deficit_flag: sex-adjusted PEF ratio (male /350, female /250) — NaN if either missing
    pef = out["pef_l_min"].to_numpy(dtype=np.float64)
    sex = out["sex_male"].to_numpy(dtype=np.float64)
    ref_pef = np.where(sex == 1.0, 350.0, np.where(sex == 0.0, 250.0, np.nan))
    out["pef_deficit_flag"] = pef / ref_pef

    return out


def apply_v2_availability_mask(
    df: pd.DataFrame,
    regime: str,
    intra_drop_prob: float = 0.0,
    rng: np.random.Generator = None,
) -> pd.DataFrame:
    """
    Masks raw features outside the target regime to NaN FIRST, then recomputes
    derived v2 physiological features strictly from the remaining observed raw fields.
    Guarantees zero cross-tier leakage (e.g. Level C ratios never leak into Level A/B).
    """
    raw_allowed = set(AVAILABILITY_REGIMES[regime])
    masked_raw = df[ALL_TIER1_FEATURES].copy()
    for col in ALL_TIER1_FEATURES:
        if col not in raw_allowed:
            masked_raw[col] = np.nan

    if intra_drop_prob > 0.0 and rng is not None:
        protected = {"age", "sex_male"}
        droppable = [c for c in raw_allowed if c not in protected and masked_raw[c].notna().any()]
        for col in droppable:
            drop_m = rng.random(len(masked_raw)) < intra_drop_prob
            masked_raw.loc[drop_m, col] = np.nan

    with_derived = add_tier1_v2_features(masked_raw)
    return with_derived[ALL_TIER1_V2_FEATURES]
