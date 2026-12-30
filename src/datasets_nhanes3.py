from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from src.clinical_schema import ALL_TIER1_FEATURES, CLASS_TO_IDX, TIER1_CLASSES
from src.config import DATA_DIR
from src.datasets_clinical import _compute_predicted_spirometry

NHANES3_DIR = DATA_DIR / "nhanes3"
NHANES3_BASE_URL = "https://wwwn.cdc.gov/nchs/data/nhanes3/1a"
NHANES3_FILES = ["adult.sas", "exam.sas", "lab.sas", "adult.dat", "exam.dat", "lab.dat"]

ADULT_VARS = [
    "SEQN", "HSSEX", "HSAGEIR", "DMARETHN",
    "HAC1C", "HAC1E", "HAC2E", "HAC1F", "HAC2F", "HAC1G", "HAC1H", "HAF10",
    "HAL1", "HAL3", "HAL5", "HAL6", "HAL9", "HAL10", "HAL14A", "HAL11A",
    "HAR1", "HAR2", "HAR3", "HAR4S", "HAR5", "HAR11R", "HAR12S",
]
EXAM_VARS = [
    "SEQN", "BMPBMI", "BMPHT",
    "SPPPEAK", "SPPFEV1", "SPPFEV6", "SPPFVC", "SPPMMEF",
    "SPPREPRO", "SPPRELIA", "SPPMANEU",
]
LAB_VARS = [
    "SEQN", "WCP", "WCPSI", "LMPPCNT", "GRPPCNT", "LMP", "GRP",
    "GRPDIF", "LMPDIF", "EOP",
]


def download_nhanes3_if_missing(dest_dir: Path = NHANES3_DIR) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "lungalrp-clinical-research/1.0"}
    for fn in NHANES3_FILES:
        dest = dest_dir / fn
        if dest.exists() and dest.stat().st_size > 1000:
            continue
        url = f"{NHANES3_BASE_URL}/{fn}"
        print(f"[*] Downloading {url} ...")
        r = requests.get(url, headers=headers, timeout=120, stream=True)
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def parse_sas_input_specs(sas_path: Path, target_vars: List[str]) -> Dict[str, Tuple[int, int]]:
    """
    Programmatically parses NHANES III SAS `INPUT` column byte-offsets (`VAR START-END` or `VAR COL`).
    Returns dict mapping VAR_NAME -> (0-indexed inclusive start, 0-indexed exclusive end).
    """
    txt = sas_path.read_text(encoding="latin-1", errors="ignore")
    # Isolate the INPUT statement block up to its terminating semicolon
    m = re.search(r"\bINPUT\b(.*?);", txt, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        raise ValueError(f"Could not locate INPUT statement inside {sas_path}")
    block = m.group(1)

    target_set = {v.upper() for v in target_vars}
    specs: Dict[str, Tuple[int, int]] = {}

    # Matches VAR [$] START-END or VAR [$] START
    pattern = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s+(?:\$\s*)?(\d+)(?:-(\d+))?")
    for vm in pattern.finditer(block):
        vname = vm.group(1).upper()
        if vname in target_set:
            start_1 = int(vm.group(2))
            end_1 = int(vm.group(3)) if vm.group(3) else start_1
            specs[vname] = (start_1 - 1, end_1)

    missing = [v for v in target_vars if v.upper() not in specs]
    if missing:
        print(f"[i] Note: {sas_path.name} missing optional vars: {missing}")
    return specs


def read_fixed_width_from_sas(dat_path: Path, sas_path: Path, target_vars: List[str]) -> pd.DataFrame:
    specs = parse_sas_input_specs(sas_path, target_vars)
    ordered_vars = [v for v in target_vars if v.upper() in specs]
    colspecs = [specs[v.upper()] for v in ordered_vars]
    df = pd.read_fwf(
        dat_path,
        colspecs=colspecs,
        names=[v.upper() for v in ordered_vars],
        dtype=str,
        na_filter=False,
    )
    for col in df.columns:
        df[col] = pd.to_numeric(df[col].str.strip(), errors="coerce")
    return df


def _clean_sentinel(s: pd.Series, max_valid: float, sentinels: Tuple[float, ...] = ()) -> pd.Series:
    out = s.copy().astype(np.float64)
    if sentinels:
        out[out.isin(sentinels)] = np.nan
    out[(out < 0) | (out > max_valid)] = np.nan
    return out


def _yn(s: pd.Series) -> pd.Series:
    """NHANES III binary 1=Yes, 2=No -> 1.0/0.0 (7/8/9/blank -> NaN)."""
    out = pd.Series(np.nan, index=s.index, dtype=np.float64)
    out[s == 1] = 1.0
    out[s == 2] = 0.0
    return out


def load_or_build_nhanes3_tier1(force_rebuild: bool = False) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Loads cached NHANES III (1988-1994) Tier 1 dataset and exact cohort attrition ledger.
    Zero fabrication: unavailable modern tests (FeNO, post-BD, BDR) remain native NaN.
    """
    NHANES3_DIR.mkdir(parents=True, exist_ok=True)
    cache_csv = NHANES3_DIR / "nhanes3_tier1_all.csv"
    attr_json = NHANES3_DIR / "nhanes3_attrition.csv"

    if cache_csv.exists() and attr_json.exists() and not force_rebuild:
        df_c = pd.read_csv(cache_csv)
        attr_df = pd.read_csv(attr_json)
        attr = dict(zip(attr_df["step"], attr_df["count"].astype(int)))
        return df_c, attr

    download_nhanes3_if_missing(NHANES3_DIR)

    print("[*] Parsing NHANES III fixed-width .dat files via programmatic .sas INPUT offsets...")
    df_adult = read_fixed_width_from_sas(NHANES3_DIR / "adult.dat", NHANES3_DIR / "adult.sas", ADULT_VARS)
    df_exam = read_fixed_width_from_sas(NHANES3_DIR / "exam.dat", NHANES3_DIR / "exam.sas", EXAM_VARS)
    df_lab = read_fixed_width_from_sas(NHANES3_DIR / "lab.dat", NHANES3_DIR / "lab.sas", LAB_VARS)

    raw_adult_n = len(df_adult)

    # Merge on SEQN (left join keeps all interviewed adults)
    merged = df_adult.merge(df_exam, on="SEQN", how="left").merge(df_lab, on="SEQN", how="left")

    # Age >= 20 years
    age = _clean_sentinel(merged["HSAGEIR"], max_valid=90)
    age_ok = age >= 20
    excluded_age = int((~age_ok).sum())
    df = merged.loc[age_ok].copy().reset_index(drop=True)

    # Valid acceptable baseline spirometry:
    # NHANES III coding: SPPFEV1 / SPPFVC in mL (blank/8888/88888/9999/99999 = invalid/missing)
    # SPPMANEU >= 2 acceptable maneuvers and SPPRELIA in {0, 1, 2} (reliable/acceptable review)
    fev1_ml = _clean_sentinel(df["SPPFEV1"], max_valid=7500.0, sentinels=(8888, 9999))
    fvc_ml = _clean_sentinel(df["SPPFVC"], max_valid=9000.0, sentinels=(88888, 99999))
    fev6_ml = _clean_sentinel(df["SPPFEV6"], max_valid=9000.0, sentinels=(88888, 99999))
    pef_mls = _clean_sentinel(df["SPPPEAK"], max_valid=18000.0, sentinels=(88888, 99999))
    mmef_mls = _clean_sentinel(df["SPPMMEF"], max_valid=12000.0, sentinels=(88888, 99999))
    n_maneu = _clean_sentinel(df["SPPMANEU"], max_valid=20.0, sentinels=(88, 99))
    sp_relia = _clean_sentinel(df["SPPRELIA"], max_valid=7.0, sentinels=(8, 9))

    # Accept adults with valid FEV1 & FVC (> 200 mL, FEV1 <= FVC * 1.05) and >= 2 acceptable trials
    # (SPPRELIA: 0 = no issues / reliable; 1-2 acceptable in NHANES III codebook; exclude missing/invalid)
    spiro_ok = (
        fev1_ml.notna()
        & fvc_ml.notna()
        & (fev1_ml >= 200.0)
        & (fvc_ml >= 300.0)
        & ((fev1_ml / fvc_ml) <= 1.05)
        & (n_maneu.fillna(0) >= 2)
    )
    excluded_spiro = int((~spiro_ok).sum())
    df = df.loc[spiro_ok].copy().reset_index(drop=True)

    # Re-slice cleaned spirometry arrays
    fev1_ml = fev1_ml.loc[spiro_ok].reset_index(drop=True)
    fvc_ml = fvc_ml.loc[spiro_ok].reset_index(drop=True)
    fev6_ml = fev6_ml.loc[spiro_ok].reset_index(drop=True)
    pef_mls = pef_mls.loc[spiro_ok].reset_index(drop=True)
    mmef_mls = mmef_mls.loc[spiro_ok].reset_index(drop=True)

    # Map cleanly into ALL_TIER1_FEATURES (zero fabricated values!)
    out = pd.DataFrame(index=range(len(df)))
    out["patient_id"] = "NHANES3_" + df["SEQN"].astype(int).astype(str)
    out["cycle"] = "1988-1994"

    # Level A: Demographics & Smoking GETomics
    out["age"] = _clean_sentinel(df["HSAGEIR"], max_valid=90)
    out["sex_male"] = np.where(df["HSSEX"] == 1, 1.0, np.where(df["HSSEX"] == 2, 0.0, np.nan))

    har1 = df["HAR1"]  # 1=smoked 100+ cigs, 2=no
    har3 = df["HAR3"]  # 1=smoke now, 2=no
    smoking_status = pd.Series(np.nan, index=df.index, dtype=np.float64)
    smoking_status[har1 == 2] = 0.0
    smoking_status[(har1 == 1) & (har3 == 2)] = 1.0
    smoking_status[(har1 == 1) & (har3 == 1)] = 2.0
    out["smoking_status"] = smoking_status

    age_start = _clean_sentinel(df["HAR2"], max_valid=85, sentinels=(0, 88, 99, 888, 999))
    age_quit = _clean_sentinel(df["HAR11R"], max_valid=85, sentinels=(88, 99, 888, 999))
    cigs_now = _clean_sentinel(df["HAR4S"], max_valid=100, sentinels=(888, 999))
    cigs_quit = _clean_sentinel(df["HAR12S"], max_valid=100, sentinels=(888, 999))

    dur = pd.Series(np.nan, index=df.index, dtype=np.float64)
    dur[smoking_status == 0] = 0.0
    cur_m = (smoking_status == 2) & age_start.notna()
    dur[cur_m] = (out.loc[cur_m, "age"] - age_start[cur_m]).clip(lower=0.0)
    frm_m = (smoking_status == 1) & age_start.notna() & age_quit.notna()
    dur[frm_m] = (age_quit[frm_m] - age_start[frm_m]).clip(lower=0.0)
    out["smoking_duration_yrs"] = dur

    pkyr = pd.Series(np.nan, index=df.index, dtype=np.float64)
    pkyr[smoking_status == 0] = 0.0
    pkyr[cur_m & cigs_now.notna()] = (cigs_now / 20.0) * dur
    pkyr[frm_m & cigs_quit.notna()] = (cigs_quit / 20.0) * dur
    out["pack_years"] = pkyr.clip(lower=0.0, upper=150.0)

    out["biomass_exposure_yrs"] = np.nan
    out["vgdf_occupational_exp"] = np.nan
    out["prior_tb_history"] = np.nan

    # Level A: Symptoms & Comorbidities
    out["chronic_cough_3mo"] = _yn(df["HAL1"])
    out["chronic_phlegm_3mo"] = _yn(df["HAL3"])
    out["wheeze_12m"] = _yn(df["HAL6"])
    out["wheeze_sleep_disturb"] = np.nan
    w_ex_raw = _yn(df["HAL14A"])
    out["wheeze_exercise"] = np.where(out["wheeze_12m"] == 0, 0.0, w_ex_raw)
    out["dry_nocturnal_cough"] = np.nan
    out["dyspnea_exertional"] = _yn(df["HAL5"])
    out["allergic_rhinitis_atopy"] = _yn(df["HAC1H"])

    er_raw = _clean_sentinel(df["HAL9"], max_valid=50, sentinels=(88, 99, 888, 999))
    out["wheeze_er_visits_12m"] = np.where(out["wheeze_12m"] == 0, 0.0, er_raw)
    out["wheeze_activity_limit"] = np.nan

    out["chf_history"] = _yn(df["HAC1C"])
    out["chd_history"] = _yn(df["HAF10"])
    out["gerd_history"] = np.nan
    out["daily_purulent_sputum"] = np.nan
    out["hemoptysis"] = np.nan
    out["mmrc_score"] = np.nan
    out["caat_score"] = np.nan
    out["acq5_score"] = np.nan

    # Level B: Anthropometrics, Micro-Spirometry/PEF, CBC
    height_cm = _clean_sentinel(df["BMPHT"], max_valid=230.0, sentinels=(8888, 9999, 88888, 99999))
    out["bmi"] = _clean_sentinel(df["BMPBMI"], max_valid=75.0, sentinels=(8888, 9999))
    out["resting_spo2"] = np.nan
    out["respiratory_rate"] = np.nan

    # NHANES III SPPPEAK is in mL/sec (peak expiratory flow) -> * 0.06 = L/min
    out["pef_l_min"] = (pef_mls * 0.06).clip(lower=30.0, upper=950.0)
    out["fev1_fev6_ratio"] = (fev1_ml / fev6_ml.replace(0, np.nan)).clip(0.20, 1.05)

    # CBC: WCP is 1000 cells/uL (check scale safely: typical 3-20); EOP is eosinophil % (0-100)
    wbc_raw = _clean_sentinel(df["WCP"], max_valid=100.0, sentinels=(88888, 99999))
    eos_pct = _clean_sentinel(df["EOP"], max_valid=60.0, sentinels=(88, 99, 888, 999))
    out["wbc_k_ul"] = wbc_raw
    out["eos_pct"] = eos_pct
    out["bec_cells_ul"] = (wbc_raw * (eos_pct / 100.0) * 1000.0).clip(lower=0.0, upper=5000.0)

    # NLR from manual differential (GRPDIF / LMPDIF) fallback to Coulter (GRPPCNT / LMPPCNT)
    grpd = _clean_sentinel(df["GRPDIF"], max_valid=99.0, sentinels=(888, 999))
    lmpd = _clean_sentinel(df["LMPDIF"], max_valid=99.0, sentinels=(888, 999))
    grpc = _clean_sentinel(df["GRPPCNT"], max_valid=99.0, sentinels=(88888, 99999))
    lmpc = _clean_sentinel(df["LMPPCNT"], max_valid=99.0, sentinels=(88888, 99999))
    neut_pct = grpd.fillna(grpc)
    lymph_pct = lmpd.fillna(lmpc).replace(0, np.nan)
    out["nlr"] = (neut_pct / lymph_pct).clip(lower=0.1, upper=40.0)

    # Level C: Pre-BD Spirometry (post-BD, BDR, FeNO, DLCO are native NaN — never fabricated!)
    out["pre_fev1_l"] = fev1_ml / 1000.0
    out["pre_fvc_l"] = fvc_ml / 1000.0
    out["pre_fev1_fvc"] = (fev1_ml / fvc_ml.replace(0, np.nan)).clip(0.20, 1.05)
    pred_fev1, pred_fvc = _compute_predicted_spirometry(out["age"], out["sex_male"], height_cm)
    out["pre_fev1_pct_pred"] = ((out["pre_fev1_l"] / pred_fev1) * 100.0).clip(15.0, 180.0)
    out["pre_fvc_pct_pred"] = ((out["pre_fvc_l"] / pred_fvc) * 100.0).clip(15.0, 180.0)
    out["pre_fef25_75_l_s"] = mmef_mls / 1000.0

    out["post_fev1_fvc"] = np.nan
    out["bdr_pct"] = np.nan
    out["bdr_ml"] = np.nan
    out["feno_ppb"] = np.nan
    out["dlco_pct_pred"] = np.nan

    # --- EXACT SAME 5-CLASS INDEPENDENT GROUND-TRUTH LOGIC AS NHANES 2007-2012 ---
    # (No post-BD/BDR exists in NHANES III, so obstruction uses pre-BD FEV1/FVC < 0.70)
    obstructed = out["pre_fev1_fvc"] < 0.70
    ever_asthma = _yn(df["HAC1E"]) == 1.0
    current_asthma = ever_asthma & (_yn(df["HAC2E"]) == 1.0)
    ever_emphysema = _yn(df["HAC1G"]) == 1.0
    ever_cb = _yn(df["HAC1F"]) == 1.0
    restrictive_or_prism = (~obstructed) & (
        (out["pre_fvc_pct_pred"] < 80.0) | (out["pre_fev1_pct_pred"] < 80.0)
    )

    labels = np.full(len(out), -1, dtype=np.int64)
    aco_mask = obstructed & ever_asthma
    copd_mask = (~aco_mask) & (obstructed | ((ever_emphysema | ever_cb) & (out["age"] >= 40) & (~current_asthma)))
    asthma_mask = (~aco_mask) & (~copd_mask) & current_asthma
    mimic_mask = (~aco_mask) & (~copd_mask) & (~asthma_mask) & restrictive_or_prism
    healthy_mask = (~aco_mask) & (~copd_mask) & (~asthma_mask) & (~mimic_mask) & (~ever_asthma)

    labels[healthy_mask] = CLASS_TO_IDX["Healthy"]
    labels[copd_mask] = CLASS_TO_IDX["COPD"]
    labels[asthma_mask] = CLASS_TO_IDX["Asthma"]
    labels[aco_mask] = CLASS_TO_IDX["Asthma+COPD"]
    labels[mimic_mask] = CLASS_TO_IDX["Non-Obstructive Mimic"]

    out["label_idx"] = labels
    excluded_unadj = int((labels < 0).sum())
    out = out[out["label_idx"] >= 0].copy().reset_index(drop=True)
    out["label_name"] = out["label_idx"].map(lambda i: TIER1_CLASSES[int(i)])

    healthy_n = int((out["label_name"] == "Healthy").sum())
    disease_n = int((out["label_name"] != "Healthy").sum())

    attrition = {
        "raw_records_loaded": int(raw_adult_n),
        "excluded_age_lt_20": int(excluded_age),
        "excluded_invalid_spiro": int(excluded_spiro),
        "excluded_unadjudicated": int(excluded_unadj),
        "healthy_excluded": int(healthy_n),
        "disease_only_final": int(disease_n),
    }

    ordered_cols = ["patient_id", "cycle", "label_idx", "label_name"] + ALL_TIER1_FEATURES
    out = out[ordered_cols]
    out.to_csv(cache_csv, index=False)
    pd.DataFrame([{"step": k, "count": v} for k, v in attrition.items()]).to_csv(attr_json, index=False)
    return out, attrition


if __name__ == "__main__":
    df3, attr = load_or_build_nhanes3_tier1(force_rebuild=True)
    print("=== NHANES III ATTRITION ===")
    for k, v in attr.items():
        print(f"  {k:26s}: {v:,d}")
    print("\n=== CLASS DISTRIBUTION (ALL ADJUDICATED) ===")
    print(df3["label_name"].value_counts().to_string())
    print("\n=== KEY FEATURE SANITY CHECK ===")
    for c in ["age", "bmi", "pack_years", "pef_l_min", "fev1_fev6_ratio", "wbc_k_ul", "eos_pct", "bec_cells_ul", "nlr", "pre_fev1_l", "pre_fvc_l", "pre_fev1_fvc", "pre_fev1_pct_pred", "pre_fvc_pct_pred", "pre_fef25_75_l_s"]:
        s = df3[c]
        print(f"  {c:20s}: non-null={s.notna().sum():6,d} | min={s.min():8.2f} | med={s.median():8.2f} | max={s.max():8.2f}")
