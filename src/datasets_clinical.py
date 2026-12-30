from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import requests

from src.clinical_schema import (
    ALL_TIER1_FEATURES,
    CLASS_TO_IDX,
    TIER1_CLASSES,
)

try:
    from src.config import NHANES_DIR, NHANES_RAW_DIR
except ImportError:
    _ROOT = Path(__file__).resolve().parent.parent
    NHANES_DIR = _ROOT / "data" / "nhanes"
    NHANES_RAW_DIR = NHANES_DIR / "raw_xpt"

# NHANES 2007-2012 Cycles (the only modern cycles with full Pre/Post-BD Spirometry + FeNO)
NHANES_CYCLES: List[Tuple[str, int, str]] = [
    ("2007-2008", 2007, "E"),
    ("2009-2010", 2009, "F"),
    ("2011-2012", 2011, "G"),
]

# Component tables needed per cycle
NHANES_TABLES: List[str] = [
    "DEMO",  # Demographics (age, sex)
    "BMX",   # Body Measures (height, BMI)
    "SPX",   # Pre- & Post-BD Spirometry (FEV1, FVC, FEV6, PEF, FEF25-75)
    "ENX",   # Exhaled Nitric Oxide (FeNO)
    "CBC",   # Complete Blood Count (Eosinophils, Neutrophils, Lymphocytes, WBC)
    "SMQ",   # Smoking Cigarette Use (status, duration, pack-years)
    "RDQ",   # Respiratory Health Symptoms (cough, phlegm, wheeze, atopy)
    "CDQ",   # Cardiovascular / Exertional Dyspnea (shortness of breath on stairs)
    "MCQ",   # Medical Conditions (physician-diagnosed asthma, emphysema, bronchitis, CHF, CHD)
]


def _download_xpt(cycle_label: str, start_year: int, table_name: str, dest_path: Path) -> Path:
    """Downloads an official CDC NHANES .xpt file with automatic URL fallback."""
    if dest_path.exists() and dest_path.stat().st_size > 1024:
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_urls = [
        f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{start_year}/DataFiles/{table_name}.xpt",
        f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{start_year}/DataFiles/{table_name}.XPT",
        f"https://wwwn.cdc.gov/Nchs/Nhanes/{cycle_label}/{table_name}.XPT",
    ]
    headers = {"User-Agent": "lungalrp-clinical-research/1.0"}

    last_err = None
    for url in candidate_urls:
        try:
            resp = requests.get(url, headers=headers, timeout=45)
            if resp.status_code == 200 and len(resp.content) > 1024 and b"<html" not in resp.content[:256].lower():
                dest_path.write_bytes(resp.content)
                return dest_path
        except Exception as exc:
            last_err = exc

    raise RuntimeError(f"Failed to download {table_name} ({cycle_label}). Last error: {last_err}")


def _read_xpt_clean(path: Path) -> pd.DataFrame:
    """Reads a SAS XPORT file and converts SAS near-zero floating artifacts to exact 0.0."""
    df = pd.read_sas(path, format="xport")
    df.columns = [str(c).upper() for c in df.columns]
    for col in df.select_dtypes(include=[np.number]).columns:
        arr = df[col].to_numpy(dtype=np.float64, copy=True)
        arr[np.abs(arr) < 1e-50] = 0.0
        df[col] = arr
    return df


def _col(df: pd.DataFrame, *names: str) -> pd.Series:
    """Returns the first existing column among candidate names, else an all-NaN Series."""
    for name in names:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=np.float64)


def _decode_yes_no(series: pd.Series) -> pd.Series:
    """Maps NHANES 1=Yes, 2=No -> 1.0 / 0.0, setting Refused (7)/Don't Know (9) to NaN."""
    out = pd.Series(np.nan, index=series.index, dtype=np.float64)
    out[series == 1] = 1.0
    out[series == 2] = 0.0
    return out


def _clean_refused(series: pd.Series, max_valid: float) -> pd.Series:
    """Replaces NHANES Refused / Don't Know sentinel codes above max_valid with NaN."""
    s = series.copy()
    s[(s < 0) | (s > max_valid)] = np.nan
    return s


def _compute_predicted_spirometry(age: pd.Series, sex_male: pd.Series, height_cm: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """
    Computes race-neutral predicted FEV1 (L) and FVC (L) using Hankinson reference
    coefficients (AJRCCM 1999) for adults >= 20 years.
    """
    h2 = height_cm ** 2
    a2 = age ** 2

    pred_fev1_m = 0.5536 - 0.01303 * age - 0.000172 * a2 + 0.00014098 * h2
    pred_fev1_f = 0.4333 - 0.00361 * age - 0.000194 * a2 + 0.00011496 * h2
    pred_fvc_m = -0.1933 + 0.00064 * age - 0.000269 * a2 + 0.00018642 * h2
    pred_fvc_f = -0.3560 + 0.01870 * age - 0.000382 * a2 + 0.00014815 * h2

    pred_fev1 = np.where(sex_male == 1, pred_fev1_m, pred_fev1_f)
    pred_fvc = np.where(sex_male == 1, pred_fvc_m, pred_fvc_f)
    return (
        pd.Series(pred_fev1, index=age.index).clip(lower=0.5),
        pd.Series(pred_fvc, index=age.index).clip(lower=0.5),
    )


def _decode_spiro_grade(series: pd.Series) -> pd.Series:
    """Decodes NHANES spirometry quality grades (bytes/strings -> uppercase single char)."""
    return series.apply(
        lambda x: x.decode("utf-8").strip().upper() if isinstance(x, (bytes, bytearray))
        else (str(x).strip().upper() if pd.notna(x) else "")
    )


def _build_cycle_dataframe(cycle_label: str, start_year: int, suffix: str) -> pd.DataFrame:
    """Downloads, merges, and extracts Level A/B/C features + ground truth for one NHANES cycle."""
    merged: Optional[pd.DataFrame] = None
    for prefix in NHANES_TABLES:
        fname = f"{prefix}_{suffix}"
        xpt_path = _download_xpt(cycle_label, start_year, fname, NHANES_RAW_DIR / f"{fname}.xpt")
        tbl = _read_xpt_clean(xpt_path)
        if merged is None:
            merged = tbl
        else:
            dup_cols = [c for c in tbl.columns if c in merged.columns and c != "SEQN"]
            merged = merged.merge(tbl.drop(columns=dup_cols), on="SEQN", how="left")

    assert merged is not None
    df = merged

    # Restrict to adults >= 20 years with acceptable baseline spirometry (Grades A, B, or C)
    age = _col(df, "RIDAGEYR")
    q_fev1 = _decode_spiro_grade(df["SPXNQFV1"]) if "SPXNQFV1" in df.columns else pd.Series("", index=df.index)
    q_fvc = _decode_spiro_grade(df["SPXNQFVC"]) if "SPXNQFVC" in df.columns else pd.Series("", index=df.index)
    valid_spiro = (
        (age >= 20)
        & _col(df, "SPXNFEV1").notna()
        & _col(df, "SPXNFVC").notna()
        & q_fev1.isin(["A", "B", "C"])
        & q_fvc.isin(["A", "B", "C"])
    )
    df = df.loc[valid_spiro].copy().reset_index(drop=True)

    out = pd.DataFrame()
    out["patient_id"] = "NHANES_" + df["SEQN"].astype(int).astype(str)
    out["cycle"] = cycle_label

    # --- LEVEL A: Demographics & Smoking GETomics ---
    out["age"] = _col(df, "RIDAGEYR")
    out["sex_male"] = (_col(df, "RIAGENDR") == 1).astype(int)

    smq020 = _col(df, "SMQ020")  # 1=smoked >=100 cigs, 2=never
    smq040 = _col(df, "SMQ040")  # 1=every day, 2=some days, 3=not at all
    smoking_status = pd.Series(np.nan, index=df.index, dtype=np.float64)
    smoking_status[smq020 == 2] = 0.0                        # Never smoker
    smoking_status[(smq020 == 1) & (smq040 == 3)] = 1.0      # Former smoker
    smoking_status[(smq020 == 1) & smq040.isin([1, 2])] = 2.0  # Current smoker
    out["smoking_status"] = smoking_status

    age_start = _clean_refused(_col(df, "SMD030"), max_valid=85)
    age_quit = _clean_refused(_col(df, "SMD055"), max_valid=85)
    cigs_current = _clean_refused(_col(df, "SMD650"), max_valid=100)
    cigs_former = _clean_refused(_col(df, "SMD057"), max_valid=100)

    duration = pd.Series(np.nan, index=df.index, dtype=np.float64)
    duration[smoking_status == 0] = 0.0
    cur_mask = (smoking_status == 2) & age_start.notna()
    duration[cur_mask] = (out.loc[cur_mask, "age"] - age_start[cur_mask]).clip(lower=0.0)
    frm_mask = (smoking_status == 1) & age_start.notna() & age_quit.notna()
    duration[frm_mask] = (age_quit[frm_mask] - age_start[frm_mask]).clip(lower=0.0)
    out["smoking_duration_yrs"] = duration

    pack_yrs = pd.Series(np.nan, index=df.index, dtype=np.float64)
    pack_yrs[smoking_status == 0] = 0.0
    pack_yrs[cur_mask & cigs_current.notna()] = (cigs_current / 20.0) * duration
    pack_yrs[frm_mask & cigs_former.notna()] = (cigs_former / 20.0) * duration
    out["pack_years"] = pack_yrs.clip(lower=0.0, upper=150.0)

    # LMIC / Extended Clinic Level A slots (kept as NaN in NHANES; native GBDT routing)
    out["biomass_exposure_yrs"] = np.nan
    out["vgdf_occupational_exp"] = np.nan
    out["prior_tb_history"] = np.nan

    # --- LEVEL A: Respiratory Symptoms, Atopy & Comorbidities ---
    out["chronic_cough_3mo"] = _decode_yes_no(_col(df, "RDQ031"))
    out["chronic_phlegm_3mo"] = _decode_yes_no(_col(df, "RDQ050"))
    out["wheeze_12m"] = _decode_yes_no(_col(df, "RDQ070"))

    # Conditional wheeze follow-ups: if wheeze_12m == 0, follow-up symptom = 0
    w_sleep = _col(df, "RDQ090")
    out["wheeze_sleep_disturb"] = np.where(out["wheeze_12m"] == 0, 0.0, np.where(w_sleep.isin([1, 2]), 1.0, np.where(w_sleep == 0, 0.0, np.nan)))
    w_ex = _decode_yes_no(_col(df, "RDQ100"))
    out["wheeze_exercise"] = np.where(out["wheeze_12m"] == 0, 0.0, w_ex)
    out["dry_nocturnal_cough"] = _decode_yes_no(_col(df, "RDQ140"))
    out["dyspnea_exertional"] = _decode_yes_no(_col(df, "CDQ010"))
    out["allergic_rhinitis_atopy"] = _decode_yes_no(_col(df, "AGQ030"))

    er_raw = _clean_refused(_col(df, "RDD120", "RDQ120"), max_valid=30)
    out["wheeze_er_visits_12m"] = np.where(out["wheeze_12m"] == 0, 0.0, er_raw)

    w_lim = _col(df, "RDQ135")
    out["wheeze_activity_limit"] = np.where(out["wheeze_12m"] == 0, 0.0, np.where(w_lim.isin([2, 3, 4, 5]), 1.0, np.where(w_lim == 1, 0.0, np.nan)))

    out["chf_history"] = _decode_yes_no(_col(df, "MCQ160B"))
    out["chd_history"] = _decode_yes_no(_col(df, "MCQ160C"))
    out["gerd_history"] = np.nan
    out["daily_purulent_sputum"] = np.nan
    out["hemoptysis"] = np.nan
    out["mmrc_score"] = np.nan
    out["caat_score"] = np.nan
    out["acq5_score"] = np.nan

    # --- LEVEL B: Anthropometrics, Handheld Micro-Spirometry/PEF & Routine CBC ---
    height_cm = _col(df, "BMXHT")
    out["bmi"] = _col(df, "BMXBMI")
    out["resting_spo2"] = np.nan
    out["respiratory_rate"] = np.nan

    pre_fev1_ml = _col(df, "SPXNFEV1")
    pre_fvc_ml = _col(df, "SPXNFVC")
    pre_fev6_ml = _col(df, "SPXNFEV6")
    pre_pef_mls = _col(df, "SPXNPEF")

    out["pef_l_min"] = (pre_pef_mls * 0.06).clip(lower=30.0, upper=950.0)  # mL/s -> L/min
    out["fev1_fev6_ratio"] = (pre_fev1_ml / pre_fev6_ml.replace(0, np.nan)).clip(0.20, 1.05)

    # CBC: LBDEONO is in 1000 cells/uL -> multiply by 1000 for absolute cells/uL
    out["bec_cells_ul"] = (_col(df, "LBDEONO") * 1000.0).clip(lower=0.0, upper=5000.0)
    out["eos_pct"] = _col(df, "LBXEOPCT")
    out["wbc_k_ul"] = _col(df, "LBXWBCSI")
    neut = _col(df, "LBDNENO")
    lymph = _col(df, "LBDLYMNO").replace(0, np.nan)
    out["nlr"] = (neut / lymph).clip(lower=0.1, upper=40.0)

    # --- LEVEL C: Full Pre/Post-BD Spirometry & FeNO ---
    out["pre_fev1_l"] = pre_fev1_ml / 1000.0
    out["pre_fvc_l"] = pre_fvc_ml / 1000.0
    out["pre_fev1_fvc"] = (pre_fev1_ml / pre_fvc_ml.replace(0, np.nan)).clip(0.20, 1.05)

    pred_fev1, pred_fvc = _compute_predicted_spirometry(out["age"], out["sex_male"], height_cm)
    out["pre_fev1_pct_pred"] = ((out["pre_fev1_l"] / pred_fev1) * 100.0).clip(15.0, 180.0)
    out["pre_fvc_pct_pred"] = ((out["pre_fvc_l"] / pred_fvc) * 100.0).clip(15.0, 180.0)
    out["pre_fef25_75_l_s"] = _col(df, "SPXNFEF") / 1000.0

    post_fev1_ml = _col(df, "SPXBFEV1")
    post_fvc_ml = _col(df, "SPXBFVC")
    out["post_fev1_fvc"] = (post_fev1_ml / post_fvc_ml.replace(0, np.nan)).clip(0.20, 1.05)
    out["bdr_ml"] = post_fev1_ml - pre_fev1_ml
    out["bdr_pct"] = ((post_fev1_ml - pre_fev1_ml) / pre_fev1_ml.replace(0, np.nan)) * 100.0

    out["feno_ppb"] = _col(df, "ENXMEAN").clip(lower=1.0, upper=300.0)
    out["dlco_pct_pred"] = np.nan

    # --- INDEPENDENT CLINICAL GROUND TRUTH ADJUDICATION (NEVER USED AS INPUT FEATURES) ---
    # Uses post-BD spirometry when available (GOLD 2027), else pre-BD, plus physician diagnosis MCQ
    best_ratio = out["post_fev1_fvc"].fillna(out["pre_fev1_fvc"])
    obstructed = best_ratio < 0.70

    # GINA 2026 classic adult BDR criterion (>= 12% and >= 200 mL increase in FEV1)
    bdr_pos = (out["bdr_pct"] >= 12.0) & (out["bdr_ml"] >= 200.0)

    ever_asthma = _decode_yes_no(_col(df, "MCQ010")) == 1.0
    current_asthma = ever_asthma & (_decode_yes_no(_col(df, "MCQ035")) == 1.0)
    ever_emphysema = _decode_yes_no(_col(df, "MCQ160G")) == 1.0
    ever_cb = _decode_yes_no(_col(df, "MCQ160K")) == 1.0

    restrictive_or_prism = (~obstructed) & (
        (out["pre_fvc_pct_pred"] < 80.0) | (out["pre_fev1_pct_pred"] < 80.0)
    )

    labels = np.full(len(out), -1, dtype=np.int64)
    # 3: Asthma+COPD (Persistent obstruction + asthma diagnosis or positive BDR)
    aco_mask = obstructed & (ever_asthma | bdr_pos)
    # 1: COPD (Persistent obstruction without asthma, OR physician COPD diagnosis with obstruction/age>=40)
    copd_mask = (~aco_mask) & (obstructed | ((ever_emphysema | ever_cb) & (out["age"] >= 40) & (~current_asthma)))
    # 2: Asthma (Current asthma or positive BDR without persistent obstruction)
    asthma_mask = (~aco_mask) & (~copd_mask) & (current_asthma | bdr_pos)
    # 4: Non-Obstructive Mimic (Restrictive/PRISm spirometry without COPD/Asthma)
    mimic_mask = (~aco_mask) & (~copd_mask) & (~asthma_mask) & restrictive_or_prism
    # 0: Healthy (Normal spirometry, no asthma/COPD diagnosis)
    healthy_mask = (~aco_mask) & (~copd_mask) & (~asthma_mask) & (~mimic_mask) & (~ever_asthma)

    labels[healthy_mask] = CLASS_TO_IDX["Healthy"]
    labels[copd_mask] = CLASS_TO_IDX["COPD"]
    labels[asthma_mask] = CLASS_TO_IDX["Asthma"]
    labels[aco_mask] = CLASS_TO_IDX["Asthma+COPD"]
    labels[mimic_mask] = CLASS_TO_IDX["Non-Obstructive Mimic"]

    out["label_idx"] = labels
    out = out[out["label_idx"] >= 0].copy().reset_index(drop=True)
    out["label_name"] = out["label_idx"].map(lambda i: TIER1_CLASSES[int(i)])

    # Ensure exact column ordering
    ordered_cols = ["patient_id", "cycle", "label_idx", "label_name"] + ALL_TIER1_FEATURES
    return out[ordered_cols]


def load_or_build_nhanes_tier1(force_rebuild: bool = False) -> pd.DataFrame:
    """Loads cached NHANES 2007-2012 Tier 1 clinical dataset or downloads and builds it."""
    NHANES_DIR.mkdir(parents=True, exist_ok=True)
    cache_csv = NHANES_DIR / "nhanes_2007_2012_tier1.csv"

    if cache_csv.exists() and not force_rebuild:
        return pd.read_csv(cache_csv)

    frames = []
    for cycle_label, start_year, suffix in NHANES_CYCLES:
        print(f"[*] Downloading & processing NHANES {cycle_label} (suffix _{suffix})...")
        cycle_df = _build_cycle_dataframe(cycle_label, start_year, suffix)
        print(f"    -> Retained {len(cycle_df):,} adjudicated adult records from {cycle_label}")
        frames.append(cycle_df)

    full_df = pd.concat(frames, ignore_index=True)
    full_df.to_csv(cache_csv, index=False)
    print(f"[*] Saved unified Tier 1 NHANES cohort to: {cache_csv}")
    return full_df