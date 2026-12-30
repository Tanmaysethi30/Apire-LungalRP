from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.clinical_schema import ALL_TIER1_FEATURES, CLASS_TO_IDX, TIER1_CLASSES
from src.config import DATA_DIR
from src.indian_spirometry import compute_spirometry_pct_pred

LASI_DIR = DATA_DIR / "lasi_india"
LASI_DOWNLOAD_URL = "https://www.iipsindia.ac.in/content/LASI-data"


def _find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lmap = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lmap:
            return lmap[cand.lower()]
    for cand in candidates:
        for lc, orig in lmap.items():
            if cand.lower() in lc:
                return orig
    return None


def _read_table(path: Path) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf == ".csv":
        return pd.read_csv(path, low_memory=False)
    if suf == ".dta":
        try:
            import pyreadstat
            df, _ = pyreadstat.read_dta(str(path))
            return df
        except Exception:
            return pd.read_stata(path, convert_categoricals=False)
    raise ValueError(f"Unsupported LASI file type: {path.suffix}")


def _to_yes_no(series: Optional[pd.Series]) -> np.ndarray:
    if series is None:
        return np.array([], dtype=np.float64)
    s = pd.to_numeric(series, errors="coerce")
    out = np.full(len(s), np.nan, dtype=np.float64)
    out[s == 1] = 1.0
    out[s.isin([0, 2])] = 0.0
    return out


def load_lasi_wave1_india(
    lasi_dir: Path = LASI_DIR,
    spirometry_standard: str = "indian_chhabra_2014",
) -> Tuple[Optional[pd.DataFrame], Dict]:
    """
    Plug-and-play loader for LASI Wave 1 (2017-2018) India Individual + Biomarker/Spirometry files.
    Auto-detects .dta or .csv files inside D:\\lungalrp\\data\\lasi_india\\, applies Chhabra 2014
    Indian predicted spirometry, and maps cleanly into ALL_TIER1_FEATURES (leaving unavailable
    fields as native NaN).

    Returns (df_or_None, status_dict). Never crashes if folder is empty.
    """
    lasi_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(list(lasi_dir.rglob("*.dta")) + list(lasi_dir.rglob("*.csv")))
    if not files:
        return None, {
            "status": f"PENDING USER IIPS DOWNLOAD ({LASI_DOWNLOAD_URL})",
            "n_loaded": 0,
            "n_healthy": 0,
            "n_diseased": 0,
        }

    # Load largest file(s) and merge on primary ID if both individual & biomarker exist
    frames = []
    for p in sorted(files, key=lambda x: x.stat().st_size, reverse=True)[:2]:
        try:
            frames.append(_read_table(p))
        except Exception as exc:
            print(f"[!] Could not read LASI file {p.name}: {exc}")

    if not frames:
        return None, {"status": "ERROR_READING_LASI_FILES", "n_loaded": 0, "n_healthy": 0, "n_diseased": 0}

    df = frames[0]
    if len(frames) == 2:
        id1 = _find_col(df, ["prim_key", "hhid", "ind_id", "person_id", "seqn"])
        id2 = _find_col(frames[1], ["prim_key", "hhid", "ind_id", "person_id", "seqn"])
        if id1 and id2:
            dups = [c for c in frames[1].columns if c in df.columns and c != id2]
            df = df.merge(frames[1].drop(columns=dups), left_on=id1, right_on=id2, how="left")

    raw_n = len(df)
    c_id = _find_col(df, ["prim_key", "ind_id", "person_id", "id"])
    c_age = _find_col(df, ["r1agey", "dm005", "age"])
    c_sex = _find_col(df, ["ragender", "dm003", "sex", "gender"])
    c_ht = _find_col(df, ["r1mht", "ht_cm", "height"])
    c_wt = _find_col(df, ["r1mwt", "wt_kg", "weight"])
    c_bmi = _find_col(df, ["r1mbmi", "bmi"])
    c_fev1 = _find_col(df, ["r1fev1", "fev1_l", "fev1"])
    c_fvc = _find_col(df, ["r1fvc", "fvc_l", "fvc"])
    c_pef = _find_col(df, ["r1pef", "pef_l_min", "pef"])
    c_smk = _find_col(df, ["r1smokev", "r1smoken", "smoking_status", "smok"])
    c_bio = _find_col(df, ["biomass", "solid_fuel", "cooking_fuel", "hs001"])
    c_tb = _find_col(df, ["ht006", "tb", "tuberculosis"])
    c_asth = _find_col(df, ["r1asthmae", "ht005a", "asthma"])
    c_copd = _find_col(df, ["r1lunge", "copd", "chronic_lung", "ht005b"])
    c_cb = _find_col(df, ["bronchitis", "ht005c"])
    c_chf = _find_col(df, ["r1hearte", "heart", "chf"])

    out = pd.DataFrame(np.nan, index=range(raw_n), columns=ALL_TIER1_FEATURES, dtype=np.float64)
    out["patient_id"] = df[c_id].astype(str).to_numpy() if c_id else [f"LASI_{i}" for i in range(raw_n)]
    out["age"] = pd.to_numeric(df[c_age], errors="coerce").to_numpy() if c_age else np.nan

    if c_sex:
        sx = pd.to_numeric(df[c_sex], errors="coerce")
        out["sex_male"] = np.where(sx == 1, 1.0, np.where(sx.isin([0, 2]), 0.0, np.nan))

    ht_cm = pd.to_numeric(df[c_ht], errors="coerce").to_numpy() if c_ht else np.full(raw_n, np.nan)
    # Auto-convert meters -> cm if median < 3
    if np.isfinite(ht_cm).any() and np.nanmedian(ht_cm) < 3.0:
        ht_cm = ht_cm * 100.0
    wt_kg = pd.to_numeric(df[c_wt], errors="coerce").to_numpy() if c_wt else np.full(raw_n, np.nan)
    bmi = pd.to_numeric(df[c_bmi], errors="coerce").to_numpy() if c_bmi else np.full(raw_n, np.nan)
    out["bmi"] = np.where(np.isfinite(bmi), bmi, wt_kg / np.maximum((ht_cm / 100.0) ** 2, 1e-4))

    fev1 = pd.to_numeric(df[c_fev1], errors="coerce").to_numpy() if c_fev1 else np.full(raw_n, np.nan)
    fvc = pd.to_numeric(df[c_fvc], errors="coerce").to_numpy() if c_fvc else np.full(raw_n, np.nan)
    if np.isfinite(fev1).any() and np.nanmedian(fev1) > 20.0:
        fev1 = fev1 / 1000.0
    if np.isfinite(fvc).any() and np.nanmedian(fvc) > 20.0:
        fvc = fvc / 1000.0

    out["pre_fev1_l"] = fev1
    out["pre_fvc_l"] = fvc
    out["pre_fev1_fvc"] = np.clip(fev1 / np.where(fvc > 0, fvc, np.nan), 0.15, 1.05)

    fev1_p, fvc_p = compute_spirometry_pct_pred(
        fev1, fvc, out["age"].to_numpy(), out["sex_male"].to_numpy(), ht_cm, wt_kg=wt_kg, bmi=out["bmi"].to_numpy(),
        standard=spirometry_standard,
    )
    out["pre_fev1_pct_pred"] = fev1_p
    out["pre_fvc_pct_pred"] = fvc_p

    if c_pef:
        out["pef_l_min"] = pd.to_numeric(df[c_pef], errors="coerce").to_numpy()
    if c_smk:
        out["smoking_status"] = pd.to_numeric(df[c_smk], errors="coerce").to_numpy()
    if c_bio:
        out["biomass_exposure_yrs"] = pd.to_numeric(df[c_bio], errors="coerce").to_numpy()
    if c_tb:
        out["prior_tb_history"] = _to_yes_no(df[c_tb])
    if c_chf:
        out["chf_history"] = _to_yes_no(df[c_chf])

    has_asth = _to_yes_no(df[c_asth]) == 1.0 if c_asth else np.zeros(raw_n, dtype=bool)
    has_copd = _to_yes_no(df[c_copd]) == 1.0 if c_copd else np.zeros(raw_n, dtype=bool)
    has_cb = _to_yes_no(df[c_cb]) == 1.0 if c_cb else np.zeros(raw_n, dtype=bool)
    obstructed = (out["pre_fev1_fvc"] < 0.70).to_numpy()
    restr = (~obstructed) & (((out["pre_fvc_pct_pred"] < 80.0) | (out["pre_fev1_pct_pred"] < 80.0)).to_numpy())

    labels = np.full(raw_n, CLASS_TO_IDX["Healthy"], dtype=np.int64)
    aco = obstructed & has_asth
    copd = (~aco) & (obstructed | has_copd | has_cb)
    asth = (~aco) & (~copd) & has_asth
    mimic = (~aco) & (~copd) & (~asth) & restr
    labels[copd] = CLASS_TO_IDX["COPD"]
    labels[asth] = CLASS_TO_IDX["Asthma"]
    labels[aco] = CLASS_TO_IDX["Asthma+COPD"]
    labels[mimic] = CLASS_TO_IDX["Non-Obstructive Mimic"]
    out["label_idx"] = labels
    out["label_name"] = [TIER1_CLASSES[int(i)] for i in labels]

    return out, {
        "status": "LOADED",
        "n_loaded": raw_n,
        "n_healthy": int((labels == 0).sum()),
        "n_diseased": int((labels != 0).sum()),
    }
