from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import requests

from src.clinical_schema import ALL_TIER1_FEATURES, CLASS_TO_IDX, TIER1_CLASSES
from src.config import DATA_DIR
from src.datasets_clinical import _clean_refused, _col, _decode_yes_no, _read_xpt_clean

MODERN_DIR = DATA_DIR / "nhanes_modern"
MODERN_RAW_DIR = MODERN_DIR / "raw_xpt"

# Post-2012 CDC NHANES cycles (4 cycles spanning 2013-2023 including post-COVID 2021-2023)
MODERN_CYCLES: List[Tuple[str, str, List[str]]] = [
    ("2013-2014", "2013", ["DEMO_H", "BMX_H", "CBC_H", "SMQ_H", "MCQ_H", "CDQ_H"]),
    ("2015-2016", "2015", ["DEMO_I", "BMX_I", "CBC_I", "SMQ_I", "MCQ_I", "CDQ_I"]),
    ("2017-2020", "2017", ["P_DEMO", "P_BMX", "P_CBC", "P_SMQ", "P_MCQ", "P_CDQ"]),
    ("2021-2023", "2021", ["DEMO_L", "BMX_L", "CBC_L", "SMQ_L", "MCQ_L", "CDQ_L"]),
]


def _download_modern_xpt(year_dir: str, table_name: str, dest: Path) -> Optional[Path]:
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    urls = [
        f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year_dir}/DataFiles/{table_name}.xpt",
        f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year_dir}/DataFiles/{table_name}.XPT",
    ]
    headers = {"User-Agent": "lungalrp-clinical-research/1.0"}
    for url in urls:
        try:
            r = requests.get(url, headers=headers, timeout=60)
            if r.status_code == 200 and len(r.content) > 1024 and b"<html" not in r.content[:256].lower():
                dest.write_bytes(r.content)
                return dest
        except Exception:
            continue
    return None


def download_all_modern_nhanes() -> Dict[str, List[str]]:
    status = {}
    for cycle_lbl, yr, tables in MODERN_CYCLES:
        ok_list = []
        for t in tables:
            p = _download_modern_xpt(yr, t, MODERN_RAW_DIR / f"{t}.xpt")
            if p is not None:
                ok_list.append(t)
        status[cycle_lbl] = ok_list
        print(f"  [{cycle_lbl}] Downloaded/cached {len(ok_list)}/{len(tables)} tables: {ok_list}")
    return status


def _build_modern_cycle(cycle_lbl: str, year_dir: str, tables: List[str]) -> Tuple[pd.DataFrame, Dict[str, int]]:
    merged: Optional[pd.DataFrame] = None
    for t in tables:
        p = MODERN_RAW_DIR / f"{t}.xpt"
        if not p.exists():
            continue
        tbl = _read_xpt_clean(p)
        if merged is None:
            merged = tbl
        else:
            dups = [c for c in tbl.columns if c in merged.columns and c != "SEQN"]
            merged = merged.merge(tbl.drop(columns=dups), on="SEQN", how="left")

    if merged is None:
        return pd.DataFrame(), {"raw": 0, "excluded_age": 0, "retained": 0}

    raw_n = len(merged)
    age = _col(merged, "RIDAGEYR")
    df = merged.loc[age >= 20].copy().reset_index(drop=True)
    excl_age = raw_n - len(df)

    out = pd.DataFrame(np.nan, index=range(len(df)), columns=ALL_TIER1_FEATURES, dtype=np.float64)
    out["patient_id"] = f"NHANES_{cycle_lbl.replace('-', '')}_" + df["SEQN"].astype(int).astype(str)
    out["cycle"] = cycle_lbl
    out["ridreth3"] = _col(df, "RIDRETH3").to_numpy()

    # Level A: Demographics & Smoking
    out["age"] = _col(df, "RIDAGEYR").to_numpy()
    out["sex_male"] = (_col(df, "RIAGENDR") == 1).astype(float).to_numpy()

    smq020 = _col(df, "SMQ020")
    smq040 = _col(df, "SMQ040")
    smk = pd.Series(np.nan, index=df.index, dtype=np.float64)
    smk[smq020 == 2] = 0.0
    smk[(smq020 == 1) & (smq040 == 3)] = 1.0
    smk[(smq020 == 1) & smq040.isin([1, 2])] = 2.0
    out["smoking_status"] = smk.to_numpy()

    age_start = _clean_refused(_col(df, "SMD030"), 85)
    age_quit = _clean_refused(_col(df, "SMD055"), 85)
    cigs_now = _clean_refused(_col(df, "SMD650"), 100)
    cigs_frm = _clean_refused(_col(df, "SMD057"), 100)
    dur = pd.Series(np.nan, index=df.index, dtype=np.float64)
    dur[smk == 0] = 0.0
    cm = (smk == 2) & age_start.notna()
    dur[cm] = (pd.Series(out["age"])[cm] - age_start[cm]).clip(lower=0.0)
    fm = (smk == 1) & age_start.notna() & age_quit.notna()
    dur[fm] = (age_quit[fm] - age_start[fm]).clip(lower=0.0)
    out["smoking_duration_yrs"] = dur.to_numpy()

    pky = pd.Series(np.nan, index=df.index, dtype=np.float64)
    pky[smk == 0] = 0.0
    pky[cm & cigs_now.notna()] = (cigs_now / 20.0) * dur
    pky[fm & cigs_frm.notna()] = (cigs_frm / 20.0) * dur
    out["pack_years"] = pky.clip(0.0, 150.0).to_numpy()

    # Symptoms / Comorbidities (CDQ010 may be absent in 2021-2023)
    out["dyspnea_exertional"] = _decode_yes_no(_col(df, "CDQ010")).to_numpy()
    out["chf_history"] = _decode_yes_no(_col(df, "MCQ160B")).to_numpy()
    out["chd_history"] = _decode_yes_no(_col(df, "MCQ160C")).to_numpy()

    # Level B: Anthropometrics & CBC (spirometry/FeNO NOT collected post-2012 -> remain native NaN!)
    out["bmi"] = _col(df, "BMXBMI").to_numpy()
    out["bec_cells_ul"] = (_col(df, "LBDEONO") * 1000.0).clip(0.0, 5000.0).to_numpy()
    out["eos_pct"] = _col(df, "LBXEOPCT").to_numpy()
    out["wbc_k_ul"] = _col(df, "LBXWBCSI").to_numpy()
    neut = _col(df, "LBDNENO")
    lymph = _col(df, "LBDLYMNO").replace(0, np.nan)
    out["nlr"] = (neut / lymph).clip(0.1, 40.0).to_numpy()

    # Independent Clinical Ground Truth (handles MCQ160O 2013-2018 & MCQ160P 2017-2023 COPD coding evolution)
    ever_asth = _decode_yes_no(_col(df, "MCQ010")) == 1.0
    curr_asth = ever_asth & (_decode_yes_no(_col(df, "MCQ035")) == 1.0)
    copd_o = _decode_yes_no(_col(df, "MCQ160O")) == 1.0  # 2013-2018
    copd_p = _decode_yes_no(_col(df, "MCQ160P")) == 1.0  # 2017-2023
    emph_g = _decode_yes_no(_col(df, "MCQ160G")) == 1.0
    cb_k = _decode_yes_no(_col(df, "MCQ160K")) == 1.0
    any_copd = copd_o | copd_p | emph_g | cb_k
    has_chf = _decode_yes_no(_col(df, "MCQ160B")) == 1.0

    labels = np.full(len(df), CLASS_TO_IDX["Healthy"], dtype=np.int64)
    aco = any_copd & ever_asth
    copd_only = any_copd & (~ever_asth)
    asth_only = (~any_copd) & curr_asth
    mimic = (~any_copd) & (~ever_asth) & has_chf

    labels[copd_only] = CLASS_TO_IDX["COPD"]
    labels[asth_only] = CLASS_TO_IDX["Asthma"]
    labels[aco] = CLASS_TO_IDX["Asthma+COPD"]
    labels[mimic] = CLASS_TO_IDX["Non-Obstructive Mimic"]

    # Exclude former/non-current asthma without COPD/CHF (matches NHANES 2007-2012 unadjudicated rule)
    excl_former_asth = (~any_copd) & (~has_chf) & ever_asth & (~curr_asth)
    keep = ~excl_former_asth

    out["label_idx"] = labels
    out["label_name"] = [TIER1_CLASSES[int(i)] for i in labels]
    out = out.loc[keep].copy().reset_index(drop=True)

    return out, {
        "raw": raw_n,
        "excluded_age": excl_age,
        "excluded_unadj": int(excl_former_asth.sum()),
        "retained": len(out),
        "healthy": int((out["label_name"] == "Healthy").sum()),
        "diseased": int((out["label_name"] != "Healthy").sum()),
    }


def load_or_build_nhanes_modern(force_rebuild: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    MODERN_DIR.mkdir(parents=True, exist_ok=True)
    cache_csv = MODERN_DIR / "nhanes_2013_2023_tier1.csv"
    attr_csv = MODERN_DIR / "nhanes_2013_2023_attrition.csv"
    if cache_csv.exists() and attr_csv.exists() and not force_rebuild:
        return pd.read_csv(cache_csv), pd.read_csv(attr_csv)

    print("[*] Downloading CDC NHANES 2013-2023 XPT files...")
    download_all_modern_nhanes()

    dfs, attrs = [], []
    for cycle_lbl, yr, tables in MODERN_CYCLES:
        cdf, am = _build_modern_cycle(cycle_lbl, yr, tables)
        if len(cdf) > 0:
            dfs.append(cdf)
        attrs.append({"cycle": cycle_lbl, **am})

    full_df = pd.concat(dfs, ignore_index=True)
    attr_df = pd.DataFrame(attrs)
    full_df.to_csv(cache_csv, index=False)
    attr_df.to_csv(attr_csv, index=False)
    return full_df, attr_df
