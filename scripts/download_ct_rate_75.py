"""Selects and downloads a strict 1-volume-per-patient balanced 75-volume CT-RATE valid_fixed subset."""

import os
import time
import winreg
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
CT_RATE_DIR = ROOT / "data" / "ct_rate_valid"
LBL_CSV = CT_RATE_DIR / "dataset" / "multi_abnormality_labels" / "valid_predicted_labels.csv"
META_CSV = CT_RATE_DIR / "dataset" / "metadata" / "validation_metadata.csv"
MANIFEST_CSV = CT_RATE_DIR / "ct_rate_75_manifest.csv"


def _get_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            tok, _ = winreg.QueryValueEx(k, "HF_TOKEN")
            if tok:
                return tok
    except OSError:
        pass
    from huggingface_hub import get_token
    tok = get_token()
    if not tok:
        raise RuntimeError("HF_TOKEN not found in env, Windows User registry, or HF cache.")
    return tok


def _vol_to_repo_path(vol_name: str) -> str:
    # e.g. valid_1_a_1.nii.gz -> dataset/valid_fixed/valid_1/valid_1_a/valid_1_a_1.nii.gz
    stem = vol_name.replace(".nii.gz", "")
    parts = stem.split("_")
    p_dir = f"{parts[0]}_{parts[1]}"
    s_dir = f"{parts[0]}_{parts[1]}_{parts[2]}"
    return f"dataset/valid_fixed/{p_dir}/{s_dir}/{vol_name}"


def _parse_age(val) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).strip().upper().replace("Y", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def _norm_vendor(val) -> str:
    s = str(val).upper()
    if "SIEMENS" in s:
        return "Siemens"
    if "PHILIPS" in s:
        return "Philips"
    return str(val)


def build_manifest(per_class: int = 15, seed: int = 42) -> pd.DataFrame:
    lbl = pd.read_csv(LBL_CSV)
    meta = pd.read_csv(META_CSV)
    mcols = ["VolumeName", "Manufacturer", "ConvolutionKernel", "Rows", "Columns", "ZSpacing", "PatientAge", "PatientSex", "NumberofSlices"]
    df = lbl.merge(meta[[c for c in mcols if c in meta.columns]], on="VolumeName", how="left")
    df["patient_id"] = df["VolumeName"].str.split("_").str[:2].str.join("_")
    df["vendor"] = df["Manufacturer"].apply(_norm_vendor)
    df["age_yrs"] = df["PatientAge"].apply(_parse_age)
    df["sex_male"] = (df["PatientSex"].astype(str).str.upper() == "M").astype(float)
    df.loc[~df["PatientSex"].astype(str).str.upper().isin(["M", "F"]), "sex_male"] = np.nan
    # Prefer standard 512x512 matrix and moderate slice count (smaller download, cleaner CT-extractor speed)
    df["pref_score"] = (
        (df["Rows"] == 512).astype(int) * 10
        + (df["vendor"].isin(["Philips", "Siemens"])).astype(int) * 5
        + ((df["ZSpacing"] >= 0.7) & (df["ZSpacing"] <= 2.5)).astype(int) * 3
    )

    ab_cols = [c for c in lbl.columns if c != "VolumeName"]
    lung_cols = [
        c for c in ab_cols
        if c not in [
            "Medical material", "Arterial wall calcification", "Cardiomegaly",
            "Pericardial effusion", "Coronary artery wall calcification",
            "Hiatal hernia", "Lymphadenopathy",
        ]
    ]

    # Ordered from scarcest (CVD Mimic=17 unique patients) to most common so zero patient overlap!
    rules = [
        ("CVD Mimic", 4, ((df["Cardiomegaly"] == 1) | (df["Coronary artery wall calcification"] == 1)) & (df[lung_cols].sum(axis=1) == 0)),
        ("Airway/Bronchiectasis", 3, ((df["Bronchiectasis"] == 1) | (df["Peribronchial thickening"] == 1)) & (df["Emphysema"] == 0) & (df["Pulmonary fibrotic sequela"] == 0)),
        ("Emphysema", 1, (df["Emphysema"] == 1) & (df["Pulmonary fibrotic sequela"] == 0)),
        ("Fibrosis/Sequela", 2, (df["Pulmonary fibrotic sequela"] == 1) & (df["Emphysema"] == 0)),
        ("Normal", 0, (df[ab_cols].sum(axis=1) == 0)),
    ]

    rng = np.random.default_rng(seed)
    used_patients = set()
    chosen: List[Dict] = []

    for cls_name, cls_idx, mask in rules:
        cand = df.loc[mask & (~df["patient_id"].isin(used_patients))].copy()
        # Deterministic random tie-breaker, then prefer 512x512 & Philips/Siemens
        cand["rnd"] = rng.random(len(cand))
        # Within vendor, pick 1 best volume per unique patient
        cand = cand.sort_values(["pref_score", "rnd"], ascending=[False, True]).drop_duplicates("patient_id")

        # Balance Philips vs Siemens where available
        ph = cand[cand["vendor"] == "Philips"]
        si = cand[cand["vendor"] == "Siemens"]
        ot = cand[~cand["vendor"].isin(["Philips", "Siemens"])]
        picks = []
        target_si = min(len(si), per_class // 2)
        target_ph = min(len(ph), per_class - target_si)
        picks.append(si.head(target_si))
        picks.append(ph.head(target_ph))
        rem = per_class - (target_si + target_ph)
        if rem > 0:
            left = pd.concat([si.iloc[target_si:], ph.iloc[target_ph:], ot])
            picks.append(left.head(rem))
        sel = pd.concat(picks).head(per_class)
        assert len(sel) == per_class, f"Only found {len(sel)} unique patients for {cls_name}"
        for _, r in sel.iterrows():
            used_patients.add(r["patient_id"])
            vname = str(r["VolumeName"])
            rpath = _vol_to_repo_path(vname)
            chosen.append({
                "patient_id": r["patient_id"],
                "volume_name": vname,
                "repo_path": rpath,
                "local_path": str(CT_RATE_DIR / rpath),
                "ct_rate_class": cls_name,
                "ct_rate_class_idx": cls_idx,
                "vendor": r["vendor"],
                "manufacturer": r["Manufacturer"],
                "convolution_kernel": str(r["ConvolutionKernel"]),
                "rows": int(r["Rows"]) if pd.notna(r["Rows"]) else -1,
                "z_spacing": float(r["ZSpacing"]) if pd.notna(r["ZSpacing"]) else np.nan,
                "age": r["age_yrs"],
                "sex_male": r["sex_male"],
            })

    mdf = pd.DataFrame(chosen)
    assert mdf["patient_id"].nunique() == len(mdf), "Duplicate patients detected!"
    mdf.to_csv(MANIFEST_CSV, index=False)
    print(f"[OK] Saved balanced 75-volume manifest -> {MANIFEST_CSV}")
    print("  Class counts:", mdf["ct_rate_class"].value_counts().to_dict())
    print("  Vendor counts:", mdf["vendor"].value_counts().to_dict())
    return mdf


def _dl_one(repo_path: str, local_path: str, tok: str) -> tuple:
    lp = Path(local_path)
    if lp.exists() and lp.stat().st_size > 100_000:
        return (repo_path, "CACHED", lp.stat().st_size)
    t0 = time.perf_counter()
    for attempt in range(3):
        try:
            p = hf_hub_download(
                repo_id="ibrahimhamamci/CT-RATE",
                filename=repo_path,
                repo_type="dataset",
                local_dir=str(CT_RATE_DIR),
                token=tok,
            )
            return (repo_path, f"OK ({time.perf_counter()-t0:.1f}s)", Path(p).stat().st_size)
        except Exception as exc:
            if attempt == 2:
                return (repo_path, f"FAIL: {type(exc).__name__}: {str(exc)[:120]}", 0)
            time.sleep(2 * (attempt + 1))


def main() -> None:
    tok = _get_hf_token()
    mdf = pd.read_csv(MANIFEST_CSV) if MANIFEST_CSV.exists() else build_manifest(per_class=15, seed=42)
    print(f"[*] Resumable download of {len(mdf)} CT-RATE volumes (workers=4)...", flush=True)
    ok, fail, total_bytes = 0, 0, 0
    t_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_dl_one, r["repo_path"], r["local_path"], tok): r["volume_name"] for _, r in mdf.iterrows()}
        for idx, fut in enumerate(as_completed(futs), start=1):
            vn = futs[fut]
            _, status, sz = fut.result()
            total_bytes += sz
            if status.startswith("FAIL"):
                fail += 1
                print(f"  [{idx:02d}/{len(mdf)}] FAIL {vn}: {status}", flush=True)
            else:
                ok += 1
                if idx % 5 == 0 or idx == len(mdf) or idx <= 3:
                    print(f"  [{idx:02d}/{len(mdf)}] {status:<12} {vn} ({sz/1e6:.1f} MB)", flush=True)
    print(f"[DONE] Downloaded/cached: {ok}/{len(mdf)} | Failed: {fail} | Total: {total_bytes/1e9:.2f} GB | Wall: {time.perf_counter()-t_all:.1f}s")


if __name__ == "__main__":
    main()
