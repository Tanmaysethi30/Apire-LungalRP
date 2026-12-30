import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import duckdb
import idc_index_data
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

NLST_DIR = ROOT / "data" / "nlst"
CLINICAL_DIR = NLST_DIR / "clinical" / "extracted"
DICOM_DIR = NLST_DIR / "dicom"
PAIRED_KERNEL_DIR = NLST_DIR / "dicom_paired_kernel"

# Real, mutually exclusive NLST T0 radiologist-confirmed structural taxonomy
# (Used when loading the public IDC-780 package, which contains radiologist T0
#  abnormality labels rather than CDAS self-reported Asthma/COPD questionnaires.)
NLST_T0_CLASSES = [
    "Healthy",
    "Emphysema",
    "Fibrosis/ILD",
    "Emphysema+Fibrosis",
    "CVD Mimic",
]
NLST_CLASS_TO_IDX = {c: i for i, c in enumerate(NLST_T0_CLASSES)}

SOFT_KERNELS = {
    "STANDARD", "STD", "SOFT", "SMOOTH", "B10F", "B20F", "B30F", "B31F",
    "I30F", "FC01", "FC02", "FC10", "FC13", "A", "B",
}
SHARP_KERNELS = {
    "LUNG", "BONE", "BONEPLUS", "DETAIL", "EDGE", "SHARP", "D", "C",
    "B45F", "B50F", "B60F", "B70F", "B80F", "B90S", "I50F", "I70F",
    "FC50", "FC51", "FC52", "FC80", "FC81", "FC82", "YD", "YC",
}


def classify_kernel(kernel_str: str) -> str:
    k = str(kernel_str).strip().upper().split("\\")[0]
    if k in SOFT_KERNELS:
        return "soft"
    if k in SHARP_KERNELS:
        return "sharp"
    if any(tok in k for tok in ("LUNG", "BONE", "SHARP", "EDGE", "B50", "B60", "B70", "B80", "B90", "FC5", "FC8")):
        return "sharp"
    if any(tok in k for tok in ("STD", "STANDARD", "SOFT", "B20", "B30", "FC0", "FC1")):
        return "soft"
    return "other"


def find_s5cmd_binary() -> Path:
    import s5cmd

    cand = Path(s5cmd.__file__).parent / "s5cmd.exe"
    if cand.exists():
        return cand
    found = list((ROOT / "venv").rglob("s5cmd.exe"))
    if found:
        return found[0]
    raise FileNotFoundError("Could not locate s5cmd.exe inside venv.")


def load_nlst_idc780_tables(extracted_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prsn_path = extracted_dir / "nlst_780_prsn_idc_20210527.csv"
    ctab_path = extracted_dir / "nlst_780_ctab_idc_20210527.csv"
    scr_path = extracted_dir / "nlst_780_screen_idc_20210527.csv"
    for p in (prsn_path, ctab_path, scr_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing extracted NLST IDC-780 table: {p}")
    prsn = pd.read_csv(prsn_path, low_memory=False)
    ctab = pd.read_csv(ctab_path, low_memory=False)
    scr = pd.read_csv(scr_path, low_memory=False)
    return prsn, ctab, scr


def query_idc_nlst_t0_series(min_slices: int = 90, max_slices: int = 260) -> pd.DataFrame:
    pq_path = str(Path(idc_index_data.__file__).parent / "idc_index.parquet").replace("\\", "/")
    con = duckdb.connect()
    df_s = con.execute(
        f"""
        SELECT
            PatientID,
            SeriesInstanceUID,
            SeriesDescription,
            instanceCount,
            series_size_MB,
            Manufacturer,
            ManufacturerModelName,
            StudyDate,
            series_aws_url
        FROM read_parquet('{pq_path}')
        WHERE collection_id = 'nlst'
          AND Modality = 'CT'
          AND instanceCount BETWEEN {int(min_slices)} AND {int(max_slices)}
          AND SeriesDescription LIKE '0,OPA,%'
          AND lower(SeriesDescription) NOT LIKE '%scout%'
          AND lower(SeriesDescription) NOT LIKE '%topo%'
        """
    ).df()
    df_s["nlst_pid"] = df_s["PatientID"].astype(str).str.strip()
    parts = df_s["SeriesDescription"].astype(str).str.split(",")
    df_s["recon_kernel_desc"] = parts.str[4].str.upper().fillna("UNKNOWN")
    df_s["slice_thickness_desc"] = pd.to_numeric(parts.str[6], errors="coerce")
    df_s["kvp_desc"] = pd.to_numeric(parts.str[7], errors="coerce")
    df_s["kernel_group"] = df_s["recon_kernel_desc"].apply(classify_kernel)
    return df_s


def build_manifests(
    per_class: int = 32,
    paired_per_class: int = 4,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("=" * 98)
    print("STAGE 1: NLST IDC-780 T0 RADIOLOGIST-CONFIRMED STRATIFIED COHORT PREPARATION")
    print("=" * 98)
    print("[i] Dataset note: package-nlst-780 is the public IDC delivery package containing")
    print("    radiologist-confirmed baseline T0 abnormality labels (nlst_780_ctab_idc_20210527.csv),")
    print("    demographics (age, gender, race, cigsmok), and CT acquisition parameters.")
    print("    It does NOT contain CDAS self-reported Asthma/COPD/pack-years/BMI fields.\n")

    prsn, ctab, scr = load_nlst_idc780_tables(CLINICAL_DIR)
    t0_scr = scr[(scr["study_yr"] == 0) & (scr["ctdxqual"] == 1)].copy()
    t0_ctab = ctab[ctab["study_yr"] == 0].copy()

    # T0 radiologist abnormality flags (zero CT-HU leakage — purely radiologist reads)
    emph_pids = set(t0_ctab.loc[t0_ctab["sct_ab_desc"] == 59, "pid"])
    fib_pids = set(t0_ctab.loc[t0_ctab["sct_ab_desc"] == 61, "pid"])
    cvd_pids = set(t0_ctab.loc[t0_ctab["sct_ab_desc"] == 60, "pid"])
    eff_pids = set(t0_ctab.loc[t0_ctab["sct_ab_desc"] == 55, "pid"])
    atel_pids = set(t0_ctab.loc[t0_ctab["sct_ab_desc"] == 54, "pid"])
    cons_pids = set(t0_ctab.loc[t0_ctab["sct_ab_desc"] == 58, "pid"])
    nod_pids = set(t0_ctab.loc[t0_ctab["sct_ab_desc"].isin([51, 52, 53]), "pid"])

    base = prsn[prsn["pid"].isin(set(t0_scr["pid"]))].copy()
    base = base[base["cancyr"].isna()].copy()  # Cancer-free screening cohort
    base = base.dropna(subset=["pid", "age", "gender", "cigsmok"]).drop_duplicates(subset=["pid"])

    base["has_emph"] = base["pid"].isin(emph_pids).astype(int)
    base["has_fib"] = base["pid"].isin(fib_pids).astype(int)
    base["has_cvd"] = base["pid"].isin(cvd_pids).astype(int)
    base["has_eff"] = base["pid"].isin(eff_pids).astype(int)
    base["has_atel"] = base["pid"].isin(atel_pids).astype(int)
    base["has_cons"] = base["pid"].isin(cons_pids).astype(int)
    base["has_nod"] = base["pid"].isin(nod_pids).astype(int)

    # Strict mutually exclusive baseline T0 structural label assignment
    def _assign_label(r) -> Optional[str]:
        e, f, c = r["has_emph"], r["has_fib"], r["has_cvd"]
        other_major = r["has_eff"] or r["has_atel"] or r["has_cons"]
        if e == 1 and f == 1:
            return "Emphysema+Fibrosis"
        if e == 1 and f == 0 and c == 0:
            return "Emphysema"
        if f == 1 and e == 0 and c == 0:
            return "Fibrosis/ILD"
        if c == 1 and e == 0 and f == 0:
            return "CVD Mimic"
        if e == 0 and f == 0 and c == 0 and not other_major:
            return "Healthy"
        return None

    base["nlst_label"] = base.apply(_assign_label, axis=1)
    base = base.dropna(subset=["nlst_label"]).copy()
    base["nlst_label_idx"] = base["nlst_label"].map(NLST_CLASS_TO_IDX).astype(int)
    base["nlst_pid"] = base["pid"].astype(int).astype(str)

    # Real demographic mapping to Tier 1 schema (unmeasured fields remain native NaN)
    base["sex_male"] = (base["gender"].astype(int) == 1).astype(int)
    # NLST cigsmok: 0=Former -> Tier1 smoking_status=1; 1=Current -> Tier1 smoking_status=2
    base["smoking_status"] = np.where(base["cigsmok"].astype(int) == 1, 2, 1)

    # Match with IDC T0 series index (guarantees valid non-scout 90-260 slice series exist)
    df_series = query_idc_nlst_t0_series(min_slices=90, max_slices=260)
    avail_pids = set(df_series["nlst_pid"])
    base = base[base["nlst_pid"].isin(avail_pids)].copy()

    # Merge T0 screen acquisition metadata
    scr_meta = t0_scr[["pid", "ct_recon_filter1", "techpara_kvp", "techpara_ma", "ctdxqual"]].drop_duplicates("pid")
    base = base.merge(scr_meta, on="pid", how="left")

    # Compute per-patient paired-kernel availability (has BOTH soft & sharp T0 series)
    grp_k = df_series.groupby("nlst_pid")["kernel_group"].agg(lambda s: set(s))
    paired_pids = set(grp_k[grp_k.apply(lambda st: ("soft" in st) and ("sharp" in st))].index)
    base["has_paired_kernel"] = base["nlst_pid"].isin(paired_pids).astype(int)

    print("--- Eligible Cancer-Free T0 Pool (ctdxqual=1, matched to 90-260 slice IDC CT) ---")
    for cls in NLST_T0_CLASSES:
        sub = base[base["nlst_label"] == cls]
        print(f"  {cls:<20}: {len(sub):6,d} total | {int(sub['has_paired_kernel'].sum()):5,d} with paired soft+sharp kernels")

    # Pick 1 primary T0 series per PID (prefer slice count near 140; prefer sharp/lung or soft evenly)
    df_series["dist_140"] = (df_series["instanceCount"] - 140).abs()
    df_series["kernel_rank"] = df_series["kernel_group"].map({"sharp": 0, "soft": 1, "other": 2})

    # Sample balanced stratified cohort across the 5 real classes
    # Ensure `paired_per_class` patients in each class have BOTH soft and sharp T0 reconstructions
    rng = np.random.default_rng(seed)
    main_parts = []
    paired_records = []

    for cls in NLST_T0_CLASSES:
        sub = base[base["nlst_label"] == cls].copy()
        sub_paired = sub[sub["has_paired_kernel"] == 1].sample(
            n=min(paired_per_class, int((sub["has_paired_kernel"] == 1).sum())),
            random_state=seed,
        )
        n_rem = max(0, per_class - len(sub_paired))
        sub_other_pool = sub[~sub["nlst_pid"].isin(set(sub_paired["nlst_pid"]))]
        sub_other = sub_other_pool.sample(n=min(n_rem, len(sub_other_pool)), random_state=seed)
        cls_sel = pd.concat([sub_paired, sub_other], ignore_index=True)

        # For primary series, alternate preference between sharp and soft to ensure real kernel diversity
        sel_rows = []
        for idx_i, (_, r) in enumerate(cls_sel.iterrows()):
            pid = r["nlst_pid"]
            ps = df_series[df_series["nlst_pid"] == pid].copy()
            want_grp = "sharp" if (idx_i % 2 == 0) else "soft"
            cand = ps[ps["kernel_group"] == want_grp]
            if cand.empty:
                cand = ps
            best = cand.sort_values(["dist_140", "series_size_MB"]).iloc[0]

            rec = r.to_dict()
            rec.update({
                "series_uid": best["SeriesInstanceUID"],
                "series_desc": best["SeriesDescription"],
                "series_aws_url": best["series_aws_url"],
                "expected_slices": int(best["instanceCount"]),
                "series_size_mb": round(float(best["series_size_MB"]), 2),
                "manufacturer": best["Manufacturer"],
                "manufacturer_model": best["ManufacturerModelName"],
                "recon_kernel_desc": best["recon_kernel_desc"],
                "kernel_group": best["kernel_group"],
                "slice_thickness_desc": best["slice_thickness_desc"],
                "kvp_desc": best["kvp_desc"],
            })
            sel_rows.append(rec)

            # Record paired soft+sharp reconstructions for the designated audit subset
            if pid in set(sub_paired["nlst_pid"]):
                for kg in ("soft", "sharp"):
                    kc = ps[ps["kernel_group"] == kg].sort_values(["dist_140", "series_size_MB"])
                    if not kc.empty:
                        ks = kc.iloc[0]
                        paired_records.append({
                            "nlst_pid": pid,
                            "nlst_label": cls,
                            "kernel_group": kg,
                            "recon_kernel_desc": ks["recon_kernel_desc"],
                            "manufacturer": ks["Manufacturer"],
                            "expected_slices": int(ks["instanceCount"]),
                            "series_size_mb": round(float(ks["series_size_MB"]), 2),
                            "series_uid": ks["SeriesInstanceUID"],
                            "series_desc": ks["SeriesDescription"],
                            "series_aws_url": ks["series_aws_url"],
                            "dicom_dir": str(PAIRED_KERNEL_DIR / pid / kg),
                        })

        main_parts.append(pd.DataFrame(sel_rows))

    manifest = pd.concat(main_parts, ignore_index=True)
    # Deterministic shuffle for clean logging
    manifest = manifest.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    paired_manifest = pd.DataFrame(paired_records)

    print(f"\n--- Selected Stratified Cohort (N = {len(manifest)}) ---")
    print(manifest.groupby(["nlst_label", "kernel_group"]).size().unstack(fill_value=0).to_string())
    print(f"\nTotal primary CT volume estimate : {manifest['series_size_mb'].sum() / 1024:.2f} GB")
    print(f"Paired soft+sharp audit subset   : {paired_manifest['nlst_pid'].nunique()} patients ({len(paired_manifest)} series, {paired_manifest['series_size_mb'].sum() / 1024:.2f} GB)")
    print(f"Vendors in primary cohort        : {dict(manifest['manufacturer'].value_counts())}")
    return manifest, paired_manifest


def _run_s5cmd_batch(copy_pairs: List[Tuple[str, Path]], label: str) -> None:
    """Runs resumable parallel S3 downloads via s5cmd run batch file."""
    if not copy_pairs:
        print(f"[OK] {label}: all series already downloaded on disk.")
        return

    s5_bin = find_s5cmd_binary()
    print(f"\n[*] Downloading {len(copy_pairs)} {label} series via s5cmd (parallel AWS S3 mirror)...")
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        cmd_file = Path(tf.name)
        for s3_url, dst_dir in copy_pairs:
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_str = str(dst_dir).replace("\\", "/")
            if not dst_str.endswith("/"):
                dst_str += "/"
            tf.write(f'cp "{s3_url}" "{dst_str}"\n')

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(s5_bin), "--no-sign-request", "--endpoint-url", "https://s3.amazonaws.com",
             "--numworkers", "24", "run", str(cmd_file)],
            capture_output=True,
            text=True,
        )
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            err_lines = [ln for ln in (proc.stderr or "").splitlines() if "ERROR" in ln][:10]
            print(f"[!] s5cmd exited with code {proc.returncode} after {dt:.1f}s ({len(err_lines)} sample errors)")
            for el in err_lines:
                print("   ", el)
        else:
            print(f"[OK] {label} batch finished in {dt:.1f}s ({dt/60:.1f} min)")
    finally:
        if cmd_file.exists():
            cmd_file.unlink()


def download_via_s5cmd(manifest: pd.DataFrame, paired_manifest: pd.DataFrame) -> pd.DataFrame:
    DICOM_DIR.mkdir(parents=True, exist_ok=True)
    PAIRED_KERNEL_DIR.mkdir(parents=True, exist_ok=True)

    # Primary cohort copy list (resumable: skip if >= 80% of expected DICOMs present)
    primary_pairs: List[Tuple[str, Path]] = []
    for _, r in manifest.iterrows():
        dst = DICOM_DIR / str(r["nlst_pid"])
        existing = len(list(dst.glob("*.dcm"))) if dst.exists() else 0
        if existing < max(40, int(0.8 * r["expected_slices"])):
            primary_pairs.append((str(r["series_aws_url"]), dst))

    _run_s5cmd_batch(primary_pairs, "primary NLST T0")

    # Paired kernel copy list (reuse primary folder if same series_uid already downloaded!)
    uid_to_primary = {str(r["series_uid"]): DICOM_DIR / str(r["nlst_pid"]) for _, r in manifest.iterrows()}
    paired_pairs: List[Tuple[str, Path]] = []
    for _, r in paired_manifest.iterrows():
        dst = Path(r["dicom_dir"])
        existing = len(list(dst.glob("*.dcm"))) if dst.exists() else 0
        if existing >= max(40, int(0.8 * r["expected_slices"])):
            continue
        uid = str(r["series_uid"])
        if uid in uid_to_primary:
            prim = uid_to_primary[uid]
            prim_dcms = list(prim.glob("*.dcm")) if prim.exists() else []
            if len(prim_dcms) >= max(40, int(0.8 * r["expected_slices"])):
                dst.mkdir(parents=True, exist_ok=True)
                for p_dcm in prim_dcms:
                    target = dst / p_dcm.name
                    if not target.exists():
                        os.link(p_dcm, target)
                continue
        paired_pairs.append((str(r["series_aws_url"]), dst))

    _run_s5cmd_batch(paired_pairs, "paired soft+sharp kernel")

    # Verify downloaded primary cohort
    verified_rows = []
    for _, r in manifest.iterrows():
        dst = DICOM_DIR / str(r["nlst_pid"])
        dcms = sorted(dst.rglob("*.dcm")) if dst.exists() else []
        if len(dcms) >= 40:
            rec = r.to_dict()
            rec["dicom_dir"] = str(dcms[0].parent)
            rec["n_slices"] = len(dcms)
            verified_rows.append(rec)

    df_paired = pd.DataFrame(verified_rows)
    out_csv = NLST_DIR / "nlst_paired_cohort.csv"
    df_paired.to_csv(out_csv, index=False)
    print(f"\n[*] Verified primary downloaded cohort: {len(df_paired)}/{len(manifest)} patients -> {out_csv}")

    # Verify paired kernel downloads
    pk_ok = 0
    for pid, grp in paired_manifest.groupby("nlst_pid"):
        if all((Path(d).exists() and len(list(Path(d).glob("*.dcm"))) >= 40) for d in grp["dicom_dir"]):
            pk_ok += 1
    print(f"[*] Verified paired soft+sharp kernel patients: {pk_ok}/{paired_manifest['nlst_pid'].nunique()}")
    return df_paired


def download_via_tcia_fallback(manifest: pd.DataFrame, max_patients: int = 160) -> pd.DataFrame:
    """Fallback downloader using TCIA NLST server (MUST pass api_url='nlst')."""
    from tcia_utils import nbia

    DICOM_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    sub = manifest.head(max_patients)
    for i, r in sub.iterrows():
        pid = str(r["nlst_pid"])
        dst = DICOM_DIR / pid
        existing = list(dst.rglob("*.dcm")) if dst.exists() else []
        if len(existing) >= max(40, int(0.8 * r["expected_slices"])):
            rec = r.to_dict()
            rec["dicom_dir"] = str(existing[0].parent)
            rec["n_slices"] = len(existing)
            rows.append(rec)
            continue
        series = nbia.getSeries(collection="NLST", patientId=pid, modality="CT", api_url="nlst")
        match = [s for s in (series or []) if s.get("SeriesInstanceUID") == r["series_uid"]]
        if not match:
            continue
        dst.mkdir(parents=True, exist_ok=True)
        nbia.downloadSeries([match[0]], path=str(dst), api_url="nlst")
        dcms = list(dst.rglob("*.dcm"))
        if len(dcms) >= 40:
            rec = r.to_dict()
            rec["dicom_dir"] = str(dcms[0].parent)
            rec["n_slices"] = len(dcms)
            rows.append(rec)
    df_out = pd.DataFrame(rows)
    df_out.to_csv(NLST_DIR / "nlst_paired_cohort.csv", index=False)
    return df_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare stratified NLST IDC-780 paired Clinical + T0 CT cohort.")
    parser.add_argument("--per-class", type=int, default=32, help="Patients per class (default: 32 -> 160 total)")
    parser.add_argument("--paired-per-class", type=int, default=4, help="Patients per class with paired soft+sharp T0 kernels")
    parser.add_argument("--download", action="store_true", help="Execute resumable download")
    parser.add_argument("--backend", choices=["s5cmd", "tcia"], default="s5cmd", help="Download backend (default: s5cmd)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    NLST_DIR.mkdir(parents=True, exist_ok=True)
    manifest, paired_manifest = build_manifests(
        per_class=args.per_class,
        paired_per_class=args.paired_per_class,
        seed=args.seed,
    )

    m_path = NLST_DIR / "nlst_stratified_manifest.csv"
    pk_path = NLST_DIR / "nlst_paired_kernel_manifest.csv"
    manifest.to_csv(m_path, index=False)
    paired_manifest.to_csv(pk_path, index=False)
    print(f"\n[*] Saved stratified manifest      -> {m_path}")
    print(f"[*] Saved paired-kernel manifest   -> {pk_path}")

    if args.download:
        if args.backend == "s5cmd":
            download_via_s5cmd(manifest, paired_manifest)
        else:
            download_via_tcia_fallback(manifest)
    else:
        print("\n[i] Dry-run complete. Re-run with --download to fetch DICOM series.")


if __name__ == "__main__":
    main()
