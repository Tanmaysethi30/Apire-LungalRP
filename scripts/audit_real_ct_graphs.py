import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
import dgl

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tier2_ct_extractor import extract_continuous_airway_graph

try:
    from src.config import REPORTS_DIR
except ImportError:
    REPORTS_DIR = ROOT / "outputs" / "reports"


def discover_aeropath_cases(aeropath_dir: Path) -> List[Tuple[str, Path, Optional[Path]]]:
    """Discovers AeroPath CT NIfTI volumes and pairs any matching ground-truth airway mask."""
    if not aeropath_dir.exists():
        return []

    nii_files = sorted(
        p for p in aeropath_dir.rglob("*.nii*")
        if p.is_file() and p.stat().st_size > 10_240
    )
    mask_tokens = ("airway", "mask", "label", "seg", "lung")
    ct_files = [p for p in nii_files if not any(t in p.name.lower() for t in mask_tokens)]

    cases = []
    for ct_p in ct_files:
        sibling_masks = [
            m for m in ct_p.parent.glob("*.nii*")
            if m != ct_p and any(t in m.name.lower() for t in ("airway", "label", "mask", "seg"))
            and "lung" not in m.name.lower()
        ]
        mask_p = sibling_masks[0] if sibling_masks else None
        case_id = f"AeroPath_{ct_p.parent.name}_{ct_p.stem.split('.')[0]}"
        cases.append((case_id, ct_p, mask_p))
    return cases


def discover_osic_cases(osic_dir: Path, max_cases: int = 10) -> List[Tuple[str, Path, Optional[Path]]]:
    """Selects real OSIC IPF DICOM series stratified across baseline FVC % predicted."""
    train_csv = osic_dir / "train.csv"
    train_dir = osic_dir / "train"
    if not train_csv.exists() or not train_dir.exists():
        return []

    df = pd.read_csv(train_csv)
    df["abs_week"] = df["Weeks"].abs()
    base = df.sort_values("abs_week").groupby("Patient", as_index=False).first()

    valid = []
    for _, row in base.iterrows():
        pdir = train_dir / str(row["Patient"])
        if pdir.is_dir() and len(list(pdir.glob("*.dcm"))) >= 20:
            valid.append((str(row["Patient"]), float(row["Percent"]), pdir))

    valid.sort(key=lambda x: x[1])
    if len(valid) > max_cases:
        idx = np.linspace(0, len(valid) - 1, max_cases, dtype=int)
        valid = [valid[i] for i in idx]

    return [(f"OSIC_{pid[:10]}", pdir, None) for pid, _, pdir in valid]


def main() -> None:
    max_per_cohort = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / "data" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 106)
    print("LUNGALRP PHASE 4B-1: CONTINUOUS, KERNEL-AWARE TIER 2 CT GRAPH EXTRACTION AUDIT (ZERO LEAKAGE)")
    print("=" * 106)

    aero_cases = discover_aeropath_cases(ROOT / "data" / "aeropath")[:max_per_cohort]
    osic_cases = discover_osic_cases(ROOT / "data" / "osic", max_cases=max_per_cohort)
    all_cases = [("AeroPath", *c) for c in aero_cases] + [("OSIC_IPF_Mimic", *c) for c in osic_cases]

    print(f"[*] Discovered {len(aero_cases)} AeroPath NIfTI cases and {len(osic_cases)} OSIC IPF DICOM cases.\n")

    rows = []
    cached_graphs = []
    t0_all = time.perf_counter()

    for idx, (cohort, cid, ct_p, mask_p) in enumerate(all_cases, start=1):
        t0 = time.perf_counter()
        try:
            g, bio, meta = extract_continuous_airway_graph(ct_p, airway_mask_path=mask_p)
            dt = time.perf_counter() - t0

            # Verify finite tensors (no NaN/Inf in node or edge features)
            assert torch.isfinite(g.ndata["feat"]).all(), "Non-finite node features"
            assert torch.isfinite(g.edata["feat"]).all(), "Non-finite edge features"

            cached_graphs.append(g)
            rec = {
                "cohort": cohort,
                "case_id": cid,
                "used_gt_mask": int(mask_p is not None),
                "source_type": meta["source_type"],
                "kernel": meta["convolution_kernel"],
                "slice_mm": meta["slice_thickness_mm"],
                "kvp": meta["kvp"],
                "sec": round(dt, 2),
                **bio,
            }
            rows.append(rec)
            print(
                f"  [{idx:02d}/{len(all_cases):02d}] {cid:<24} ({cohort:<14}) | "
                f"Kernel: {meta['convolution_kernel']:<10} | Slice: {meta['slice_thickness_mm']:<5}mm | "
                f"N={int(bio['nodes']):3d} | %LAA950={bio['laa_950_pct']:5.1f}% | "
                f"%HAA700={bio['haa_700_pct']:5.1f}% | LA={bio['mean_la_mm2']:5.2f}mm² | {dt:.1f}s"
            )
        except Exception as exc:
            print(f"  [{idx:02d}/{len(all_cases):02d}] {cid:<24} SKIPPED ({exc})")

    df_out = pd.DataFrame(rows)
    csv_path = REPORTS_DIR / "real_ct_continuous_biomarkers.csv"
    df_out.to_csv(csv_path, index=False)

    if cached_graphs:
        graph_bin = cache_dir / "real_ct_continuous_graphs.bin"
        dgl.save_graphs(str(graph_bin), cached_graphs)
        print(f"\n[*] Cached {len(cached_graphs)} verified DGL graphs -> {graph_bin}")

    if len(df_out) > 0:
        print("\n--- Cohort-Level Continuous Morphological Summary (Mean ± SD, Zero Threshold Overrides) ---")
        summary_cols = ["nodes", "laa_950_pct", "haa_700_pct", "mean_wall_hu", "mean_la_mm2", "mean_wa_pct", "mean_pi10_mm"]
        for coh, grp in df_out.groupby("cohort"):
            stats = " | ".join(f"{c}: {grp[c].mean():.2f}±{grp[c].std():.2f}" for c in summary_cols)
            print(f"  {coh:<16} (n={len(grp):2d}) -> {stats}")

    print(f"\n[*] Saved continuous CT biomarker table -> {csv_path} (Total time: {time.perf_counter()-t0_all:.1f}s)")
    print("=" * 106)


if __name__ == "__main__":
    import torch
    main()