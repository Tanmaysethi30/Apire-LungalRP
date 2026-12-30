import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("DGLBACKEND", "pytorch")

import dgl
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tier2_ct_extractor import extract_continuous_airway_graph

CACHE_DIR = ROOT / "data" / "cache"
NLST_DIR = ROOT / "data" / "nlst"
PRIMARY_GRAPH_BIN = CACHE_DIR / "nlst_continuous_graphs.bin"
PRIMARY_BIO_CSV = CACHE_DIR / "nlst_ct_biomarkers.csv"
PAIRED_KERNEL_CSV = CACHE_DIR / "nlst_paired_kernel_biomarkers.csv"


def _extract_single_task(task: Tuple[str, str, str, str, str]) -> Dict:
    """Worker function: extracts one continuous DGL graph + biomarkers + DICOM metadata."""
    os.environ["DGLBACKEND"] = "pytorch"
    item_id, nlst_pid, nlst_label, kernel_group, dicom_dir = task
    t0 = time.perf_counter()
    try:
        g, bio, meta = extract_continuous_airway_graph(Path(dicom_dir), target_grid=128)
        elapsed = time.perf_counter() - t0

        nf = g.ndata["feat"]
        ef = g.edata["feat"]
        valid = (
            g.num_nodes() >= 2
            and g.num_edges() >= 2
            and bool(torch.isfinite(nf).all().item())
            and bool(torch.isfinite(ef).all().item())
        )
        if not valid:
            return {
                "ok": False,
                "item_id": item_id,
                "nlst_pid": nlst_pid,
                "error": f"Invalid graph tensors (nodes={g.num_nodes()}, edges={g.num_edges()})",
                "elapsed_sec": round(elapsed, 2),
            }

        row = {
            "item_id": item_id,
            "nlst_pid": str(nlst_pid),
            "nlst_label": str(nlst_label),
            "kernel_group_manifest": str(kernel_group),
            "dicom_dir": str(dicom_dir),
            "convolution_kernel": str(meta.get("convolution_kernel", "UNKNOWN")),
            "slice_thickness_mm": str(meta.get("slice_thickness_mm", "UNKNOWN")),
            "kvp": str(meta.get("kvp", "UNKNOWN")),
            "source_type": str(meta.get("source_type", "dicom")),
            "elapsed_sec": round(elapsed, 2),
            "is_finite": 1,
            **bio,
        }
        return {"ok": True, "item_id": item_id, "graph": g, "row": row}
    except Exception as exc:
        return {
            "ok": False,
            "item_id": item_id,
            "nlst_pid": nlst_pid,
            "error": str(exc),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }


def _save_primary_checkpoint(graphs_by_id: Dict[str, dgl.DGLGraph], rows_by_id: Dict[str, Dict]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ordered_ids = sorted(rows_by_id.keys())
    g_list = [graphs_by_id[k] for k in ordered_ids]
    rows = []
    for idx, k in enumerate(ordered_ids):
        r = dict(rows_by_id[k])
        r["graph_idx"] = idx
        rows.append(r)
    dgl.save_graphs(str(PRIMARY_GRAPH_BIN), g_list)
    pd.DataFrame(rows).to_csv(PRIMARY_BIO_CSV, index=False)


def run_primary_extraction(workers: int = 4, checkpoint_every: int = 10, limit: Optional[int] = None) -> pd.DataFrame:
    cohort_csv = NLST_DIR / "nlst_paired_cohort.csv"
    if not cohort_csv.exists():
        raise FileNotFoundError(f"Missing {cohort_csv}. Run scripts/prepare_nlst_cohort.py --download first.")

    df_cohort = pd.read_csv(cohort_csv)
    if limit is not None:
        df_cohort = df_cohort.head(limit)

    graphs_by_id: Dict[str, dgl.DGLGraph] = {}
    rows_by_id: Dict[str, Dict] = {}

    # Resume from existing cache if present
    if PRIMARY_GRAPH_BIN.exists() and PRIMARY_BIO_CSV.exists():
        df_prev = pd.read_csv(PRIMARY_BIO_CSV)
        g_prev, _ = dgl.load_graphs(str(PRIMARY_GRAPH_BIN))
        if len(df_prev) == len(g_prev):
            for _, r in df_prev.iterrows():
                iid = str(r["nlst_pid"])
                idx = int(r["graph_idx"])
                if 0 <= idx < len(g_prev):
                    graphs_by_id[iid] = g_prev[idx]
                    rows_by_id[iid] = r.to_dict()
            print(f"[*] Resumed {len(rows_by_id)} cached NLST graphs from {PRIMARY_GRAPH_BIN}")

    tasks = []
    for _, r in df_cohort.iterrows():
        pid = str(r["nlst_pid"])
        if pid in rows_by_id:
            continue
        tasks.append((
            pid,
            pid,
            str(r["nlst_label"]),
            str(r.get("kernel_group", "unknown")),
            str(r["dicom_dir"]),
        ))

    print("=" * 98)
    print(f"STAGE 2A: EXTRACTING CONTINUOUS 3D AIRWAY GRAPHS (PRIMARY NLST COHORT)")
    print("=" * 98)
    print(f"[*] Total cohort: {len(df_cohort)} | Cached: {len(rows_by_id)} | Remaining: {len(tasks)} | Workers: {workers}")

    failures: List[Tuple[str, str]] = []
    done_since_ckpt = 0
    t_all = time.perf_counter()

    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_extract_single_task, t) for t in tasks]
            completed = 0
            for fut in as_completed(futs):
                completed += 1
                res = fut.result()
                if res["ok"]:
                    iid = res["item_id"]
                    graphs_by_id[iid] = res["graph"]
                    rows_by_id[iid] = res["row"]
                    done_since_ckpt += 1
                    row = res["row"]
                    print(
                        f"  [{completed:03d}/{len(tasks):03d}] PID {iid} ({row['nlst_label']:<18} | "
                        f"{row['convolution_kernel']:<8}) -> "
                        f"{int(row['nodes']):3d}N/{int(row['segments']):3d}E | "
                        f"LAA={row['laa_950_pct']:5.2f}% | HAA={row['haa_700_pct']:5.2f}% | "
                        f"Pi10={row['mean_pi10_mm']:.2f} ({row['elapsed_sec']:.1f}s)",
                        flush=True,
                    )
                else:
                    failures.append((res["nlst_pid"], res["error"]))
                    print(f"  [{completed:03d}/{len(tasks):03d}] PID {res['nlst_pid']} FAILED: {res['error']}", flush=True)

                if done_since_ckpt >= checkpoint_every:
                    _save_primary_checkpoint(graphs_by_id, rows_by_id)
                    done_since_ckpt = 0

        _save_primary_checkpoint(graphs_by_id, rows_by_id)

    df_out = pd.read_csv(PRIMARY_BIO_CSV) if PRIMARY_BIO_CSV.exists() else pd.DataFrame()
    total_s = time.perf_counter() - t_all
    print(f"\n[OK] Primary cache saved: {len(df_out)} valid finite graphs | {len(failures)} failures | {total_s:.1f}s wall")
    if len(df_out) > 0:
        print(f"     Mean extraction latency : {df_out['elapsed_sec'].mean():.2f}s ± {df_out['elapsed_sec'].std():.2f}s per 3D CT")
        print(f"     Saved graphs            -> {PRIMARY_GRAPH_BIN}")
        print(f"     Saved biomarkers        -> {PRIMARY_BIO_CSV}")
    if failures:
        fail_csv = CACHE_DIR / "nlst_extraction_failures.csv"
        pd.DataFrame(failures, columns=["nlst_pid", "error"]).to_csv(fail_csv, index=False)
        print(f"     Failure log             -> {fail_csv}")
    return df_out


def run_paired_kernel_extraction(workers: int = 4) -> pd.DataFrame:
    pk_manifest = NLST_DIR / "nlst_paired_kernel_manifest.csv"
    if not pk_manifest.exists():
        print("[i] No paired-kernel manifest found; skipping Stage 2B.")
        return pd.DataFrame()

    df_pk = pd.read_csv(pk_manifest)
    existing_map: Dict[str, Dict] = {}
    if PAIRED_KERNEL_CSV.exists():
        df_prev = pd.read_csv(PAIRED_KERNEL_CSV)
        for _, r in df_prev.iterrows():
            existing_map[str(r["item_id"])] = r.to_dict()

    tasks = []
    for _, r in df_pk.iterrows():
        pid = str(r["nlst_pid"])
        kg = str(r["kernel_group"])
        iid = f"{pid}_{kg}"
        d_dir = Path(str(r["dicom_dir"]))
        if iid in existing_map or not d_dir.exists() or len(list(d_dir.glob("*.dcm"))) < 40:
            continue
        tasks.append((iid, pid, str(r["nlst_label"]), kg, str(d_dir)))

    print("\n" + "=" * 98)
    print("STAGE 2B: EXTRACTING WITHIN-PATIENT PAIRED SOFT vs. SHARP KERNEL BIOMARKERS")
    print("=" * 98)
    print(f"[*] Total paired series: {len(df_pk)} | Cached: {len(existing_map)} | Remaining: {len(tasks)}")

    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_extract_single_task, t) for t in tasks]
            done = 0
            for fut in as_completed(futs):
                done += 1
                res = fut.result()
                if res["ok"]:
                    existing_map[res["item_id"]] = res["row"]
                    row = res["row"]
                    print(
                        f"  [{done:02d}/{len(tasks):02d}] {res['item_id']:<14} ({row['convolution_kernel']:<8}) | "
                        f"LAA={row['laa_950_pct']:5.2f}% | HAA={row['haa_700_pct']:5.2f}% | "
                        f"WA%={row['mean_wa_pct']:5.2f} | Pi10={row['mean_pi10_mm']:.2f}",
                        flush=True,
                    )
                else:
                    print(f"  [{done:02d}/{len(tasks):02d}] {res['item_id']} FAILED: {res['error']}", flush=True)

        df_out = pd.DataFrame(sorted(existing_map.values(), key=lambda d: d["item_id"]))
        df_out.to_csv(PAIRED_KERNEL_CSV, index=False)
    else:
        df_out = pd.DataFrame(list(existing_map.values()))

    print(f"[OK] Paired-kernel biomarkers saved ({len(df_out)} series) -> {PAIRED_KERNEL_CSV}")
    return df_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract leak-free continuous 3D airway graphs for NLST.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default: 4)")
    parser.add_argument("--checkpoint-every", type=int, default=10, help="Flush cache every N completed patients")
    parser.add_argument("--limit", type=int, default=None, help="Optional patient cap for smoke test")
    parser.add_argument("--skip-paired-kernel", action="store_true")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    run_primary_extraction(workers=args.workers, checkpoint_every=args.checkpoint_every, limit=args.limit)
    if not args.skip_paired_kernel:
        run_paired_kernel_extraction(workers=args.workers)


if __name__ == "__main__":
    main()
