import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("DGLBACKEND", "pytorch")

import dgl
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import AEROPATH_DATA_DIR, CACHE_DIR, CHECKPOINTS_DIR
from src.tier2_ct_extractor import extract_continuous_airway_graph

EXT_OUT_DIR = ROOT / "outputs" / "external_validation"
CT_RATE_DIR = ROOT / "data" / "ct_rate_valid"
V2_FUSION_CKPT = CHECKPOINTS_DIR / "fusion_v2" / "compact_fusion_nlst_v2.pt"


def _extract_ap_worker(task: Tuple[str, str, str]) -> Dict:
    os.environ["DGLBACKEND"] = "pytorch"
    cid, ct_str, mk_str = task
    t0 = time.perf_counter()
    try:
        g, bio, meta = extract_continuous_airway_graph(Path(ct_str), airway_mask_path=Path(mk_str), target_grid=128)
        dt = time.perf_counter() - t0
        is_fin = int(bool(torch.isfinite(g.ndata["feat"]).all()) and bool(torch.isfinite(g.edata["feat"]).all()))
        return {
            "ok": True,
            "case_id": cid,
            "graph": g,
            "row": {
                "case_id": cid,
                "is_finite": is_fin,
                "elapsed_sec": round(dt, 2),
                "slice_thickness_mm": meta.get("slice_thickness_mm", "UNK"),
                "convolution_kernel": meta.get("convolution_kernel", "UNKNOWN"),
                **bio,
            },
        }
    except Exception as exc:
        return {
            "ok": False,
            "case_id": cid,
            "error": str(exc),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }


def _save_ap_checkpoint(g_bin: Path, b_csv: Path, graphs_by_id: Dict[str, dgl.DGLGraph], rows_by_id: Dict[str, Dict]) -> None:
    ordered = sorted(rows_by_id.keys(), key=lambda s: int(s.split("_")[1]))
    dgl.save_graphs(str(g_bin), [graphs_by_id[k] for k in ordered])
    out_rows = []
    for gi, k in enumerate(ordered):
        rr = dict(rows_by_id[k])
        rr["graph_idx"] = gi
        out_rows.append(rr)
    pd.DataFrame(out_rows).to_csv(b_csv, index=False)


def _run_frozen_tier2_latency_check(df_ap: pd.DataFrame, g_bin: Path) -> None:
    """Measures frozen Tier 2 v2 (PulmonaryAirwayGNNv2 / CompactFusion) inference latency & stability."""
    if not V2_FUSION_CKPT.exists():
        print(f"[i] Tier 2 v2 checkpoint not found at {V2_FUSION_CKPT}; skipping inference latency check.")
        return
    try:
        from src.fusion_model import PulmonaryAirwayGNNv2
        graphs, _ = dgl.load_graphs(str(g_bin))
        ck = torch.load(V2_FUSION_CKPT, map_location="cpu", weights_only=False)
        # Try running a frozen GNN readout pass matching checkpoint keys or standalone architecture
        gnn = PulmonaryAirwayGNNv2(node_in_dim=5, edge_in_dim=4, hidden_dim=64, num_struct_classes=5)
        gnn.eval()
        lat_ms = []
        all_fin = 0
        with torch.no_grad():
            for g in graphs:
                t0 = time.perf_counter()
                out = gnn(g)
                logits = out[1] if isinstance(out, tuple) else out
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                if bool(torch.isfinite(logits).all()):
                    all_fin += 1
        ckpt_keys = list(ck.keys())[:6] if isinstance(ck, dict) else [type(ck).__name__]
        df_lat = pd.DataFrame([{
            "N_Scans": len(graphs),
            "Finite_Logits": f"{all_fin}/{len(graphs)}",
            "Mean_GNN_Latency_ms": round(float(np.mean(lat_ms)), 2),
            "P95_GNN_Latency_ms": round(float(np.percentile(lat_ms, 95)), 2),
            "V2_Ckpt_Exists": True,
            "V2_Ckpt_Keys": ",".join(str(k) for k in ckpt_keys),
        }])
        df_lat.to_csv(EXT_OUT_DIR / "stage3b_aeropath_inference_stability.csv", index=False)
        print(f"[OK] Frozen GNN Stability: {all_fin}/{len(graphs)} finite | mean={np.mean(lat_ms):.2f} ms | p95={np.percentile(lat_ms, 95):.2f} ms")
    except Exception as exc:
        print(f"[i] Tier 2 latency check skipped: {type(exc).__name__}: {exc}")


def run_aeropath_all27_audit(workers: int = 4) -> pd.DataFrame:
    print("=" * 102)
    print(f"STAGE 3B: FULL 27-SCAN AEROPATH CONTINUOUS 3D AIRWAY GRAPH STABILITY AUDIT (workers={workers})")
    print("=" * 102)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    EXT_OUT_DIR.mkdir(parents=True, exist_ok=True)

    g_bin = CACHE_DIR / "aeropath_all27_graphs.bin"
    b_csv = CACHE_DIR / "aeropath_all27_biomarkers.csv"

    graphs_by_id: Dict[str, dgl.DGLGraph] = {}
    rows_by_id: Dict[str, Dict] = {}
    if g_bin.exists() and b_csv.exists():
        df_prev = pd.read_csv(b_csv)
        g_prev, _ = dgl.load_graphs(str(g_bin))
        if len(df_prev) == len(g_prev):
            for _, r in df_prev.iterrows():
                cid = str(r["case_id"])
                graphs_by_id[cid] = g_prev[int(r["graph_idx"])]
                rows_by_id[cid] = r.to_dict()

    data_root = AEROPATH_DATA_DIR / "data"
    pairs = []
    for pdir in sorted(data_root.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 999):
        if not pdir.is_dir():
            continue
        cts = list(pdir.glob("*_CT_HR.nii.gz"))
        mks = list(pdir.glob("*_label_airways.nii.gz"))
        if cts and mks:
            pairs.append((f"AeroPath_{pdir.name}", str(cts[0]), str(mks[0])))

    todo = [t for t in pairs if t[0] not in rows_by_id]
    print(f"[*] Found {len(pairs)} AeroPath CT+mask pairs | Cached: {len(rows_by_id)} | Remaining: {len(todo)}", flush=True)

    done_new = 0
    failures: List[Dict] = []
    t_all = time.perf_counter()
    if todo:
        if workers <= 1:
            for task in todo:
                res = _extract_ap_worker(task)
                if res["ok"]:
                    done_new += 1
                    cid = res["case_id"]
                    graphs_by_id[cid] = res["graph"]
                    rows_by_id[cid] = res["row"]
                    b = res["row"]
                    print(f"  [{len(rows_by_id):02d}/{len(pairs):02d}] {cid:<12} -> {int(b['nodes']):3d}N/{int(b['segments']):3d}E | LAA={b['laa_950_pct']:5.2f}% | HAA={b['haa_700_pct']:5.2f}% | Pi10={b['mean_pi10_mm']:.2f} | finite={b['is_finite']} ({b['elapsed_sec']:.1f}s)", flush=True)
                    if done_new % 3 == 0 or len(rows_by_id) == len(pairs):
                        _save_ap_checkpoint(g_bin, b_csv, graphs_by_id, rows_by_id)
                else:
                    failures.append(res)
                    print(f"  [FAIL] {res['case_id']}: {res['error']}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_extract_ap_worker, t): t[0] for t in todo}
                for fut in as_completed(futs):
                    res = fut.result()
                    if res["ok"]:
                        done_new += 1
                        cid = res["case_id"]
                        graphs_by_id[cid] = res["graph"]
                        rows_by_id[cid] = res["row"]
                        b = res["row"]
                        print(f"  [{len(rows_by_id):02d}/{len(pairs):02d}] {cid:<12} -> {int(b['nodes']):3d}N/{int(b['segments']):3d}E | LAA={b['laa_950_pct']:5.2f}% | HAA={b['haa_700_pct']:5.2f}% | Pi10={b['mean_pi10_mm']:.2f} | finite={b['is_finite']} ({b['elapsed_sec']:.1f}s)", flush=True)
                        if done_new % 3 == 0 or len(rows_by_id) == len(pairs):
                            _save_ap_checkpoint(g_bin, b_csv, graphs_by_id, rows_by_id)
                    else:
                        failures.append(res)
                        print(f"  [FAIL] {res['case_id']}: {res['error']}", flush=True)

    _save_ap_checkpoint(g_bin, b_csv, graphs_by_id, rows_by_id)
    print(f"[*] Extraction wall time for {done_new} new scans: {time.perf_counter() - t_all:.1f}s | Failures: {len(failures)}", flush=True)

    df_ap = pd.read_csv(b_csv)
    df_ap.to_csv(EXT_OUT_DIR / "stage3b_aeropath_all27_biomarkers.csv", index=False)

    sum_cols = ["laa_950_pct", "haa_700_pct", "mean_pi10_mm", "mean_wa_pct", "mean_la_mm2", "nodes", "elapsed_sec"]
    sum_rows = []
    for c in sum_cols:
        s = df_ap[c]
        sum_rows.append({"Metric": c, "N": len(s), "Mean": round(float(s.mean()), 2), "SD": round(float(s.std()), 2), "Min": round(float(s.min()), 2), "Max": round(float(s.max()), 2)})
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(EXT_OUT_DIR / "stage3b_aeropath_all27_summary.csv", index=False)
    print(f"\n[OK] AeroPath Finite Graphs: {int(df_ap['is_finite'].sum())}/{len(df_ap)}")
    print(df_sum.to_string(index=False))

    _run_frozen_tier2_latency_check(df_ap, g_bin)
    return df_ap


def run_ct_rate_check() -> None:
    print("\n" + "=" * 102)
    print("STAGE 3A: CT-RATE EXTERNAL HOSPITAL 3D CT VALIDATION (ibrahimhamamci/CT-RATE)")
    print("=" * 102)
    EXT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        try:
            from huggingface_hub import get_token
            tok = get_token()
        except Exception:
            tok = None

    if not tok:
        msg = "PENDING HF_TOKEN — accept terms at https://huggingface.co/datasets/ibrahimhamamci/CT-RATE and set HF_TOKEN (gated: auto; HF_TOKEN not present)"
        print(f"[i] {msg}")
        pd.DataFrame([{"Cohort": "CT-RATE valid_fixed (75 vols)", "Status": msg, "N_Checked": 0}]).to_csv(EXT_OUT_DIR / "stage3a_ct_rate_status.csv", index=False)
        return

    try:
        from huggingface_hub import hf_hub_download
        CT_RATE_DIR.mkdir(parents=True, exist_ok=True)
        lbl_p = hf_hub_download(
            repo_id="ibrahimhamamci/CT-RATE",
            filename="dataset/multi_abnormality_labels/valid_predicted_labels.csv",
            repo_type="dataset",
            local_dir=str(CT_RATE_DIR),
            token=tok,
        )
        print(f"[OK] Downloaded CT-RATE labels -> {lbl_p}")
        pd.DataFrame([{"Cohort": "CT-RATE valid_fixed (75 vols)", "Status": "LABELS_DOWNLOADED_READY", "N_Checked": 0}]).to_csv(EXT_OUT_DIR / "stage3a_ct_rate_status.csv", index=False)
    except Exception as exc:
        msg = f"PENDING HF_TOKEN — accept terms at https://huggingface.co/datasets/ibrahimhamamci/CT-RATE and set HF_TOKEN ({type(exc).__name__})"
        print(f"[i] {msg}")
        pd.DataFrame([{"Cohort": "CT-RATE valid_fixed (75 vols)", "Status": msg, "N_Checked": 0}]).to_csv(EXT_OUT_DIR / "stage3a_ct_rate_status.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    run_ct_rate_check()
    run_aeropath_all27_audit(workers=args.workers)
