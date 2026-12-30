"""Stage 3A: Zero-shot external hospital 3D CT audit on CT-RATE valid_fixed (75 balanced vols)."""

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
import torch.nn.functional as F
from catboost import CatBoostClassifier
from scipy.special import softmax
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clinical_schema import ALL_TIER1_FEATURES
from src.config import CACHE_DIR, CHECKPOINTS_DIR, TIER1_CHECKPOINT_DIR
from src.fusion_model import ClinicalTabularEncoder
from src.tier2_ct_extractor import extract_continuous_airway_graph
from scripts.train_fusion_nlst_v2 import (
    CT_BIO_COLS,
    CompactPulmonaryFusionNet,
    apply_masked_std,
    fit_fold_std,
    load_nlst_aligned,
)

CT_RATE_DIR = ROOT / "data" / "ct_rate_valid"
MANIFEST_CSV = CT_RATE_DIR / "ct_rate_75_manifest.csv"
G_BIN = CACHE_DIR / "ct_rate_75_graphs.bin"
B_CSV = CACHE_DIR / "ct_rate_75_biomarkers.csv"
EXT_OUT_DIR = ROOT / "outputs" / "external_validation"
V2_FUSION_CKPT = CHECKPOINTS_DIR / "fusion_v2" / "compact_fusion_nlst_v2.pt"


def _kn(k: int, n: int) -> str:
    return f"{k}/{n} ({100.0 * k / n:.2f}%)" if n > 0 else "0/0 (NA)"


def _extract_worker(task: Tuple[str, str, str, str, str, str, str]) -> Dict:
    os.environ["DGLBACKEND"] = "pytorch"
    vol_name, pid, cls_name, cls_idx, vendor, kernel, local_path = task
    t0 = time.perf_counter()
    try:
        g, bio, meta = extract_continuous_airway_graph(Path(local_path), target_grid=128)
        dt = time.perf_counter() - t0
        is_fin = int(bool(torch.isfinite(g.ndata["feat"]).all()) and bool(torch.isfinite(g.edata["feat"]).all()))
        return {
            "ok": True,
            "volume_name": vol_name,
            "graph": g,
            "row": {
                "volume_name": vol_name,
                "patient_id": pid,
                "ct_rate_class": cls_name,
                "ct_rate_class_idx": int(cls_idx),
                "vendor": vendor,
                "convolution_kernel": kernel,
                "slice_thickness_mm": meta.get("slice_thickness_mm", "UNK"),
                "is_finite": is_fin,
                "elapsed_sec": round(dt, 2),
                **bio,
            },
        }
    except Exception as exc:
        return {"ok": False, "volume_name": vol_name, "error": str(exc), "elapsed_sec": round(time.perf_counter() - t0, 2)}


def _save_ckpt(graphs_by_vn: Dict[str, dgl.DGLGraph], rows_by_vn: Dict[str, Dict]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    keys = sorted(rows_by_vn.keys())
    dgl.save_graphs(str(G_BIN), [graphs_by_vn[k] for k in keys])
    out = []
    for gi, k in enumerate(keys):
        r = dict(rows_by_vn[k])
        r["graph_idx"] = gi
        out.append(r)
    pd.DataFrame(out).to_csv(B_CSV, index=False)


def extract_all_75(workers: int = 4) -> Tuple[pd.DataFrame, List[dgl.DGLGraph]]:
    mdf = pd.read_csv(MANIFEST_CSV)
    graphs_by_vn: Dict[str, dgl.DGLGraph] = {}
    rows_by_vn: Dict[str, Dict] = {}
    if G_BIN.exists() and B_CSV.exists():
        dp = pd.read_csv(B_CSV)
        gp, _ = dgl.load_graphs(str(G_BIN))
        if len(dp) == len(gp):
            for _, r in dp.iterrows():
                vn = str(r["volume_name"])
                graphs_by_vn[vn] = gp[int(r["graph_idx"])]
                rows_by_vn[vn] = r.to_dict()

    todo = []
    for _, r in mdf.iterrows():
        vn = str(r["volume_name"])
        lp = Path(str(r["local_path"]))
        if vn not in rows_by_vn and lp.exists():
            todo.append((vn, str(r["patient_id"]), str(r["ct_rate_class"]), str(r["ct_rate_class_idx"]), str(r["vendor"]), str(r["convolution_kernel"]), str(lp)))

    print(f"[*] CT-RATE manifest: {len(mdf)} | Cached: {len(rows_by_vn)} | Ready to extract: {len(todo)}", flush=True)
    done_new, fails = 0, []
    t_all = time.perf_counter()
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_extract_worker, t): t[0] for t in todo}
            for fut in as_completed(futs):
                res = fut.result()
                if res["ok"]:
                    done_new += 1
                    vn = res["volume_name"]
                    graphs_by_vn[vn] = res["graph"]
                    rows_by_vn[vn] = res["row"]
                    b = res["row"]
                    print(f"  [{len(rows_by_vn):02d}/{len(mdf):02d}] {vn:<20} {b['ct_rate_class']:<22} {b['vendor']:<8} | LAA={b['laa_950_pct']:5.2f}% | HAA={b['haa_700_pct']:5.2f}% | WA={b['mean_wa_pct']:4.1f}% | Pi10={b['mean_pi10_mm']:.2f} ({b['elapsed_sec']:.1f}s)", flush=True)
                    if done_new % 5 == 0 or len(rows_by_vn) == len(mdf):
                        _save_ckpt(graphs_by_vn, rows_by_vn)
                else:
                    fails.append(res)
                    print(f"  [FAIL] {res['volume_name']}: {res['error']}", flush=True)

    _save_ckpt(graphs_by_vn, rows_by_vn)
    print(f"[*] Extraction done ({done_new} new, {len(fails)} failed) in {time.perf_counter()-t_all:.1f}s", flush=True)
    df_b = pd.read_csv(B_CSV)
    # Merge age/sex from manifest (smoking_status unavailable in CT-RATE -> native NaN!)
    df_b = df_b.merge(mdf[["volume_name", "age", "sex_male"]], on="volume_name", how="left")
    graphs_all, _ = dgl.load_graphs(str(G_BIN))
    graphs = [graphs_all[int(i)] for i in df_b["graph_idx"].to_numpy()]
    return df_b, graphs


def run_zero_shot_eval(df_ct: pd.DataFrame, graphs_ct: List[dgl.DGLGraph]) -> None:
    EXT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 102)
    print("ZERO-SHOT NLST -> CT-RATE EXTERNAL HOSPITAL EVALUATION")
    print("=" * 102)

    # Load NLST strictly for reconstructing fold-matched scaler & frozen Tier 2 GBDT (ZERO CT-RATE data touched!)
    df_nlst, _, y_nlst = load_nlst_aligned()
    ck = torch.load(V2_FUSION_CKPT, map_location="cpu", weights_only=False)
    best_fold = int(ck["fold"])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, va_idx = list(skf.split(np.arange(len(df_nlst)), y_nlst))[best_fold - 1]

    raw_clin_nlst = np.full((len(df_nlst), len(ALL_TIER1_FEATURES)), np.nan, dtype=np.float32)
    for c in ("age", "sex_male", "smoking_status"):
        raw_clin_nlst[:, ALL_TIER1_FEATURES.index(c)] = df_nlst[c].to_numpy(dtype=np.float32)
    raw_demo_nlst = df_nlst[["age", "sex_male", "smoking_status"]].to_numpy(dtype=np.float32)
    raw_bio_nlst = df_nlst[CT_BIO_COLS].to_numpy(dtype=np.float32)

    cm, cs = fit_fold_std(raw_clin_nlst[tr_idx])
    dm, ds = fit_fold_std(raw_demo_nlst[tr_idx])
    bm, bs = fit_fold_std(raw_bio_nlst[tr_idx])

    # Build CT-RATE inputs (smoking_status unavailable -> native NaN)
    n_ct = len(df_ct)
    raw_clin_ct = np.full((n_ct, len(ALL_TIER1_FEATURES)), np.nan, dtype=np.float32)
    raw_clin_ct[:, ALL_TIER1_FEATURES.index("age")] = df_ct["age"].to_numpy(dtype=np.float32)
    raw_clin_ct[:, ALL_TIER1_FEATURES.index("sex_male")] = df_ct["sex_male"].to_numpy(dtype=np.float32)
    raw_demo_ct = np.column_stack([
        df_ct["age"].to_numpy(dtype=np.float32),
        df_ct["sex_male"].to_numpy(dtype=np.float32),
        np.full(n_ct, np.nan, dtype=np.float32),
    ])
    raw_bio_ct = df_ct[CT_BIO_COLS].to_numpy(dtype=np.float32)

    # 1. Frozen CompactPulmonaryFusionNet (loaded from checkpoints/fusion_v2/compact_fusion_nlst_v2.pt)
    t1_ckpt = torch.load(TIER1_CHECKPOINT_DIR / "clinical_tabular_encoder.pt", map_location="cpu", weights_only=False)
    clin_enc = ClinicalTabularEncoder(n_features=len(ALL_TIER1_FEATURES), d_model=128, n_heads=4, dropout=0.20)
    clin_enc.load_state_dict(t1_ckpt["encoder_state_dict"])
    model = CompactPulmonaryFusionNet(clin_enc, n_bio=len(CT_BIO_COLS), d_model=32, dropout=0.35)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    xv, xm = apply_masked_std(raw_clin_ct, cm, cs)
    d_t, _ = apply_masked_std(raw_demo_ct, dm, ds)
    b_t, _ = apply_masked_std(raw_bio_ct, bm, bs)
    gb = dgl.batch(graphs_ct)
    with torch.no_grad():
        logits = model(xv, xm, gb, b_t, d_t).cpu().numpy()
    p_v2 = softmax(logits, axis=1)

    # 2. NLST-trained CT-Biomarker + Demo GBDT (zero CT-RATE data touched!)
    cb = CatBoostClassifier(
        loss_function="MultiClass", iterations=350, learning_rate=0.04,
        depth=4, l2_leaf_reg=8.0, random_seed=42 + best_fold, allow_writing_files=False, verbose=False,
    )
    cb.fit(
        np.hstack([raw_bio_nlst[tr_idx], raw_demo_nlst[tr_idx]]), y_nlst[tr_idx],
        eval_set=(np.hstack([raw_bio_nlst[va_idx], raw_demo_nlst[va_idx]]), y_nlst[va_idx]),
        early_stopping_rounds=40, verbose=False,
    )
    p_gbdt = cb.predict_proba(np.hstack([raw_bio_ct, raw_demo_ct]))

    # Binary Normal vs Abnormal CT evaluation (Normal=0, Abnormal=1..4)
    y_norm = (df_ct["ct_rate_class"] == "Normal").to_numpy()
    y_abn = (~y_norm).astype(int)

    model_rows = []
    for m_lbl, probs in [("CT-Biomarker + Demo GBDT (NLST-frozen)", p_gbdt), ("v2 CompactPulmonaryFusionNet (NLST-frozen)", p_v2)]:
        abn_score = 1.0 - probs[:, 0]
        bin_auc = float(roc_auc_score(y_abn, abn_score)) if (y_norm.any() and (~y_norm).any()) else float("nan")
        pred_cls = np.argmax(probs, axis=1)
        spec_k = int((pred_cls[y_norm] == 0).sum())
        sens_k = int((pred_cls[~y_norm] != 0).sum())

        # Per-class detection (flagged abnormal for disease classes; cleared Normal for Normal)
        per_cls = {}
        for cname in ["Normal", "Emphysema", "Fibrosis/Sequela", "Airway/Bronchiectasis", "CVD Mimic"]:
            cmask = (df_ct["ct_rate_class"] == cname).to_numpy()
            if cname == "Normal":
                per_cls[cname] = _kn(int((pred_cls[cmask] == 0).sum()), int(cmask.sum()))
            else:
                per_cls[cname] = _kn(int((pred_cls[cmask] != 0).sum()), int(cmask.sum()))

        # Emphysema p(class=1 or 3) AUROC & Fibrosis p(class=2 or 3) AUROC
        y_emph = (df_ct["ct_rate_class"] == "Emphysema").astype(int).to_numpy()
        y_fib = (df_ct["ct_rate_class"] == "Fibrosis/Sequela").astype(int).to_numpy()
        emph_auc = float(roc_auc_score(y_emph, probs[:, 1] + probs[:, 3]))
        fib_auc = float(roc_auc_score(y_fib, probs[:, 2] + probs[:, 3]))

        model_rows.append({
            "Model": m_lbl,
            "N_Volumes": n_ct,
            "Binary_Abn_vs_Normal_AUROC": round(bin_auc, 4),
            "Binary_Normal_Spec": _kn(spec_k, int(y_norm.sum())),
            "Binary_Abn_Sens": _kn(sens_k, int((~y_norm).sum())),
            "Emphysema_OvR_AUROC": round(emph_auc, 4),
            "Fibrosis_OvR_AUROC": round(fib_auc, 4),
            **{f"Det_{k.replace('/', '_')}": v for k, v in per_cls.items()},
        })

    df_mres = pd.DataFrame(model_rows)
    df_mres.to_csv(EXT_OUT_DIR / "stage3a_ct_rate_model_results.csv", index=False)

    # Physical biomarker separation (vs Normal)
    bio_tests = [
        ("laa_950_pct", "Emphysema", "Normal"),
        ("upper_laa_950_pct", "Emphysema", "Normal"),
        ("haa_700_pct", "Fibrosis/Sequela", "Normal"),
        ("mean_wa_pct", "Airway/Bronchiectasis", "Normal"),
        ("mean_pi10_mm", "Airway/Bronchiectasis", "Normal"),
        ("mean_la_mm2", "Airway/Bronchiectasis", "Normal"),
    ]
    bio_rows = []
    for col, pos_c, neg_c in bio_tests:
        vp = df_ct.loc[df_ct["ct_rate_class"] == pos_c, col].dropna().to_numpy()
        vn = df_ct.loc[df_ct["ct_rate_class"] == neg_c, col].dropna().to_numpy()
        auc = float(roc_auc_score(np.r_[np.ones(len(vp)), np.zeros(len(vn))], np.r_[vp, vn])) if len(vp) and len(vn) else float("nan")
        pval = float(mannwhitneyu(vp, vn, alternative="two-sided").pvalue) if len(vp) and len(vn) else float("nan")
        bio_rows.append({
            "Biomarker": col,
            "Positive_Class": f"{pos_c} (n={len(vp)})",
            "Pos_Mean_SD": f"{vp.mean():.2f} ± {vp.std():.2f}",
            "Normal_Mean_SD": f"{vn.mean():.2f} ± {vn.std():.2f}",
            "Univariate_AUROC": round(auc, 4),
            "MannWhitney_p": round(pval, 4),
        })
    df_bsep = pd.DataFrame(bio_rows)
    df_bsep.to_csv(EXT_OUT_DIR / "stage3a_ct_rate_biomarker_separation.csv", index=False)

    # Vendor stability (Philips vs Siemens)
    vend_rows = []
    for vname in ["Philips", "Siemens"]:
        vm = (df_ct["vendor"] == vname).to_numpy()
        if vm.sum() < 5:
            continue
        sub_y = y_abn[vm]
        sub_score = 1.0 - p_gbdt[vm, 0]
        v_auc = float(roc_auc_score(sub_y, sub_score)) if (sub_y.any() and (sub_y == 0).any()) else float("nan")
        pred_v = np.argmax(p_gbdt[vm], axis=1)
        n_vnorm = int((sub_y == 0).sum())
        n_vabn = int((sub_y == 1).sum())
        vend_rows.append({
            "Vendor": vname,
            "N": int(vm.sum()),
            "N_Normal": n_vnorm,
            "N_Abnormal": n_vabn,
            "GBDT_Bin_AUROC": round(v_auc, 4),
            "Normal_Spec": _kn(int((pred_v[sub_y == 0] == 0).sum()), n_vnorm),
            "Abn_Sens": _kn(int((pred_v[sub_y == 1] != 0).sum()), n_vabn),
            "Mean_LAA_950": round(float(df_ct.loc[vm, "laa_950_pct"].mean()), 2),
            "Mean_HAA_700": round(float(df_ct.loc[vm, "haa_700_pct"].mean()), 2),
            "Mean_Pi10": round(float(df_ct.loc[vm, "mean_pi10_mm"].mean()), 2),
        })
    df_vend = pd.DataFrame(vend_rows)
    df_vend.to_csv(EXT_OUT_DIR / "stage3a_ct_rate_vendor_stability.csv", index=False)

    # Update status CSV & export full per-volume biomarkers
    df_ct.to_csv(EXT_OUT_DIR / "stage3a_ct_rate_75_biomarkers.csv", index=False)
    pd.DataFrame([{
        "Cohort": "CT-RATE valid_fixed (75 vols)",
        "Status": "COMPLETED",
        "N_Checked": n_ct,
        "Finite_Graphs": f"{int(df_ct['is_finite'].sum())}/{n_ct}",
    }]).to_csv(EXT_OUT_DIR / "stage3a_ct_rate_status.csv", index=False)

    print("\n--- Zero-Shot CT-RATE Model Performance ---")
    print(df_mres.to_string(index=False))
    print("\n--- Physical CT Biomarker Separation vs Normal ---")
    print(df_bsep.to_string(index=False))
    print("\n--- Scanner Vendor Stability (Philips vs Siemens) ---")
    print(df_vend.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    df_ct, graphs_ct = extract_all_75(workers=args.workers)
    run_zero_shot_eval(df_ct, graphs_ct)
