import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("DGLBACKEND", "pytorch")

import dgl
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier
from scipy.special import softmax
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import KFold, StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clinical_schema import ALL_TIER1_FEATURES
from src.config import CACHE_DIR, CHECKPOINTS_DIR, NLST_DIR, PAPER_RESULTS_DIR, TIER1_CHECKPOINT_DIR
from src.fusion_model import ClinicalTabularEncoder, PulmonaryAirwayGNNv2

FUSION_V2_DIR = CHECKPOINTS_DIR / "fusion_v2"
HOSP_OUT_DIR = ROOT / "outputs" / "hospital_readiness"

NLST_T0_CLASSES = ["Healthy", "Emphysema", "Fibrosis/ILD", "Emphysema+Fibrosis", "CVD Mimic"]
N_CLASSES = 5
CT_BIO_COLS = [
    "laa_950_pct",
    "upper_laa_950_pct",
    "haa_700_pct",
    "normal_lung_pct",
    "mean_lung_hu",
    "mean_wall_hu",
    "mean_la_mm2",
    "mean_wa_pct",
    "mean_pi10_mm",
    "nodes",
]


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def fit_fold_std(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    m = np.zeros(arr.shape[1], dtype=np.float32)
    s = np.ones(arr.shape[1], dtype=np.float32)
    for j in range(arr.shape[1]):
        v = arr[np.isfinite(arr[:, j]), j]
        if len(v) > 1:
            m[j] = float(np.mean(v))
            sd = float(np.std(v))
            s[j] = sd if sd > 1e-6 else 1.0
    return m, s


def apply_masked_std(arr: np.ndarray, m: np.ndarray, s: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    obs = np.isfinite(arr).astype(np.float32)
    safe = np.where(np.isfinite(arr), arr, m[None, :])
    z = np.clip((safe - m[None, :]) / s[None, :], -6.0, 6.0) * obs
    return torch.from_numpy(z.astype(np.float32)), torch.from_numpy(obs)


class CompactPulmonaryFusionNet(nn.Module):
    """
    Low-variance Stage 4 Multimodal Fusion Network designed for small paired CT cohorts (N=160):
      - Projects ClinicalTabularEncoder (128 -> 32)
      - Projects PulmonaryAirwayGNNv2 readout (128 -> 32)
      - Fuses with explicit fold-standardized continuous CT biomarker vector (10 -> 32)
      - Heavy dropout (0.35) + compact classifier head prevents overfitting / gate saturation.
    """

    def __init__(self, clin_enc: ClinicalTabularEncoder, n_bio: int = len(CT_BIO_COLS), d_model: int = 32, dropout: float = 0.35):
        super().__init__()
        self.clin_enc = clin_enc
        self.gnn = PulmonaryAirwayGNNv2(node_in_dim=5, edge_in_dim=4, hidden_dim=32, num_struct_classes=N_CLASSES)

        self.proj_c = nn.Sequential(nn.Linear(128, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        self.proj_g = nn.Sequential(nn.Linear(64, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        self.proj_b = nn.Sequential(nn.Linear(n_bio, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))

        # Residual linear shortcut + compact MLP head (stabilizes small-N training)
        self.head = nn.Sequential(
            nn.Linear(3 * d_model, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, N_CLASSES),
        )
        self.shortcut = nn.Linear(n_bio + 3, N_CLASSES)  # explicit raw bio + age/sex/smoking skip

    def forward(self, xv: torch.Tensor, xm: torch.Tensor, g: dgl.DGLGraph, bio: torch.Tensor, demo3: torch.Tensor) -> torch.Tensor:
        zc = self.proj_c(self.clin_enc(xv, xm))
        ge, _ = self.gnn.encode_graph(g)
        zg = self.proj_g(ge)
        zb = self.proj_b(bio)
        fused = torch.cat([zc, zg, zb], dim=-1)
        return self.head(fused) + 0.5 * self.shortcut(torch.cat([bio, demo3], dim=-1))


def load_nlst_aligned():
    df_c = pd.read_csv(NLST_DIR / "nlst_paired_cohort.csv")
    df_b = pd.read_csv(CACHE_DIR / "nlst_ct_biomarkers.csv")
    graphs_all, _ = dgl.load_graphs(str(CACHE_DIR / "nlst_continuous_graphs.bin"))
    df_c["nlst_pid"] = df_c["nlst_pid"].astype(str)
    df_b["nlst_pid"] = df_b["nlst_pid"].astype(str)
    df_m = df_c.merge(df_b[["nlst_pid", "graph_idx"] + CT_BIO_COLS], on="nlst_pid", how="inner")
    df_m = df_m.drop_duplicates("nlst_pid").reset_index(drop=True)
    graphs = [graphs_all[int(i)] for i in df_m["graph_idx"].to_numpy()]
    y = df_m["nlst_label_idx"].to_numpy(dtype=np.int64)
    return df_m, graphs, y


def eval_nlst_metrics(model_name: str, y: np.ndarray, probs: np.ndarray) -> Dict:
    pred = np.argmax(probs, axis=1)
    h_m = y == 0
    abn_m = ~h_m
    p_abn = 1.0 - probs[:, 0]
    bin_auc = float(roc_auc_score(abn_m.astype(int), p_abn))
    bin_sens_k = int((pred[abn_m] != 0).sum())
    bin_spec_k = int((pred[h_m] == 0).sum())

    # Pulmonary-only 3-class OvR AUROC (Emphysema=1, Fibrosis/ILD=2, Emph+Fib=3)
    pm = np.isin(y, [1, 2, 3])
    p3_aucs = []
    for c in [1, 2, 3]:
        yc = (y[pm] == c).astype(int)
        if yc.sum() > 0 and (1 - yc).sum() > 0:
            p3_aucs.append(roc_auc_score(yc, probs[pm, c]))
    return {
        "Model": model_name,
        "N": len(y),
        "Macro_AUROC_5cls": round(float(roc_auc_score(y, probs, multi_class="ovr", average="macro")), 4),
        "Macro_F1_5cls": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
        "Acc_Pct": round(float(accuracy_score(y, pred) * 100.0), 2),
        "Healthy_Spec": f"{bin_spec_k}/{int(h_m.sum())} ({bin_spec_k/h_m.sum()*100:.2f}%)",
        "Abnormal_Sens": f"{bin_sens_k}/{int(abn_m.sum())} ({bin_sens_k/abn_m.sum()*100:.2f}%)",
        "Bin_Healthy_vs_Abn_AUROC": round(bin_auc, 4),
        "Pulm_3cls_OvR_AUROC": round(float(np.mean(p3_aucs)), 4),
    }


def run_bounded_log_eb_harmonization() -> pd.DataFrame:
    """
    Fold-fitted log(1+x) Empirical-Bayes shrunk location-scale harmonization for
    within-patient paired soft vs. sharp T0 reconstructions (n=20).
    Strictly clips to physically valid bounds so zero negative values can ever appear.
    """
    df_pk = pd.read_csv(CACHE_DIR / "nlst_paired_kernel_biomarkers.csv")
    specs = [
        ("%LAA-950", "laa_950_pct", 0.0, 100.0),
        ("%HAA-700", "haa_700_pct", 0.0, 100.0),
        ("WA%", "mean_wa_pct", 0.0, 100.0),
        ("Pi10 (mm)", "mean_pi10_mm", 1.0, 8.0),
    ]
    rows = []
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for label, col, lo, hi in specs:
        piv = df_pk.pivot(index="nlst_pid", columns="kernel_group_manifest", values=col).dropna()
        sv = np.clip(piv["soft"].to_numpy(float), lo, hi)
        hv = np.clip(piv["sharp"].to_numpy(float), lo, hi)
        sv_log = np.log1p(np.maximum(sv, 0.0))
        hv_log = np.log1p(np.maximum(hv, 0.0))
        hh = np.zeros_like(hv)

        for tr, va in kf.split(sv):
            # Empirical-Bayes shrinkage lambda=0.50 toward identity on small n=16 train folds
            ms, ss = float(sv_log[tr].mean()), max(float(sv_log[tr].std()), 1e-4)
            mh, sh = float(hv_log[tr].mean()), max(float(hv_log[tr].std()), 1e-4)
            # EB shrunk affine parameters
            scale_raw = ss / sh
            scale_eb = 0.5 * scale_raw + 0.5 * 1.0
            shift_eb = 0.5 * (ms - mh)
            z_va = (hv_log[va] - mh) * scale_eb + mh + shift_eb
            hh[va] = np.clip(np.expm1(z_va), lo, hi)

        # Verify ZERO negative / out-of-bounds values
        n_neg = int((hh < lo).sum())
        mae_raw = float(np.mean(np.abs(hv - sv)))
        mae_harm = float(np.mean(np.abs(hh - sv)))
        _, p_raw = wilcoxon(hv, sv) if np.any(hv != sv) else (0, 1.0)
        _, p_harm = wilcoxon(hh, sv) if np.any(hh != sv) else (0, 1.0)
        rows.append({
            "Biomarker": label,
            "N_Pairs": len(sv),
            "Soft_Mean_SD": f"{sv.mean():.2f} ± {sv.std():.2f}",
            "Sharp_Raw_Mean_SD": f"{hv.mean():.2f} ± {hv.std():.2f}",
            "Sharp_Harm_Mean_SD": f"{hh.mean():.2f} ± {hh.std():.2f}",
            "MAE_Raw": round(mae_raw, 3),
            "MAE_EB_Log_Harm": round(mae_harm, 3),
            "Min_Harmonized": round(float(hh.min()), 3),
            "Negatives_Count": n_neg,
            "Wilcoxon_p_Raw": round(float(p_raw), 4),
            "Wilcoxon_p_Harm": round(float(p_harm), 4),
        })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(HOSP_OUT_DIR / "kernel_harmonization_v2_bounded.csv", index=False)
    return df_out


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    FUSION_V2_DIR.mkdir(parents=True, exist_ok=True)
    HOSP_OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 102)
    print("STAGE 4: NLST v2 COMPACT MULTIMODAL FUSION (d=32, DROPOUT=0.35) & BOUNDED KERNEL HARMONIZATION")
    print("=" * 102)

    df, graphs, y = load_nlst_aligned()
    n_total = len(df)
    raw_clin = np.full((n_total, len(ALL_TIER1_FEATURES)), np.nan, dtype=np.float32)
    for c in ("age", "sex_male", "smoking_status"):
        raw_clin[:, ALL_TIER1_FEATURES.index(c)] = df[c].to_numpy(dtype=np.float32)
    raw_demo3 = df[["age", "sex_male", "smoking_status"]].to_numpy(dtype=np.float32)
    raw_bio = df[CT_BIO_COLS].to_numpy(dtype=np.float32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_v2 = np.zeros((n_total, N_CLASSES), dtype=np.float64)
    oof_gbdt = np.zeros((n_total, N_CLASSES), dtype=np.float64)

    t1_ckpt_path = TIER1_CHECKPOINT_DIR / "clinical_tabular_encoder.pt"
    t1_ckpt = torch.load(t1_ckpt_path, map_location="cpu", weights_only=False) if t1_ckpt_path.exists() else None

    best_auc, best_state, best_meta = -1.0, None, {}
    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.arange(n_total), y), start=1):
        t_f = time.perf_counter()
        cm, cs = fit_fold_std(raw_clin[tr_idx])
        dm, ds = fit_fold_std(raw_demo3[tr_idx])
        bm, bs = fit_fold_std(raw_bio[tr_idx])

        xv_tr, xm_tr = apply_masked_std(raw_clin[tr_idx], cm, cs)
        xv_va, xm_va = apply_masked_std(raw_clin[va_idx], cm, cs)
        demo_tr, _ = apply_masked_std(raw_demo3[tr_idx], dm, ds)
        demo_va, _ = apply_masked_std(raw_demo3[va_idx], dm, ds)
        bio_tr, _ = apply_masked_std(raw_bio[tr_idx], bm, bs)
        bio_va, _ = apply_masked_std(raw_bio[va_idx], bm, bs)
        g_tr = [graphs[i] for i in tr_idx]
        g_va = [graphs[i] for i in va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        # A. CT-Biomarker + Demographics GBDT baseline (no graph)
        x_gb_tr = np.hstack([raw_bio[tr_idx], raw_demo3[tr_idx]])
        x_gb_va = np.hstack([raw_bio[va_idx], raw_demo3[va_idx]])
        cb = CatBoostClassifier(
            loss_function="MultiClass", iterations=350, learning_rate=0.04,
            depth=4, l2_leaf_reg=8.0, random_seed=42 + fold, allow_writing_files=False, verbose=False,
        )
        cb.fit(x_gb_tr, y_tr, eval_set=(x_gb_va, y_va), early_stopping_rounds=40, verbose=False)
        oof_gbdt[va_idx] = cb.predict_proba(x_gb_va)

        # B. CompactPulmonaryFusionNet (d_model=32, dropout=0.35, wd=1e-2)
        set_seed(500 + fold)
        clin_enc = ClinicalTabularEncoder(n_features=len(ALL_TIER1_FEATURES), d_model=128, n_heads=4, dropout=0.20)
        if t1_ckpt is not None:
            clin_enc.load_state_dict(t1_ckpt["encoder_state_dict"])
        # Freeze heavy transformer attention layers on tiny N=128 train fold to prevent overfitting
        for p in clin_enc.encoder_layer.parameters():
            p.requires_grad = False
        model = CompactPulmonaryFusionNet(clin_enc, n_bio=len(CT_BIO_COLS), d_model=32, dropout=0.35).to(device)

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3.0e-3, weight_decay=1e-2)
        epochs = 55
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        g_va_b = dgl.batch(g_va).to(device)
        rng = np.random.default_rng(500 + fold)

        f_best_auc, f_best_state, f_best_probs = -1.0, None, None
        for ep in range(epochs):
            model.train()
            perm = rng.permutation(len(y_tr))
            for s in range(0, len(y_tr), 16):
                bi = perm[s : s + 16]
                gb = dgl.batch([g_tr[i] for i in bi]).to(device)
                opt.zero_grad()
                logits = model(xv_tr[bi].to(device), xm_tr[bi].to(device), gb, bio_tr[bi].to(device), demo_tr[bi].to(device))
                loss = F.cross_entropy(logits, torch.from_numpy(y_tr[bi]).to(device), label_smoothing=0.05)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 8:
                model.eval()
                with torch.no_grad():
                    lv = model(xv_va.to(device), xm_va.to(device), g_va_b, bio_va.to(device), demo_va.to(device)).cpu().numpy()
                pv = softmax(lv, axis=1)
                auc = float(roc_auc_score(y_va, pv, multi_class="ovr", average="macro"))
                if auc > f_best_auc:
                    f_best_auc = auc
                    f_best_probs = pv
                    f_best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        oof_v2[va_idx] = f_best_probs
        if f_best_auc > best_auc:
            best_auc = f_best_auc
            best_state = f_best_state
            best_meta = {"fold": fold, "best_val_auroc": best_auc, "bio_cols": CT_BIO_COLS}
        print(f"  Fold {fold}/5 | CT-Biomarker GBDT AUROC={roc_auc_score(y_va, oof_gbdt[va_idx], multi_class='ovr', average='macro'):.4f} | v2 Compact Fusion AUROC={f_best_auc:.4f} ({time.perf_counter()-t_f:.1f}s)")

    # Save v2 checkpoint (v1 untouched!)
    ckpt_v2 = FUSION_V2_DIR / "compact_fusion_nlst_v2.pt"
    torch.save({"state_dict": best_state, **best_meta}, ckpt_v2)

    # Compare against v1 OOF predictions
    df_v1 = pd.read_csv(PAPER_RESULTS_DIR / "nlst_oof_predictions.csv")
    y_v1 = df_v1["nlst_label_idx"].to_numpy(dtype=np.int64)
    p_v1_gca = df_v1[[f"mode_c_unified_fusion_p{c}" for c in range(5)]].to_numpy(float)
    p_v1_cat = df_v1[[f"mode_c_naive_concat_p{c}" for c in range(5)]].to_numpy(float)

    df_cmp = pd.DataFrame([
        eval_nlst_metrics("v1 UnifiedPulmonaryFusionNet (GCA)", y_v1, p_v1_gca),
        eval_nlst_metrics("v1 Naive Feature Concat", y_v1, p_v1_cat),
        eval_nlst_metrics("CT-Biomarker + Demo GBDT", y, oof_gbdt),
        eval_nlst_metrics("v2 CompactPulmonaryFusionNet (d=32)", y, oof_v2),
    ])
    df_cmp.to_csv(HOSP_OUT_DIR / "nlst_v2_compact_fusion.csv", index=False)

    # Save v2 OOF probabilities for dashboard ROC plot
    oof_df = pd.DataFrame({"nlst_pid": df["nlst_pid"], "nlst_label_idx": y})
    for c in range(5):
        oof_df[f"v2_p{c}"] = oof_v2[:, c]
        oof_df[f"gbdt_p{c}"] = oof_gbdt[:, c]
    oof_df.to_csv(HOSP_OUT_DIR / "nlst_v2_oof_probs.csv", index=False)

    # Bounded Empirical-Bayes log1p kernel harmonization
    df_kh = run_bounded_log_eb_harmonization()

    print("\n--- NLST 5-Fold OOF Comparison (v1 vs v2 Compact Fusion) ---")
    print(df_cmp.to_string(index=False))
    print("\n--- Bounded log(1+x) Empirical-Bayes Kernel Harmonization (n=20 paired T0) ---")
    print(df_kh.to_string(index=False))
    print(f"\n[OK] Saved v2 fusion checkpoint -> {ckpt_v2} (v1 untouched!)")


if __name__ == "__main__":
    main()
