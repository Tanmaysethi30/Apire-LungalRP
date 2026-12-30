import sys
import time
from pathlib import Path
from typing import Dict, Tuple
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, average_precision_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clinical_schema import ALL_TIER1_FEATURES, AVAILABILITY_REGIMES, TIER1_CLASSES
from src.datasets_clinical import load_or_build_nhanes_tier1
from src.tier1_triage import Tier1ClinicalTriageEngine, apply_availability_mask
from src.calibration_conformal import compute_calibration_audit
from src.fusion_model import ClinicalTabularEncoder

try:
    from src.config import TIER1_CHECKPOINT_DIR, REPORTS_DIR
except ImportError:
    TIER1_CHECKPOINT_DIR = ROOT / "checkpoints" / "tier1"
    REPORTS_DIR = ROOT / "outputs" / "reports"

REGIMES = ["A", "A+CBC", "A+B", "A+B+C"]


def fit_nan_standardizer(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Fits leak-free per-feature mean/std strictly on training data (ignoring NaN)."""
    arr = df[ALL_TIER1_FEATURES].to_numpy(dtype=np.float32)
    means = np.zeros(arr.shape[1], dtype=np.float32)
    stds = np.ones(arr.shape[1], dtype=np.float32)
    for j in range(arr.shape[1]):
        valid = arr[~np.isnan(arr[:, j]), j]
        if len(valid) > 1:
            m = float(np.mean(valid))
            s = float(np.std(valid))
            means[j] = m
            stds[j] = s if s > 1e-6 else 1.0
    return means, stds


def df_to_masked_tensors(
    df: pd.DataFrame,
    means: np.ndarray,
    stds: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Converts clinical DataFrame into standardized (x_vals, x_mask) tensors with no NaNs."""
    raw = df[ALL_TIER1_FEATURES].to_numpy(dtype=np.float32)
    obs = (~np.isnan(raw)).astype(np.float32)
    safe_raw = np.where(np.isnan(raw), means[None, :], raw)
    normed = np.clip((safe_raw - means[None, :]) / stds[None, :], -8.0, 8.0) * obs
    return torch.from_numpy(normed.astype(np.float32)), torch.from_numpy(obs)


def build_regime_mask_tensor() -> torch.Tensor:
    """Returns [4, F] binary tensor indicating features allowed in each availability regime."""
    mat = np.zeros((len(REGIMES), len(ALL_TIER1_FEATURES)), dtype=np.float32)
    for r_idx, reg in enumerate(REGIMES):
        allowed = set(AVAILABILITY_REGIMES[reg])
        for f_idx, fname in enumerate(ALL_TIER1_FEATURES):
            if fname in allowed:
                mat[r_idx, f_idx] = 1.0
    return torch.from_numpy(mat)


def precompute_teacher_probs(
    engine: Tier1ClinicalTriageEngine,
    gate,
    df: pd.DataFrame,
) -> torch.Tensor:
    """Computes calibrated GBDT teacher probabilities [4, N, 5] across all 4 regimes."""
    probs_list = []
    for reg in REGIMES:
        x_reg = apply_availability_mask(df, regime=reg)
        raw_p = engine.predict_raw_proba(x_reg)
        cal_p = gate.calibrate(reg, raw_p)
        probs_list.append(cal_p.astype(np.float32))
    return torch.from_numpy(np.stack(probs_list, axis=0))  # [4, N, 5]


@torch.no_grad()
def predict_neural_probs(
    encoder: ClinicalTabularEncoder,
    head: nn.Module,
    x_vals: torch.Tensor,
    x_mask: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    encoder.eval()
    head.eval()
    preds = []
    for start in range(0, len(x_vals), batch_size):
        xv = x_vals[start : start + batch_size].to(device)
        xm = x_mask[start : start + batch_size].to(device)
        z = encoder(xv, xm)
        p = F.softmax(head(z), dim=-1).cpu().numpy()
        preds.append(p)
    return np.concatenate(preds, axis=0)


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    TIER1_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 104)
    print("LUNGALRP PHASE 4A: DISTILLED NEURAL TIER 1 ENCODER (ClinicalTabularEncoder, d=128)")
    print("=" * 104)

    # 1. Exact same strict temporal split as scripts/train_tier1.py
    df = load_or_build_nhanes_tier1()
    df_dev = df[df["cycle"].isin(["2007-2008", "2009-2010"])].copy().reset_index(drop=True)
    df_test = df[df["cycle"] == "2011-2012"].copy().reset_index(drop=True)

    df_train, df_cal = train_test_split(
        df_dev, test_size=0.25, random_state=42, stratify=df_dev["label_idx"]
    )
    df_train = df_train.reset_index(drop=True)
    df_cal = df_cal.reset_index(drop=True)

    y_train = df_train["label_idx"].to_numpy(dtype=np.int64)
    y_cal = df_cal["label_idx"].to_numpy(dtype=np.int64)
    y_test = df_test["label_idx"].to_numpy(dtype=np.int64)

    # 2. Load saved calibrated GBDT teacher
    engine = Tier1ClinicalTriageEngine.load(TIER1_CHECKPOINT_DIR / "tier1_ensemble.joblib")
    gate = joblib.load(TIER1_CHECKPOINT_DIR / "tier1_conformal_gate.joblib")

    print("[*] Computing regime-matched calibrated GBDT teacher targets (A, A+CBC, A+B, A+B+C)...")
    teacher_train = precompute_teacher_probs(engine, gate, df_train)  # [4, N_tr, 5]
    means, stds = fit_nan_standardizer(df_train)

    x_tr_vals, x_tr_obs = df_to_masked_tensors(df_train, means, stds)
    x_cal_vals, x_cal_obs = df_to_masked_tensors(df_cal, means, stds)
    x_te_vals, x_te_obs = df_to_masked_tensors(df_test, means, stds)
    regime_masks = build_regime_mask_tensor()  # [4, F]

    # Protected indices (age, sex_male) exempt from random intra-tier dropout
    protected_idx = [ALL_TIER1_FEATURES.index("age"), ALL_TIER1_FEATURES.index("sex_male")]

    # Mild inverse-sqrt class weights for CE term
    counts = np.bincount(y_train, minlength=len(TIER1_CLASSES)).astype(np.float32)
    cls_w = (len(y_train) / (len(TIER1_CLASSES) * np.maximum(counts, 1.0))) ** 0.30
    cls_w = torch.from_numpy((cls_w / np.mean(cls_w)).astype(np.float32)).to(device)

    # 3. Initialize ClinicalTabularEncoder + 5-class head (directly compatible with UnifiedPulmonaryFusionNet)
    encoder = ClinicalTabularEncoder(n_features=len(ALL_TIER1_FEATURES), d_model=128, n_heads=4, dropout=0.15).to(device)
    head = nn.Linear(128, len(TIER1_CLASSES)).to(device)

    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(head.parameters()),
        lr=2.5e-3,
        weight_decay=1e-2,
    )
    epochs = 28
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    train_ds = TensorDataset(
        torch.arange(len(df_train), dtype=torch.long),
        x_tr_vals,
        x_tr_obs,
        torch.from_numpy(y_train),
    )
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)

    kd_temp = 2.0
    best_cal_auc = -1.0
    best_state: Dict[str, dict] = {}
    t_start = time.perf_counter()

    print(f"[*] Training ClinicalTabularEncoder ({sum(p.numel() for p in encoder.parameters()):,} params) on {device} for {epochs} epochs...\n")

    for epoch in range(1, epochs + 1):
        encoder.train()
        head.train()
        running_loss = 0.0
        n_batches = 0

        for idx_b, xv_b, xo_b, y_b in train_loader:
            B = idx_b.size(0)
            # Sample availability regime uniformly per patient in batch
            r_idx = torch.randint(0, len(REGIMES), (B,))
            rm = regime_masks[r_idx]  # [B, F]
            mask = xo_b * rm

            # Light intra-tier dropout (6%) on non-protected features
            drop = (torch.rand_like(mask) > 0.06).float()
            drop[:, protected_idx] = 1.0
            mask = mask * drop
            xv_masked = xv_b * mask

            t_probs = teacher_train[r_idx, idx_b]  # [B, 5]

            xv_masked = xv_masked.to(device)
            mask = mask.to(device)
            y_b = y_b.to(device)
            t_probs = t_probs.to(device)

            optimizer.zero_grad()
            z = encoder(xv_masked, mask)
            logits = head(z)

            loss_ce = F.cross_entropy(logits, y_b, weight=cls_w)
            t_soft = F.softmax(torch.log(t_probs.clamp(min=1e-6)) / kd_temp, dim=-1)
            s_log_soft = F.log_softmax(logits / kd_temp, dim=-1)
            loss_kd = F.kl_div(s_log_soft, t_soft, reduction="batchmean") * (kd_temp ** 2)

            loss = 0.45 * loss_ce + 0.55 * loss_kd
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(head.parameters()), 2.0)
            optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        # Evaluate mean Macro AUROC across all 4 regimes on df_cal
        if epoch == 1 or epoch % 4 == 0 or epoch == epochs:
            cal_aucs = []
            for r_i in range(len(REGIMES)):
                cm = x_cal_obs * regime_masks[r_i].unsqueeze(0)
                p_cal = predict_neural_probs(encoder, head, x_cal_vals * cm, cm, device)
                cal_aucs.append(roc_auc_score(y_cal, p_cal, multi_class="ovr", average="macro"))
            mean_cal_auc = float(np.mean(cal_aucs))
            if mean_cal_auc > best_cal_auc:
                best_cal_auc = mean_cal_auc
                best_state = {
                    "encoder": {k: v.cpu().clone() for k, v in encoder.state_dict().items()},
                    "head": {k: v.cpu().clone() for k, v in head.state_dict().items()},
                }
            elapsed = time.perf_counter() - t_start
            print(
                f"  Epoch {epoch:02d}/{epochs} | Loss: {running_loss/n_batches:.4f} | "
                f"Cal Macro-AUROC [A: {cal_aucs[0]:.4f}, A+B: {cal_aucs[2]:.4f}, A+B+C: {cal_aucs[3]:.4f}] | "
                f"Mean: {mean_cal_auc:.4f} ({elapsed:.1f}s)"
            )

    # Restore best calibration checkpoint
    encoder.load_state_dict(best_state["encoder"])
    head.load_state_dict(best_state["head"])

    # 4. Locked External Temporal Benchmark: Neural Encoder vs. GBDT Ensemble (NHANES 2011-2012, N=4,001)
    print("\n" + "=" * 104)
    print("LOCKED EXTERNAL TEMPORAL BENCHMARK (NHANES 2011-2012, N = 4,001): NEURAL ENCODER vs. GBDT ENSEMBLE")
    print("=" * 104)

    rows = []
    for r_i, reg in enumerate(REGIMES):
        # GBDT calibrated probs
        x_te_reg_df = apply_availability_mask(df_test, regime=reg)
        p_gbdt = gate.calibrate(reg, engine.predict_raw_proba(x_te_reg_df))

        # Neural encoder probs
        tm = x_te_obs * regime_masks[r_i].unsqueeze(0)
        p_nn = predict_neural_probs(encoder, head, x_te_vals * tm, tm, device)

        # Soft Hybrid (0.7 GBDT + 0.3 Neural)
        p_hyb = 0.70 * p_gbdt + 0.30 * p_nn

        y_oh = np.eye(len(TIER1_CLASSES))[y_test]
        for model_label, probs in [("GBDT_Calibrated", p_gbdt), ("Neural_Distilled", p_nn), ("Hybrid_70_30", p_hyb)]:
            y_pred = np.argmax(probs, axis=1)
            auc = roc_auc_score(y_test, probs, multi_class="ovr", average="macro")
            auprc = average_precision_score(y_oh, probs, average="macro")
            f1 = f1_score(y_test, y_pred, average="macro")
            acc = accuracy_score(y_test, y_pred) * 100.0
            cal_m = compute_calibration_audit(y_test, probs)
            rows.append({
                "Regime": reg,
                "Model": model_label,
                "Macro_AUROC": round(auc, 4),
                "Macro_AUPRC": round(auprc, 4),
                "Macro_F1": round(f1, 4),
                "Accuracy_Pct": round(acc, 2),
                "LogLoss": cal_m["log_loss"],
                "Classwise_ACE": cal_m["classwise_ace"],
            })

    df_bench = pd.DataFrame(rows)
    bench_csv = REPORTS_DIR / "tier1_neural_vs_gbdt_benchmark.csv"
    df_bench.to_csv(bench_csv, index=False)
    print(df_bench.to_string(index=False))

    # 5. Save ClinicalTabularEncoder checkpoint (ready to plug into UnifiedPulmonaryFusionNet)
    ckpt_path = TIER1_CHECKPOINT_DIR / "clinical_tabular_encoder.pt"
    torch.save(
        {
            "encoder_state_dict": best_state["encoder"],
            "head_state_dict": best_state["head"],
            "feature_names": ALL_TIER1_FEATURES,
            "means": means,
            "stds": stds,
            "d_model": 128,
            "n_classes": len(TIER1_CLASSES),
            "best_cal_mean_auroc": best_cal_auc,
        },
        ckpt_path,
    )

    # 6. Zero-Shot OSIC IPF Restrictive-Mimic Check (verifies learned [MASK] tokens with FEV1=NaN)
    osic_csv = ROOT / "data" / "osic" / "train.csv"
    if osic_csv.exists():
        df_osic = pd.read_csv(osic_csv)
        df_osic["abs_week"] = df_osic["Weeks"].abs()
        base = df_osic.sort_values("abs_week").groupby("Patient", as_index=False).first()
        x_osic = pd.DataFrame(np.nan, index=range(len(base)), columns=ALL_TIER1_FEATURES, dtype=np.float64)
        x_osic["age"] = base["Age"].astype(float).to_numpy()
        x_osic["sex_male"] = (base["Sex"].str.strip().str.lower() == "male").astype(float).to_numpy()
        smoke_map = {"never smoked": 0.0, "ex-smoker": 1.0, "currently smokes": 2.0}
        x_osic["smoking_status"] = base["SmokingStatus"].str.strip().str.lower().map(smoke_map).to_numpy()
        x_osic["pre_fvc_l"] = (base["FVC"].astype(float) / 1000.0).to_numpy()
        x_osic["pre_fvc_pct_pred"] = base["Percent"].astype(float).to_numpy()

        xo_v, xo_m = df_to_masked_tensors(x_osic, means, stds)
        p_osic_nn = predict_neural_probs(encoder, head, xo_v, xo_m, device)
        pred_osic = np.argmax(p_osic_nn, axis=1)
        impaired = (base["Percent"] < 80.0).to_numpy()
        mimic_acc_imp = float(np.mean(pred_osic[impaired] == 4) * 100.0)
        copd_fp_all = float(np.mean(pred_osic == 1) * 100.0)
        print("\n--- Zero-Shot OSIC IPF [MASK]-Token Safety Check (FEV1=NaN) ---")
        print(f"  * Impaired IPF (FVC < 80%, n={impaired.sum()}) -> Neural Top-1 'Non-Obstructive Mimic': {mimic_acc_imp:.2f}%")
        print(f"  * Full IPF Cohort (N={len(base)}) -> False-Positive COPD Misclassification Rate       : {copd_fp_all:.2f}%")

    print(f"\n[*] Saved Pretrained ClinicalTabularEncoder -> {ckpt_path}")
    print(f"[*] Saved Head-to-Head Benchmark CSV        -> {bench_csv}")
    print("=" * 104)


if __name__ == "__main__":
    main()