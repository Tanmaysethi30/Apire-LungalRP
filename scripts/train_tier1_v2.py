import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("DGLBACKEND", "pytorch")

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier
import lightgbm as lgb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration_conformal import (
    MaskConditionalConformalGate,
    compute_calibration_audit,
    decision_curve_analysis,
)
from src.clinical_schema import (
    ALL_TIER1_FEATURES,
    TIER1_CLASSES,
    evaluate_ct_red_flags,
)
from src.config import CHECKPOINTS_DIR, TIER1_CHECKPOINT_DIR
from src.datasets_clinical import load_or_build_nhanes_tier1
from src.fusion_model import ClinicalTabularEncoder
from src.tier1_triage import Tier1ClinicalTriageEngine, apply_availability_mask
from src.tier1_v2_features import (
    ALL_TIER1_V2_FEATURES,
    V2_AVAILABILITY_REGIMES,
    apply_v2_availability_mask,
)

V2_CKPT_DIR = CHECKPOINTS_DIR / "tier1_v2"
HOSP_OUT_DIR = ROOT / "outputs" / "hospital_readiness"
REGIMES = ["A", "A+CBC", "A+B", "A+B+C"]


def _compute_class_weights(y: np.ndarray, power: float = 0.42) -> np.ndarray:
    counts = np.bincount(y, minlength=len(TIER1_CLASSES)).astype(np.float64)
    cls_w = (len(y) / (len(TIER1_CLASSES) * np.maximum(counts, 1.0))) ** power
    cls_w = cls_w / np.mean(cls_w)
    return cls_w[y]


def build_v2_augmented(df: pd.DataFrame, y: np.ndarray, seed: int = 42) -> Tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for reg in REGIMES:
        dp = 0.08 if reg != "A" else 0.05
        xs.append(apply_v2_availability_mask(df, regime=reg, intra_drop_prob=dp, rng=rng))
        ys.append(y.copy())
    X_aug = pd.concat(xs, axis=0, ignore_index=True)
    y_aug = np.concatenate(ys, axis=0)
    perm = rng.permutation(len(y_aug))
    return X_aug.iloc[perm].reset_index(drop=True), y_aug[perm]


class Tier1V2GBDTEnsemble:
    """Upgraded Tier 1 v2 CatBoost + LightGBM ensemble trained on 53 raw+interaction features."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.feature_names = list(ALL_TIER1_V2_FEATURES)
        self.active_features: List[str] = []
        self.catboost_model: Optional[CatBoostClassifier] = None
        self.lgb_model: Optional[lgb.LGBMClassifier] = None

    def fit(self, df_train: pd.DataFrame, y_train: np.ndarray, df_val: pd.DataFrame, y_val: np.ndarray):
        X_aug, y_aug = build_v2_augmented(df_train, y_train, seed=self.random_state)
        w_aug = _compute_class_weights(y_aug, power=0.42)
        self.active_features = [c for c in self.feature_names if X_aug[c].notna().any()]
        X_tr = X_aug[self.active_features]

        X_v_aug, y_v_aug = build_v2_augmented(df_val, y_val, seed=self.random_state + 1)
        X_v = X_v_aug[self.active_features]

        self.catboost_model = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            iterations=1100,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=self.random_state,
            allow_writing_files=False,
            verbose=False,
            thread_count=-1,
        )
        self.catboost_model.fit(
            X_tr, y_aug, sample_weight=w_aug, eval_set=(X_v, y_v_aug),
            early_stopping_rounds=65, verbose=False,
        )

        self.lgb_model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=len(TIER1_CLASSES),
            n_estimators=1100,
            learning_rate=0.035,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=3.5,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.lgb_model.fit(
                X_tr, y_aug, sample_weight=w_aug,
                eval_set=[(X_v, y_v_aug)],
                callbacks=[lgb.early_stopping(stopping_rounds=65, verbose=False)],
            )
        return self

    def predict_raw_proba(self, df_v2: pd.DataFrame) -> np.ndarray:
        X = df_v2[self.active_features]
        p = 0.5 * self.catboost_model.predict_proba(X) + 0.5 * self.lgb_model.predict_proba(X)
        return np.clip(p, 1e-7, 1.0)


def fit_nan_std(df: pd.DataFrame, cols: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    arr = df[cols].to_numpy(dtype=np.float32)
    means = np.zeros(arr.shape[1], dtype=np.float32)
    stds = np.ones(arr.shape[1], dtype=np.float32)
    for j in range(arr.shape[1]):
        v = arr[~np.isnan(arr[:, j]), j]
        if len(v) > 1:
            means[j] = float(np.mean(v))
            s = float(np.std(v))
            stds[j] = s if s > 1e-6 else 1.0
    return means, stds


def df_to_masked_v2(df: pd.DataFrame, cols: List[str], means: np.ndarray, stds: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    raw = df[cols].to_numpy(dtype=np.float32)
    obs = (~np.isnan(raw)).astype(np.float32)
    safe = np.where(np.isnan(raw), means[None, :], raw)
    z = np.clip((safe - means[None, :]) / stds[None, :], -8.0, 8.0) * obs
    return torch.from_numpy(z.astype(np.float32)), torch.from_numpy(obs)


@torch.no_grad()
def predict_nn(enc: ClinicalTabularEncoder, head: nn.Module, xv: torch.Tensor, xm: torch.Tensor, device: torch.device) -> np.ndarray:
    enc.eval(); head.eval()
    out = []
    for s in range(0, len(xv), 256):
        z = enc(xv[s : s + 256].to(device), xm[s : s + 256].to(device))
        p = F.softmax(head(z), dim=-1).cpu().numpy().astype(np.float64)
        out.append(p)
    arr = np.concatenate(out, axis=0)
    return arr / np.sum(arr, axis=1, keepdims=True)


def eval_summary(tag: str, y: np.ndarray, probs: np.ndarray, routes: pd.DataFrame) -> Dict:
    y_oh = np.eye(len(TIER1_CLASSES))[y]
    pred = np.argmax(probs, axis=1)
    h_m = y == 0
    a_m = y == 2
    aco_m = y == 3
    f1_per_cls = f1_score(y, pred, average=None, labels=list(range(5)), zero_division=0)
    return {
        "Version": tag,
        "Macro_AUROC": round(float(roc_auc_score(y, probs, multi_class="ovr", average="macro")), 4),
        "Macro_AUPRC": round(float(average_precision_score(y_oh, probs, average="macro")), 4),
        "Macro_F1": round(float(f1_score(y, pred, average="macro")), 4),
        "Asthma_Recall": f"{int((pred[a_m]==2).sum())}/{int(a_m.sum())} ({(pred[a_m]==2).mean()*100:.2f}%)",
        "Asthma_F1": round(float(f1_per_cls[2]), 4),
        "ACO_Recall": f"{int((pred[aco_m]==3).sum())}/{int(aco_m.sum())} ({(pred[aco_m]==3).mean()*100:.2f}%)",
        "ACO_F1": round(float(f1_per_cls[3]), 4),
        "Healthy_Spec": f"{int((pred[h_m]==0).sum())}/{int(h_m.sum())} ({(pred[h_m]==0).mean()*100:.2f}%)",
        "Healthy_FPR": f"{int((pred[h_m]!=0).sum())}/{int(h_m.sum())} ({(pred[h_m]!=0).mean()*100:.2f}%)",
        "Mean_Set_Width": round(float(routes["set_size"].mean()), 2),
        "Acc_Pct": round(float(accuracy_score(y, pred) * 100.0), 2),
    }


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    V2_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    HOSP_OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 104)
    print("STAGE 1: TIER 1 v2 CLINICAL FEATURE ENGINEERING, TRAINING & CALIBRATION (NHANES 2007-2010 ONLY)")
    print("=" * 104)

    df = load_or_build_nhanes_tier1()
    df_dev = df[df["cycle"].isin(["2007-2008", "2009-2010"])].copy().reset_index(drop=True)
    df_test = df[df["cycle"] == "2011-2012"].copy().reset_index(drop=True)
    df_train, df_cal = train_test_split(df_dev, test_size=0.25, random_state=42, stratify=df_dev["label_idx"])
    df_train, df_cal = df_train.reset_index(drop=True), df_cal.reset_index(drop=True)

    y_train = df_train["label_idx"].to_numpy(dtype=np.int64)
    y_cal = df_cal["label_idx"].to_numpy(dtype=np.int64)
    y_test = df_test["label_idx"].to_numpy(dtype=np.int64)

    train_priors = np.bincount(y_train, minlength=len(TIER1_CLASSES)).astype(np.float64) / float(len(y_train))
    print(f"[*] Proper Train (2007-2010, 75%): n={len(df_train):,d} | Cal (25%): n={len(df_cal):,d} | Locked Test (2011-2012): n={len(df_test):,d}")
    print(f"[*] Training priors: {dict(zip(TIER1_CLASSES, np.round(train_priors, 4)))}")
    print(f"[*] Tier 1 v2 features: {len(ALL_TIER1_V2_FEATURES)} ({len(ALL_TIER1_FEATURES)} raw + 7 physiological interactions)\n")

    # 1. Train v2 GBDT Ensemble
    t0 = time.perf_counter()
    print("[*] Training Tier 1 v2 CatBoost + LightGBM Ensemble...")
    v2_engine = Tier1V2GBDTEnsemble(random_state=42).fit(df_train, y_train, df_cal, y_cal)
    joblib.dump(v2_engine, V2_CKPT_DIR / "tier1_v2_ensemble.joblib")
    print(f"    [OK] GBDT v2 trained in {time.perf_counter() - t0:.1f}s -> {V2_CKPT_DIR / 'tier1_v2_ensemble.joblib'}")

    # 2. Fit per-regime Vector Calibration + Mondrian RAPS strictly on df_cal
    v2_gate = MaskConditionalConformalGate(raps_lambda=0.05, raps_k_reg=1, tau_min_conf=0.70)
    teacher_train_list = []
    for reg in REGIMES:
        x_cal_r = apply_v2_availability_mask(df_cal, reg)
        v2_gate.fit_regime(reg, v2_engine.predict_raw_proba(x_cal_r), y_cal)
        x_tr_r = apply_v2_availability_mask(df_train, reg)
        teacher_train_list.append(v2_gate.calibrate(reg, v2_engine.predict_raw_proba(x_tr_r)).astype(np.float32))
    teacher_train = torch.from_numpy(np.stack(teacher_train_list, axis=0))  # [4, N_tr, 5]
    joblib.dump({"gate": v2_gate, "train_priors": train_priors}, V2_CKPT_DIR / "tier1_v2_conformal_gate.joblib")

    # 3. Train distilled ClinicalTabularEncoder_v2 on 53 features
    df_tr_v2 = apply_v2_availability_mask(df_train, "A+B+C")
    df_cal_v2 = apply_v2_availability_mask(df_cal, "A+B+C")
    means_v2, stds_v2 = fit_nan_std(df_tr_v2, ALL_TIER1_V2_FEATURES)

    # Precompute masked tensors for all 4 regimes to ensure derived features match exact availability
    tr_v_reg, tr_m_reg, cal_v_reg, cal_m_reg = [], [], [], []
    for reg in REGIMES:
        xr = apply_v2_availability_mask(df_train, reg)
        vr, mr = df_to_masked_v2(xr, ALL_TIER1_V2_FEATURES, means_v2, stds_v2)
        tr_v_reg.append(vr); tr_m_reg.append(mr)
        xc = apply_v2_availability_mask(df_cal, reg)
        vc, mc = df_to_masked_v2(xc, ALL_TIER1_V2_FEATURES, means_v2, stds_v2)
        cal_v_reg.append(vc); cal_m_reg.append(mc)
    tr_v_all = torch.stack(tr_v_reg, dim=0)   # [4, N_tr, F]
    tr_m_all = torch.stack(tr_m_reg, dim=0)

    enc_v2 = ClinicalTabularEncoder(n_features=len(ALL_TIER1_V2_FEATURES), d_model=128, n_heads=4, dropout=0.15).to(device)
    head_v2 = nn.Linear(128, len(TIER1_CLASSES)).to(device)
    opt = torch.optim.AdamW(list(enc_v2.parameters()) + list(head_v2.parameters()), lr=2.2e-3, weight_decay=1e-2)
    epochs = 28
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    cls_counts = np.bincount(y_train, minlength=len(TIER1_CLASSES)).astype(np.float32)
    cls_w = (len(y_train) / (len(TIER1_CLASSES) * np.maximum(cls_counts, 1.0))) ** 0.35
    cls_w = torch.from_numpy((cls_w / np.mean(cls_w)).astype(np.float32)).to(device)

    loader = DataLoader(TensorDataset(torch.arange(len(df_train)), torch.from_numpy(y_train)), batch_size=128, shuffle=True)
    best_cal_auc, best_state = -1.0, None
    t_nn = time.perf_counter()
    print(f"[*] Training distilled ClinicalTabularEncoder_v2 ({sum(p.numel() for p in enc_v2.parameters()):,} params)...")
    for ep in range(1, epochs + 1):
        enc_v2.train(); head_v2.train()
        for idx_b, y_b in loader:
            r_idx = torch.randint(0, len(REGIMES), (len(idx_b),))
            xv = tr_v_all[r_idx, idx_b].to(device)
            xm = tr_m_all[r_idx, idx_b].to(device)
            tp = teacher_train[r_idx, idx_b].to(device)
            y_b = y_b.to(device)

            opt.zero_grad()
            logits = head_v2(enc_v2(xv, xm))
            loss_ce = F.cross_entropy(logits, y_b, weight=cls_w)
            t_soft = F.softmax(torch.log(tp.clamp(min=1e-6)) / 2.0, dim=-1)
            loss_kd = F.kl_div(F.log_softmax(logits / 2.0, dim=-1), t_soft, reduction="batchmean") * 4.0
            (0.45 * loss_ce + 0.55 * loss_kd).backward()
            torch.nn.utils.clip_grad_norm_(list(enc_v2.parameters()) + list(head_v2.parameters()), 2.0)
            opt.step()
        sched.step()

        if ep == 1 or ep % 4 == 0 or ep == epochs:
            aucs = []
            for ri in range(len(REGIMES)):
                pc = predict_nn(enc_v2, head_v2, cal_v_reg[ri], cal_m_reg[ri], device)
                aucs.append(roc_auc_score(y_cal, pc, multi_class="ovr", average="macro"))
            ma = float(np.mean(aucs))
            if ma > best_cal_auc:
                best_cal_auc = ma
                best_state = {
                    "encoder": {k: v.cpu().clone() for k, v in enc_v2.state_dict().items()},
                    "head": {k: v.cpu().clone() for k, v in head_v2.state_dict().items()},
                }
            if ep % 8 == 0 or ep == epochs:
                print(f"    Epoch {ep:02d}/{epochs} | Cal Mean Macro-AUROC: {ma:.4f} ({time.perf_counter()-t_nn:.1f}s)")

    enc_v2.load_state_dict(best_state["encoder"]); head_v2.load_state_dict(best_state["head"])
    torch.save({
        "encoder_state_dict": best_state["encoder"],
        "head_state_dict": best_state["head"],
        "feature_names": ALL_TIER1_V2_FEATURES,
        "means": means_v2,
        "stds": stds_v2,
        "d_model": 128,
        "n_classes": len(TIER1_CLASSES),
        "best_cal_mean_auroc": best_cal_auc,
        "train_priors": train_priors,
    }, V2_CKPT_DIR / "clinical_tabular_encoder_v2.pt")

    # 4. Head-to-head v1 vs v2 benchmark on locked NHANES 2011-2012 (N=4,001, FULL Healthy + Diseased)
    v1_engine = Tier1ClinicalTriageEngine.load(TIER1_CHECKPOINT_DIR / "tier1_ensemble.joblib")
    v1_gate: MaskConditionalConformalGate = joblib.load(TIER1_CHECKPOINT_DIR / "tier1_conformal_gate.joblib")
    v1_ckpt = torch.load(TIER1_CHECKPOINT_DIR / "clinical_tabular_encoder.pt", map_location="cpu", weights_only=False)
    enc_v1 = ClinicalTabularEncoder(n_features=len(ALL_TIER1_FEATURES), d_model=128)
    enc_v1.load_state_dict(v1_ckpt["encoder_state_dict"]); enc_v1.eval()
    head_v1 = nn.Linear(128, len(TIER1_CLASSES))
    head_v1.load_state_dict(v1_ckpt["head_state_dict"]); head_v1.eval()

    x_te_v1 = apply_availability_mask(df_test, "A+B+C")
    raw_te_v1 = v1_engine.predict_raw_proba(x_te_v1)
    p_te_v1_g = v1_gate.calibrate("A+B+C", raw_te_v1)
    xv1, xm1 = df_to_masked_v2(x_te_v1, ALL_TIER1_FEATURES, v1_ckpt["means"], v1_ckpt["stds"])
    p_te_v1_n = predict_nn(enc_v1, head_v1, xv1, xm1, torch.device("cpu"))
    p_te_v1_h = 0.70 * p_te_v1_g + 0.30 * p_te_v1_n
    p_te_v1_h /= p_te_v1_h.sum(axis=1, keepdims=True)
    rt_v1 = v1_gate.predict_sets_and_route("A+B+C", raw_te_v1, x_te_v1)

    x_te_v2 = apply_v2_availability_mask(df_test, "A+B+C")
    raw_te_v2 = v2_engine.predict_raw_proba(x_te_v2)
    p_te_v2_g = v2_gate.calibrate("A+B+C", raw_te_v2)
    xv2, xm2 = df_to_masked_v2(x_te_v2, ALL_TIER1_V2_FEATURES, means_v2, stds_v2)
    p_te_v2_n = predict_nn(enc_v2, head_v2, xv2, xm2, device)
    p_te_v2_h = 0.70 * p_te_v2_g + 0.30 * p_te_v2_n
    p_te_v2_h /= p_te_v2_h.sum(axis=1, keepdims=True)
    rt_v2 = v2_gate.predict_sets_and_route("A+B+C", raw_te_v2, x_te_v2)

    comp = pd.DataFrame([
        eval_summary("v1_Hybrid_70_30 (A+B+C)", y_test, p_te_v1_h, rt_v1),
        eval_summary("v2_Hybrid_70_30 (A+B+C)", y_test, p_te_v2_h, rt_v2),
        eval_summary("v1_Neural_Distilled", y_test, p_te_v1_n, rt_v1),
        eval_summary("v2_Neural_Distilled", y_test, p_te_v2_n, rt_v2),
        eval_summary("v1_GBDT_Calibrated", y_test, p_te_v1_g, rt_v1),
        eval_summary("v2_GBDT_Calibrated", y_test, p_te_v2_g, rt_v2),
    ])
    comp.to_csv(HOSP_OUT_DIR / "v1_vs_v2_comparison.csv", index=False)

    # Non-circular Conformal-Only DCA on Non-Red-Flag subgroup (Phi_CT == 0)
    phi_ct = df_test.apply(lambda r: int(evaluate_ct_red_flags(r.to_dict())[0]), axis=1).to_numpy()
    nrf = phi_ct == 0
    # Complex non-red-flag target: Asthma+COPD overlap OR misclassified structural disease (COPD/Mimic)
    y_nrf_complex = ((y_test[nrf] == 3) | ((y_test[nrf] == 1) & (np.argmax(p_te_v2_h[nrf], axis=1) != 1))).astype(int)
    esc_v2_nrf = (rt_v2.loc[nrf, "action"] == "a2_CT_Tier2").astype(int).to_numpy()
    esc_naive_nrf = (np.max(p_te_v2_g[nrf], axis=1) < 0.70).astype(int)
    dca_v2 = decision_curve_analysis(y_nrf_complex, esc_v2_nrf, thresholds=[0.05, 0.10, 0.15, 0.20, 0.25])
    dca_nv = decision_curve_analysis(y_nrf_complex, esc_naive_nrf, thresholds=[0.05, 0.10, 0.15, 0.20, 0.25])
    dca_cmp = pd.DataFrame({
        "pt": dca_v2["threshold_pt"],
        "NonRF_N": int(nrf.sum()),
        "NB_v2_Conformal": dca_v2["nb_gate"],
        "NB_Naive_Softmax": dca_nv["nb_gate"],
        "NB_CT_All": dca_v2["nb_ct_all"],
        "NetCT_v2_per100": dca_v2["net_cts_avoided_per_100"],
        "NetCT_Naive_per100": dca_nv["net_cts_avoided_per_100"],
    })
    dca_cmp.to_csv(HOSP_OUT_DIR / "non_red_flag_conformal_dca.csv", index=False)

    print("\n" + "=" * 104)
    print("STAGE 1 HEAD-TO-HEAD: v1 vs. v2 ON LOCKED NHANES 2011-2012 (N=4,001, FULL HEALTHY + DISEASED)")
    print("=" * 104)
    print(comp.to_string(index=False))
    print("\n--- Non-Red-Flag (Phi_CT == 0) Conformal-Only DCA ---")
    print(dca_cmp.to_string(index=False))
    print(f"\n[OK] Saved v2 checkpoints -> {V2_CKPT_DIR} (v1 untouched!)")


if __name__ == "__main__":
    main()
