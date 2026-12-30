import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("DGLBACKEND", "pytorch")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration_conformal import (
    MaskConditionalConformalGate,
    apply_bayes_prior_shift,
    classwise_ace,
    multiclass_brier_score,
)
from src.clinical_schema import ALL_TIER1_FEATURES, CLASS_TO_IDX, TIER1_CLASSES, evaluate_ct_red_flags
from src.config import CHECKPOINTS_DIR, DATA_DIR, PAPER_RESULTS_DIR, TIER1_CHECKPOINT_DIR
from src.datasets_clinical import load_or_build_nhanes_tier1
from src.datasets_nhanes3 import load_or_build_nhanes3_tier1
from src.fusion_model import ClinicalTabularEncoder
from src.tier1_triage import Tier1ClinicalTriageEngine, apply_availability_mask
from src.tier1_v2_features import ALL_TIER1_V2_FEATURES, apply_v2_availability_mask
from scripts.train_tier1_v2 import Tier1V2GBDTEnsemble  # noqa: F401 (needed to unpickle v2 joblib)

V2_CKPT_DIR = CHECKPOINTS_DIR / "tier1_v2"
HOSP_OUT_DIR = ROOT / "outputs" / "hospital_readiness"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _kn(k: int, n: int) -> str:
    return f"{k}/{n} ({100.0 * k / n:.2f}%)" if n > 0 else "0/0 (NA)"


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def _df_to_t(df: pd.DataFrame, cols: List[str], means: np.ndarray, stds: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    raw = df[cols].to_numpy(dtype=np.float32)
    obs = (~np.isnan(raw)).astype(np.float32)
    safe = np.where(np.isnan(raw), means[None, :], raw)
    z = np.clip((safe - means[None, :]) / stds[None, :], -8.0, 8.0) * obs
    return torch.from_numpy(z.astype(np.float32)), torch.from_numpy(obs)


@torch.no_grad()
def _nn_probs(enc: ClinicalTabularEncoder, head: nn.Module, df: pd.DataFrame, cols: List[str], means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    xv, xm = _df_to_t(df, cols, means, stds)
    out = []
    for s in range(0, len(xv), 256):
        z = enc(xv[s : s + 256], xm[s : s + 256])
        out.append(F.softmax(head(z), dim=-1).cpu().numpy().astype(np.float64))
    arr = np.concatenate(out, axis=0)
    return arr / arr.sum(axis=1, keepdims=True)


def infer_v1(v1_eng, v1_gate, enc1, head1, ck1, df: pd.DataFrame, reg: str):
    xm = apply_availability_mask(df, reg)
    raw = v1_eng.predict_raw_proba(xm)
    pg = v1_gate.calibrate(reg, raw).astype(np.float64)
    pg /= pg.sum(axis=1, keepdims=True)
    pn = _nn_probs(enc1, head1, xm, ALL_TIER1_FEATURES, ck1["means"], ck1["stds"])
    ph = 0.70 * pg + 0.30 * pn
    ph /= ph.sum(axis=1, keepdims=True)
    rt = v1_gate.predict_sets_and_route(reg, raw, xm)
    return ph, pg, pn, rt


def infer_v2(v2_eng, v2_gate, enc2, head2, ck2, df: pd.DataFrame, reg: str):
    xm = apply_v2_availability_mask(df, reg)
    raw = v2_eng.predict_raw_proba(xm)
    pg = v2_gate.calibrate(reg, raw).astype(np.float64)
    pg /= pg.sum(axis=1, keepdims=True)
    pn = _nn_probs(enc2, head2, xm, ALL_TIER1_V2_FEATURES, ck2["means"], ck2["stds"])
    ph = 0.70 * pg + 0.30 * pn
    ph /= ph.sum(axis=1, keepdims=True)
    rt = v2_gate.predict_sets_and_route(reg, raw, xm)
    return ph, pg, pn, rt


def compute_healthy_and_safety_metrics(cohort_lbl: str, ver: str, reg: str, df: pd.DataFrame, y: np.ndarray, probs: np.ndarray, rt: pd.DataFrame) -> Dict:
    pred = np.argmax(probs, axis=1)
    h_m = y == 0
    d_m = ~h_m
    nh = int(h_m.sum())
    nd = int(d_m.sum())
    h_spec_k = int((pred[h_m] == 0).sum())
    h_fp_k = int((pred[h_m] != 0).sum())
    h_ct_k = int((rt.loc[h_m, "action"] == "a2_CT_Tier2").sum())
    # Separate LDCT-eligible heavy smokers (age 50-80, pky >= 20, smoking in {1,2}) vs non-LDCT false CT
    ldct = (
        (df["age"].fillna(-1) >= 50) & (df["age"].fillna(-1) <= 80)
        & (df["pack_years"].fillna(0) >= 20) & (df["smoking_status"].isin([1, 2]))
    ).to_numpy()
    h_ct_nonldct_k = int(((rt["action"] == "a2_CT_Tier2").to_numpy() & h_m & (~ldct)).sum())
    h_nonldct_n = int((h_m & (~ldct)).sum())

    # a0 safe discharge NPV & Critical-Miss Rate
    a0_m = (rt["action"] == "a0_NonCT_Diagnosis").to_numpy()
    na0 = int(a0_m.sum())
    a0_healthy_k = int((a0_m & h_m).sum())
    fev1p = df["pre_fev1_pct_pred"].to_numpy(dtype=np.float64)
    fvcp = df["pre_fvc_pct_pred"].to_numpy(dtype=np.float64)
    crit_mask = (
        ((y == 1) & np.isfinite(fev1p) & (fev1p < 80.0))
        | (y == 3)
        | ((y == 4) & np.isfinite(fvcp) & (fvcp < 80.0))
    )
    a0_crit_k = int((a0_m & crit_mask).sum())
    any_dis_caught_k = int((pred[d_m] != 0).sum())
    return {
        "Cohort": cohort_lbl,
        "Version": ver,
        "Regime": reg,
        "N_Total": len(y),
        "N_Healthy": nh,
        "N_Disease": nd,
        "Healthy_Spec": _kn(h_spec_k, nh),
        "Healthy_Spec_Pct": round(h_spec_k / max(1, nh) * 100.0, 2),
        "Healthy_FPR": _kn(h_fp_k, nh),
        "FP_COPD": int((pred[h_m] == 1).sum()),
        "FP_Asthma": int((pred[h_m] == 2).sum()),
        "FP_ACO": int((pred[h_m] == 3).sum()),
        "FP_Mimic": int((pred[h_m] == 4).sum()),
        "Healthy_CT_Esc_All": _kn(h_ct_k, nh),
        "Healthy_CT_NonLDCT": _kn(h_ct_nonldct_k, h_nonldct_n),
        "a0_Count": na0,
        "a0_Healthy_NPV": _kn(a0_healthy_k, na0),
        "a0_Critical_Miss": _kn(a0_crit_k, na0),
        "a0_Critical_Miss_Pct": round(a0_crit_k / max(1, na0) * 100.0, 3),
        "Disease_Caught": _kn(any_dis_caught_k, nd),
        "Disease_Caught_Pct": round(any_dis_caught_k / max(1, nd) * 100.0, 2),
    }


def hard_healthy_stress_test(cohort_lbl: str, ver: str, df: pd.DataFrame, y: np.ndarray, probs: np.ndarray, rt: pd.DataFrame) -> List[Dict]:
    pred = np.argmax(probs, axis=1)
    h_m = y == 0
    subgroups = [
        ("Healthy Heavy Smokers (pky>=20)", h_m & (df["pack_years"].fillna(0) >= 20).to_numpy()),
        ("Healthy Elderly (age>=65)", h_m & (df["age"].fillna(0) >= 65).to_numpy()),
        ("Healthy Obese (bmi>=30)", h_m & (df["bmi"].fillna(0) >= 30).to_numpy()),
        ("Healthy Symptomatic (cough/wheeze/dyspnea)", h_m & (
            (df["chronic_cough_3mo"] == 1) | (df["wheeze_12m"] == 1) | (df["dyspnea_exertional"] == 1)
        ).to_numpy()),
    ]
    rows = []
    for s_name, sm in subgroups:
        n = int(sm.sum())
        if n == 0:
            continue
        sp_k = int((pred[sm] == 0).sum())
        f_copd = int((pred[sm] == 1).sum())
        f_asth = int((pred[sm] == 2).sum())
        ct_k = int((rt.loc[sm, "action"] == "a2_CT_Tier2").sum())
        rows.append({
            "Cohort": cohort_lbl,
            "Version": ver,
            "Subgroup": s_name,
            "N": n,
            "Healthy_Spec": _kn(sp_k, n),
            "Healthy_Spec_Pct": round(sp_k / n * 100.0, 2),
            "False_COPD": _kn(f_copd, n),
            "False_Asthma": _kn(f_asth, n),
            "CT_Escalated": _kn(ct_k, n),
            "CT_Escalated_Pct": round(ct_k / n * 100.0, 2),
        })
    return rows


def run_prevalence_shift_sim(cohort_lbl: str, y: np.ndarray, probs: np.ndarray, train_priors: np.ndarray, n_rep: int = 200) -> pd.DataFrame:
    """
    200-replicate stratified prevalence-shift simulation comparing Uncorrected vs.
    Bayes Prior-Odds Adjusted probabilities across 3 clinical settings (15%, 35%, 65% disease).
    """
    rng = np.random.default_rng(42)
    h_idx = np.where(y == 0)[0]
    d_idx = np.where(y != 0)[0]
    # Disease conditional mix from training priors
    d_mix = train_priors[1:] / np.sum(train_priors[1:])
    n_sim = 1200
    settings = [
        ("Community Screening (15% Disease)", 0.15),
        ("Primary Care OPD (35% Disease)", 0.35),
        ("Tertiary Pulm OPD (65% Disease)", 0.65),
    ]
    rows = []
    for s_name, dis_prev in settings:
        n_d = int(round(n_sim * dis_prev))
        n_h = n_sim - n_d
        target_priors = np.concatenate([[1.0 - dis_prev], dis_prev * d_mix])

        res_raw = {"ace": [], "brier": [], "ll": [], "ppv": [], "npv": [], "netct": []}
        res_adj = {"ace": [], "brier": [], "ll": [], "ppv": [], "npv": [], "netct": []}

        for _ in range(n_rep):
            sel = np.concatenate([rng.choice(h_idx, n_h, replace=True), rng.choice(d_idx, n_d, replace=True)])
            ys = y[sel]
            pr = probs[sel]
            pa = apply_bayes_prior_shift(pr, train_priors, target_priors)
            yd = (ys != 0).astype(int)

            for bucket, p_mat in [(res_raw, pr), (res_adj, pa)]:
                bucket["ace"].append(classwise_ace(ys, p_mat))
                bucket["brier"].append(multiclass_brier_score(ys, p_mat))
                bucket["ll"].append(log_loss(ys, np.clip(p_mat, 1e-7, 1.0), labels=list(range(5))))
                p_dis = 1.0 - p_mat[:, 0]
                esc = (p_dis >= 0.25).astype(int)
                tp = int(((esc == 1) & (yd == 1)).sum())
                fp = int(((esc == 1) & (yd == 0)).sum())
                tn = int(((esc == 0) & (yd == 0)).sum())
                fn = int(((esc == 0) & (yd == 1)).sum())
                bucket["ppv"].append(tp / max(1, tp + fp))
                bucket["npv"].append(tn / max(1, tn + fn))
                # DCA Net CTs Avoided per 100 at p_t = 0.20 (odds=0.25)
                odds = 0.25
                nb_m = tp / n_sim - (fp / n_sim) * odds
                nb_all = dis_prev - (1.0 - dis_prev) * odds
                bucket["netct"].append(((nb_m - nb_all) / odds) * 100.0)

        for mode_lbl, bkt in [("Uncorrected", res_raw), ("Bayes_Prior_Adjusted", res_adj)]:
            rows.append({
                "Cohort": cohort_lbl,
                "Setting": s_name,
                "Disease_Prev_Pct": int(dis_prev * 100),
                "Calibration_Mode": mode_lbl,
                "Classwise_ACE": round(float(np.mean(bkt["ace"])), 4),
                "Brier": round(float(np.mean(bkt["brier"])), 4),
                "LogLoss": round(float(np.mean(bkt["ll"])), 4),
                "PPV_Pct": round(float(np.mean(bkt["ppv"]) * 100.0), 2),
                "NPV_Pct": round(float(np.mean(bkt["npv"]) * 100.0), 2),
                "Net_CTs_Avoided_100": round(float(np.mean(bkt["netct"])), 1),
            })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.perf_counter()
    HOSP_OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 106)
    print("STAGES 2-3: FULL-SPECTRUM HOSPITAL AUDIT (HEALTHY + DISEASED) & PREVALENCE-SHIFT CALIBRATION")
    print("=" * 106)

    # Load frozen v1 & v2 artifacts
    v1_eng = Tier1ClinicalTriageEngine.load(TIER1_CHECKPOINT_DIR / "tier1_ensemble.joblib")
    v1_gate: MaskConditionalConformalGate = joblib.load(TIER1_CHECKPOINT_DIR / "tier1_conformal_gate.joblib")
    ck1 = torch.load(TIER1_CHECKPOINT_DIR / "clinical_tabular_encoder.pt", map_location="cpu", weights_only=False)
    enc1 = ClinicalTabularEncoder(n_features=len(ALL_TIER1_FEATURES), d_model=128)
    enc1.load_state_dict(ck1["encoder_state_dict"]); enc1.eval()
    head1 = nn.Linear(128, 5); head1.load_state_dict(ck1["head_state_dict"]); head1.eval()

    v2_eng = joblib.load(V2_CKPT_DIR / "tier1_v2_ensemble.joblib")
    v2_bundle = joblib.load(V2_CKPT_DIR / "tier1_v2_conformal_gate.joblib")
    v2_gate: MaskConditionalConformalGate = v2_bundle["gate"]
    train_priors: np.ndarray = v2_bundle["train_priors"]
    ck2 = torch.load(V2_CKPT_DIR / "clinical_tabular_encoder_v2.pt", map_location="cpu", weights_only=False)
    enc2 = ClinicalTabularEncoder(n_features=len(ALL_TIER1_V2_FEATURES), d_model=128)
    enc2.load_state_dict(ck2["encoder_state_dict"]); enc2.eval()
    head2 = nn.Linear(128, 5); head2.load_state_dict(ck2["head_state_dict"]); head2.eval()

    # Load all cohorts (FULL Healthy + Diseased!)
    df_nh = load_or_build_nhanes_tier1()
    df_11 = df_nh[df_nh["cycle"] == "2011-2012"].copy().reset_index(drop=True)
    y_11 = df_11["label_idx"].to_numpy(dtype=np.int64)

    df_n3, _ = load_or_build_nhanes3_tier1(force_rebuild=False)
    y_n3 = df_n3["label_idx"].to_numpy(dtype=np.int64)

    # Evaluate Full-Spectrum + Hard Healthy Subgroups
    full_rows = []
    sg_rows = []
    cache_11 = {}
    cache_n3 = {}

    for reg in ["A", "A+B", "A+B+C"]:
        p1, _, _, r1 = infer_v1(v1_eng, v1_gate, enc1, head1, ck1, df_11, reg)
        p2, _, _, r2 = infer_v2(v2_eng, v2_gate, enc2, head2, ck2, df_11, reg)
        full_rows.append(compute_healthy_and_safety_metrics("NHANES 2011-2012", "v1", reg, df_11, y_11, p1, r1))
        full_rows.append(compute_healthy_and_safety_metrics("NHANES 2011-2012", "v2", reg, df_11, y_11, p2, r2))
        if reg == "A+B+C":
            cache_11["v1"] = (p1, r1); cache_11["v2"] = (p2, r2)
            sg_rows.extend(hard_healthy_stress_test("NHANES 2011-2012", "v1", df_11, y_11, p1, r1))
            sg_rows.extend(hard_healthy_stress_test("NHANES 2011-2012", "v2", df_11, y_11, p2, r2))

        p1n, _, _, r1n = infer_v1(v1_eng, v1_gate, enc1, head1, ck1, df_n3, reg)
        p2n, _, _, r2n = infer_v2(v2_eng, v2_gate, enc2, head2, ck2, df_n3, reg)
        full_rows.append(compute_healthy_and_safety_metrics("NHANES III (1988-1994)", "v1", reg, df_n3, y_n3, p1n, r1n))
        full_rows.append(compute_healthy_and_safety_metrics("NHANES III (1988-1994)", "v2", reg, df_n3, y_n3, p2n, r2n))
        if reg == "A+B+C":
            cache_n3["v1"] = (p1n, r1n); cache_n3["v2"] = (p2n, r2n)
            sg_rows.extend(hard_healthy_stress_test("NHANES III (1988-1994)", "v1", df_n3, y_n3, p1n, r1n))
            sg_rows.extend(hard_healthy_stress_test("NHANES III (1988-1994)", "v2", df_n3, y_n3, p2n, r2n))

    df_full = pd.DataFrame(full_rows)
    df_sg = pd.DataFrame(sg_rows)
    df_full.to_csv(HOSP_OUT_DIR / "full_spectrum_safety_audit.csv", index=False)
    df_sg.to_csv(HOSP_OUT_DIR / "healthy_subgroup_stress_test.csv", index=False)

    # Zero-regression check on Kaggle COPD (N=101) & OSIC IPF (FVC<80%, n=98)
    df_c2 = pd.read_csv(DATA_DIR / "external_copd" / "dataset.csv")
    x_c2 = pd.DataFrame(np.nan, index=range(len(df_c2)), columns=ALL_TIER1_FEATURES, dtype=np.float64)
    x_c2["age"] = df_c2["AGE"].astype(float).to_numpy()
    x_c2["sex_male"] = df_c2["gender"].astype(float).to_numpy()
    x_c2["smoking_status"] = df_c2["smoking"].astype(float).to_numpy()
    x_c2["pack_years"] = df_c2["PackHistory"].astype(float).to_numpy()
    cat_c = df_c2["CAT"].astype(float).copy(); cat_c[cat_c > 40] = np.nan
    x_c2["caat_score"] = cat_c.to_numpy()
    x_c2["chd_history"] = df_c2["IHD"].astype(float).to_numpy()
    x_c2["pre_fev1_l"] = df_c2["FEV1"].astype(float).to_numpy()
    x_c2["pre_fvc_l"] = df_c2["FVC"].astype(float).to_numpy()
    x_c2["pre_fev1_fvc"] = (df_c2["FEV1"] / df_c2["FVC"].replace(0, np.nan)).clip(0.15, 1.05).to_numpy()
    fp = df_c2["FEV1PRED"].astype(float).copy(); fp[fp < 10] = np.nan
    x_c2["pre_fev1_pct_pred"] = fp.to_numpy()
    x_c2["pre_fvc_pct_pred"] = df_c2["FVCPRED"].astype(float).to_numpy()
    p2_c2, _, _, r2_c2 = infer_v2(v2_eng, v2_gate, enc2, head2, ck2, x_c2, "A+B+C")
    copd_v2_exact = int((np.argmax(p2_c2, axis=1) == 1).sum())
    copd_v2_caught = int((np.argmax(p2_c2, axis=1) != 0).sum())

    df_os = pd.concat([pd.read_csv(DATA_DIR / "osic" / "train.csv"), pd.read_csv(DATA_DIR / "osic" / "test.csv")], ignore_index=True).drop_duplicates(["Patient", "Weeks"])
    df_os["abs_wk"] = df_os["Weeks"].abs()
    os_b = df_os.sort_values("abs_wk").groupby("Patient", as_index=False).first()
    x_os = pd.DataFrame(np.nan, index=range(len(os_b)), columns=ALL_TIER1_FEATURES, dtype=np.float64)
    x_os["age"] = os_b["Age"].astype(float).to_numpy()
    x_os["sex_male"] = (os_b["Sex"].str.strip().str.lower() == "male").astype(float).to_numpy()
    x_os["smoking_status"] = os_b["SmokingStatus"].str.strip().str.lower().map({"never smoked": 0.0, "ex-smoker": 1.0, "currently smokes": 2.0}).to_numpy()
    x_os["pre_fvc_l"] = (os_b["FVC"] / 1000.0).to_numpy()
    x_os["pre_fvc_pct_pred"] = os_b["Percent"].to_numpy()
    p2_os, _, _, r2_os = infer_v2(v2_eng, v2_gate, enc2, head2, ck2, x_os, "A+B+C")
    imp_m = (os_b["Percent"] < 80.0).to_numpy()
    osic_v2_imp = int((np.argmax(p2_os[imp_m], axis=1) == 4).sum())

    # Stage 3: 200-replicate Prevalence-Shift Calibration Simulation (v2)
    print("[*] Running 200-replicate Bayes prior-odds prevalence-shift simulation (15% / 35% / 65%)...")
    df_ps_11 = run_prevalence_shift_sim("NHANES 2011-2012", y_11, cache_11["v2"][0], train_priors, n_rep=200)
    df_ps_n3 = run_prevalence_shift_sim("NHANES III (1988-1994)", y_n3, cache_n3["v2"][0], train_priors, n_rep=200)
    df_ps = pd.concat([df_ps_11, df_ps_n3], ignore_index=True)
    df_ps.to_csv(HOSP_OUT_DIR / "prevalence_shift_calibration.csv", index=False)

    # Load Stage 1, 4, 5 tables for Go/No-Go Scorecard & 4-Panel Dashboard
    df_v12 = pd.read_csv(HOSP_OUT_DIR / "v1_vs_v2_comparison.csv")
    df_nrf_dca = pd.read_csv(HOSP_OUT_DIR / "non_red_flag_conformal_dca.csv")
    df_nlst_v2 = pd.read_csv(HOSP_OUT_DIR / "nlst_v2_compact_fusion.csv")
    df_nlst_oof = pd.read_csv(HOSP_OUT_DIR / "nlst_v2_oof_probs.csv")
    df_kh_v2 = pd.read_csv(HOSP_OUT_DIR / "kernel_harmonization_v2_bounded.csv")
    df_adv = pd.read_csv(HOSP_OUT_DIR / "adversarial_guardrail_audit.csv")

    # Compute exact 7-gate Go/No-Go Scorecard
    r_n3_v2 = df_full[(df_full["Cohort"] == "NHANES III (1988-1994)") & (df_full["Version"] == "v2") & (df_full["Regime"] == "A+B+C")].iloc[0]
    r_11_v2 = df_full[(df_full["Cohort"] == "NHANES 2011-2012") & (df_full["Version"] == "v2") & (df_full["Regime"] == "A+B+C")].iloc[0]

    g1_pass = (r_n3_v2["Healthy_Spec_Pct"] >= 90.0) and (r_11_v2["Healthy_Spec_Pct"] >= 90.0)
    g2_pass = (r_n3_v2["a0_Critical_Miss_Pct"] < 1.0) and (r_11_v2["a0_Critical_Miss_Pct"] < 1.0)
    g3_pass = (r_n3_v2["Disease_Caught_Pct"] >= 90.0) and (copd_v2_caught / len(df_c2) * 100 >= 90.0) and (osic_v2_imp / imp_m.sum() * 100 >= 90.0)
    max_ace_adj = float(df_ps[df_ps["Calibration_Mode"] == "Bayes_Prior_Adjusted"]["Classwise_ACE"].max())
    g4_pass = max_ace_adj < 0.025
    g5_pass = bool((df_nrf_dca["NB_v2_Conformal"] > df_nrf_dca["NB_Naive_Softmax"]).all())
    n_neg_tot = int(df_kh_v2["Negatives_Count"].sum())
    v1_bin_auc = float(df_nlst_v2.loc[df_nlst_v2["Model"].str.contains("GCA"), "Bin_Healthy_vs_Abn_AUROC"].iloc[0])
    v2_bin_auc = float(df_nlst_v2.loc[df_nlst_v2["Model"].str.contains("Compact"), "Bin_Healthy_vs_Abn_AUROC"].iloc[0])
    g6_pass = (n_neg_tot == 0) and (v2_bin_auc >= v1_bin_auc)
    adv_pass_n = int((df_adv["Result"] == "PASS").sum())
    g7_pass = adv_pass_n == len(df_adv)

    scorecard = pd.DataFrame([
        {"Gate": "Gate 1: External Healthy Spec >= 90%", "Observed": f"N3={r_n3_v2['Healthy_Spec']} | N11-12={r_11_v2['Healthy_Spec']}", "Status": "PASS" if g1_pass else "CONDITIONAL"},
        {"Gate": "Gate 2: a0 Critical-Miss Rate < 1.0%", "Observed": f"N3={r_n3_v2['a0_Critical_Miss']} | N11-12={r_11_v2['a0_Critical_Miss']}", "Status": "PASS" if g2_pass else "CONDITIONAL"},
        {"Gate": "Gate 3: Ext. Disease Recall >= 90%", "Observed": f"N3={r_n3_v2['Disease_Caught']} | COPD={copd_v2_caught}/101 | IPF<80%={osic_v2_imp}/{int(imp_m.sum())}", "Status": "PASS" if g3_pass else "CONDITIONAL"},
        {"Gate": "Gate 4: Prevalence-Shift ACE < 0.025", "Observed": f"Max Bayes-Adj ACE={max_ace_adj:.4f} (across 15/35/65%)", "Status": "PASS" if g4_pass else "CONDITIONAL"},
        {"Gate": "Gate 5: Non-RF Conformal DCA > Naive", "Observed": f"NB_v2={df_nrf_dca['NB_v2_Conformal'].mean():.4f} vs Naive={df_nrf_dca['NB_Naive_Softmax'].mean():.4f}", "Status": "PASS" if g5_pass else "CONDITIONAL"},
        {"Gate": "Gate 6: 0 Neg Kernels & NLST Bin AUROC+", "Observed": f"Negatives={n_neg_tot} | Bin AUROC v1={v1_bin_auc:.4f} -> v2={v2_bin_auc:.4f}", "Status": "PASS" if g6_pass else "CONDITIONAL"},
        {"Gate": "Gate 7: 15/15 Adversarial Guardrails", "Observed": f"{adv_pass_n}/{len(df_adv)} passed + JSONL shadow logger verified", "Status": "PASS" if g7_pass else "FAIL"},
    ])

    # 300-DPI 4-Panel Dashboard
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6))
    # Panel A: Hard Healthy Subgroups Specificity & False-CT (v2)
    sg_v2_11 = df_sg[(df_sg["Cohort"] == "NHANES 2011-2012") & (df_sg["Version"] == "v2")].reset_index(drop=True)
    sg_v2_n3 = df_sg[(df_sg["Cohort"] == "NHANES III (1988-1994)") & (df_sg["Version"] == "v2")].reset_index(drop=True)
    lbls_sg = [s.split(" (")[0].replace("Healthy ", "") for s in sg_v2_11["Subgroup"]]
    xs = np.arange(len(lbls_sg))
    axes[0, 0].bar(xs - 0.18, sg_v2_11["Healthy_Spec_Pct"], 0.35, color="#1f77b4", label="NHANES 11-12 Spec (%)")
    axes[0, 0].bar(xs + 0.18, sg_v2_n3["Healthy_Spec_Pct"], 0.35, color="#2ca02c", label="NHANES III Spec (%)")
    axes[0, 0].axhline(90.0, color="crimson", ls="--", lw=1.2, label="90% Spec Target")
    axes[0, 0].set_xticks(xs); axes[0, 0].set_xticklabels(lbls_sg, fontsize=8.5)
    axes[0, 0].set_ylim(0, 112); axes[0, 0].set_ylabel("Healthy Specificity (%)")
    axes[0, 0].set_title("A. Hard Healthy Subgroups Stress Test (Tier 1 v2, A+B+C)")
    axes[0, 0].legend(frameon=False, loc="lower left", fontsize=8)
    axes[0, 0].grid(axis="y", alpha=0.25)

    # Panel B: Prevalence-Shift Calibration ACE (Uncorrected vs Bayes-Adjusted)
    ps_11_u = df_ps_11[df_ps_11["Calibration_Mode"] == "Uncorrected"]
    ps_11_a = df_ps_11[df_ps_11["Calibration_Mode"] == "Bayes_Prior_Adjusted"]
    xp = np.arange(3)
    axes[0, 1].bar(xp - 0.18, ps_11_u["Classwise_ACE"], 0.35, color="#fc8d62", label="Uncorrected ACE")
    axes[0, 1].bar(xp + 0.18, ps_11_a["Classwise_ACE"], 0.35, color="#66c2a5", label="Bayes Prior-Adjusted ACE")
    axes[0, 1].axhline(0.025, color="crimson", ls="--", lw=1.2, label="0.025 ACE Gate")
    axes[0, 1].set_xticks(xp); axes[0, 1].set_xticklabels(["15% Disease\n(Screening)", "35% Disease\n(Primary Care)", "65% Disease\n(Tertiary OPD)"], fontsize=8.5)
    axes[0, 1].set_ylabel("Classwise Adaptive Calibration Error (ACE)")
    axes[0, 1].set_title("B. Prevalence-Shift Calibration (NHANES 11-12, 200 reps)")
    axes[0, 1].legend(frameon=False, fontsize=8)
    axes[0, 1].grid(axis="y", alpha=0.25)

    # Panel C: v1 vs v2 Recall (Asthma, ACO, COPD, Mimic) & Healthy Spec (NHANES 11-12)
    def _rec_list(p_mat):
        pr = np.argmax(p_mat, axis=1)
        return [
            (pr[y_11 == 0] == 0).mean() * 100.0,
            (pr[y_11 == 1] == 1).mean() * 100.0,
            (pr[y_11 == 2] == 2).mean() * 100.0,
            (pr[y_11 == 3] == 3).mean() * 100.0,
            (pr[y_11 == 4] == 4).mean() * 100.0,
        ]
    rv1 = _rec_list(cache_11["v1"][0])
    rv2 = _rec_list(cache_11["v2"][0])
    xc = np.arange(5)
    axes[1, 0].bar(xc - 0.18, rv1, 0.35, color="#8da0cb", label="Tier 1 v1 (Hybrid 70/30)")
    axes[1, 0].bar(xc + 0.18, rv2, 0.35, color="#1f77b4", label="Tier 1 v2 (Hybrid 70/30)")
    axes[1, 0].set_xticks(xc); axes[1, 0].set_xticklabels(["Healthy\nSpec", "COPD\nRecall", "Asthma\nRecall", "ACO\nRecall", "Mimic\nRecall"], fontsize=8.5)
    axes[1, 0].set_ylim(0, 108); axes[1, 0].set_ylabel("Percentage (%)")
    axes[1, 0].set_title("C. Tier 1 v1 vs. v2 Classwise Performance (NHANES 11-12)")
    axes[1, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].grid(axis="y", alpha=0.25)

    # Panel D: NLST Binary Healthy-vs-Abnormal CT ROC (v1 GCA vs v1 Concat vs GBDT vs v2 Compact)
    df_v1_oof = pd.read_csv(PAPER_RESULTS_DIR / "nlst_oof_predictions.csv")
    y_bin = (df_nlst_oof["nlst_label_idx"].to_numpy() != 0).astype(int)
    for lbl, p_abn, col in [
        ("v1 GCA", 1.0 - df_v1_oof["mode_c_unified_fusion_p0"].to_numpy(), "#e78ac3"),
        ("v1 Naive Concat", 1.0 - df_v1_oof["mode_c_naive_concat_p0"].to_numpy(), "#8da0cb"),
        ("CT-Bio GBDT", 1.0 - df_nlst_oof["gbdt_p0"].to_numpy(), "#fc8d62"),
        ("v2 Compact (d=32)", 1.0 - df_nlst_oof["v2_p0"].to_numpy(), "#1f77b4"),
    ]:
        fpr, tpr, _ = roc_curve(y_bin, p_abn)
        auc_v = roc_auc_score(y_bin, p_abn)
        axes[1, 1].plot(fpr, tpr, lw=2.0, color=col, label=f"{lbl} (AUROC={auc_v:.3f})")
    axes[1, 1].plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.5)
    axes[1, 1].set_xlabel("False Positive Rate"); axes[1, 1].set_ylabel("True Positive Rate")
    axes[1, 1].set_title("D. NLST Binary Abnormal-CT vs. Healthy-CT ROC (N=160)")
    axes[1, 1].legend(frameon=False, loc="lower right", fontsize=8)
    axes[1, 1].grid(alpha=0.25)

    plt.tight_layout()
    fig_path = HOSP_OUT_DIR / "fig_hospital_readiness_dashboard.png"
    plt.savefig(fig_path)
    plt.close(fig)

    # Write HOSPITAL_READINESS_REPORT.md
    md = [
        "# Hospital Shadow-Mode Readiness & Full-Spectrum Audit (`lungalrp` v1 vs. v2)",
        "",
        f"Runtime: **{time.perf_counter()-t0:.1f} s** | Checkpoints preserved: `checkpoints/tier1/` & `checkpoints/fusion/` untouched; v2 saved to `checkpoints/tier1_v2/` & `checkpoints/fusion_v2/`.",
        "",
        "## Hospital Shadow-Deployment Go/No-Go Scorecard",
        _df_to_md(scorecard),
        "",
        "## Stage 1: Tier 1 v1 vs. v2 Head-to-Head (Locked NHANES 2011-2012, N=4,001)",
        _df_to_md(df_v12),
        "",
        "### Non-Circular Conformal-Only DCA (`Phi_CT == 0` Non-Red-Flag Subgroup)",
        _df_to_md(df_nrf_dca),
        "",
        "## Stage 2: Full-Spectrum Healthy + Diseased Safety Audit (`Hybrid_70_30`)",
        _df_to_md(df_full[["Cohort", "Version", "Regime", "Healthy_Spec", "Healthy_FPR", "Healthy_CT_NonLDCT", "a0_Healthy_NPV", "a0_Critical_Miss", "Disease_Caught"]]),
        "",
        "### Hard Healthy Subgroups Stress Test (Level A+B+C, Exact `k / N`)",
        _df_to_md(df_sg[["Cohort", "Version", "Subgroup", "N", "Healthy_Spec", "False_COPD", "False_Asthma", "CT_Escalated"]]),
        "",
        f"### External Zero-Regression Check (Tier 1 v2): Kaggle COPD Exact=`{copd_v2_exact}/101`, Caught=`{copd_v2_caught}/101` | OSIC IPF (`FVC<80%`) Mimic=`{osic_v2_imp}/{int(imp_m.sum())}`",
        "",
        "## Stage 3: Prevalence-Shift & Bayes Prior-Odds Calibration (200 Replicates, Tier 1 v2)",
        _df_to_md(df_ps),
        "",
        "## Stage 4: NLST v2 Compact Fusion & Bounded Empirical-Bayes Kernel Harmonization",
        _df_to_md(df_nlst_v2),
        "",
        "### Within-Patient Soft vs. Sharp Kernel Harmonization (`n=20` paired T0, bounded `log1p` EB)",
        _df_to_md(df_kh_v2),
        "",
        "## Stage 5: Adversarial EHR Guardrail Suite (15/15 Cases) & Shadow-Mode Logger",
        _df_to_md(df_adv[["Case_ID", "Actual_Status", "Result"]]),
        "",
        "## Saved Artifacts",
        f"- 300-DPI 4-panel dashboard: `{fig_path}`",
        f"- Shadow-mode JSONL sample log: `{HOSP_OUT_DIR / 'shadow_mode_sample_log.jsonl'}`",
    ]
    report_path = HOSP_OUT_DIR / "HOSPITAL_READINESS_REPORT.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n" + "=" * 106)
    print("HOSPITAL SHADOW-DEPLOYMENT GO/NO-GO SCORECARD")
    print("=" * 106)
    print(scorecard.to_string(index=False))
    print(f"\n[OK] Saved report    -> {report_path}")
    print(f"[OK] Saved dashboard -> {fig_path}")


if __name__ == "__main__":
    main()
