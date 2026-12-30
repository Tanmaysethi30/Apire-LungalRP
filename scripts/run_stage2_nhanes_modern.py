import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("DGLBACKEND", "pytorch")

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration_conformal import MaskConditionalConformalGate, apply_bayes_prior_shift
from src.clinical_schema import TIER1_CLASSES
from src.config import CHECKPOINTS_DIR
from src.datasets_nhanes_modern import MODERN_RAW_DIR, download_all_modern_nhanes, load_or_build_nhanes_modern
from src.fusion_model import ClinicalTabularEncoder
from src.tier1_v2_features import ALL_TIER1_V2_FEATURES, apply_v2_availability_mask
from scripts.train_tier1_v2 import Tier1V2GBDTEnsemble  # noqa: F401

V2_CKPT_DIR = CHECKPOINTS_DIR / "tier1_v2"
EXT_OUT_DIR = ROOT / "outputs" / "external_validation"


def _kn(k: int, n: int) -> str:
    return f"{k}/{n} ({100.0 * k / n:.2f}%)" if n > 0 else "0/0 (NA)"


def _load_v2():
    eng = joblib.load(V2_CKPT_DIR / "tier1_v2_ensemble.joblib")
    bundle = joblib.load(V2_CKPT_DIR / "tier1_v2_conformal_gate.joblib")
    ck = torch.load(V2_CKPT_DIR / "clinical_tabular_encoder_v2.pt", map_location="cpu", weights_only=False)
    enc = ClinicalTabularEncoder(len(ALL_TIER1_V2_FEATURES), 128)
    enc.load_state_dict(ck["encoder_state_dict"]); enc.eval()
    head = nn.Linear(128, 5); head.load_state_dict(ck["head_state_dict"]); head.eval()
    return eng, bundle["gate"], bundle["train_priors"], enc, head, ck["means"], ck["stds"]


@torch.no_grad()
def _infer_all(eng, gate, enc, head, means, stds, df: pd.DataFrame, reg: str):
    xm = apply_v2_availability_mask(df, reg)
    raw = eng.predict_raw_proba(xm)
    pg = gate.calibrate(reg, raw).astype(np.float64); pg /= pg.sum(axis=1, keepdims=True)
    arr = xm[ALL_TIER1_V2_FEATURES].to_numpy(dtype=np.float32)
    obs = (~np.isnan(arr)).astype(np.float32)
    safe = np.where(np.isnan(arr), means[None, :], arr)
    z = np.clip((safe - means[None, :]) / stds[None, :], -8.0, 8.0) * obs
    pn = F.softmax(head(enc(torch.from_numpy(z), torch.from_numpy(obs))), dim=-1).cpu().numpy().astype(np.float64)
    pn /= pn.sum(axis=1, keepdims=True)
    ph = 0.70 * pg + 0.30 * pn; ph /= ph.sum(axis=1, keepdims=True)
    rt = gate.predict_sets_and_route(reg, raw, xm)
    return {"Hybrid_70_30": ph, "GBDT": pg, "Neural_Distilled": pn}, rt


def _metrics(group_lbl: str, reg: str, mode_lbl: str, model_lbl: str, y: np.ndarray, probs: np.ndarray, rt: pd.DataFrame) -> Dict:
    pred = np.argmax(probs, axis=1)
    h_m = y == 0
    d_m = ~h_m
    copd_m = np.isin(y, [1, 3])
    # Binary Any-Disease AUROC
    bin_auc = float(roc_auc_score(d_m.astype(int), 1.0 - probs[:, 0])) if (h_m.any() and d_m.any()) else float("nan")
    # COPD-vs-Healthy AUROC
    ch_m = h_m | copd_m
    if h_m.any() and copd_m.any():
        copd_auc = float(roc_auc_score(copd_m[ch_m].astype(int), probs[ch_m, 1] + probs[ch_m, 3]))
    else:
        copd_auc = float("nan")
    # Macro OvR AUROC across present classes
    present = [c for c in range(5) if (y == c).any() and (y != c).any()]
    macro_auc = float(np.mean([roc_auc_score((y == c).astype(int), probs[:, c]) for c in present])) if present else float("nan")

    # a1/a2 referral yield for obstructive diseases (COPD, Asthma, ACO)
    ob_m = np.isin(y, [1, 2, 3])
    ref_flag = rt["action"].isin(["a1_Spiro_FeNO", "a2_CT_Tier2"]).to_numpy()
    a0_flag = (rt["action"] == "a0_NonCT_Diagnosis").to_numpy()

    return {
        "Group": group_lbl,
        "Regime": reg,
        "Prior_Mode": mode_lbl,
        "Model": model_lbl,
        "N_Total": len(y),
        "N_Healthy": int(h_m.sum()),
        "N_Disease": int(d_m.sum()),
        "Macro_AUROC": round(macro_auc, 4),
        "Bin_Disease_AUROC": round(bin_auc, 4),
        "COPD_vs_H_AUROC": round(copd_auc, 4),
        "Healthy_Spec": _kn(int((pred[h_m] == 0).sum()), int(h_m.sum())),
        "Any_Disease_Recall": _kn(int((pred[d_m] != 0).sum()), int(d_m.sum())),
        "Obstruct_Referred_a1a2": _kn(int((ob_m & ref_flag).sum()), int(ob_m.sum())),
        "Healthy_Cleared_a0": _kn(int((h_m & a0_flag).sum()), int(h_m.sum())),
    }


def main() -> None:
    EXT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 104)
    print("STAGE 2: MODERN-ERA CDC NHANES 2013-2023 EXTERNAL VALIDATION (OVERALL + ASIAN SUBGROUP)")
    print("=" * 104)

    df_mod, df_attr = load_or_build_nhanes_modern(force_rebuild=False)
    print("\n--- NHANES 2013-2023 Cycle Attrition ---")
    print(df_attr.to_string(index=False))
    df_attr.to_csv(EXT_OUT_DIR / "stage2_nhanes_modern_attrition.csv", index=False)

    # Programmatic column inspection check
    print(f"\n[*] Total 2013-2023 adjudicated adults: N={len(df_mod):,d} | Non-Hispanic Asian (RIDRETH3==6): n={int((df_mod['ridreth3']==6).sum()):,d}")
    print(f"    Class distribution: {dict(df_mod['label_name'].value_counts())}")

    eng, gate, train_priors, enc, head, means, stds = _load_v2()

    rows = []
    # Run across all cycles + pooled overall + Non-Hispanic Asian subgroup
    groups = [(f"Cycle {c}", (df_mod["cycle"] == c).to_numpy()) for c in sorted(df_mod["cycle"].unique())]
    groups.append(("All 2013-2023", np.ones(len(df_mod), dtype=bool)))
    groups.append(("Asian 2013-2023 (RIDRETH3=6)", (df_mod["ridreth3"] == 6).to_numpy()))

    # Hard Healthy subgroups in 2013-2023
    h_all = (df_mod["label_name"] == "Healthy").to_numpy()
    hard_rows = []

    for reg in ["A", "A+CBC"]:
        pmap, rt = _infer_all(eng, gate, enc, head, means, stds, df_mod, reg)
        # Estimate target empirical prior from cohort overall (or use realistic general OPD)
        emp_priors = np.bincount(df_mod["label_idx"].to_numpy(int), minlength=5).astype(np.float64)
        emp_priors /= emp_priors.sum()

        for g_lbl, gm in groups:
            if gm.sum() < 20:
                continue
            yg = df_mod.loc[gm, "label_idx"].to_numpy(dtype=np.int64)
            rtg = rt.loc[gm]
            for m_lbl, pm in pmap.items():
                pmg = pm[gm]
                rows.append(_metrics(g_lbl, reg, "Uncorrected", m_lbl, yg, pmg, rtg))
                if m_lbl == "Hybrid_70_30":
                    pmg_adj = apply_bayes_prior_shift(pmg, train_priors, emp_priors)
                    rows.append(_metrics(g_lbl, reg, "Bayes_Prior_Adj", m_lbl, yg, pmg_adj, rtg))

        if reg == "A+CBC":
            ph = pmap["Hybrid_70_30"]
            pred_h = np.argmax(ph, axis=1)
            for sg_lbl, sm in [
                ("Healthy Heavy Smokers (pky>=20)", h_all & (df_mod["pack_years"].fillna(0) >= 20).to_numpy()),
                ("Healthy Elderly (age>=65)", h_all & (df_mod["age"].fillna(0) >= 65).to_numpy()),
                ("Healthy Obese (bmi>=30)", h_all & (df_mod["bmi"].fillna(0) >= 30).to_numpy()),
            ]:
                n_s = int(sm.sum())
                sp_k = int((pred_h[sm] == 0).sum())
                a0_k = int((rt.loc[sm, "action"] == "a0_NonCT_Diagnosis").sum())
                hard_rows.append({
                    "Subgroup": sg_lbl, "Regime": reg, "N": n_s,
                    "Healthy_Spec": _kn(sp_k, n_s), "Cleared_a0": _kn(a0_k, n_s),
                })

    df_res = pd.DataFrame(rows)
    df_hard = pd.DataFrame(hard_rows)
    df_res.to_csv(EXT_OUT_DIR / "stage2_nhanes_2013_2023_results.csv", index=False)
    df_hard.to_csv(EXT_OUT_DIR / "stage2_nhanes_2013_2023_hard_healthy.csv", index=False)

    print("\n--- Headline Results (Hybrid_70_30, Regime A+CBC, Uncorrected) ---")
    sub = df_res[(df_res["Model"] == "Hybrid_70_30") & (df_res["Regime"] == "A+CBC") & (df_res["Prior_Mode"] == "Uncorrected")]
    print(sub[["Group", "N_Total", "Macro_AUROC", "Bin_Disease_AUROC", "COPD_vs_H_AUROC", "Healthy_Spec", "Obstruct_Referred_a1a2", "Healthy_Cleared_a0"]].to_string(index=False))
    print("\n--- Hard Healthy Subgroups (2013-2023, A+CBC) ---")
    print(df_hard.to_string(index=False))


if __name__ == "__main__":
    main()
