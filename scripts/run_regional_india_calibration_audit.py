"""Stage 1B: Regional South India (CMC Vellore 2023) vs North India (Chhabra 2014) vs Western (Hankinson) Audit."""

import os
import sys
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("DGLBACKEND", "pytorch")

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clinical_schema import ALL_TIER1_FEATURES, TIER1_CLASSES
from src.config import CHECKPOINTS_DIR, DATA_DIR
from src.fusion_model import ClinicalTabularEncoder
from src.indian_spirometry import (
    compute_chhabra_2014_predicted,
    compute_spirometry_reference_metrics,
    compute_vellore_2023_predicted,
)
from src.tier1_v2_features import ALL_TIER1_V2_FEATURES, apply_v2_availability_mask
from scripts.train_tier1_v2 import Tier1V2GBDTEnsemble  # noqa: F401

OUT_DIR = ROOT / "outputs" / "final_pre_jipmer_package"
V2_DIR = CHECKPOINTS_DIR / "tier1_v2"
STANDARDS = ["western_hankinson", "north_indian_chhabra_2014", "south_indian_vellore_2023"]


def _kn(k: int, n: int) -> str:
    return f"{k}/{n} ({100.0 * k / n:.2f}%)" if n > 0 else "0/0 (NA)"


def _load_v2():
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and not hasattr(main_mod, "Tier1V2GBDTEnsemble"):
        setattr(main_mod, "Tier1V2GBDTEnsemble", Tier1V2GBDTEnsemble)
    eng = joblib.load(V2_DIR / "tier1_v2_ensemble.joblib")
    bundle = joblib.load(V2_DIR / "tier1_v2_conformal_gate.joblib")
    ck = torch.load(V2_DIR / "clinical_tabular_encoder_v2.pt", map_location="cpu", weights_only=False)
    enc = ClinicalTabularEncoder(len(ALL_TIER1_V2_FEATURES), 128)
    enc.load_state_dict(ck["encoder_state_dict"]); enc.eval()
    head = nn.Linear(128, 5); head.load_state_dict(ck["head_state_dict"]); head.eval()
    return eng, bundle["gate"], enc, head, ck["means"], ck["stds"]


@torch.no_grad()
def _infer_v2(eng, gate, enc, head, means, stds, df: pd.DataFrame, reg: str = "A+B+C"):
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
    return ph, rt


def _make_base_profile(pid: str, region: str, age: float, sex_male: float, ht_cm: float, wt_kg: float, fev1_l: float, fvc_l: float) -> Dict:
    bmi = round(wt_kg / ((ht_cm / 100.0) ** 2), 2)
    d = {c: np.nan for c in ALL_TIER1_FEATURES}
    d.update({
        "patient_id": pid,
        "region": region,
        "age": age,
        "sex_male": sex_male,
        "height_cm": ht_cm,
        "weight_kg": wt_kg,
        "bmi": bmi,
        "smoking_status": 0.0,
        "pack_years": 0.0,
        "chronic_cough_3mo": 0.0,
        "chronic_phlegm_3mo": 0.0,
        "wheeze_12m": 0.0,
        "wheeze_sleep_disturb": 0.0,
        "dyspnea_exertional": 0.0,
        "chf_history": 0.0,
        "prior_tb_history": 0.0,
        "pre_fev1_l": fev1_l,
        "pre_fvc_l": fvc_l,
        "pre_fev1_fvc": fev1_l / fvc_l,
    })
    return d


def build_regional_profiles() -> pd.DataFrame:
    profiles: List[Dict] = []
    # 12 Healthy Rural South Indian adult profiles anchored to CMC Vellore 2023 Table 2 & Table 3
    # Table 2 cohort means: M age 51, ht 162.5, wt 63.4, FEV1 2.34, FVC 2.90 | F age 50, ht 151.5, wt 56.8, FEV1 1.65, FVC 2.03
    profiles.append(_make_base_profile("SI_VEL_M_MEAN", "South_India_Vellore2023", 51.0, 1.0, 162.5, 63.4, 2.34, 2.90))
    profiles.append(_make_base_profile("SI_VEL_F_MEAN", "South_India_Vellore2023", 50.0, 0.0, 151.5, 56.8, 1.65, 2.03))
    for age in (35.0, 45.0, 55.0, 65.0):
        # Male along published Vellore Table 3 normal curve (ht 162.5 cm, wt 63.4 kg)
        p1m, pvm, _, _, _, _ = compute_vellore_2023_predicted(age, 1.0, 162.5, wt_kg=63.4)
        profiles.append(_make_base_profile(f"SI_VEL_M_A{int(age)}", "South_India_Vellore2023", age, 1.0, 162.5, 63.4, float(p1m), float(pvm)))
        # Female along published Vellore Table 3 normal curve (ht 151.5 cm, wt 56.8 kg)
        p1f, pvf, _, _, _, _ = compute_vellore_2023_predicted(age, 0.0, 151.5, wt_kg=56.8)
        profiles.append(_make_base_profile(f"SI_VEL_F_A{int(age)}", "South_India_Vellore2023", age, 0.0, 151.5, 56.8, float(p1f), float(pvf)))
    # Two additional typical South Indian adult frames (shorter rural female, taller urban male)
    p1s, pvs, _, _, _, _ = compute_vellore_2023_predicted(42.0, 0.0, 148.0, wt_kg=52.0)
    profiles.append(_make_base_profile("SI_VEL_F_148", "South_India_Vellore2023", 42.0, 0.0, 148.0, 52.0, float(p1s), float(pvs)))
    p1t, pvt, _, _, _, _ = compute_vellore_2023_predicted(40.0, 1.0, 168.0, wt_kg=68.0)
    profiles.append(_make_base_profile("SI_VEL_M_168", "South_India_Vellore2023", 40.0, 1.0, 168.0, 68.0, float(p1t), float(pvt)))

    # 10 Healthy North Indian adult profiles anchored to Chhabra 2014 Table 2 means + age grid
    # Table 2 means: M ht 169, FVC 4.06, FEV1 3.26 | F ht 156, FVC 2.89, FEV1 2.35
    profiles.append(_make_base_profile("NI_CHH_M_MEAN", "North_India_Chhabra2014", 38.0, 1.0, 169.0, 68.0, 3.26, 4.06))
    profiles.append(_make_base_profile("NI_CHH_F_MEAN", "North_India_Chhabra2014", 36.0, 0.0, 156.0, 57.0, 2.35, 2.89))
    for age in (35.0, 45.0, 55.0, 65.0):
        p1m, pvm, _ = compute_chhabra_2014_predicted(age, 1.0, 169.0, wt_kg=68.0)
        profiles.append(_make_base_profile(f"NI_CHH_M_A{int(age)}", "North_India_Chhabra2014", age, 1.0, 169.0, 68.0, float(p1m), float(pvm)))
        p1f, pvf, _ = compute_chhabra_2014_predicted(age, 0.0, 156.0, wt_kg=57.0)
        profiles.append(_make_base_profile(f"NI_CHH_F_A{int(age)}", "North_India_Chhabra2014", age, 0.0, 156.0, 57.0, float(p1f), float(pvf)))

    return pd.DataFrame(profiles)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 102)
    print("STAGE 1B: REGIONAL SOUTH INDIA (VELLORE 2023) vs NORTH INDIA (CHHABRA 2014) vs WESTERN AUDIT")
    print("=" * 102)

    eng, gate, enc, head, means, stds = _load_v2()
    df_prof = build_regional_profiles()

    detail_rows = []
    summary_rows = []
    for region_lbl in ["South_India_Vellore2023", "North_India_Chhabra2014"]:
        sub = df_prof[df_prof["region"] == region_lbl].copy().reset_index(drop=True)
        for std in STANDARDS:
            m = compute_spirometry_reference_metrics(
                sub["pre_fev1_l"], sub["pre_fvc_l"], sub["age"], sub["sex_male"],
                sub["height_cm"], wt_kg=sub["weight_kg"], standard=std,
            )
            sub_e = sub.copy()
            sub_e["pre_fev1_pct_pred"] = m["fev1_pct_pred"]
            sub_e["pre_fvc_pct_pred"] = m["fvc_pct_pred"]
            probs, rt = _infer_v2(eng, gate, enc, head, means, stds, sub_e, "A+B+C")
            preds = [TIER1_CLASSES[int(i)] for i in np.argmax(probs, axis=1)]
            acts = rt["action"].tolist()

            n = len(sub)
            n_healthy = sum(p == "Healthy" for p in preds)
            n_mimic = sum(p == "Non-Obstructive Mimic" for p in preds)
            n_ct = sum(a == "a2_CT_Tier2" for a in acts)
            n_a0 = sum(a == "a0_NonCT_Diagnosis" for a in acts)
            n_lln_fvc = int(np.sum(m["below_lln_fvc"]))
            n_lln_rat = int(np.sum(m["below_lln_ratio"]))
            summary_rows.append({
                "Cohort": region_lbl,
                "Equation": std,
                "N_Checked": n,
                "Mean_FEV1_Pct": round(float(np.mean(m["fev1_pct_pred"])), 1),
                "Mean_FVC_Pct": round(float(np.mean(m["fvc_pct_pred"])), 1),
                "Below_LLN_FVC": _kn(n_lln_fvc, n),
                "Below_LLN_Ratio": _kn(n_lln_rat, n),
                "Healthy_OK": _kn(n_healthy, n),
                "False_Mimic": _kn(n_mimic, n),
                "False_CT_a2": _kn(n_ct, n),
                "Cleared_a0": _kn(n_a0, n),
            })
            for i in range(n):
                detail_rows.append({
                    "patient_id": sub.loc[i, "patient_id"],
                    "region": region_lbl,
                    "age": sub.loc[i, "age"],
                    "sex_male": sub.loc[i, "sex_male"],
                    "height_cm": sub.loc[i, "height_cm"],
                    "fev1_l": round(float(sub.loc[i, "pre_fev1_l"]), 2),
                    "fvc_l": round(float(sub.loc[i, "pre_fvc_l"]), 2),
                    "equation": std,
                    "fev1_pct_pred": round(float(m["fev1_pct_pred"][i]), 1),
                    "fvc_pct_pred": round(float(m["fvc_pct_pred"][i]), 1),
                    "fvc_z": round(float(m["fvc_z"][i]), 2),
                    "lln_fvc_l": round(float(m["lln_fvc_l"][i]), 2),
                    "below_lln_fvc": bool(m["below_lln_fvc"][i]),
                    "pred_class": preds[i],
                    "action": acts[i],
                })

    # Re-evaluate REAL NHANES 2011-2012 Non-Hispanic Asian (RIDRETH3 == 6, N=583) under all 3 equations
    df_nh = pd.read_csv(DATA_DIR / "nhanes" / "nhanes_2007_2012_tier1.csv")
    df_nh = df_nh[df_nh["cycle"] == "2011-2012"].copy()
    df_nh["SEQN"] = df_nh["patient_id"].str.extract(r"(\d+)$").astype(int)
    demo_g = pd.read_sas(DATA_DIR / "nhanes" / "raw_xpt" / "DEMO_G.xpt", format="xport", encoding="latin1")[["SEQN", "RIDRETH3"]]
    bmx_g = pd.read_sas(DATA_DIR / "nhanes" / "raw_xpt" / "BMX_G.xpt", format="xport", encoding="latin1")[["SEQN", "BMXHT", "BMXWT"]]
    demo_g["SEQN"] = demo_g["SEQN"].astype(int); bmx_g["SEQN"] = bmx_g["SEQN"].astype(int)
    df_as = df_nh.merge(demo_g, on="SEQN", how="left").merge(bmx_g, on="SEQN", how="left")
    df_as = df_as[df_as["RIDRETH3"] == 6].copy().reset_index(drop=True)

    y_as = df_as["label_idx"].to_numpy(dtype=int)
    h_all = y_as == 0
    # Clinically healthy (normal ratio >= 0.70, no diagnosis, no chronic respiratory symptoms)
    sym_cols = [c for c in ["chronic_cough_3mo", "chronic_phlegm_3mo", "wheeze_12m", "dyspnea_exertional"] if c in df_as.columns]
    no_sym = (df_as[sym_cols].fillna(0).sum(axis=1) == 0).to_numpy()
    clin_h = h_all & no_sym & (df_as["pre_fev1_fvc"].fillna(1.0) >= 0.70).to_numpy()
    obstr = np.isin(y_as, [1, 3]) & (df_as["pre_fev1_fvc"].fillna(1.0) < 0.70).to_numpy()

    for std in STANDARDS:
        m = compute_spirometry_reference_metrics(
            df_as["pre_fev1_l"], df_as["pre_fvc_l"], df_as["age"], df_as["sex_male"],
            df_as["BMXHT"], wt_kg=df_as["BMXWT"], standard=std,
        )
        df_e = df_as.copy()
        df_e["pre_fev1_pct_pred"] = m["fev1_pct_pred"]
        df_e["pre_fvc_pct_pred"] = m["fvc_pct_pred"]
        probs, rt = _infer_v2(eng, gate, enc, head, means, stds, df_e, "A+B+C")
        pred_i = np.argmax(probs, axis=1)
        ct_esc = (rt["action"] == "a2_CT_Tier2").to_numpy()
        a0_clr = (rt["action"] == "a0_NonCT_Diagnosis").to_numpy()

        summary_rows.append({
            "Cohort": f"NHANES_2011_2012_Asian (N={len(df_as)})",
            "Equation": std,
            "N_Checked": len(df_as),
            "Mean_FEV1_Pct": round(float(np.nanmean(m["fev1_pct_pred"][h_all])), 1),
            "Mean_FVC_Pct": round(float(np.nanmean(m["fvc_pct_pred"][h_all])), 1),
            "Below_LLN_FVC": _kn(int(np.nansum(m["below_lln_fvc"][clin_h])), int(clin_h.sum())),
            "Below_LLN_Ratio": _kn(int(np.nansum(m["below_lln_ratio"][clin_h])), int(clin_h.sum())),
            "Healthy_OK": _kn(int((pred_i[h_all] == 0).sum()), int(h_all.sum())),
            "False_Mimic": _kn(int((pred_i[clin_h] == 4).sum()), int(clin_h.sum())),
            "False_CT_a2": _kn(int((clin_h & ct_esc).sum()), int(clin_h.sum())),
            "Cleared_a0": _kn(int((h_all & a0_clr).sum()), int(h_all.sum())),
        })
        print(f"  [NHANES Asian, {std}] Obstr Caught: {_kn(int((pred_i[obstr] != 0).sum()), int(obstr.sum()))} | Clin-Healthy False Mimic: {_kn(int((pred_i[clin_h] == 4).sum()), int(clin_h.sum()))} | False CT: {_kn(int((clin_h & ct_esc).sum()), int(clin_h.sum()))}")

    df_sum = pd.DataFrame(summary_rows)
    df_det = pd.DataFrame(detail_rows)
    df_sum.to_csv(OUT_DIR / "regional_india_south_vs_north_audit.csv", index=False)
    df_det.to_csv(OUT_DIR / "regional_india_profiles_detail.csv", index=False)

    print("\n--- Regional South vs North India vs Western Audit Summary ---")
    print(df_sum.to_string(index=False))
    print(f"\n[OK] Saved -> {OUT_DIR / 'regional_india_south_vs_north_audit.csv'}")


if __name__ == "__main__":
    main()
