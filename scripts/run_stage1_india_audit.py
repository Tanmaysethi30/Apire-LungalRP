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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration_conformal import MaskConditionalConformalGate
from src.clinical_schema import ALL_TIER1_FEATURES, TIER1_CLASSES, evaluate_ct_red_flags
from src.config import CHECKPOINTS_DIR, DATA_DIR, NHANES_RAW_DIR
from src.datasets_clinical import _read_xpt_clean, load_or_build_nhanes_tier1
from src.datasets_lasi_india import load_lasi_wave1_india
from src.fusion_model import ClinicalTabularEncoder
from src.indian_spirometry import compute_spirometry_pct_pred
from src.tier1_v2_features import ALL_TIER1_V2_FEATURES, apply_v2_availability_mask
from scripts.train_tier1_v2 import Tier1V2GBDTEnsemble  # noqa: F401

V2_CKPT_DIR = CHECKPOINTS_DIR / "tier1_v2"
EXT_OUT_DIR = ROOT / "outputs" / "external_validation"


def _load_v2():
    eng = joblib.load(V2_CKPT_DIR / "tier1_v2_ensemble.joblib")
    bundle = joblib.load(V2_CKPT_DIR / "tier1_v2_conformal_gate.joblib")
    gate: MaskConditionalConformalGate = bundle["gate"]
    ck = torch.load(V2_CKPT_DIR / "clinical_tabular_encoder_v2.pt", map_location="cpu", weights_only=False)
    enc = ClinicalTabularEncoder(len(ALL_TIER1_V2_FEATURES), 128)
    enc.load_state_dict(ck["encoder_state_dict"]); enc.eval()
    head = nn.Linear(128, 5); head.load_state_dict(ck["head_state_dict"]); head.eval()
    return eng, gate, enc, head, ck["means"], ck["stds"], bundle["train_priors"]


@torch.no_grad()
def _infer_v2(eng, gate, enc, head, means, stds, df: pd.DataFrame, reg: str = "A+B+C"):
    xm = apply_v2_availability_mask(df, reg)
    raw = eng.predict_raw_proba(xm)
    pg = gate.calibrate(reg, raw).astype(np.float64)
    pg /= pg.sum(axis=1, keepdims=True)
    arr = xm[ALL_TIER1_V2_FEATURES].to_numpy(dtype=np.float32)
    obs = (~np.isnan(arr)).astype(np.float32)
    safe = np.where(np.isnan(arr), means[None, :], arr)
    z = np.clip((safe - means[None, :]) / stds[None, :], -8.0, 8.0) * obs
    p_nn = F.softmax(head(enc(torch.from_numpy(z), torch.from_numpy(obs))), dim=-1).cpu().numpy().astype(np.float64)
    p_nn /= p_nn.sum(axis=1, keepdims=True)
    ph = 0.70 * pg + 0.30 * p_nn
    ph /= ph.sum(axis=1, keepdims=True)
    rt = gate.predict_sets_and_route(reg, raw, xm)
    return ph, rt


def _kn(k: int, n: int) -> str:
    return f"{k}/{n} ({100.0 * k / n:.2f}%)" if n > 0 else "0/0 (NA)"


def run_asian_subgroup_ablation(eng, gate, enc, head, means, stds) -> Tuple[pd.DataFrame, Dict]:
    """
    1B. Real Non-Hispanic Asian (RIDRETH3 == 6) subgroup audit on locked NHANES 2011-2012.
    Directly compares Western Hankinson (1999) vs. Indian Chhabra (2014) on identical raw FEV1/FVC (L).
    """
    df_nh = load_or_build_nhanes_tier1()
    df_11 = df_nh[df_nh["cycle"] == "2011-2012"].copy().reset_index(drop=True)
    df_11["SEQN"] = df_11["patient_id"].str.replace("NHANES_", "", regex=False).astype(int)

    demo_g = _read_xpt_clean(NHANES_RAW_DIR / "DEMO_G.xpt")[["SEQN", "RIDRETH3"]]
    bmx_g = _read_xpt_clean(NHANES_RAW_DIR / "BMX_G.xpt")[["SEQN", "BMXHT", "BMXWT"]]
    df_11 = df_11.merge(demo_g, on="SEQN", how="left").merge(bmx_g, on="SEQN", how="left")

    df_asian = df_11[df_11["RIDRETH3"] == 6].copy().reset_index(drop=True)
    n_tot = len(df_asian)
    n_h = int((df_asian["label_name"] == "Healthy").sum())
    n_d = int((df_asian["label_name"] != "Healthy").sum())

    # Clinically healthy Asian adults (normal ratio >= 0.70, no chronic symptoms, no COPD/Asthma/CHF label)
    clin_healthy = (
        (df_asian["label_name"] == "Healthy")
        & (df_asian["pre_fev1_fvc"] >= 0.70)
        & (df_asian["chronic_cough_3mo"].fillna(0) == 0)
        & (df_asian["wheeze_12m"].fillna(0) == 0)
        & (df_asian["chf_history"].fillna(0) == 0)
    ).to_numpy()
    obstructed = (df_asian["label_name"].isin(["COPD", "Asthma+COPD"]) & (df_asian["pre_fev1_fvc"] < 0.70)).to_numpy()

    rows = []
    for std_key, std_lbl in [("western_hankinson", "Western Hankinson (1999)"), ("indian_chhabra_2014", "Indian Chhabra (2014)")]:
        df_arm = df_asian.copy()
        fev1_p, fvc_p = compute_spirometry_pct_pred(
            df_arm["pre_fev1_l"], df_arm["pre_fvc_l"],
            df_arm["age"], df_arm["sex_male"],
            df_arm["BMXHT"], wt_kg=df_arm["BMXWT"], bmi=df_arm["bmi"],
            standard=std_key,
        )
        df_arm["pre_fev1_pct_pred"] = fev1_p
        df_arm["pre_fvc_pct_pred"] = fvc_p

        probs, rt = _infer_v2(eng, gate, enc, head, means, stds, df_arm, "A+B+C")
        pred = np.argmax(probs, axis=1)

        false_fvc80 = int((df_arm.loc[clin_healthy, "pre_fvc_pct_pred"] < 80.0).sum())
        false_mimic = int((pred[clin_healthy] == 4).sum())
        false_ct = int((rt.loc[clin_healthy, "action"] == "a2_CT_Tier2").sum())
        healthy_spec = int((pred[df_asian["label_name"] == "Healthy"] == 0).sum())
        obs_caught = int((pred[obstructed] != 0).sum())
        obs_copd_spec = int(np.isin(pred[obstructed], [1, 3]).sum())

        rows.append({
            "Reference_Equation": std_lbl,
            "N_Asian_Total": n_tot,
            "N_Clin_Healthy": int(clin_healthy.sum()),
            "False_FVC_lt80_Healthy": _kn(false_fvc80, int(clin_healthy.sum())),
            "False_Mimic_Pred_Healthy": _kn(false_mimic, int(clin_healthy.sum())),
            "False_CT_Esc_Healthy": _kn(false_ct, int(clin_healthy.sum())),
            "All_Asian_Healthy_Spec": _kn(healthy_spec, n_h),
            "Obstructed_COPD_ACO_Caught": _kn(obs_caught, int(obstructed.sum())),
            "Obstructed_COPD_ACO_Exact": _kn(obs_copd_spec, int(obstructed.sum())),
            "Mean_FVC_Pct_Healthy": round(float(np.nanmean(df_arm.loc[clin_healthy, "pre_fvc_pct_pred"])), 1),
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(EXT_OUT_DIR / "stage1_nhanes_asian_chhabra_vs_hankinson.csv", index=False)
    meta = {"n_total": n_tot, "n_healthy": n_h, "n_diseased": n_d, "n_clin_healthy": int(clin_healthy.sum()), "n_obstructed": int(obstructed.sum())}
    return df_out, meta


def build_20_indian_vignettes() -> List[Dict]:
    """20 physiologically realistic Indian OPD & Rural PHC clinical vignettes (zero fabrication of labels)."""
    v = [
        # 5 Healthy Indian Adults (average Indian height 152-172 cm; normal Indian volumes, low vs US Hankinson)
        {"id": "IN_H01", "group": "Healthy_Indian", "age": 38, "sex_male": 0, "ht_cm": 154, "wt_kg": 56, "smoking_status": 0, "pack_years": 0, "pre_fev1_l": 1.98, "pre_fvc_l": 2.40, "expected": "Healthy"},
        {"id": "IN_H02", "group": "Healthy_Indian", "age": 45, "sex_male": 1, "ht_cm": 165, "wt_kg": 66, "smoking_status": 0, "pack_years": 0, "pre_fev1_l": 2.68, "pre_fvc_l": 3.30, "expected": "Healthy"},
        {"id": "IN_H03", "group": "Healthy_Indian", "age": 52, "sex_male": 0, "ht_cm": 152, "wt_kg": 58, "smoking_status": 0, "pack_years": 0, "pre_fev1_l": 1.68, "pre_fvc_l": 2.05, "expected": "Healthy"},
        {"id": "IN_H04", "group": "Healthy_Indian", "age": 41, "sex_male": 1, "ht_cm": 167, "wt_kg": 68, "smoking_status": 0, "pack_years": 0, "pre_fev1_l": 2.86, "pre_fvc_l": 3.52, "expected": "Healthy"},
        {"id": "IN_H05", "group": "Healthy_Indian", "age": 34, "sex_male": 0, "ht_cm": 156, "wt_kg": 54, "smoking_status": 0, "pack_years": 0, "pre_fev1_l": 2.15, "pre_fvc_l": 2.58, "expected": "Healthy"},
        # 5 Non-smoking rural Indian women with Biomass COPD-P
        {"id": "IN_B01", "group": "Biomass_COPD_P", "age": 58, "sex_male": 0, "ht_cm": 153, "wt_kg": 52, "smoking_status": 0, "pack_years": 0, "biomass_exposure_yrs": 28, "chronic_cough_3mo": 1, "chronic_phlegm_3mo": 1, "dyspnea_exertional": 1, "wheeze_12m": 1, "pre_fev1_l": 1.05, "pre_fvc_l": 1.78, "expected": "COPD"},
        {"id": "IN_B02", "group": "Biomass_COPD_P", "age": 62, "sex_male": 0, "ht_cm": 150, "wt_kg": 49, "smoking_status": 0, "pack_years": 0, "biomass_exposure_yrs": 35, "chronic_cough_3mo": 1, "dyspnea_exertional": 1, "pre_fev1_l": 0.92, "pre_fvc_l": 1.62, "expected": "COPD"},
        {"id": "IN_B03", "group": "Biomass_COPD_P", "age": 51, "sex_male": 0, "ht_cm": 155, "wt_kg": 57, "smoking_status": 0, "pack_years": 0, "biomass_exposure_yrs": 20, "chronic_cough_3mo": 1, "wheeze_12m": 1, "pre_fev1_l": 1.28, "pre_fvc_l": 1.98, "expected": "COPD"},
        {"id": "IN_B04", "group": "Biomass_COPD_P", "age": 64, "sex_male": 0, "ht_cm": 149, "wt_kg": 50, "smoking_status": 0, "pack_years": 0, "biomass_exposure_yrs": 32, "chronic_phlegm_3mo": 1, "dyspnea_exertional": 1, "mmrc_score": 2, "pre_fev1_l": 0.88, "pre_fvc_l": 1.56, "expected": "COPD"},
        {"id": "IN_B05", "group": "Biomass_COPD_P", "age": 55, "sex_male": 0, "ht_cm": 154, "wt_kg": 54, "smoking_status": 0, "pack_years": 0, "biomass_exposure_yrs": 24, "chronic_cough_3mo": 1, "dyspnea_exertional": 1, "pre_fev1_l": 1.18, "pre_fvc_l": 1.88, "expected": "COPD"},
        # 5 Post-TB Lung Disease (PTLD / COPD-I) — must trigger deterministic Tier 2 CT escalation (Phi_CT = 1)
        {"id": "IN_TB01", "group": "PTLD_COPD_I", "age": 48, "sex_male": 1, "ht_cm": 166, "wt_kg": 54, "smoking_status": 0, "pack_years": 0, "prior_tb_history": 1, "chronic_cough_3mo": 1, "dyspnea_exertional": 1, "pre_fev1_l": 1.45, "pre_fvc_l": 2.38, "expected": "COPD/Mimic"},
        {"id": "IN_TB02", "group": "PTLD_COPD_I", "age": 54, "sex_male": 0, "ht_cm": 155, "wt_kg": 48, "smoking_status": 0, "pack_years": 0, "prior_tb_history": 1, "chronic_phlegm_3mo": 1, "pre_fev1_l": 1.25, "pre_fvc_l": 1.62, "expected": "Mimic"},
        {"id": "IN_TB03", "group": "PTLD_COPD_I", "age": 60, "sex_male": 1, "ht_cm": 168, "wt_kg": 58, "smoking_status": 1, "pack_years": 12, "prior_tb_history": 1, "daily_purulent_sputum": 1, "pre_fev1_l": 1.18, "pre_fvc_l": 2.15, "expected": "COPD/Mimic"},
        {"id": "IN_TB04", "group": "PTLD_COPD_I", "age": 43, "sex_male": 1, "ht_cm": 164, "wt_kg": 52, "smoking_status": 0, "pack_years": 0, "prior_tb_history": 1, "hemoptysis": 1, "pre_fev1_l": 1.85, "pre_fvc_l": 2.35, "expected": "Mimic"},
        {"id": "IN_TB05", "group": "PTLD_COPD_I", "age": 57, "sex_male": 0, "ht_cm": 152, "wt_kg": 46, "smoking_status": 0, "pack_years": 0, "prior_tb_history": 1, "dyspnea_exertional": 1, "pre_fev1_l": 0.95, "pre_fvc_l": 1.38, "expected": "COPD/Mimic"},
        # 5 SWORD-style Uncontrolled Asthma, ACO, Bronchiectasis & CHF Mimic
        {"id": "IN_SW01", "group": "SWORD_Asthma_ACO_Mimic", "age": 32, "sex_male": 0, "ht_cm": 158, "wt_kg": 60, "smoking_status": 0, "pack_years": 0, "wheeze_12m": 1, "wheeze_sleep_disturb": 1, "allergic_rhinitis_atopy": 1, "bec_cells_ul": 480, "feno_ppb": 62, "pre_fev1_l": 1.82, "pre_fvc_l": 2.55, "bdr_pct": 16.0, "bdr_ml": 290, "expected": "Asthma"},
        {"id": "IN_SW02", "group": "SWORD_Asthma_ACO_Mimic", "age": 56, "sex_male": 1, "ht_cm": 169, "wt_kg": 72, "smoking_status": 2, "pack_years": 25, "wheeze_12m": 1, "allergic_rhinitis_atopy": 1, "bec_cells_ul": 360, "feno_ppb": 42, "pre_fev1_l": 1.55, "pre_fvc_l": 2.65, "bdr_pct": 14.0, "bdr_ml": 220, "expected": "Asthma+COPD"},
        {"id": "IN_SW03", "group": "SWORD_Asthma_ACO_Mimic", "age": 49, "sex_male": 0, "ht_cm": 156, "wt_kg": 55, "smoking_status": 0, "pack_years": 0, "daily_purulent_sputum": 1, "hemoptysis": 1, "chronic_cough_3mo": 1, "pre_fev1_l": 1.48, "pre_fvc_l": 2.02, "expected": "Mimic"},
        {"id": "IN_SW04", "group": "SWORD_Asthma_ACO_Mimic", "age": 68, "sex_male": 1, "ht_cm": 166, "wt_kg": 78, "smoking_status": 1, "pack_years": 8, "chf_history": 1, "chd_history": 1, "dyspnea_exertional": 1, "pre_fev1_l": 1.65, "pre_fvc_l": 2.15, "expected": "Mimic"},
        {"id": "IN_SW05", "group": "SWORD_Asthma_ACO_Mimic", "age": 29, "sex_male": 1, "ht_cm": 170, "wt_kg": 68, "smoking_status": 0, "pack_years": 0, "wheeze_12m": 1, "wheeze_er_visits_12m": 2, "allergic_rhinitis_atopy": 1, "bec_cells_ul": 550, "feno_ppb": 75, "pre_fev1_l": 1.95, "pre_fvc_l": 2.85, "expected": "Asthma"},
    ]
    return v


def run_indian_vignettes(eng, gate, enc, head, means, stds) -> pd.DataFrame:
    vigs = build_20_indian_vignettes()
    rows = []
    for v in vigs:
        rec = {c: np.nan for c in ALL_TIER1_FEATURES}
        for k, val in v.items():
            if k in ALL_TIER1_FEATURES:
                rec[k] = float(val)
        rec["pre_fev1_fvc"] = float(np.clip(v["pre_fev1_l"] / v["pre_fvc_l"], 0.15, 1.05))
        rec["bmi"] = round(v["wt_kg"] / ((v["ht_cm"] / 100.0) ** 2), 1)

        # Evaluate under BOTH Hankinson and Chhabra 2014
        out_pair = {}
        for std_key in ("western_hankinson", "indian_chhabra_2014"):
            rc = dict(rec)
            f1p, fvcp = compute_spirometry_pct_pred(
                v["pre_fev1_l"], v["pre_fvc_l"], v["age"], v["sex_male"], v["ht_cm"], wt_kg=v["wt_kg"], standard=std_key
            )
            rc["pre_fev1_pct_pred"] = float(f1p)
            rc["pre_fvc_pct_pred"] = float(fvcp)
            df_1 = pd.DataFrame([rc])
            p, rt = _infer_v2(eng, gate, enc, head, means, stds, df_1, "A+B+C")
            phi, reasons = evaluate_ct_red_flags(rc)
            out_pair[std_key] = {
                "f1p": float(f1p), "fvcp": float(fvcp),
                "pred": TIER1_CLASSES[int(np.argmax(p[0]))],
                "prob": float(np.max(p[0])),
                "action": str(rt.iloc[0]["action"]),
                "phi_ct": int(phi),
                "reasons": "; ".join(reasons),
            }

        ch = out_pair["indian_chhabra_2014"]
        hk = out_pair["western_hankinson"]
        rows.append({
            "ID": v["id"],
            "Group": v["group"],
            "Expected": v["expected"],
            "FEV1_FVC": round(rec["pre_fev1_fvc"], 3),
            "Hankinson_FVC_Pct": round(hk["fvcp"], 1),
            "Hankinson_Pred": hk["pred"],
            "Hankinson_Action": hk["action"],
            "Chhabra_FVC_Pct": round(ch["fvcp"], 1),
            "Chhabra_Pred": ch["pred"],
            "Chhabra_Action": ch["action"],
            "Phi_CT": ch["phi_ct"],
            "Red_Flag_Reason": ch["reasons"] or "None",
        })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(EXT_OUT_DIR / "stage1_indian_20_vignettes.csv", index=False)
    return df_out


def main() -> None:
    EXT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 102)
    print("STAGE 1: INDIA & SOUTH ASIA SPIROMETRY CALIBRATION, ASIAN SUBGROUP & 20 INDIAN VIGNETTES")
    print("=" * 102)

    eng, gate, enc, head, means, stds, _ = _load_v2()

    # 1B: Real Asian subgroup ablation
    df_asian, ameta = run_asian_subgroup_ablation(eng, gate, enc, head, means, stds)
    print(f"\n--- 1B. NHANES 2011-2012 Non-Hispanic Asian (RIDRETH3==6, N={ameta['n_total']}) ---")
    print(df_asian.to_string(index=False))

    # 1C: 20 Indian Clinical Vignettes
    df_vig = run_indian_vignettes(eng, gate, enc, head, means, stds)
    print("\n--- 1C. 20 Indian OPD / Rural PHC Clinical Vignettes ---")
    print(df_vig[["ID", "Group", "FEV1_FVC", "Hankinson_FVC_Pct", "Hankinson_Pred", "Chhabra_FVC_Pct", "Chhabra_Pred", "Chhabra_Action", "Phi_CT"]].to_string(index=False))
    ptld = df_vig[df_vig["Group"] == "PTLD_COPD_I"]
    h_in = df_vig[df_vig["Group"] == "Healthy_Indian"]
    bm_in = df_vig[df_vig["Group"] == "Biomass_COPD_P"]
    print(f"\n[*] Healthy Indian cleared a0: Hankinson={int((h_in['Hankinson_Action']=='a0_NonCT_Diagnosis').sum())}/5 -> Chhabra={int((h_in['Chhabra_Action']=='a0_NonCT_Diagnosis').sum())}/5")
    print(f"[*] Biomass COPD-P detected as COPD: {int((bm_in['Chhabra_Pred']=='COPD').sum())}/5 | Caught as Disease: {int((bm_in['Chhabra_Pred']!='Healthy').sum())}/5")
    print(f"[*] PTLD deterministic CT escalation (Phi_CT=1): {int((ptld['Phi_CT']==1).sum())}/5")

    # 1D: LASI Wave 1 India loader check
    df_lasi, lasi_meta = load_lasi_wave1_india()
    pd.DataFrame([lasi_meta]).to_csv(EXT_OUT_DIR / "stage1_lasi_status.csv", index=False)
    print(f"\n--- 1D. LASI Wave 1 India Loader Status: {lasi_meta['status']} ---")


if __name__ == "__main__":
    main()
