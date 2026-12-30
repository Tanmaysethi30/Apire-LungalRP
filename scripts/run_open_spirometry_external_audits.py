"""Stage 2: Zero-shot external validation on AWARE (Pre/Post-BD + BDR%) & PulmoPred (IPCR Kolkata, India)."""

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
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clinical_schema import ALL_TIER1_FEATURES, TIER1_CLASSES
from src.config import CHECKPOINTS_DIR, DATA_DIR
from src.fusion_model import ClinicalTabularEncoder
from src.tier1_v2_features import ALL_TIER1_V2_FEATURES, apply_v2_availability_mask
from scripts.train_tier1_v2 import Tier1V2GBDTEnsemble  # noqa: F401

OUT_DIR = ROOT / "outputs" / "final_pre_jipmer_package"
V2_DIR = CHECKPOINTS_DIR / "tier1_v2"
AWARE_CSV = DATA_DIR / "external_aware" / "aware_csa.csv"
PP_DIR = DATA_DIR / "external_pulmopred"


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
def _infer_all_3(eng, gate, enc, head, means, stds, df: pd.DataFrame, reg: str = "A+B+C"):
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


def run_aware_audit(eng, gate, enc, head, means, stds) -> Dict:
    print("\n" + "=" * 102)
    print("STAGE 2A: AWARE EXTERNAL PRE/POST-BD + BDR% SPIROMETRY AUDIT")
    print("=" * 102)
    raw = pd.read_csv(AWARE_CSV, low_memory=False)
    n_raw = len(raw)

    age = pd.to_numeric(raw["Calculated age (years):"], errors="coerce")
    m_adult = age >= 18.0
    n_ped = int((~m_adult).sum())
    df = raw.loc[m_adult].copy().reset_index(drop=True)

    f1 = pd.to_numeric(df["Baseline FEV1 (liters):"], errors="coerce")
    fvc = pd.to_numeric(df["Baseline FVC (liters):"], errors="coerce")
    rat = f1 / fvc.replace(0, np.nan)
    m_valid = f1.notna() & fvc.notna() & (f1 > 0.1) & (fvc > 0.1) & (rat >= 0.05) & (rat <= 1.05)
    n_inv = int((~m_valid).sum())
    df = df.loc[m_valid].copy().reset_index(drop=True)

    # Deduplicate to 1 baseline test per adult patient? Keep unique patient count clearly logged too
    out = pd.DataFrame(np.nan, index=range(len(df)), columns=ALL_TIER1_FEATURES, dtype=np.float64)
    out["patient_id"] = df["AWARE STUDY ID:"].astype(str)
    out["age"] = pd.to_numeric(df["Calculated age (years):"], errors="coerce").to_numpy()
    out["sex_male"] = (df["Sex:"].astype(str).str.strip().str.lower() == "male").astype(float).to_numpy()
    ht = pd.to_numeric(df["Height (cm):"], errors="coerce")
    wt = pd.to_numeric(df["Weight (kg):"], errors="coerce")
    out["bmi"] = (wt / ((ht / 100.0) ** 2)).replace([np.inf, -np.inf], np.nan).to_numpy()
    out["pre_fev1_l"] = pd.to_numeric(df["Baseline FEV1 (liters):"], errors="coerce").to_numpy()
    out["pre_fvc_l"] = pd.to_numeric(df["Baseline FVC (liters):"], errors="coerce").to_numpy()
    out["pre_fev1_fvc"] = (out["pre_fev1_l"] / out["pre_fvc_l"]).to_numpy()
    out["pre_fev1_pct_pred"] = pd.to_numeric(df["Baseline FEV1 (%pred):"], errors="coerce").to_numpy()
    out["pre_fvc_pct_pred"] = pd.to_numeric(df["Baseline FVC (%pred):"], errors="coerce").to_numpy()
    out["post_fev1_l"] = pd.to_numeric(df["Post FEV1 (liters):"], errors="coerce").to_numpy()
    out["post_fvc_l"] = pd.to_numeric(df["Post FVC (liters):"], errors="coerce").to_numpy()
    out["post_fev1_fvc"] = (out["post_fev1_l"] / np.where(out["post_fvc_l"] > 0, out["post_fvc_l"], np.nan)).to_numpy()
    out["post_fev1_pct_pred"] = pd.to_numeric(df["Post FEV1 (%pred):"], errors="coerce").to_numpy()
    out["bdr_pct"] = pd.to_numeric(df["BDR (as percent of baseline FEV1)"], errors="coerce").to_numpy()
    out["bdr_ml"] = (pd.to_numeric(df["BDR (liters)"], errors="coerce") * 1000.0).to_numpy()

    is_asian = (df["Race/ethnicity: (choice=Asian)"].astype(str).str.strip() == "Checked").to_numpy()
    part_lbl = df["Participant:"].astype(str).to_numpy()

    # Objective Pre/Post-BD spirometric ground-truth phenotypes
    bdr_pos = (out["bdr_pct"].fillna(-999) >= 12.0) & (out["bdr_ml"].fillna(-999) >= 200.0)
    post_obstr = out["post_fev1_fvc"].notna() & (out["post_fev1_fvc"] < 0.70)
    pre_obstr = out["pre_fev1_fvc"] < 0.70
    restrict = (out["pre_fev1_fvc"] >= 0.70) & (out["pre_fvc_pct_pred"].notna()) & (out["pre_fvc_pct_pred"] < 80.0)
    normal_sp = (out["pre_fev1_fvc"] >= 0.70) & (out["pre_fvc_pct_pred"].fillna(0) >= 80.0) & (~bdr_pos)

    pmap, rt = _infer_all_3(eng, gate, enc, head, means, stds, out, "A+B+C")
    sets = rt["conformal_set_names"].tolist()
    acts = rt["action"].to_numpy()

    n_uniq = int(df["AWARE STUDY ID:"].nunique())
    print(f"[*] Attrition: Raw={n_raw} -> Ped(<18) excl={n_ped} -> Invalid excl={n_inv} -> Adults={len(df)} (unique IDs={n_uniq}, Asian={int(is_asian.sum())})")
    print(f"    Phenotypes: Normal={int(normal_sp.sum())} | BDR+={int(bdr_pos.sum())} | Post-BD Obstr={int(post_obstr.sum())} | Pre-BD Obstr={int(pre_obstr.sum())} | Restrictive/PRISm={int(restrict.sum())}")

    rows = []
    for m_lbl, probs in pmap.items():
        pred = np.argmax(probs, axis=1)
        # Conformal coverage against objective phenotype
        cov_norm = sum("Healthy" in sets[i] for i in np.where(normal_sp)[0])
        cov_bdr = sum(("Asthma" in sets[i]) or ("Asthma+COPD" in sets[i]) for i in np.where(bdr_pos)[0])
        cov_post = sum(("COPD" in sets[i]) or ("Asthma+COPD" in sets[i]) for i in np.where(post_obstr)[0])
        cov_rest = sum("Non-Obstructive Mimic" in sets[i] for i in np.where(restrict)[0])
        # Clinical binary AUROC: Healthy Control vs Obstructive/Asthma/COPD/CF
        m_hc = (part_lbl == "Control / healthy / no pulmonary disease")
        m_dis = np.isin(part_lbl, ["Asthma", "COPD", "CF"])
        auc_hc = float(roc_auc_score(m_dis[m_hc | m_dis].astype(int), 1.0 - probs[m_hc | m_dis, 0])) if (m_hc.any() and m_dis.any()) else float("nan")
        rows.append({
            "Cohort": "AWARE_PrePostBD_Adults",
            "Model": m_lbl,
            "N_Rows": len(df),
            "N_Unique_IDs": n_uniq,
            "N_Asian": int(is_asian.sum()),
            "Normal_Spec": _kn(int((pred[normal_sp] == 0).sum()), int(normal_sp.sum())),
            "PreBD_Obstr_Caught_COPD_ACO": _kn(int(np.isin(pred[pre_obstr], [1, 3]).sum()), int(pre_obstr.sum())),
            "PostBD_Obstr_Caught_COPD_ACO": _kn(int(np.isin(pred[post_obstr], [1, 3]).sum()), int(post_obstr.sum())),
            "BDR_Pos_Caught_Asthma_ACO": _kn(int(np.isin(pred[bdr_pos], [2, 3]).sum()), int(bdr_pos.sum())),
            "Restrict_PRISm_Mimic": _kn(int((pred[restrict] == 4).sum()), int(restrict.sum())),
            "Restrict_CT_Escalated": _kn(int((restrict & (acts == "a2_CT_Tier2")).sum()), int(restrict.sum())),
            "Conf_Cov_Normal": _kn(cov_norm, int(normal_sp.sum())),
            "Conf_Cov_BDR_Pos": _kn(cov_bdr, int(bdr_pos.sum())),
            "Conf_Cov_PostBD_Obstr": _kn(cov_post, int(post_obstr.sum())),
            "Conf_Cov_Restrict": _kn(cov_rest, int(restrict.sum())),
            "Clinical_Dis_vs_Ctrl_AUROC": round(auc_hc, 4),
            "Asian_Normal_Spec": _kn(int((pred[normal_sp & is_asian] == 0).sum()), int((normal_sp & is_asian).sum())),
        })
    dfa = pd.DataFrame(rows)
    dfa.to_csv(OUT_DIR / "stage2a_aware_prepostbd_results.csv", index=False)
    print(dfa[["Model", "Normal_Spec", "PreBD_Obstr_Caught_COPD_ACO", "PostBD_Obstr_Caught_COPD_ACO", "BDR_Pos_Caught_Asthma_ACO", "Restrict_PRISm_Mimic", "Restrict_CT_Escalated", "Clinical_Dis_vs_Ctrl_AUROC"]].to_string(index=False))
    return {"raw": n_raw, "excluded": n_ped + n_inv, "retained": len(df), "unique": n_uniq, "df": dfa}


def run_pulmopred_audit(eng, gate, enc, head, means, stds) -> Dict:
    print("\n" + "=" * 102)
    print("STAGE 2B: PULMOPRED (IPCR HOSPITAL, KOLKATA, INDIA) REAL INDIAN PFT AUDIT")
    print("=" * 102)
    p_ono = PP_DIR / "PFT_O_NO.csv"
    p_obs = PP_DIR / "PFT_Obstructive.csv"
    rows = []

    # 1. PFT_O_NO.csv (Obstructive vs Non-Obstructive, N=1,326)
    df1 = pd.read_csv(p_ono)
    n1_raw = len(df1)
    f1 = pd.to_numeric(df1["FEV1PreVal"], errors="coerce")
    fvc = pd.to_numeric(df1["FVCPreVal"], errors="coerce")
    rat = f1 / fvc.replace(0, np.nan)
    m1 = f1.notna() & fvc.notna() & (f1 > 0.1) & (fvc > 0.1) & (rat >= 0.05) & (rat <= 1.05)
    df1 = df1.loc[m1].copy().reset_index(drop=True)
    df1 = df1.drop_duplicates("PID").reset_index(drop=True)
    n1_excl = n1_raw - len(df1)

    x1 = pd.DataFrame(np.nan, index=range(len(df1)), columns=ALL_TIER1_FEATURES, dtype=np.float64)
    x1["patient_id"] = df1["PID"].astype(str)
    x1["pre_fev1_l"] = pd.to_numeric(df1["FEV1PreVal"], errors="coerce").to_numpy()
    x1["pre_fvc_l"] = pd.to_numeric(df1["FVCPreVal"], errors="coerce").to_numpy()
    x1["pre_fev1_fvc"] = (x1["pre_fev1_l"] / x1["pre_fvc_l"]).to_numpy()
    x1["pre_fev1_pct_pred"] = pd.to_numeric(df1["FEV1PrePercent"], errors="coerce").clip(10, 180).to_numpy()
    x1["pre_fvc_pct_pred"] = pd.to_numeric(df1["FVCPrePercent"], errors="coerce").clip(10, 180).to_numpy()
    x1["post_fev1_l"] = pd.to_numeric(df1["FEV1PostVal"], errors="coerce").to_numpy()
    x1["post_fvc_l"] = pd.to_numeric(df1["FVCPostVal"], errors="coerce").to_numpy()
    x1["post_fev1_fvc"] = (x1["post_fev1_l"] / np.where(x1["post_fvc_l"] > 0, x1["post_fvc_l"], np.nan)).to_numpy()
    x1["post_fev1_pct_pred"] = pd.to_numeric(df1["FEV1PostPercent"], errors="coerce").clip(10, 180).to_numpy()
    x1["bdr_ml"] = ((x1["post_fev1_l"] - x1["pre_fev1_l"]) * 1000.0).to_numpy()
    x1["bdr_pct"] = (((x1["post_fev1_l"] - x1["pre_fev1_l"]) / np.where(x1["pre_fev1_l"] > 0, x1["pre_fev1_l"], np.nan)) * 100.0).to_numpy()

    y_o = (df1["Label"].astype(str) == "O").to_numpy()
    pmap1, rt1 = _infer_all_3(eng, gate, enc, head, means, stds, x1, "A+B+C")
    for m_lbl, probs in pmap1.items():
        pred = np.argmax(probs, axis=1)
        # Obstructive score = p(COPD) + p(Asthma) + p(ACO)
        ob_score = probs[:, 1] + probs[:, 2] + probs[:, 3]
        auc = float(roc_auc_score(y_o.astype(int), ob_score))
        rows.append({
            "Dataset": "PulmoPred_Kolkata_PFT_O_NO",
            "Model": m_lbl,
            "Raw_Loaded": n1_raw,
            "Excluded": n1_excl,
            "N_Unique_PID": len(df1),
            "N_Obstructive": int(y_o.sum()),
            "N_NonObstructive": int((~y_o).sum()),
            "Obstr_vs_NonObstr_AUROC": round(auc, 4),
            "Obstr_Caught_Any_Disease": _kn(int((pred[y_o] != 0).sum()), int(y_o.sum())),
            "Obstr_Predicted_Obstr": _kn(int(np.isin(pred[y_o], [1, 2, 3]).sum()), int(y_o.sum())),
            "NonObstr_Not_COPD": _kn(int((pred[~y_o] != 1).sum()), int((~y_o).sum())),
            "NonObstr_Predicted_Healthy_or_Mimic": _kn(int(np.isin(pred[~y_o], [0, 4]).sum()), int((~y_o).sum())),
        })

    # 2. PFT_Obstructive.csv (Asthma vs COPD vs A+C, N=2,580)
    df2 = pd.read_csv(p_obs)
    n2_raw = len(df2)
    f2 = pd.to_numeric(df2["FEV1PreValue"], errors="coerce")
    fv2 = pd.to_numeric(df2["FVCPreValue"], errors="coerce")
    r2 = f2 / fv2.replace(0, np.nan)
    m2 = f2.notna() & fv2.notna() & (f2 > 0.1) & (fv2 > 0.1) & (r2 >= 0.05) & (r2 <= 1.05) & df2["Label"].isin(["A", "C", "A+C"])
    df2 = df2.loc[m2].copy().reset_index(drop=True)
    df2 = df2.drop_duplicates("PID").reset_index(drop=True)
    n2_excl = n2_raw - len(df2)

    x2 = pd.DataFrame(np.nan, index=range(len(df2)), columns=ALL_TIER1_FEATURES, dtype=np.float64)
    x2["patient_id"] = df2["PID"].astype(str)
    x2["pre_fev1_l"] = pd.to_numeric(df2["FEV1PreValue"], errors="coerce").to_numpy()
    x2["pre_fvc_l"] = pd.to_numeric(df2["FVCPreValue"], errors="coerce").to_numpy()
    x2["pre_fev1_fvc"] = (x2["pre_fev1_l"] / x2["pre_fvc_l"]).to_numpy()
    x2["pre_fev1_pct_pred"] = pd.to_numeric(df2["FEV1PrePercent"], errors="coerce").clip(10, 180).to_numpy()
    x2["pre_fvc_pct_pred"] = pd.to_numeric(df2["FVCPrePercent"], errors="coerce").clip(10, 180).to_numpy()
    x2["post_fev1_l"] = pd.to_numeric(df2["FEV1PostValue"], errors="coerce").to_numpy()
    x2["post_fvc_l"] = pd.to_numeric(df2["FVCPostValue"], errors="coerce").to_numpy()
    x2["post_fev1_fvc"] = (x2["post_fev1_l"] / np.where(x2["post_fvc_l"] > 0, x2["post_fvc_l"], np.nan)).to_numpy()
    x2["post_fev1_pct_pred"] = pd.to_numeric(df2["FEV1PostPercent"], errors="coerce").clip(10, 180).to_numpy()
    x2["bdr_ml"] = ((x2["post_fev1_l"] - x2["pre_fev1_l"]) * 1000.0).to_numpy()
    x2["bdr_pct"] = (((x2["post_fev1_l"] - x2["pre_fev1_l"]) / np.where(x2["pre_fev1_l"] > 0, x2["pre_fev1_l"], np.nan)) * 100.0).to_numpy()

    lbl2 = df2["Label"].astype(str).to_numpy()
    pmap2, rt2 = _infer_all_3(eng, gate, enc, head, means, stds, x2, "A+B+C")
    sub_rows = []
    for m_lbl, probs in pmap2.items():
        pred = np.argmax(probs, axis=1)
        m_a = lbl2 == "A"
        m_c = lbl2 == "C"
        m_ac = lbl2 == "A+C"
        m_bin = m_a | m_c
        auc_ac = float(roc_auc_score(m_c[m_bin].astype(int), probs[m_bin, 1] + probs[m_bin, 3] - probs[m_bin, 2]))
        sub_rows.append({
            "Dataset": "PulmoPred_Kolkata_Obstructive_Subtypes",
            "Model": m_lbl,
            "Raw_Loaded": n2_raw,
            "Excluded": n2_excl,
            "N_Unique_PID": len(df2),
            "N_Asthma": int(m_a.sum()),
            "N_COPD": int(m_c.sum()),
            "N_ACO": int(m_ac.sum()),
            "COPD_vs_Asthma_AUROC": round(auc_ac, 4),
            "COPD_Caught_COPD_or_ACO": _kn(int(np.isin(pred[m_c], [1, 3]).sum()), int(m_c.sum())),
            "Asthma_Caught_Any_Disease": _kn(int((pred[m_a] != 0).sum()), int(m_a.sum())),
            "ACO_Caught_Any_Disease": _kn(int((pred[m_ac] != 0).sum()), int(m_ac.sum())),
            "All_Obstr_Referred_CT_a2": _kn(int((rt2["action"] == "a2_CT_Tier2").sum()), len(df2)),
        })

    unique_pids_total = len(set(df1["PID"].astype(str)).union(set(df2["PID"].astype(str))))
    df_p1 = pd.DataFrame(rows)
    df_p2 = pd.DataFrame(sub_rows)
    df_p1.to_csv(OUT_DIR / "stage2b_pulmopred_ono_results.csv", index=False)
    df_p2.to_csv(OUT_DIR / "stage2b_pulmopred_subtypes_results.csv", index=False)
    print(f"[*] Unique Kolkata PIDs across both CSVs (deduped): {unique_pids_total}")
    print("\n--- PFT_O_NO (Obstructive vs Non-Obstructive, Zero Demographics) ---")
    print(df_p1[["Model", "N_Unique_PID", "Obstr_vs_NonObstr_AUROC", "Obstr_Caught_Any_Disease", "Obstr_Predicted_Obstr", "NonObstr_Predicted_Healthy_or_Mimic"]].to_string(index=False))
    print("\n--- PFT_Obstructive Subtypes (Asthma vs COPD vs A+C, Zero Demographics) ---")
    print(df_p2[["Model", "N_Unique_PID", "COPD_vs_Asthma_AUROC", "COPD_Caught_COPD_or_ACO", "Asthma_Caught_Any_Disease", "ACO_Caught_Any_Disease"]].to_string(index=False))
    return {"unique_pids": unique_pids_total, "df1": df_p1, "df2": df_p2}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eng, gate, enc, head, means, stds = _load_v2()
    run_aware_audit(eng, gate, enc, head, means, stds)
    run_pulmopred_audit(eng, gate, enc, head, means, stds)


if __name__ == "__main__":
    main()
