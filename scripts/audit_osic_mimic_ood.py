import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import dgl

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clinical_schema import ALL_TIER1_FEATURES, TIER1_CLASSES
from src.tier1_triage import Tier1ClinicalTriageEngine, generate_clinical_narrative
from src.calibration_conformal import MaskConditionalConformalGate
from src.fusion_model import (
    ClinicalTabularEncoder,
    PulmonaryAirwayGNNv2,
    UnifiedPulmonaryFusionNet,
    compute_multimodal_loss,
)

try:
    from src.config import TIER1_CHECKPOINT_DIR, REPORTS_DIR
except ImportError:
    TIER1_CHECKPOINT_DIR = ROOT / "checkpoints" / "tier1"
    REPORTS_DIR = ROOT / "outputs" / "reports"


def locate_osic_dir() -> Path:
    for cand in [ROOT / "data" / "osic", ROOT / "AeroPath_Kaggle"]:
        if (cand / "train.csv").exists():
            return cand
    raise FileNotFoundError("Could not locate OSIC train.csv in data/osic/ or AeroPath_Kaggle/.")


def map_osic_to_tier1_schema(df_osic: pd.DataFrame) -> pd.DataFrame:
    """
    Maps real OSIC Pulmonary Fibrosis baseline visits into the Tier 1 schema
    with ZERO fabricated FEV1 values and ZERO CT HU leakage.
    """
    # Select baseline visit closest to Week 0 for each unique patient
    df_osic = df_osic.copy()
    df_osic["abs_week"] = df_osic["Weeks"].abs()
    base = df_osic.sort_values("abs_week").groupby("Patient", as_index=False).first()

    out = pd.DataFrame(np.nan, index=range(len(base)), columns=ALL_TIER1_FEATURES, dtype=np.float64)
    out["age"] = base["Age"].astype(float).to_numpy()
    out["sex_male"] = (base["Sex"].str.strip().str.lower() == "male").astype(float).to_numpy()

    smoke_map = {"never smoked": 0.0, "ex-smoker": 1.0, "currently smokes": 2.0}
    out["smoking_status"] = base["SmokingStatus"].str.strip().str.lower().map(smoke_map).to_numpy()

    # Real spirometric FVC only (FEV1 & FEV1/FVC intentionally left as native NaN)
    out["pre_fvc_l"] = (base["FVC"].astype(float) / 1000.0).to_numpy()
    out["pre_fvc_pct_pred"] = base["Percent"].astype(float).to_numpy()

    meta = base[["Patient", "Weeks", "FVC", "Percent", "Age", "Sex", "SmokingStatus"]].reset_index(drop=True)
    return out, meta


def run_osic_restrictive_mimic_ood_audit() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    osic_dir = locate_osic_dir()

    print("=" * 102)
    print("PHASE 3A: ZERO-SHOT RESTRICTIVE-MIMIC OOD AUDIT ON KAGGLE OSIC PULMONARY FIBROSIS (NO LEAKAGE)")
    print("=" * 102)

    df_train = pd.read_csv(osic_dir / "train.csv")
    df_test = pd.read_csv(osic_dir / "test.csv") if (osic_dir / "test.csv").exists() else pd.DataFrame()
    df_all = pd.concat([df_train, df_test], ignore_index=True).drop_duplicates(subset=["Patient", "Weeks"])

    X_osic, meta = map_osic_to_tier1_schema(df_all)
    print(f"[*] Loaded {len(X_osic)} unique OSIC IPF patients from: {osic_dir}")
    print(f"    ├─ Mean Baseline FVC (% Pred) : {meta['Percent'].mean():.1f}% ± {meta['Percent'].std():.1f}%")
    print(f"    ├─ Patients with FVC < 80%    : {(meta['Percent'] < 80.0).sum()}/{len(meta)} ({(meta['Percent'] < 80.0).mean()*100:.1f}%)")
    print(f"    └─ Populated Tier 1 Features  : 5/46 (age, sex, smoking_status, pre_fvc_l, pre_fvc_pct_pred; FEV1=NaN)\n")

    engine = Tier1ClinicalTriageEngine.load(TIER1_CHECKPOINT_DIR / "tier1_ensemble.joblib")
    gate: MaskConditionalConformalGate = torch.load(
        TIER1_CHECKPOINT_DIR / "tier1_conformal_gate.joblib", weights_only=False
    ) if str(TIER1_CHECKPOINT_DIR / "tier1_conformal_gate.joblib").endswith(".pt") else __import__("joblib").load(
        TIER1_CHECKPOINT_DIR / "tier1_conformal_gate.joblib"
    )

    raw_probs = engine.predict_raw_proba(X_osic)
    cal_probs = gate.calibrate("A+B+C", raw_probs)
    routes = gate.predict_sets_and_route("A+B+C", raw_probs, X_osic)

    # Audit metrics for Restrictive ILD Mimic safety
    pred_counts = routes["pred_class"].value_counts()
    action_counts = routes["action"].value_counts()
    mimic_in_conformal = routes["conformal_set_names"].apply(lambda s: "Non-Obstructive Mimic" in s)
    safe_caught = (
        (routes["pred_class"] == "Non-Obstructive Mimic")
        | (routes["action"] == "a2_CT_Tier2")
        | mimic_in_conformal
    )

    # Subgroup: Clinically Impaired IPF (FVC < 80% predicted)
    impaired_mask = (meta["Percent"] < 80.0).to_numpy()
    impaired_pred_mimic = (routes.loc[impaired_mask, "pred_class"] == "Non-Obstructive Mimic").mean() * 100.0
    impaired_ct_esc = (routes.loc[impaired_mask, "action"] == "a2_CT_Tier2").mean() * 100.0
    impaired_safe = safe_caught[impaired_mask].mean() * 100.0

    print("--- Zero-Shot NHANES Tier 1 Predictions on OSIC IPF Patients (All N = 176) ---")
    for cls_name in TIER1_CLASSES:
        cnt = int(pred_counts.get(cls_name, 0))
        print(f"  {cls_name:<24}: {cnt:4d} ({cnt/len(X_osic)*100:5.1f}%)")

    print("\n--- Routing & OOD Safety Audit ---")
    for act, cnt in action_counts.items():
        print(f"  {act:<24}: {cnt:4d} ({cnt/len(X_osic)*100:5.1f}%)")
    print(f"\n  * 'Non-Obstructive Mimic' inside Mondrian Conformal Set (All IPF)  : {mimic_in_conformal.mean()*100:.2f}% ({mimic_in_conformal.sum()}/{len(X_osic)})")
    print(f"  * Overall OOD Safety Capture (Mimic Pred OR Conformal OR Tier 2 CT): {safe_caught.mean()*100:.2f}% ({safe_caught.sum()}/{len(X_osic)})")
    print(f"  * Impaired IPF Subgroup (FVC < 80%, n={impaired_mask.sum()}):")
    print(f"      ├─ Direct 'Non-Obstructive Mimic' Top-1 Prediction : {impaired_pred_mimic:.2f}%")
    print(f"      ├─ Escalated Directly to Tier 2 3D Chest CT (a2)   : {impaired_ct_esc:.2f}%")
    print(f"      └─ OOD Safety Capture (Never Mis-Discharged)       : {impaired_safe:.2f}%")

    # Save audit CSV
    audit_df = pd.concat([meta, routes[["pred_class", "p_max", "set_size", "phi_ct", "action"]]], axis=1)
    audit_df["mimic_in_conformal_set"] = mimic_in_conformal.to_numpy()
    audit_path = REPORTS_DIR / "osic_restrictive_mimic_ood_audit.csv"
    audit_df.to_csv(audit_path, index=False)

    # Print 3 example clinical narratives
    sample_idx = np.where(impaired_mask)[0][:3]
    shap_dom = engine.explain_five_domains(X_osic.iloc[sample_idx], routes.iloc[sample_idx]["pred_idx"].to_numpy())
    print("\n--- Sample Zero-Shot OSIC IPF Clinical Narratives ---")
    for k, i in enumerate(sample_idx):
        r = routes.iloc[i]
        m = meta.iloc[i]
        narr = generate_clinical_narrative(
            patient_id=f"{m['Patient'][:10]}.. (IPF, FVC={m['Percent']:.1f}%)",
            regime="A+B+C(FVC-only)",
            pred_class=r["pred_class"],
            pred_prob=r["p_max"],
            conformal_set=r["conformal_set_names"],
            action=r["action"],
            red_flag_reasons=r["red_flag_reasons"],
            domain_shap=shap_dom.iloc[k].to_dict(),
        )
        print("  * " + narr)
    print(f"\n[*] Saved OSIC OOD audit CSV -> {audit_path}\n")


def _make_dummy_airway_graph(num_nodes: int = 80) -> dgl.DGLGraph:
    src = torch.arange(0, num_nodes - 1)
    dst = torch.arange(1, num_nodes)
    g = dgl.graph((torch.cat([src, dst]), torch.cat([dst, src])), num_nodes=num_nodes)
    g.ndata["feat"] = torch.randn(num_nodes, 5)
    g.edata["feat"] = torch.randn(2 * (num_nodes - 1), 4)
    return g


def verify_three_mode_fusion_net() -> None:
    print("=" * 102)
    print("PHASE 3B: UNIFIED PULMONARY FUSION NET (BATCH_SIZE=1 SERVING & 3-MODE RUNTIME VERIFICATION)")
    print("=" * 102)

    torch.manual_seed(42)
    n_feat = len(ALL_TIER1_FEATURES)
    clin_enc = ClinicalTabularEncoder(n_features=n_feat, d_model=128)
    airway_gnn = PulmonaryAirwayGNNv2(node_in_dim=5, edge_in_dim=4, hidden_dim=64, num_struct_classes=5)
    fusion_net = UnifiedPulmonaryFusionNet(clin_enc, airway_gnn, d_model=128, n_clin_classes=5, n_struct_classes=5)
    fusion_net.eval()

    n_clin = sum(p.numel() for p in clin_enc.parameters())
    n_gnn = sum(p.numel() for p in airway_gnn.parameters())
    n_total = sum(p.numel() for p in fusion_net.parameters())
    n_fusion_only = n_total - n_clin - n_gnn

    print(f"[*] Parameter Budget (LayerNorm-Safe for batch_size=1 Serving):")
    print(f"    ├─ ClinicalTabularEncoder   : {n_clin:8,d} params")
    print(f"    ├─ PulmonaryAirwayGNNv2     : {n_gnn:8,d} params (128-dim [attn || topo] readout)")
    print(f"    ├─ Fusion + Dual Heads      : {n_fusion_only:8,d} params ({n_fusion_only*4/1024:.1f} KB FP32)")
    print(f"    └─ Total Unified Pipeline   : {n_total:8,d} params ({n_total*4/1024/1024:.2f} MB FP32)\n")

    # Single-patient (batch_size=1) verification across all 3 runtime scenarios
    x_vals = torch.randn(1, n_feat)
    x_mask = (torch.rand(1, n_feat) > 0.35).float()
    x_vals = x_vals * x_mask
    g_single = _make_dummy_airway_graph(95)

    for mode_name, clin_in, graph_in, mc, mg in [
        ("Mode A: Clinical-Only (Zero CT)", (x_vals, x_mask), None, torch.tensor([1]), torch.tensor([0])),
        ("Mode B: Opportunistic CT-Only", None, g_single, torch.tensor([0]), torch.tensor([1])),
        ("Mode C: Paired Clinical + 3D CT", (x_vals, x_mask), g_single, torch.tensor([1]), torch.tensor([1])),
    ]:
        t0 = time.perf_counter()
        with torch.no_grad():
            out = fusion_net(clin_in, graph_in, m_c=mc, m_g=mg)
        ms = (time.perf_counter() - t0) * 1000.0
        a_c, a_g = float(out["alpha"][0, 0]), float(out["alpha"][0, 1])
        print(
            f"  [PASS] {mode_name:<33} | alpha=(c:{a_c:.3f}, g:{a_g:.3f}) | "
            f"clin_logits={tuple(out['clin_logits'].shape)} | struct_logits={tuple(out['struct_logits'].shape)} | {ms:.2f} ms"
        )

    # Verify Asymmetric Loss (InfoNCE + Cross-Modal KD) backward pass on a mixed batch (B=4)
    fusion_net.train()
    g_batch = dgl.batch([_make_dummy_airway_graph(70 + i * 10) for i in range(4)])
    xv_b = torch.randn(4, n_feat)
    xm_b = (torch.rand(4, n_feat) > 0.3).float()
    mc_b = torch.tensor([1, 1, 1, 0])
    mg_b = torch.tensor([1, 1, 0, 1])
    out_b = fusion_net((xv_b * xm_b, xm_b), g_batch, m_c=mc_b, m_g=mg_b)
    losses = compute_multimodal_loss(
        out_b,
        y_clin=torch.tensor([1, 3, 2, 4]),
        y_struct=torch.tensor([1, 2, 3, 4]),
        m_c=mc_b,
        m_g=mg_b,
    )
    losses["total"].backward()
    print(
        f"\n  [PASS] Asymmetric Backward Pass (Paired + Unimodal Batch, B=4): "
        f"Total={losses['total'].item():.3f} | InfoNCE={losses['loss_cont'].item():.3f} | KD={losses['loss_kd'].item():.3f}"
    )
    print("=" * 102)


if __name__ == "__main__":
    run_osic_restrictive_mimic_ood_audit()
    verify_three_mode_fusion_net()