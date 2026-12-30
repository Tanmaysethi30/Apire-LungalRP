import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clinical_schema import (
    ALL_TIER1_FEATURES,
    AVAILABILITY_REGIMES,
    IDX_TO_CLASS,
    LEVEL_B_FEATURES,
    LEVEL_C_FEATURES,
    TIER1_CLASSES,
)
from src.tier1_triage import (
    Tier1ClinicalTriageEngine,
    apply_availability_mask,
    generate_clinical_narrative,
)
from src.calibration_conformal import MaskConditionalConformalGate
from src.fusion_model import (
    ClinicalTabularEncoder,
    PulmonaryAirwayGNNv2,
    STRUCTURAL_CLASSES,
    UnifiedPulmonaryFusionNet,
)
from src.tier2_ct_extractor import extract_continuous_airway_graph

try:
    from src.config import TIER1_CHECKPOINT_DIR
except ImportError:
    TIER1_CHECKPOINT_DIR = ROOT / "checkpoints" / "tier1"


def infer_availability_regime(row_dict: Dict[str, Any]) -> str:
    """Automatically detects the highest clinical availability tier present in an encounter."""
    def _has_any(cols) -> bool:
        for c in cols:
            v = row_dict.get(c)
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                return True
        return False

    if _has_any(LEVEL_C_FEATURES):
        return "A+B+C"
    if _has_any(["pef_l_min", "fev1_fev6_ratio", "resting_spo2", "respiratory_rate"]):
        return "A+B"
    if _has_any(["bec_cells_ul", "eos_pct", "wbc_k_ul", "nlr", "bmi"]):
        return "A+CBC"
    return "A"


class TwoTierPulmonarySystem:
    """
    Deployment-ready Two-Tier Clinical-to-CT Diagnostic System:
      - Tier 1: Calibrated CatBoost+LightGBM + Distilled ClinicalTabularEncoder (70/30 hybrid)
      - Escalation Gate: Mask-Conditional Mondrian RAPS + GOLD 2027 / GINA 2026 red flags
      - Explainability: 5-Domain Grouped Interventional TreeSHAP + deterministic rationale
      - Tier 2 (Conditional): Kernel-aware continuous 3D CT Airway DAG + UnifiedPulmonaryFusionNet
    """

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.engine = Tier1ClinicalTriageEngine.load(TIER1_CHECKPOINT_DIR / "tier1_ensemble.joblib")
        self.gate: MaskConditionalConformalGate = joblib.load(
            TIER1_CHECKPOINT_DIR / "tier1_conformal_gate.joblib"
        )

        # Load distilled ClinicalTabularEncoder (d=128) & plug into UnifiedPulmonaryFusionNet
        ckpt = torch.load(
            TIER1_CHECKPOINT_DIR / "clinical_tabular_encoder.pt",
            map_location=self.device,
            weights_only=False,
        )
        self.means: np.ndarray = ckpt["means"]
        self.stds: np.ndarray = ckpt["stds"]

        clin_enc = ClinicalTabularEncoder(n_features=len(ALL_TIER1_FEATURES), d_model=128)
        clin_enc.load_state_dict(ckpt["encoder_state_dict"])

        self.neural_head = nn.Linear(128, len(TIER1_CLASSES))
        self.neural_head.load_state_dict(ckpt["head_state_dict"])
        self.neural_head.to(self.device).eval()

        airway_gnn = PulmonaryAirwayGNNv2(node_in_dim=5, edge_in_dim=4, hidden_dim=64, num_struct_classes=5)
        self.fusion_net = UnifiedPulmonaryFusionNet(
            clin_encoder=clin_enc,
            airway_gnn=airway_gnn,
            d_model=128,
            n_clin_classes=len(TIER1_CLASSES),
            n_struct_classes=len(STRUCTURAL_CLASSES),
        ).to(self.device)
        self.fusion_net.student_clin_head.load_state_dict(ckpt["head_state_dict"])
        self.fusion_net.eval()

    def _to_masked_tensors(self, df_row: pd.DataFrame) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = df_row[ALL_TIER1_FEATURES].to_numpy(dtype=np.float32)
        obs = (~np.isnan(raw)).astype(np.float32)
        safe = np.where(np.isnan(raw), self.means[None, :], raw)
        normed = np.clip((safe - self.means[None, :]) / self.stds[None, :], -8.0, 8.0) * obs
        return torch.from_numpy(normed).to(self.device), torch.from_numpy(obs).to(self.device)

    @torch.no_grad()
    def evaluate_patient(
        self,
        clinical_record: Dict[str, Any],
        ct_path: Optional[Path] = None,
        airway_mask_path: Optional[Path] = None,
        regime: Optional[str] = None,
        force_opportunistic_ct: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes a full clinical encounter:
          1. Runs zero-CT Tier 1 triage + Mondrian RAPS gate + 5-Domain SHAP.
          2. Skips 3D CT completely for a0/a1 unless force_opportunistic_ct=True.
          3. Invokes Tier 2 continuous CT airway extraction + UnifiedPulmonaryFusionNet on a2.
        """
        t0 = time.perf_counter()
        pid = str(clinical_record.get("patient_id", "PATIENT"))
        det_regime = regime or infer_availability_regime(clinical_record)

        # Build single-row aligned clinical DataFrame
        row_vals = {col: clinical_record.get(col, np.nan) for col in ALL_TIER1_FEATURES}
        df_row = apply_availability_mask(pd.DataFrame([row_vals]), regime=det_regime)

        # Tier 1A: Calibrated GBDT + Mondrian RAPS Routing
        raw_p_gbdt = self.engine.predict_raw_proba(df_row)
        cal_p_gbdt = self.gate.calibrate(det_regime, raw_p_gbdt)[0]
        route = self.gate.predict_sets_and_route(det_regime, raw_p_gbdt, df_row).iloc[0]

        # Tier 1B: Distilled Neural ClinicalTabularEncoder -> 70/30 Hybrid Probability
        xv, xm = self._to_masked_tensors(df_row)
        z_c = self.fusion_net.clin_encoder(xv, xm)
        p_nn = F.softmax(self.neural_head(z_c), dim=-1).squeeze(0).cpu().numpy()
        p_hybrid = 0.70 * cal_p_gbdt + 0.30 * p_nn
        p_hybrid = p_hybrid / float(np.sum(p_hybrid))

        pred_idx = int(np.argmax(p_hybrid))
        pred_class = IDX_TO_CLASS[pred_idx]
        pred_prob = float(p_hybrid[pred_idx])

        # 5-Domain Grouped Interventional TreeSHAP
        domain_shap = self.engine.explain_five_domains(
            df_row, target_class_indices=np.array([pred_idx])
        ).iloc[0].to_dict()

        narrative = generate_clinical_narrative(
            patient_id=pid,
            regime=det_regime,
            pred_class=pred_class,
            pred_prob=pred_prob,
            conformal_set=route["conformal_set_names"],
            action=route["action"],
            red_flag_reasons=route["red_flag_reasons"],
            domain_shap=domain_shap,
        )

        tier1_ms = (time.perf_counter() - t0) * 1000.0
        result: Dict[str, Any] = {
            "patient_id": pid,
            "regime": det_regime,
            "tier1_pred_class": pred_class,
            "tier1_pred_prob": round(pred_prob, 4),
            "tier1_hybrid_probs": {TIER1_CLASSES[i]: round(float(p_hybrid[i]), 4) for i in range(len(TIER1_CLASSES))},
            "conformal_set": route["conformal_set_names"],
            "action": route["action"],
            "phi_ct": bool(route["phi_ct"]),
            "red_flag_reasons": route["red_flag_reasons"],
            "domain_shap": {k: round(v, 3) for k, v in domain_shap.items()},
            "narrative": narrative,
            "tier1_latency_ms": round(tier1_ms, 2),
            "tier2_invoked": False,
        }

        # Tier 2 Conditional Execution (ONLY on a2_CT_Tier2 or Opportunistic CT)
        should_run_ct = (route["action"] == "a2_CT_Tier2") or force_opportunistic_ct
        if should_run_ct and ct_path is not None:
            t_ct = time.perf_counter()
            g, biomarkers, ct_meta = extract_continuous_airway_graph(
                Path(ct_path), airway_mask_path=airway_mask_path
            )
            g = g.to(self.device)
            fusion_out = self.fusion_net(
                clin_batch=(xv, xm),
                graph_batch=g,
                m_c=torch.tensor([1], device=self.device),
                m_g=torch.tensor([1], device=self.device),
            )
            alpha = fusion_out["alpha"].squeeze(0).cpu().numpy()
            result.update({
                "tier2_invoked": True,
                "tier2_latency_ms": round((time.perf_counter() - t_ct) * 1000.0, 1),
                "ct_metadata": ct_meta,
                "ct_biomarkers": biomarkers,
                "fusion_reliability_alpha": {"clinical": round(float(alpha[0]), 3), "airway_gnn": round(float(alpha[1]), 3)},
                "fusion_status": "Architecture active (paired cross-attention weights await multi-class NLST/COPDGene Phase 4B training)",
            })
        elif should_run_ct and ct_path is None:
            result["tier2_status"] = "CT recommended (a2_CT_Tier2) — awaiting 3D Chest CT scan upload."
        else:
            result["tier2_status"] = "3D CT safely avoided — zero imaging compute executed."

        return result


def _run_end_to_end_demo() -> None:
    print("=" * 106)
    print("LUNGALRP END-TO-END TWO-TIER CLINICAL-TO-CT LIVE PIPELINE DEMO (3 REAL PATIENTS FROM DISK)")
    print("=" * 106)

    system = TwoTierPulmonarySystem(device="cpu")

    # Case 1 & 2: Real NHANES 2011-2012 locked test patients
    df_nhanes = pd.read_csv(ROOT / "data" / "nhanes" / "nhanes_2007_2012_tier1.csv")
    df_2011 = df_nhanes[df_nhanes["cycle"] == "2011-2012"].reset_index(drop=True)

    healthy_row = df_2011[df_2011["label_name"] == "Healthy"].iloc[0].to_dict()
    copd_row = df_2011[df_2011["label_name"] == "COPD"].iloc[0].to_dict()

    # Case 3: Real OSIC IPF patient (FVC < 75%) paired with actual 3D DICOM folder
    df_osic = pd.read_csv(ROOT / "data" / "osic" / "train.csv")
    df_osic["abs_week"] = df_osic["Weeks"].abs()
    osic_base = df_osic.sort_values("abs_week").groupby("Patient", as_index=False).first()
    osic_imp = osic_base[osic_base["Percent"] < 75.0]
    osic_row, osic_ct_dir = None, None
    for _, r in osic_imp.iterrows():
        pdir = ROOT / "data" / "osic" / "train" / str(r["Patient"])
        if pdir.is_dir() and len(list(pdir.glob("*.dcm"))) >= 20:
            smoke_map = {"never smoked": 0.0, "ex-smoker": 1.0, "currently smokes": 2.0}
            osic_row = {
                "patient_id": f"OSIC_{str(r['Patient'])[:10]}",
                "age": float(r["Age"]),
                "sex_male": 1.0 if str(r["Sex"]).strip().lower() == "male" else 0.0,
                "smoking_status": smoke_map.get(str(r["SmokingStatus"]).strip().lower(), np.nan),
                "pre_fvc_l": float(r["FVC"]) / 1000.0,
                "pre_fvc_pct_pred": float(r["Percent"]),
            }
            osic_ct_dir = pdir
            break

    cases = [
        ("Case 1 (Healthy Adult, Full Workup -> Expect a0 Zero-CT)", healthy_row, None, "A+B+C"),
        ("Case 2 (COPD Adult, Basic Clinic Only -> Expect a1 Spiro/FeNO)", copd_row, None, "A+B"),
    ]
    if osic_row is not None:
        cases.append(("Case 3 (OSIC IPF Mimic + Real 3D DICOM -> Expect a2 Tier 2 CT)", osic_row, osic_ct_dir, "A+B+C"))

    for title, rec, ct_p, reg in cases:
        print(f"\n>>> {title}")
        res = system.evaluate_patient(rec, ct_path=ct_p, regime=reg)
        print(f"    {res['narrative']}")
        print(f"    Tier 1 Latency: {res['tier1_latency_ms']:.1f} ms | Tier 2 CT Invoked: {res['tier2_invoked']}")
        if res["tier2_invoked"]:
            bio = res["ct_biomarkers"]
            meta = res["ct_metadata"]
            print(
                f"    Tier 2 3D DICOM Extraction ({res['tier2_latency_ms']:.0f} ms) | "
                f"Kernel: {meta['convolution_kernel']} | Slice: {meta['slice_thickness_mm']}mm"
            )
            print(
                f"    Airway DAG: {int(bio['nodes'])} nodes / {int(bio['segments'])} segs | "
                f"%LAA-950: {bio['laa_950_pct']}% | %HAA-700 (Fibrosis/Inflamm): {bio['haa_700_pct']}% | "
                f"Mean LA: {bio['mean_la_mm2']} mm² | Reliability Alpha: {res['fusion_reliability_alpha']}"
            )
        else:
            print(f"    Status: {res['tier2_status']}")

    print("\n" + "=" * 106)


if __name__ == "__main__":
    _run_end_to_end_demo()