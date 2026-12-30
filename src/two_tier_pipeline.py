import hashlib
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

from src.calibration_conformal import MaskConditionalConformalGate, apply_bayes_prior_shift
from src.clinical_schema import (
    ALL_TIER1_FEATURES,
    IDX_TO_CLASS,
    LEVEL_C_FEATURES,
    TIER1_CLASSES,
)
from src.config import CHECKPOINTS_DIR, FUSION_CHECKPOINT_DIR, TIER1_CHECKPOINT_DIR
from src.fusion_model import (
    ClinicalTabularEncoder,
    PulmonaryAirwayGNNv2,
    UnifiedPulmonaryFusionNet,
)
from src.hospital_guardrails import ShadowModeLogger, validate_hospital_encounter
from src.indian_spirometry import (
    compute_effective_pack_years,
    compute_spirometry_reference_metrics,
    get_prior_vector,
)
from src.tier1_triage import (
    Tier1ClinicalTriageEngine,
    apply_availability_mask,
    generate_clinical_narrative,
)
from src.tier1_v2_features import ALL_TIER1_V2_FEATURES, apply_v2_availability_mask
from src.tier2_ct_extractor import extract_continuous_airway_graph

V2_TIER1_DIR = CHECKPOINTS_DIR / "tier1_v2"
V2_FUSION_DIR = CHECKPOINTS_DIR / "fusion_v2"
DEFAULT_SHADOW_LOG = ROOT / "outputs" / "hospital_shadow_logs" / "opd_shadow_encounters.jsonl"


def _compute_checkpoint_bundle_sha256(paths: List[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        if p.exists():
            h.update(p.name.encode("utf-8"))
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(chunk)
    return h.hexdigest()[:16]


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
    Clinician-Only Production Two-Tier Clinical-to-CT Pulmonary CDSS (defaults to v2.0):
      - Guardrails: EHR plausibility/unit validation before every model call
      - Spirometry Standards: South Indian (CMC Vellore 2023), North Indian (Chhabra 2014), Western (Hankinson 1999)
      - ICS-NCCP LLN & Z-Scores computed for FEV1, FVC, and FEV1/FVC
      - Bidi + Cigarette pack-years support
      - DPDP 2023 / ICMR 2023 Traceability: SHA-256 of frozen checkpoints & DICOM paths (never raw paths)
    """

    def __init__(
        self,
        device: str = "cpu",
        version: str = "v2",
        shadow_log_path: Optional[Path] = None,
    ):
        self.device = torch.device(device)
        self.version = version
        self.shadow_logger = ShadowModeLogger(
            shadow_log_path or DEFAULT_SHADOW_LOG,
            schema_version=f"tier1_{version}",
            model_version=f"hybrid_70_30_{version}",
        )

        self._v1_engine = Tier1ClinicalTriageEngine.load(TIER1_CHECKPOINT_DIR / "tier1_ensemble.joblib")

        if version == "v2" and (V2_TIER1_DIR / "tier1_v2_ensemble.joblib").exists():
            import scripts.train_tier1_v2 as _tv2
            main_mod = sys.modules.get("__main__")
            if main_mod is not None and not hasattr(main_mod, "Tier1V2GBDTEnsemble"):
                setattr(main_mod, "Tier1V2GBDTEnsemble", _tv2.Tier1V2GBDTEnsemble)

            ckpt_files = [
                V2_TIER1_DIR / "tier1_v2_ensemble.joblib",
                V2_TIER1_DIR / "tier1_v2_conformal_gate.joblib",
                V2_TIER1_DIR / "clinical_tabular_encoder_v2.pt",
            ]
            self.model_version_sha256 = _compute_checkpoint_bundle_sha256(ckpt_files)
            self.v2_engine = joblib.load(ckpt_files[0])
            bundle = joblib.load(ckpt_files[1])
            self.gate: MaskConditionalConformalGate = bundle["gate"]
            self.train_priors: np.ndarray = bundle["train_priors"]

            ck = torch.load(ckpt_files[2], map_location=self.device, weights_only=False)
            self.means: np.ndarray = ck["means"]
            self.stds: np.ndarray = ck["stds"]
            self.feature_names = list(ALL_TIER1_V2_FEATURES)
            self.clin_enc = ClinicalTabularEncoder(n_features=len(ALL_TIER1_V2_FEATURES), d_model=128).to(self.device)
            self.clin_enc.load_state_dict(ck["encoder_state_dict"]); self.clin_enc.eval()
            self.neural_head = nn.Linear(128, len(TIER1_CLASSES)).to(self.device)
            self.neural_head.load_state_dict(ck["head_state_dict"]); self.neural_head.eval()
            self.fusion_net = None
            self.tier2_v2_ckpt_path = V2_FUSION_DIR / "compact_fusion_nlst_v2.pt"
        else:
            self.version = "v1"
            ckpt_files = [
                TIER1_CHECKPOINT_DIR / "tier1_ensemble.joblib",
                TIER1_CHECKPOINT_DIR / "tier1_conformal_gate.joblib",
                TIER1_CHECKPOINT_DIR / "clinical_tabular_encoder.pt",
            ]
            self.model_version_sha256 = _compute_checkpoint_bundle_sha256(ckpt_files)
            self.v2_engine = None
            self.gate = joblib.load(ckpt_files[1])
            self.train_priors = np.array([0.6679, 0.11, 0.0616, 0.0267, 0.1338], dtype=np.float64)
            ck = torch.load(ckpt_files[2], map_location=self.device, weights_only=False)
            self.means = ck["means"]
            self.stds = ck["stds"]
            self.feature_names = list(ALL_TIER1_FEATURES)
            self.clin_enc = ClinicalTabularEncoder(n_features=len(ALL_TIER1_FEATURES), d_model=128).to(self.device)
            self.clin_enc.load_state_dict(ck["encoder_state_dict"]); self.clin_enc.eval()
            self.neural_head = nn.Linear(128, len(TIER1_CLASSES)).to(self.device)
            self.neural_head.load_state_dict(ck["head_state_dict"]); self.neural_head.eval()
            airway_gnn = PulmonaryAirwayGNNv2(node_in_dim=5, edge_in_dim=4, hidden_dim=64, num_struct_classes=5)
            self.fusion_net = UnifiedPulmonaryFusionNet(
                self.clin_enc, airway_gnn, d_model=128, n_clin_classes=5, n_struct_classes=5
            ).to(self.device)
            self.fusion_net.student_clin_head.load_state_dict(ck["head_state_dict"])
            self.fusion_net.eval()

    def _to_masked_tensors(self, df_row: pd.DataFrame) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = df_row[self.feature_names].to_numpy(dtype=np.float32)
        obs = (~np.isnan(raw)).astype(np.float32)
        safe = np.where(np.isnan(raw), self.means[None, :], raw)
        z = np.clip((safe - self.means[None, :]) / self.stds[None, :], -8.0, 8.0) * obs
        return torch.from_numpy(z).to(self.device), torch.from_numpy(obs).to(self.device)

    @torch.no_grad()
    def evaluate_patient(
        self,
        clinical_record: Dict[str, Any],
        ct_path: Optional[Path] = None,
        airway_mask_path: Optional[Path] = None,
        regime: Optional[str] = None,
        spirometry_standard: str = "south_indian_vellore_2023",
        clinical_setting: str = "nhanes_train_default",
        force_opportunistic_ct: bool = False,
        log_shadow: bool = False,
        iec_protocol_ref: Optional[str] = None,
        clinician_confirmed: bool = False,
        clinician_ai_disagreement: bool = False,
        bias_adverse_feedback: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Full guardrail-protected clinical encounter evaluation (supports v2 & v1)."""
        t0 = time.perf_counter()
        pid = str(clinical_record.get("patient_id", "PATIENT"))
        rec = dict(clinical_record)

        # Bidi + Cigarette pack-years calculation when supplied
        bidi_info = None
        if any(k in rec for k in ("bidis_per_day", "bidi_years", "cigs_per_day", "cig_years")):
            bidi_info = compute_effective_pack_years(
                cigs_per_day=rec.get("cigs_per_day", 0.0),
                cig_years=rec.get("cig_years", 0.0),
                bidis_per_day=rec.get("bidis_per_day", 0.0),
                bidi_years=rec.get("bidi_years", 0.0),
            )
            if bidi_info["total_pack_years"] > 0 or rec.get("pack_years") is None:
                rec["pack_years"] = bidi_info["total_pack_years"]
                if bidi_info["total_pack_years"] > 0 and (rec.get("smoking_status") in (None, 0.0)):
                    rec["smoking_status"] = 2.0

        # Auto-compute BMI
        ht_cm = rec.get("height_cm")
        wt_kg = rec.get("weight_kg")
        if (rec.get("bmi") is None or (isinstance(rec.get("bmi"), float) and np.isnan(rec.get("bmi")))) and ht_cm and wt_kg:
            rec["bmi"] = round(float(wt_kg) / max((float(ht_cm) / 100.0) ** 2, 1e-4), 2)

        # Auto-compute %pred, Z-score, and ICS-NCCP LLN using selected regional equation
        spiro_metrics: Optional[Dict[str, Any]] = None
        f1, fvc = rec.get("pre_fev1_l"), rec.get("pre_fvc_l")
        if f1 is not None and fvc is not None:
            try:
                f1f, fvcf = float(f1), float(fvc)
                if np.isfinite(f1f) and np.isfinite(fvcf) and fvcf > 0 and f1f <= 12.0 and fvcf <= 15.0:
                    if rec.get("pre_fev1_fvc") is None or np.isnan(float(rec.get("pre_fev1_fvc"))):
                        rec["pre_fev1_fvc"] = f1f / fvcf
                    if ht_cm is not None and rec.get("age") is not None and rec.get("sex_male") is not None:
                        m = compute_spirometry_reference_metrics(
                            f1f, fvcf, float(rec["age"]), float(rec["sex_male"]), float(ht_cm),
                            wt_kg=wt_kg, bmi=rec.get("bmi"), standard=spirometry_standard,
                        )
                        if np.isfinite(m["fev1_pct_pred"]):
                            rec["pre_fev1_pct_pred"] = float(m["fev1_pct_pred"])
                        if np.isfinite(m["fvc_pct_pred"]):
                            rec["pre_fvc_pct_pred"] = float(m["fvc_pct_pred"])
                        spiro_metrics = {
                            "standard": str(m["standard"]),
                            "fev1_pct_pred": round(float(m["fev1_pct_pred"]), 1),
                            "fvc_pct_pred": round(float(m["fvc_pct_pred"]), 1),
                            "fev1_z": round(float(m["fev1_z"]), 2),
                            "fvc_z": round(float(m["fvc_z"]), 2),
                            "fev1_fvc_z": round(float(m["fev1_fvc_z"]), 2),
                            "lln_fev1_l": round(float(m["lln_fev1_l"]), 2),
                            "lln_fvc_l": round(float(m["lln_fvc_l"]), 2),
                            "lln_fev1_fvc_pct": round(float(m["lln_fev1_fvc_pct"]), 1),
                            "below_lln_fev1": bool(m["below_lln_fev1"]),
                            "below_lln_fvc": bool(m["below_lln_fvc"]),
                            "below_lln_ratio": bool(m["below_lln_ratio"]),
                        }
            except (TypeError, ValueError):
                pass

        # Hash DICOM path immediately (DPDP 2023 — never log raw folder paths)
        dicom_sha = (
            hashlib.sha256(str(Path(ct_path).resolve()).encode("utf-8")).hexdigest()[:16]
            if ct_path is not None else None
        )

        # 1. Enforce EHR Guardrails BEFORE any model call
        guard = validate_hospital_encounter(rec)
        det_regime = regime or infer_availability_regime(guard["sanitized_record"])
        if not guard["allow_inference"]:
            if log_shadow:
                self.shadow_logger.log_encounter(
                    pid, guard, det_regime,
                    model_version_sha256=self.model_version_sha256,
                    dicom_path_sha256=dicom_sha,
                    spirometry_standard=spirometry_standard,
                    iec_protocol_ref=iec_protocol_ref,
                    clinician_confirmed=clinician_confirmed,
                    clinician_ai_disagreement=clinician_ai_disagreement,
                    bias_adverse_feedback=bias_adverse_feedback,
                )
            return {
                "patient_id": pid,
                "model_version": self.version,
                "model_version_sha256": self.model_version_sha256,
                "dicom_path_sha256": dicom_sha,
                "guardrail_status": guard["status"],
                "allow_inference": False,
                "errors": guard["errors"],
                "warnings": guard["warnings"],
                "regime": det_regime,
                "action": "DEFER_TO_CLINICIAN",
                "tier1_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "tier2_invoked": False,
            }

        clean_rec = guard["sanitized_record"]
        row_vals = {c: clean_rec.get(c, np.nan) for c in ALL_TIER1_FEATURES}
        df_raw_1 = pd.DataFrame([row_vals])

        if self.version == "v2" and self.v2_engine is not None:
            df_row = apply_v2_availability_mask(df_raw_1, regime=det_regime)
            raw_p_gbdt = self.v2_engine.predict_raw_proba(df_row)
        else:
            df_row = apply_availability_mask(df_raw_1, regime=det_regime)
            raw_p_gbdt = self._v1_engine.predict_raw_proba(df_row)

        cal_p_gbdt = self.gate.calibrate(det_regime, raw_p_gbdt)[0]
        route = self.gate.predict_sets_and_route(det_regime, raw_p_gbdt, df_row).iloc[0]

        xv, xm = self._to_masked_tensors(df_row)
        p_nn = F.softmax(self.neural_head(self.clin_enc(xv, xm)), dim=-1).squeeze(0).cpu().numpy()
        p_hybrid = 0.70 * cal_p_gbdt + 0.30 * p_nn
        p_hybrid = p_hybrid / float(np.sum(p_hybrid))

        target_priors = get_prior_vector(clinical_setting, TIER1_CLASSES)
        p_adj = apply_bayes_prior_shift(p_hybrid[None, :], self.train_priors, target_priors)[0]

        pred_idx = int(np.argmax(p_adj))
        pred_class = IDX_TO_CLASS[pred_idx]
        pred_prob = float(p_adj[pred_idx])

        df_shap_1 = apply_availability_mask(df_raw_1, regime=det_regime)
        domain_shap = self._v1_engine.explain_five_domains(
            df_shap_1, target_class_indices=np.array([pred_idx])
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

        raw_prob_dict = {TIER1_CLASSES[i]: round(float(p_hybrid[i]), 4) for i in range(5)}
        adj_prob_dict = {TIER1_CLASSES[i]: round(float(p_adj[i]), 4) for i in range(5)}

        if log_shadow:
            self.shadow_logger.log_encounter(
                encounter_id=pid,
                guardrail_result=guard,
                availability_regime=det_regime,
                raw_probs=raw_prob_dict,
                prior_adjusted_probs=adj_prob_dict,
                conformal_set=list(route["conformal_set_names"]),
                routing_action=str(route["action"]),
                domain_shap={k: round(float(v), 3) for k, v in domain_shap.items()},
                model_version_sha256=self.model_version_sha256,
                dicom_path_sha256=dicom_sha,
                spirometry_standard=spirometry_standard,
                iec_protocol_ref=iec_protocol_ref,
                clinician_confirmed=clinician_confirmed,
                clinician_ai_disagreement=clinician_ai_disagreement,
                bias_adverse_feedback=bias_adverse_feedback,
            )

        tier1_ms = (time.perf_counter() - t0) * 1000.0
        result: Dict[str, Any] = {
            "patient_id": pid,
            "model_version": self.version,
            "model_version_sha256": self.model_version_sha256,
            "dicom_path_sha256": dicom_sha,
            "spirometry_standard": spirometry_standard,
            "spirometry_metrics": spiro_metrics,
            "bidi_exposure": bidi_info,
            "clinical_setting": clinical_setting,
            "guardrail_status": guard["status"],
            "allow_inference": True,
            "warnings": guard["warnings"],
            "regime": det_regime,
            "tier1_pred_class": pred_class,
            "tier1_pred_prob": round(pred_prob, 4),
            "tier1_raw_probs": raw_prob_dict,
            "tier1_prior_adjusted_probs": adj_prob_dict,
            "conformal_set": route["conformal_set_names"],
            "action": route["action"],
            "phi_ct": bool(route["phi_ct"]),
            "red_flag_reasons": route["red_flag_reasons"],
            "domain_shap": {k: round(float(v), 3) for k, v in domain_shap.items()},
            "narrative": narrative,
            "tier1_latency_ms": round(tier1_ms, 2),
            "tier2_invoked": False,
        }

        should_run_ct = (route["action"] == "a2_CT_Tier2") or force_opportunistic_ct
        if should_run_ct and ct_path is not None and Path(ct_path).exists():
            t_ct = time.perf_counter()
            _, biomarkers, ct_meta = extract_continuous_airway_graph(
                Path(ct_path), airway_mask_path=airway_mask_path
            )
            result.update({
                "tier2_invoked": True,
                "tier2_latency_ms": round((time.perf_counter() - t_ct) * 1000.0, 1),
                "ct_metadata": ct_meta,
                "ct_biomarkers": biomarkers,
            })
        elif should_run_ct:
            result["tier2_status"] = "CT recommended (a2_CT_Tier2) — awaiting local 3D Chest CT path."
        else:
            result["tier2_status"] = "3D CT safely avoided — zero imaging compute executed."
        return result
