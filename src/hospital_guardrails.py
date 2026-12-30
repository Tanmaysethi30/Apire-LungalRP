from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        fv = float(val)
        return None if (fv != fv or not np.isfinite(fv)) else fv
    except (TypeError, ValueError):
        return None


def validate_hospital_encounter(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Hospital EHR Input Guardrail & Physiological Plausibility Validator.
    Returns structured decision:
      - status: "ALLOW" | "ALLOW_WITH_WARNINGS" | "REJECT_UNIT_ERROR" | "REJECT_OUT_OF_SCOPE" | "INSUFFICIENT_DATA_DEFER_TO_CLINICIAN"
      - errors: blocking issues preventing safe model inference
      - warnings: non-blocking flags attached to shadow-mode audit log
      - sanitized_record: copy with impossible fields nulled when allowed with warnings
    """
    errors: List[str] = []
    warnings: List[str] = []
    san = dict(record)

    age = _safe_float(record.get("age"))
    sex = _safe_float(record.get("sex_male"))

    # Count valid non-demographic clinical features
    ignore_keys = {"patient_id", "cycle", "label_idx", "label_name"}
    valid_feats = sum(1 for k, v in record.items() if k not in ignore_keys and _safe_float(v) is not None)

    if age is None or sex is None:
        errors.append("Missing required demographic field(s): age and/or sex_male.")
        return {
            "status": "INSUFFICIENT_DATA_DEFER_TO_CLINICIAN",
            "allow_inference": False,
            "errors": errors,
            "warnings": warnings,
            "sanitized_record": san,
        }

    if valid_feats < 3:
        errors.append(f"Insufficient valid clinical features ({valid_feats} < 3 minimum).")
        return {
            "status": "INSUFFICIENT_DATA_DEFER_TO_CLINICIAN",
            "allow_inference": False,
            "errors": errors,
            "warnings": warnings,
            "sanitized_record": san,
        }

    # Out-of-scope age check
    if age < 18.0:
        errors.append(f"Pediatric patient out of adult model scope (age={age} < 18).")
        return {
            "status": "REJECT_OUT_OF_SCOPE",
            "allow_inference": False,
            "errors": errors,
            "warnings": warnings,
            "sanitized_record": san,
        }
    if age > 115.0:
        errors.append(f"Physiologically implausible age (age={age} > 115).")
        return {
            "status": "REJECT_UNIT_ERROR",
            "allow_inference": False,
            "errors": errors,
            "warnings": warnings,
            "sanitized_record": san,
        }

    # Unit mix-up detection (mL vs L, 10^3/uL vs cells/uL)
    fev1 = _safe_float(record.get("pre_fev1_l"))
    fvc = _safe_float(record.get("pre_fvc_l"))
    if fev1 is not None and (fev1 > 12.0 or fev1 <= 0.1):
        errors.append(f"Likely unit error on pre_fev1_l={fev1} (expected 0.1-12.0 L; check mL-vs-L entry).")
    if fvc is not None and (fvc > 15.0 or fvc <= 0.1):
        errors.append(f"Likely unit error on pre_fvc_l={fvc} (expected 0.1-15.0 L; check mL-vs-L entry).")

    bec = _safe_float(record.get("bec_cells_ul"))
    wbc = _safe_float(record.get("wbc_k_ul"))
    if bec is not None and 0.0 < bec < 1.0 and (wbc is not None and 2.0 <= wbc <= 30.0):
        errors.append(f"Likely unit error on bec_cells_ul={bec} with normal WBC={wbc} (looks like 10^3/uL instead of cells/uL).")

    # Physiological contradictions
    ratio = _safe_float(record.get("pre_fev1_fvc"))
    if fev1 is not None and fvc is not None and fev1 <= 12.0 and fvc <= 15.0 and fvc > 0:
        if fev1 > fvc * 1.05:
            errors.append(f"Physiological contradiction: pre_fev1_l ({fev1}) > 1.05 * pre_fvc_l ({fvc}).")
    if ratio is not None and (ratio > 1.05 or ratio < 0.05):
        errors.append(f"Physiological contradiction: pre_fev1_fvc={ratio} outside [0.05, 1.05].")

    if errors:
        return {
            "status": "REJECT_UNIT_ERROR",
            "allow_inference": False,
            "errors": errors,
            "warnings": warnings,
            "sanitized_record": san,
        }

    # Soft extreme-outlier clamping / nulling to NaN with warning (safe graceful degradation)
    spo2 = _safe_float(record.get("resting_spo2"))
    if spo2 is not None and (spo2 > 100.0 or spo2 < 50.0):
        warnings.append(f"Out-of-range resting_spo2={spo2} masked to NaN.")
        san["resting_spo2"] = np.nan

    bmi = _safe_float(record.get("bmi"))
    if bmi is not None and (bmi < 10.0 or bmi > 85.0):
        warnings.append(f"Extreme outlier bmi={bmi} masked to NaN.")
        san["bmi"] = np.nan

    feno = _safe_float(record.get("feno_ppb"))
    if feno is not None and (feno < 0.5 or feno > 350.0):
        warnings.append(f"Extreme outlier feno_ppb={feno} masked to NaN.")
        san["feno_ppb"] = np.nan

    cat = _safe_float(record.get("caat_score"))
    if cat is not None and (cat < 0.0 or cat > 40.0):
        warnings.append(f"Out-of-range caat_score={cat} (expected 0-40) masked to NaN.")
        san["caat_score"] = np.nan

    fev1_pct = _safe_float(record.get("pre_fev1_pct_pred"))
    if fev1_pct is not None and (fev1_pct < 10.0 or fev1_pct > 200.0):
        warnings.append(f"Corrupted outlier pre_fev1_pct_pred={fev1_pct} masked to NaN.")
        san["pre_fev1_pct_pred"] = np.nan

    return {
        "status": "ALLOW_WITH_WARNINGS" if warnings else "ALLOW",
        "allow_inference": True,
        "errors": errors,
        "warnings": warnings,
        "sanitized_record": san,
    }


class ShadowModeLogger:
    """
    Silent hospital shadow-mode JSONL audit logger (IRB/IEC prospective verification ready).
    Never alters clinical workflows; captures anonymized encounter predictions, uncertainty,
    prior-adjusted probabilities, 5-domain SHAP, and empty clinician adjudication slots.
    """

    def __init__(self, log_path: Path, schema_version: str = "tier1_v2.0", model_version: str = "hybrid_70_30_v2"):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.schema_version = schema_version
        self.model_version = model_version

    def log_encounter(
        self,
        encounter_id: str,
        guardrail_result: Dict[str, Any],
        availability_regime: str,
        raw_probs: Optional[Dict[str, float]] = None,
        prior_adjusted_probs: Optional[Dict[str, float]] = None,
        conformal_set: Optional[List[str]] = None,
        routing_action: Optional[str] = None,
        domain_shap: Optional[Dict[str, float]] = None,
        model_version_sha256: Optional[str] = None,
        dicom_path_sha256: Optional[str] = None,
        spirometry_standard: Optional[str] = None,
        iec_protocol_ref: Optional[str] = None,
        clinician_confirmed: bool = False,
        clinician_ai_disagreement: bool = False,
        bias_adverse_feedback: Optional[str] = None,
    ) -> Dict[str, Any]:
        entry = {
            "encounter_id": str(encounter_id),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "schema_version": self.schema_version,
            "model_version": self.model_version,
            "model_version_sha256": model_version_sha256,
            "spirometry_standard": spirometry_standard,
            "dicom_path_sha256": dicom_path_sha256,
            "iec_protocol_ref": iec_protocol_ref,
            "clinician_confirmed": bool(clinician_confirmed),
            "guardrail_status": guardrail_result["status"],
            "guardrail_allow": bool(guardrail_result["allow_inference"]),
            "guardrail_errors": guardrail_result["errors"],
            "guardrail_warnings": guardrail_result["warnings"],
            "availability_regime": availability_regime,
            "raw_probs": raw_probs,
            "prior_adjusted_probs": prior_adjusted_probs,
            "conformal_set": conformal_set,
            "routing_action": routing_action,
            "domain_shap": domain_shap,
            "clinician_ai_disagreement": bool(clinician_ai_disagreement),
            "bias_adverse_feedback": bias_adverse_feedback,
            "clinician_adjudicated_diagnosis": None,
            "clinician_adjudicated_notes": None,
        }
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry
