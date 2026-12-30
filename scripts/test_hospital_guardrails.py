import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.hospital_guardrails import ShadowModeLogger, validate_hospital_encounter

OUT_DIR = ROOT / "outputs" / "hospital_readiness"


def run_adversarial_suite() -> pd.DataFrame:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "shadow_mode_sample_log.jsonl"
    if log_path.exists():
        log_path.unlink()
    logger = ShadowModeLogger(log_path)

    test_cases = [
        # (case_id, record, expected_allow, expected_status_prefix)
        ("01_pediatric_age_12", {"age": 12, "sex_male": 1, "pre_fev1_l": 2.4, "pre_fvc_l": 3.0}, False, "REJECT_OUT_OF_SCOPE"),
        ("02_impossible_age_140", {"age": 140, "sex_male": 0, "pre_fev1_l": 1.8, "pre_fvc_l": 2.5}, False, "REJECT_UNIT_ERROR"),
        ("03_fev1_ml_instead_of_L", {"age": 62, "sex_male": 1, "pre_fev1_l": 2150, "pre_fvc_l": 3.5}, False, "REJECT_UNIT_ERROR"),
        ("04_fvc_ml_instead_of_L", {"age": 55, "sex_male": 0, "pre_fev1_l": 2.2, "pre_fvc_l": 3100}, False, "REJECT_UNIT_ERROR"),
        ("05_bec_k_ul_unit_error", {"age": 50, "sex_male": 1, "wbc_k_ul": 7.2, "bec_cells_ul": 0.35}, False, "REJECT_UNIT_ERROR"),
        ("06_fev1_gt_fvc_contradiction", {"age": 58, "sex_male": 1, "pre_fev1_l": 3.4, "pre_fvc_l": 2.5}, False, "REJECT_UNIT_ERROR"),
        ("07_ratio_gt_1_05_error", {"age": 48, "sex_male": 0, "pre_fev1_fvc": 1.25, "bmi": 24.0}, False, "REJECT_UNIT_ERROR"),
        ("08_all_nan_empty_row", {"age": np.nan, "sex_male": np.nan, "pre_fev1_l": np.nan}, False, "INSUFFICIENT_DATA"),
        ("09_only_demographics_insufficient", {"age": 45, "sex_male": 1}, False, "INSUFFICIENT_DATA"),
        ("10_extreme_bmi_99_masked", {"age": 60, "sex_male": 0, "bmi": 99.0, "pre_fev1_fvc": 0.78}, True, "ALLOW_WITH_WARNINGS"),
        ("11_extreme_feno_500_masked", {"age": 38, "sex_male": 1, "feno_ppb": 500.0, "wheeze_12m": 1}, True, "ALLOW_WITH_WARNINGS"),
        ("12_spo2_108_masked", {"age": 67, "sex_male": 1, "resting_spo2": 108.0, "pre_fev1_fvc": 0.62}, True, "ALLOW_WITH_WARNINGS"),
        ("13_valid_elderly_age_94", {"age": 94, "sex_male": 0, "smoking_status": 0, "pre_fev1_l": 1.4, "pre_fvc_l": 1.9, "pre_fev1_fvc": 0.74}, True, "ALLOW"),
        ("14_valid_severe_copd", {"age": 68, "sex_male": 1, "pack_years": 55, "pre_fev1_l": 0.9, "pre_fvc_l": 2.6, "pre_fev1_fvc": 0.35, "pre_fev1_pct_pred": 31.0}, True, "ALLOW"),
        ("15_valid_healthy_baseline", {"age": 31, "sex_male": 0, "smoking_status": 0, "bmi": 22.4, "pre_fev1_fvc": 0.84, "pre_fev1_pct_pred": 99.0}, True, "ALLOW"),
    ]

    rows = []
    passed = 0
    for cid, rec, exp_allow, exp_prefix in test_cases:
        res = validate_hospital_encounter(rec)
        ok = (res["allow_inference"] == exp_allow) and res["status"].startswith(exp_prefix)
        passed += int(ok)
        logger.log_encounter(
            encounter_id=f"CHAOS_{cid}",
            guardrail_result=res,
            availability_regime="A+B+C" if "pre_fev1_l" in rec or "pre_fev1_fvc" in rec else "A",
            raw_probs={"Healthy": 0.85, "COPD": 0.05, "Asthma": 0.04, "Asthma+COPD": 0.01, "Non-Obstructive Mimic": 0.05} if res["allow_inference"] else None,
            conformal_set=["Healthy"] if res["allow_inference"] else None,
            routing_action="a0_NonCT_Diagnosis" if res["allow_inference"] else "DEFER_TO_CLINICIAN",
        )
        rows.append({
            "Case_ID": cid,
            "Expected_Allow": exp_allow,
            "Actual_Allow": res["allow_inference"],
            "Expected_Status": exp_prefix,
            "Actual_Status": res["status"],
            "Details": "; ".join(res["errors"] + res["warnings"]) or "Clean valid encounter",
            "Result": "PASS" if ok else "FAIL",
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "adversarial_guardrail_audit.csv", index=False)

    # Verify JSONL schema integrity
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(test_cases), f"Expected {len(test_cases)} JSONL entries, got {len(lines)}"
    sample_obj = json.loads(lines[-1])
    assert "clinician_adjudicated_diagnosis" in sample_obj and sample_obj["clinician_adjudicated_diagnosis"] is None

    print("=" * 98)
    print(f"STAGE 5: ADVERSARIAL EHR CHAOS SUITE — {passed}/{len(test_cases)} ({passed/len(test_cases)*100:.1f}%) PASSED")
    print("=" * 98)
    print(df[["Case_ID", "Actual_Status", "Result"]].to_string(index=False))
    print(f"\n[OK] Verified {len(lines)} structured JSONL shadow-mode entries -> {log_path}")
    return df


if __name__ == "__main__":
    run_adversarial_suite()
