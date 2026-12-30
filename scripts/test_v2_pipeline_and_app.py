"""Headless smoke test for production v2 orchestrator & offline Streamlit hospital app."""

import json
import os
import py_compile
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("DGLBACKEND", "pytorch")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.two_tier_pipeline import TwoTierPulmonarySystem


def main() -> None:
    print("=" * 90)
    print("STAGE 4 SMOKE TEST: v2 ORCHESTRATOR, GUARDRAILS, CHHABRA/HANKINSON, SHADOW LOG & APP")
    print("=" * 90)

    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "smoke_shadow.jsonl"
        sys_v2 = TwoTierPulmonarySystem(device="cpu", version="v2", shadow_log_path=log_path)
        assert sys_v2.version == "v2", f"Expected v2, got {sys_v2.version}"

        # 1. Healthy North Indian Adult: Hankinson vs Chhabra 2014
        healthy_in = {
            "patient_id": "SMOKE_IN_H01",
            "age": 42.0,
            "sex_male": 1.0,
            "height_cm": 162.0,
            "weight_kg": 62.0,
            "smoking_status": 0.0,
            "pack_years": 0.0,
            "chronic_cough_3mo": 0.0,
            "chronic_phlegm_3mo": 0.0,
            "wheeze_12m": 0.0,
            "dyspnea_exertional": 0.0,
            "chf_history": 0.0,
            "prior_tb_history": 0.0,
            "pre_fev1_l": 2.45,
            "pre_fvc_l": 2.97,
        }
        r_hank = sys_v2.evaluate_patient(healthy_in, spirometry_standard="western_hankinson", log_shadow=True)
        r_chh = sys_v2.evaluate_patient(healthy_in, spirometry_standard="indian_chhabra_2014", log_shadow=True)
        print(f"  [1] Healthy Indian (Hankinson): pred={r_hank['tier1_pred_class']} | action={r_hank['action']}")
        print(f"  [1] Healthy Indian (Chhabra):   pred={r_chh['tier1_pred_class']} | action={r_chh['action']}")
        assert r_hank["tier1_pred_class"] == "Non-Obstructive Mimic", f"Unexpected Hankinson pred: {r_hank['tier1_pred_class']}"
        assert r_chh["tier1_pred_class"] == "Healthy", f"Unexpected Chhabra pred: {r_chh['tier1_pred_class']}"
        assert r_chh["action"] == "a0_NonCT_Diagnosis", f"Unexpected Chhabra action: {r_chh['action']}"

        # 2. Biomass COPD-P (non-smoking rural Indian woman)
        bio_copd = {
            "patient_id": "SMOKE_BIO_01",
            "age": 58.0,
            "sex_male": 0.0,
            "height_cm": 152.0,
            "weight_kg": 50.0,
            "smoking_status": 0.0,
            "pack_years": 0.0,
            "biomass_exposure_yrs": 30.0,
            "chronic_cough_3mo": 1.0,
            "chronic_phlegm_3mo": 1.0,
            "wheeze_12m": 1.0,
            "dyspnea_exertional": 1.0,
            "pre_fev1_l": 1.02,
            "pre_fvc_l": 1.75,
        }
        r_bio = sys_v2.evaluate_patient(
            bio_copd, spirometry_standard="indian_chhabra_2014", clinical_setting="india_rural_phc", log_shadow=True
        )
        print(f"  [2] Biomass COPD-P (India Rural PHC): pred={r_bio['tier1_pred_class']} | action={r_bio['action']} | prob={r_bio['tier1_pred_prob']}")
        assert r_bio["tier1_pred_class"] == "COPD", f"Expected COPD, got {r_bio['tier1_pred_class']}"
        assert r_bio["action"] == "a2_CT_Tier2", f"Expected CT escalation, got {r_bio['action']}"

        # 3. PTLD / Post-TB red flag + SWORD Bayes prior shift
        ptld = {
            "patient_id": "SMOKE_PTLD_01",
            "age": 49.0,
            "sex_male": 1.0,
            "height_cm": 165.0,
            "weight_kg": 56.0,
            "smoking_status": 0.0,
            "pack_years": 0.0,
            "prior_tb_history": 1.0,
            "chronic_cough_3mo": 1.0,
            "dyspnea_exertional": 1.0,
            "pre_fev1_l": 1.38,
            "pre_fvc_l": 2.20,
        }
        r_ptld = sys_v2.evaluate_patient(
            ptld, spirometry_standard="indian_chhabra_2014", clinical_setting="india_chest_opd_sword", log_shadow=True
        )
        print(f"  [3] PTLD (SWORD OPD): pred={r_ptld['tier1_pred_class']} | phi_ct={r_ptld['phi_ct']} | action={r_ptld['action']} | reasons={r_ptld['red_flag_reasons']}")
        assert r_ptld["phi_ct"] is True and r_ptld["action"] == "a2_CT_Tier2"
        assert r_ptld["tier1_raw_probs"] != r_ptld["tier1_prior_adjusted_probs"], "Expected SWORD Bayes prior shift to change probabilities"

        # 4. Guardrail block (unit error + pediatric)
        bad_rec = {"patient_id": "SMOKE_BAD_01", "age": 12.0, "sex_male": 1.0, "pre_fev1_l": 2400.0, "pre_fvc_l": 3100.0}
        r_bad = sys_v2.evaluate_patient(bad_rec, log_shadow=True)
        print(f"  [4] Guardrail Block: status={r_bad['guardrail_status']} | allow={r_bad['allow_inference']} | action={r_bad['action']}")
        assert r_bad["allow_inference"] is False and r_bad["action"] == "DEFER_TO_CLINICIAN"

        # 5. Verify JSONL shadow log
        lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 5, f"Expected 5 shadow log lines, got {len(lines)}"
        parsed = [json.loads(ln) for ln in lines]
        assert all("clinician_adjudicated_diagnosis" in p for p in parsed)
        print(f"  [5] Shadow JSONL Logger OK: {len(lines)} structured records verified.")

        # 6. Backward compatibility with version='v1'
        sys_v1 = TwoTierPulmonarySystem(device="cpu", version="v1", shadow_log_path=log_path)
        r_v1 = sys_v1.evaluate_patient(healthy_in, spirometry_standard="indian_chhabra_2014", log_shadow=False)
        assert r_v1["model_version"] == "v1" and r_v1["allow_inference"] is True
        print(f"  [6] Backward Compatibility v1 OK: pred={r_v1['tier1_pred_class']} | action={r_v1['action']}")

    # 7. Verify app/hospital_opd_app.py compiles & imports cleanly
    app_path = ROOT / "app" / "hospital_opd_app.py"
    py_compile.compile(str(app_path), doraise=True)
    import importlib.util
    spec = importlib.util.spec_from_file_location("hospital_opd_app", str(app_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "main") and hasattr(mod, "_load_system")
    print(f"  [7] Streamlit App Compile + Import OK: {app_path}")
    print("\n[PASS] 7/7 Stage 4 v2 pipeline & offline app smoke tests passed!")


if __name__ == "__main__":
    main()
