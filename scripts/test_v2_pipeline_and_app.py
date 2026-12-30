"""Expanded Stage 3 smoke test: Vellore 2023, Chhabra 2014, LLN/Z, Bidi, SHA-256 traceability, ICMR flags & Streamlit app."""

import importlib.util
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

from src.indian_spirometry import compute_effective_pack_years
from src.tier2_ct_extractor import ALLOWED_DICOM_PHYSICS_TAGS
from src.two_tier_pipeline import TwoTierPulmonarySystem


def main() -> None:
    print("=" * 96)
    print("STAGE 3 HARDENED SMOKE TEST: VELLORE 2023, CHHABRA 2014, LLN/Z, BIDI, SHA-256 & ICMR APP")
    print("=" * 96)

    # Assert strict physics-only DICOM tag whitelist
    assert {t[0] for t in ALLOWED_DICOM_PHYSICS_TAGS} == {"0018|1210", "0018|0050", "0018|0060"}
    print("  [0] DICOM PHI-Scrubbing Physics-Only Tag Whitelist OK:", [t[0] for t in ALLOWED_DICOM_PHYSICS_TAGS])

    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "icmr_smoke_shadow.jsonl"
        sys_v2 = TwoTierPulmonarySystem(device="cpu", version="v2", shadow_log_path=log_path)
        assert sys_v2.version == "v2" and len(sys_v2.model_version_sha256) == 16
        print(f"  [1] Frozen v2 Checkpoint SHA-256 OK: {sys_v2.model_version_sha256}")

        # 2. Healthy Rural South Indian Male (CMC Vellore 2023 Table 2 mean: age 51, ht 162.5, wt 63.4, FEV1 2.34, FVC 2.90)
        si_male = {
            "patient_id": "SMOKE_SI_M01",
            "age": 51.0,
            "sex_male": 1.0,
            "height_cm": 162.5,
            "weight_kg": 63.4,
            "smoking_status": 0.0,
            "pack_years": 0.0,
            "chronic_cough_3mo": 0.0,
            "chronic_phlegm_3mo": 0.0,
            "wheeze_12m": 0.0,
            "dyspnea_exertional": 0.0,
            "chf_history": 0.0,
            "prior_tb_history": 0.0,
            "pre_fev1_l": 2.34,
            "pre_fvc_l": 2.90,
        }
        r_hank = sys_v2.evaluate_patient(si_male, spirometry_standard="western_hankinson", log_shadow=True, iec_protocol_ref="IEC/JIPMER/TEST-01", clinician_confirmed=True)
        r_vel = sys_v2.evaluate_patient(si_male, spirometry_standard="south_indian_vellore_2023", clinical_setting="south_india_jipmer_opd", log_shadow=True, iec_protocol_ref="IEC/JIPMER/TEST-01", clinician_confirmed=True)
        assert r_hank["tier1_pred_class"] == "Non-Obstructive Mimic"
        assert r_vel["tier1_pred_class"] == "Healthy"
        assert r_vel["spirometry_metrics"]["below_lln_fvc"] is False
        assert r_hank["spirometry_metrics"]["below_lln_fvc"] is True
        print(f"  [2] South Indian Male (Hankinson): {r_hank['tier1_pred_class']} (FVC%={r_hank['spirometry_metrics']['fvc_pct_pred']}, below_LLN={r_hank['spirometry_metrics']['below_lln_fvc']})")
        print(f"  [2] South Indian Male (Vellore):   {r_vel['tier1_pred_class']} (FVC%={r_vel['spirometry_metrics']['fvc_pct_pred']}, Z={r_vel['spirometry_metrics']['fvc_z']}, LLN={r_vel['spirometry_metrics']['lln_fvc_l']}L)")

        # 3. Healthy North Indian Male (Chhabra 2014 Table 2 mean)
        ni_male = dict(si_male, patient_id="SMOKE_NI_M01", age=38.0, height_cm=169.0, weight_kg=68.0, pre_fev1_l=3.26, pre_fvc_l=4.06)
        r_chh = sys_v2.evaluate_patient(ni_male, spirometry_standard="north_indian_chhabra_2014", clinical_setting="north_india_chest_opd", log_shadow=True, iec_protocol_ref="IEC/NORTH/TEST-01", clinician_confirmed=True)
        assert r_chh["tier1_pred_class"] == "Healthy"
        print(f"  [3] North Indian Male (Chhabra):   {r_chh['tier1_pred_class']} (FVC%={r_chh['spirometry_metrics']['fvc_pct_pred']}, LLN={r_chh['spirometry_metrics']['lln_fvc_l']}L)")

        # 4. Bidi smoker + Biomass COPD-P + PTLD red flag + fake CT path SHA-256 hashing check
        bidi = compute_effective_pack_years(cigs_per_day=0.0, cig_years=0.0, bidis_per_day=20.0, bidi_years=25.0)
        assert bidi["total_pack_years"] == 25.0 and bidi["bidi_smoking_flag"] is True
        ptld_bidi = {
            "patient_id": "SMOKE_BIDI_PTLD",
            "age": 58.0,
            "sex_male": 1.0,
            "height_cm": 161.0,
            "weight_kg": 54.0,
            "bidis_per_day": 20.0,
            "bidi_years": 25.0,
            "prior_tb_history": 1.0,
            "chronic_cough_3mo": 1.0,
            "dyspnea_exertional": 1.0,
            "pre_fev1_l": 1.15,
            "pre_fvc_l": 2.05,
        }
        fake_raw_ct_path = Path(td) / "SECRET_PATIENT_NAME_MRN12345" / "ct.nii.gz"
        r_ptld = sys_v2.evaluate_patient(
            ptld_bidi,
            ct_path=fake_raw_ct_path,
            spirometry_standard="south_indian_vellore_2023",
            clinical_setting="south_india_jipmer_opd",
            log_shadow=True,
            iec_protocol_ref="IEC/JIPMER/TEST-02",
            clinician_confirmed=True,
            clinician_ai_disagreement=True,
            bias_adverse_feedback="Smoke-test feedback",
        )
        assert r_ptld["phi_ct"] is True and r_ptld["action"] == "a2_CT_Tier2"
        assert r_ptld["bidi_exposure"]["bidi_smoking_flag"] is True
        assert r_ptld["dicom_path_sha256"] and len(r_ptld["dicom_path_sha256"]) == 16
        print(f"  [4] Bidi+PTLD OK: pred={r_ptld['tier1_pred_class']} | phi_ct={r_ptld['phi_ct']} | bidi_py={r_ptld['bidi_exposure']['bidi_pack_years']} | ct_sha256={r_ptld['dicom_path_sha256']}")

        # 5. Guardrail block (pediatric + mL-vs-L unit error)
        r_bad = sys_v2.evaluate_patient(
            {"patient_id": "SMOKE_BAD_01", "age": 12.0, "sex_male": 1.0, "pre_fev1_l": 2400.0, "pre_fvc_l": 3100.0},
            log_shadow=True, iec_protocol_ref="IEC/TEST", clinician_confirmed=True,
        )
        assert r_bad["allow_inference"] is False and r_bad["action"] == "DEFER_TO_CLINICIAN"
        print(f"  [5] Guardrail Block OK: {r_bad['guardrail_status']}")

        # 6. Verify DPDP-safe JSONL log (no SECRET_PATIENT_NAME leaked, SHA-256 present, ICMR fields present)
        raw_txt = log_path.read_text(encoding="utf-8")
        assert "SECRET_PATIENT_NAME" not in raw_txt and "MRN12345" not in raw_txt
        entries = [json.loads(ln) for ln in raw_txt.splitlines() if ln.strip()]
        assert len(entries) == 5
        assert all(e["model_version_sha256"] == sys_v2.model_version_sha256 for e in entries)
        assert entries[3]["dicom_path_sha256"] == r_ptld["dicom_path_sha256"]
        assert entries[3]["clinician_ai_disagreement"] is True
        assert entries[3]["iec_protocol_ref"] == "IEC/JIPMER/TEST-02"
        print(f"  [6] DPDP/ICMR JSONL Audit Log OK: {len(entries)} records, zero raw path leak, SHA-256 verified.")

        # 7. Backward compatibility v1
        sys_v1 = TwoTierPulmonarySystem(device="cpu", version="v1", shadow_log_path=log_path)
        r_v1 = sys_v1.evaluate_patient(si_male, spirometry_standard="south_indian_vellore_2023", log_shadow=False)
        assert r_v1["model_version"] == "v1" and r_v1["allow_inference"] is True
        print(f"  [7] v1 Backward Compatibility OK: pred={r_v1['tier1_pred_class']}")

    # 8. Streamlit app compile & import
    app_path = ROOT / "app" / "hospital_opd_app.py"
    py_compile.compile(str(app_path), doraise=True)
    spec = importlib.util.spec_from_file_location("hospital_opd_app", str(app_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "main") and hasattr(mod, "_load_system")
    print(f"  [8] Clinician-Only ICMR Streamlit App Compile + Import OK: {app_path}")
    print("\n[PASS] 8/8 Stage 3 hardened pipeline, privacy, LLN, bidi & app smoke tests passed!")


if __name__ == "__main__":
    main()
