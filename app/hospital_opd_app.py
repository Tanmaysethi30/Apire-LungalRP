import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.indian_spirometry import PRESET_LABELS, compute_spirometry_pct_pred
from src.two_tier_pipeline import DEFAULT_SHADOW_LOG, TwoTierPulmonarySystem

st.set_page_config(page_title="lungalrp Indian Hospital OPD Shadow-Mode", layout="wide")


@st.cache_resource
def _load_system() -> TwoTierPulmonarySystem:
    return TwoTierPulmonarySystem(device="cpu", version="v2", shadow_log_path=DEFAULT_SHADOW_LOG)


def main() -> None:
    st.title("lungalrp — Offline Pulmonary Triage & Shadow-Mode OPD Console")
    st.warning(
        "**ICMR 2023 AI-in-Healthcare Research Disclaimer:** Shadow-Mode Research Verification Tool — "
        "**NOT for autonomous clinical diagnosis or treatment.** Runs 100% offline with zero external API/cloud calls."
    )

    with st.sidebar:
        st.header("Hospital Configuration")
        op_mode = st.radio(
            "Operating Mode",
            ["Silent Shadow Mode (Blind Pilot — AI Hidden)", "Clinician Review / Demo Mode"],
            index=0,
        )
        blind_mode = op_mode.startswith("Silent Shadow")

        spiro_label = st.selectbox(
            "Spirometry Reference Equation",
            ["Indian Adult (Chhabra 2014 — Recommended in India)", "Western (Hankinson / NHANES)"],
            index=0,
        )
        spiro_std = "indian_chhabra_2014" if "Chhabra" in spiro_label else "western_hankinson"

        preset_key = st.selectbox(
            "Clinical Setting (Bayes Prior-Odds)",
            list(PRESET_LABELS.keys()),
            format_func=lambda k: PRESET_LABELS[k],
            index=0,
        )
        st.caption(f"Audit log: `{DEFAULT_SHADOW_LOG}`")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Level A — Intake & Indian GETomics",
        "Level B — Basic Clinic & CBC",
        "Level C — Spirometry, FeNO & 3D CT",
        "Physician Adjudication & IEC Export",
    ])

    with tab1:
        c1, c2, c3 = st.columns(3)
        patient_id = c1.text_input("Anonymized Encounter ID", value=f"OPD_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        age = c2.number_input("Age (years)", min_value=0, max_value=120, value=48)
        sex = c3.selectbox("Sex", ["Male", "Female"])
        ht_cm = c1.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=164.0)
        wt_kg = c2.number_input("Weight (kg)", min_value=25.0, max_value=180.0, value=64.0)
        smoking = c3.selectbox("Smoking Status", ["Never", "Former", "Current"])
        pack_yrs = c1.number_input("Pack-Years", min_value=0.0, max_value=150.0, value=0.0)
        biomass_yrs = c2.number_input("Biomass / Chulha Exposure (yrs)", min_value=0.0, max_value=80.0, value=0.0)
        vgdf = c3.checkbox("Occupational Dust / VGDF Exposure")
        prior_tb = c1.checkbox("Prior Pulmonary TB History (PTLD risk)")
        cough = c2.checkbox("Chronic Cough (>= 3 mo)")
        phlegm = c3.checkbox("Chronic Phlegm (>= 3 mo)")
        wheeze = c1.checkbox("Wheeze (past 12 mo)")
        w_sleep = c2.checkbox("Wheeze Sleep Disturbance")
        dyspnea = c3.checkbox("Exertional Dyspnea")
        atopy = c1.checkbox("Allergic Rhinitis / Atopy")
        hemoptysis = c2.checkbox("Hemoptysis (Red Flag)")
        purulent = c3.checkbox("Daily Purulent Sputum (Red Flag)")
        chf = c3.checkbox("Heart Failure (CHF) History")
        chd = c1.checkbox("Coronary Heart Disease (CHD)")
        gerd = c2.checkbox("GERD History")
        er_visits = c3.number_input("Acute Respiratory ER Visits (12 mo)", min_value=0, max_value=20, value=0)
        mmrc = c1.number_input("mMRC Dyspnea Score (optional, -1=skip)", min_value=-1, max_value=4, value=-1)
        caat = c2.number_input("CAT / CAAT Score (optional, -1=skip)", min_value=-1, max_value=40, value=-1)
        acq5 = c3.number_input("ACQ-5 Score (optional, -1=skip)", min_value=-1.0, max_value=6.0, value=-1.0)

    with tab2:
        auto_bmi = round(wt_kg / max((ht_cm / 100.0) ** 2, 1e-4), 1)
        st.info(f"Auto-calculated BMI: **{auto_bmi} kg/m²**")
        b1, b2, b3 = st.columns(3)
        spo2 = b1.number_input("Resting SpO2 (%, 0=skip)", min_value=0.0, max_value=110.0, value=0.0)
        rr = b2.number_input("Respiratory Rate (0=skip)", min_value=0.0, max_value=60.0, value=0.0)
        pef = b3.number_input("PEF (L/min, 0=skip)", min_value=0.0, max_value=1000.0, value=0.0)
        fev1_fev6 = b1.number_input("Handheld FEV1/FEV6 (0=skip)", min_value=0.0, max_value=1.2, value=0.0)
        bec = b2.number_input("Blood Eosinophils BEC (cells/uL, 0=skip)", min_value=0.0, max_value=5000.0, value=0.0)
        eos_pct = b3.number_input("Eosinophil % (0=skip)", min_value=0.0, max_value=60.0, value=0.0)
        wbc = b1.number_input("WBC (10^3/uL, 0=skip)", min_value=0.0, max_value=80.0, value=0.0)
        nlr = b2.number_input("NLR (0=skip)", min_value=0.0, max_value=40.0, value=0.0)

    with tab3:
        s1, s2, s3 = st.columns(3)
        fev1_l = s1.number_input("Pre-BD FEV1 (L, 0=skip)", min_value=0.0, max_value=15.0, value=0.0)
        fvc_l = s2.number_input("Pre-BD FVC (L, 0=skip)", min_value=0.0, max_value=20.0, value=0.0)
        feno = s3.number_input("FeNO (ppb, 0=skip)", min_value=0.0, max_value=400.0, value=0.0)
        bdr_pct = s1.number_input("BDR % (0=skip)", min_value=-30.0, max_value=100.0, value=0.0)
        bdr_ml = s2.number_input("BDR mL (0=skip)", min_value=-500.0, max_value=2000.0, value=0.0)
        dlco = s3.number_input("DLCO % Pred (0=skip)", min_value=0.0, max_value=180.0, value=0.0)
        ct_path_str = st.text_input("Optional Local 3D CT Path (DICOM folder or .nii.gz)", value="")

        if fev1_l > 0 and fvc_l > 0:
            p1, pv = compute_spirometry_pct_pred(
                fev1_l, fvc_l, age, 1 if sex == "Male" else 0, ht_cm, wt_kg=wt_kg, standard=spiro_std
            )
            st.success(f"FEV1/FVC = **{fev1_l/fvc_l:.3f}** | **{spiro_std}**: FEV1 = **{p1:.1f}% pred**, FVC = **{pv:.1f}% pred**")

    rec = {
        "patient_id": patient_id,
        "age": float(age),
        "sex_male": 1.0 if sex == "Male" else 0.0,
        "height_cm": float(ht_cm),
        "weight_kg": float(wt_kg),
        "bmi": float(auto_bmi),
        "smoking_status": {"Never": 0.0, "Former": 1.0, "Current": 2.0}[smoking],
        "pack_years": float(pack_yrs),
        "biomass_exposure_yrs": float(biomass_yrs) if biomass_yrs > 0 else np.nan,
        "vgdf_occupational_exp": 1.0 if vgdf else np.nan,
        "prior_tb_history": 1.0 if prior_tb else 0.0,
        "chronic_cough_3mo": 1.0 if cough else 0.0,
        "chronic_phlegm_3mo": 1.0 if phlegm else 0.0,
        "wheeze_12m": 1.0 if wheeze else 0.0,
        "wheeze_sleep_disturb": 1.0 if w_sleep else 0.0,
        "dyspnea_exertional": 1.0 if dyspnea else 0.0,
        "allergic_rhinitis_atopy": 1.0 if atopy else 0.0,
        "hemoptysis": 1.0 if hemoptysis else 0.0,
        "daily_purulent_sputum": 1.0 if purulent else 0.0,
        "chf_history": 1.0 if chf else 0.0,
        "chd_history": 1.0 if chd else 0.0,
        "gerd_history": 1.0 if gerd else np.nan,
        "wheeze_er_visits_12m": float(er_visits),
        "mmrc_score": float(mmrc) if mmrc >= 0 else np.nan,
        "caat_score": float(caat) if caat >= 0 else np.nan,
        "acq5_score": float(acq5) if acq5 >= 0 else np.nan,
        "resting_spo2": float(spo2) if spo2 > 0 else np.nan,
        "respiratory_rate": float(rr) if rr > 0 else np.nan,
        "pef_l_min": float(pef) if pef > 0 else np.nan,
        "fev1_fev6_ratio": float(fev1_fev6) if fev1_fev6 > 0 else np.nan,
        "bec_cells_ul": float(bec) if bec > 0 else np.nan,
        "eos_pct": float(eos_pct) if eos_pct > 0 else np.nan,
        "wbc_k_ul": float(wbc) if wbc > 0 else np.nan,
        "nlr": float(nlr) if nlr > 0 else np.nan,
        "pre_fev1_l": float(fev1_l) if fev1_l > 0 else np.nan,
        "pre_fvc_l": float(fvc_l) if fvc_l > 0 else np.nan,
        "feno_ppb": float(feno) if feno > 0 else np.nan,
        "bdr_pct": float(bdr_pct) if bdr_pct != 0 else np.nan,
        "bdr_ml": float(bdr_ml) if bdr_ml != 0 else np.nan,
        "dlco_pct_pred": float(dlco) if dlco > 0 else np.nan,
    }

    with tab4:
        st.subheader("Run Encounter & Log Physician Adjudication")
        if st.button("Evaluate & Log Encounter (Shadow Mode)", type="primary"):
            sys_pipe = _load_system()
            ct_p = Path(ct_path_str) if ct_path_str.strip() else None
            res = sys_pipe.evaluate_patient(
                rec,
                ct_path=ct_p,
                spirometry_standard=spiro_std,
                clinical_setting=preset_key,
                log_shadow=True,
            )
            if blind_mode:
                st.success(f"Encounter `{patient_id}` safely logged in **Silent Shadow Mode** (AI output hidden for unbiased IEC pilot).")
            else:
                st.write(f"**Guardrail Status:** `{res['guardrail_status']}` | **Regime:** `{res['regime']}` | **Action:** `{res.get('action')}`")
                if res.get("allow_inference"):
                    st.write(res["narrative"])
                    st.bar_chart(pd.Series(res["tier1_prior_adjusted_probs"]))
                else:
                    st.error("; ".join(res.get("errors", [])))

        doc_dx = st.selectbox("Final Physician Diagnosis", ["(Not yet adjudicated)", "Healthy", "COPD", "Asthma", "Asthma+COPD", "Non-Obstructive Mimic / ILD / PTLD"])
        ct_ord = st.checkbox("Physician Actually Ordered Chest CT")
        doc_notes = st.text_area("Clinical Notes (de-identified)")
        if st.button("Save Physician Adjudication"):
            DEFAULT_SHADOW_LOG.parent.mkdir(parents=True, exist_ok=True)
            adj_entry = {
                "encounter_id": patient_id,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "record_type": "PHYSICIAN_ADJUDICATION",
                "clinician_adjudicated_diagnosis": doc_dx,
                "physician_ordered_ct": bool(ct_ord),
                "clinician_adjudicated_notes": doc_notes,
            }
            with open(DEFAULT_SHADOW_LOG, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(adj_entry) + "\n")
            st.success("Physician adjudication saved to local JSONL audit log.")

        if DEFAULT_SHADOW_LOG.exists():
            rows = [json.loads(ln) for ln in DEFAULT_SHADOW_LOG.read_text(encoding="utf-8").splitlines() if ln.strip()]
            st.caption(f"Local JSONL records: {len(rows)}")
            if rows:
                df_exp = pd.json_normalize(rows)
                st.download_button(
                    "Export De-Identified Shadow Audit CSV",
                    df_exp.to_csv(index=False).encode("utf-8"),
                    file_name="lungalrp_shadow_audit_export.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
