import sys
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    accuracy_score,
    average_precision_score,
    classification_report,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clinical_schema import (
    AVAILABILITY_REGIMES,
    TIER1_CLASSES,
    evaluate_ct_red_flags,
)
from src.datasets_clinical import load_or_build_nhanes_tier1
from src.tier1_triage import (
    Tier1ClinicalTriageEngine,
    apply_availability_mask,
    generate_clinical_narrative,
)
from src.calibration_conformal import (
    MaskConditionalConformalGate,
    compute_calibration_audit,
    decision_curve_analysis,
)

try:
    from src.config import TIER1_CHECKPOINT_DIR, FIGURES_DIR, REPORTS_DIR
except ImportError:
    TIER1_CHECKPOINT_DIR = ROOT / "checkpoints" / "tier1"
    FIGURES_DIR = ROOT / "outputs" / "figures"
    REPORTS_DIR = ROOT / "outputs" / "reports"


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    TIER1_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 104)
    print("LUNGALRP TIER 1: AVAILABILITY-MASKED TRIAGE + MONDRIAN RAPS CONFORMAL ESCALATION (NHANES 2007-2012)")
    print("=" * 104)

    df = load_or_build_nhanes_tier1()

    # Strict Temporal Hold-Out Split (TRIPOD+AI compliant)
    # Dev: 2007-2010 (split 75% Proper Train / 25% Held-Out Calibration)
    # Locked Temporal External Test: 2011-2012 (never touched during fit/calibration)
    df_dev = df[df["cycle"].isin(["2007-2008", "2009-2010"])].copy().reset_index(drop=True)
    df_test = df[df["cycle"] == "2011-2012"].copy().reset_index(drop=True)

    df_train, df_cal = train_test_split(
        df_dev,
        test_size=0.25,
        random_state=42,
        stratify=df_dev["label_idx"],
    )
    df_train = df_train.reset_index(drop=True)
    df_cal = df_cal.reset_index(drop=True)

    y_train = df_train["label_idx"].to_numpy(dtype=np.int64)
    y_cal = df_cal["label_idx"].to_numpy(dtype=np.int64)
    y_test = df_test["label_idx"].to_numpy(dtype=np.int64)

    print(f"[*] Strict Temporal Split:")
    print(f"    ├─ Proper Training (NHANES 2007-2010, 75%) : {len(df_train):,d} patients (x4 masks = {len(df_train)*4:,d} views)")
    print(f"    ├─ Conformal Calibration Split (25%)       : {len(df_cal):,d} patients")
    print(f"    └─ Locked External Test (NHANES 2011-2012) : {len(df_test):,d} patients\n")

    # 1. Train Availability-Masked CatBoost + LightGBM Ensemble
    print("[*] Training Availability-Masked CatBoost + LightGBM Ensemble (CPU)...")
    engine = Tier1ClinicalTriageEngine(random_state=42)
    engine.fit(df_train, y_train, df_val=df_cal, y_val=y_cal)
    ckpt_model = engine.save(TIER1_CHECKPOINT_DIR)
    print(f"[*] Saved Tier 1 Ensemble -> {ckpt_model}\n")

    # 2. Fit Per-Regime Temperature Scaling & Mondrian RAPS Quantiles strictly on df_cal
    gate = MaskConditionalConformalGate(raps_lambda=0.05, raps_k_reg=1, tau_min_conf=0.70)
    regimes = ["A", "A+CBC", "A+B", "A+B+C"]

    summary_rows = []
    class_cov_rows = []
    test_routes: Dict[str, pd.DataFrame] = {}
    test_cal_probs: Dict[str, np.ndarray] = {}

    print("=" * 104)
    print("LOCKED EXTERNAL TEMPORAL VALIDATION (NHANES 2011-2012, N = 4,001) ACROSS AVAILABILITY TIERS")
    print("=" * 104)

    for reg in regimes:
        # Calibrate strictly on held-out calibration split masked to regime
        X_cal_reg = apply_availability_mask(df_cal, regime=reg)
        raw_p_cal = engine.predict_raw_proba(X_cal_reg)
        gate.fit_regime(reg, raw_p_cal, y_cal)

        # Evaluate on locked 2011-2012 temporal test set masked to regime
        X_test_reg = apply_availability_mask(df_test, regime=reg)
        raw_p_test = engine.predict_raw_proba(X_test_reg)
        cal_p_test = gate.calibrate(reg, raw_p_test)
        test_cal_probs[reg] = cal_p_test

        y_pred = np.argmax(cal_p_test, axis=1)
        macro_auc = roc_auc_score(y_test, cal_p_test, multi_class="ovr", average="macro")
        y_onehot = np.eye(len(TIER1_CLASSES))[y_test]
        macro_auprc = average_precision_score(y_onehot, cal_p_test, average="macro")
        macro_f1 = f1_score(y_test, y_pred, average="macro")
        acc = accuracy_score(y_test, y_pred) * 100.0
        cal_audit = compute_calibration_audit(y_test, cal_p_test)

        # Conformal prediction sets & 3-action routing
        route_df = gate.predict_sets_and_route(reg, raw_p_test, X_test_reg)
        test_routes[reg] = route_df

        covered = np.array([
            int(y_test[i] in route_df.iloc[i]["conformal_set_indices"])
            for i in range(len(y_test))
        ])
        overall_cov = float(np.mean(covered) * 100.0)
        mean_width = float(route_df["set_size"].mean())

        # Per-class Mondrian empirical coverage
        for c_idx, c_name in enumerate(TIER1_CLASSES):
            c_mask = y_test == c_idx
            c_cov = float(np.mean(covered[c_mask]) * 100.0)
            target_cov = (1.0 - gate.class_alphas[c_idx]) * 100.0
            class_cov_rows.append({
                "Regime": reg,
                "Class": c_name,
                "Target_Cov_Pct": target_cov,
                "Empirical_Cov_Pct": round(c_cov, 2),
                "Support": int(c_mask.sum()),
            })

        pct_a0 = (route_df["action"] == "a0_NonCT_Diagnosis").mean() * 100.0
        pct_a1 = (route_df["action"] == "a1_Spiro_FeNO").mean() * 100.0
        pct_a2 = (route_df["action"] == "a2_CT_Tier2").mean() * 100.0

        summary_rows.append({
            "Regime": reg,
            "Temp": round(gate.temperatures[reg], 3),
            "Macro_AUROC": round(macro_auc, 4),
            "Macro_AUPRC": round(macro_auprc, 4),
            "Macro_F1": round(macro_f1, 4),
            "Accuracy_Pct": round(acc, 2),
            "Brier": cal_audit["brier"],
            "LogLoss": cal_audit["log_loss"],
            "Classwise_ACE": cal_audit["classwise_ace"],
            "Spiegelhalter_p": cal_audit["spiegelhalter_p"],
            "Empirical_Cov_Pct": round(overall_cov, 2),
            "Mean_Set_Width": round(mean_width, 2),
            "Action_a0_NonCT_Pct": round(pct_a0, 1),
            "Action_a1_Spiro_Pct": round(pct_a1, 1),
            "Action_a2_CT_Pct": round(pct_a2, 1),
        })

    ckpt_gate = gate.save(TIER1_CHECKPOINT_DIR)
    df_summary = pd.DataFrame(summary_rows)
    df_cov = pd.DataFrame(class_cov_rows)
    df_summary.to_csv(REPORTS_DIR / "tier1_temporal_validation_summary.csv", index=False)
    df_cov.to_csv(REPORTS_DIR / "tier1_mondrian_coverage_by_class.csv", index=False)

    print(df_summary.to_string(index=False))

    # Print Level C detailed classification report
    print("\n--- Detailed 5-Class Report on Locked External Test (2011-2012, Level A+B+C) ---")
    y_pred_c = np.argmax(test_cal_probs["A+B+C"], axis=1)
    print(classification_report(y_test, y_pred_c, target_names=TIER1_CLASSES, digits=4))

    # Print Mondrian Class-Conditional Coverage Check (Level A & Level C)
    print("--- Mondrian RAPS Class-Conditional Coverage Audit (Guarantee >= 95% on Disease Classes) ---")
    cov_pivot = df_cov.pivot(index="Class", columns="Regime", values="Empirical_Cov_Pct")[regimes]
    print(cov_pivot.to_string())

    # 3. Decision Curve Analysis (Clinical Utility of Selective CT Escalation at Level C)
    # Define true CT-warranting complex cases: severe/discordant/red-flag OR Asthma+COPD overlap
    red_flag_gt = df_test.apply(lambda r: int(evaluate_ct_red_flags(r.to_dict())[0]), axis=1).to_numpy()
    y_need_ct = ((red_flag_gt == 1) | (y_test == 3)).astype(int)
    escalated_c = (test_routes["A+B+C"]["action"] == "a2_CT_Tier2").astype(int).to_numpy()

    df_dca = decision_curve_analysis(y_need_ct, escalated_c)
    df_dca.to_csv(REPORTS_DIR / "tier1_decision_curve_analysis.csv", index=False)

    print("\n" + "=" * 104)
    print("DECISION CURVE ANALYSIS: CLINICAL CT-SPARING UTILITY (LOCKED 2011-2012 COHORT, N = 4,001)")
    print("=" * 104)
    print(df_dca.to_string(index=False))

    # 4. Five-Domain Grouped Interventional SHAP Narratives on Representative Patients
    print("\n" + "=" * 104)
    print("CLINICIAN-FACING 5-DOMAIN GROUPED SHAP & CONFORMAL NARRATIVES (SAMPLE PATIENTS)")
    print("=" * 104)
    sample_indices = []
    for cls_i in [1, 2, 3, 4]:
        matches = np.where(y_test == cls_i)[0]
        if len(matches) > 0:
            sample_indices.append(int(matches[0]))

    sample_df_b = apply_availability_mask(df_test.iloc[sample_indices], regime="A+B")
    sample_routes_b = test_routes["A+B"].iloc[sample_indices]
    sample_shap_b = engine.explain_five_domains(
        sample_df_b,
        target_class_indices=sample_routes_b["pred_idx"].to_numpy(),
    )

    for k, orig_idx in enumerate(sample_indices):
        r = sample_routes_b.iloc[k]
        pid = str(df_test.iloc[orig_idx]["patient_id"])
        true_lbl = TIER1_CLASSES[int(y_test[orig_idx])]
        narr = generate_clinical_narrative(
            patient_id=f"{pid} (True: {true_lbl})",
            regime="A+B",
            pred_class=r["pred_class"],
            pred_prob=r["p_max"],
            conformal_set=r["conformal_set_names"],
            action=r["action"],
            red_flag_reasons=r["red_flag_reasons"],
            domain_shap=sample_shap_b.iloc[k].to_dict(),
        )
        print("  * " + narr)

    # 5. Save 3-Panel Validation Dashboard Figure
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel A: AUROC & Macro-F1 Progression Across Availability Tiers
    x_pos = np.arange(len(regimes))
    axes[0].bar(x_pos - 0.18, df_summary["Macro_AUROC"], width=0.35, label="Macro AUROC", color="#1f77b4")
    axes[0].bar(x_pos + 0.18, df_summary["Macro_F1"], width=0.35, label="Macro F1", color="#ff7f0e")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(regimes, fontweight="bold")
    axes[0].set_ylim(0.0, 1.08)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Tier 1 Performance vs. Clinical Availability\n(Locked NHANES 2011-2012, N=4,001)", fontweight="bold")
    axes[0].legend(loc="lower right")
    for idx_r, row in df_summary.iterrows():
        axes[0].text(idx_r - 0.18, row["Macro_AUROC"] + 0.015, f"{row['Macro_AUROC']:.2f}", ha="center", fontsize=8.5, fontweight="bold")
        axes[0].text(idx_r + 0.18, row["Macro_F1"] + 0.015, f"{row['Macro_F1']:.2f}", ha="center", fontsize=8.5, fontweight="bold")

    # Panel B: Routing Action Breakdown Across Tiers
    a0_vals = df_summary["Action_a0_NonCT_Pct"].to_numpy()
    a1_vals = df_summary["Action_a1_Spiro_Pct"].to_numpy()
    a2_vals = df_summary["Action_a2_CT_Pct"].to_numpy()
    axes[1].bar(x_pos, a0_vals, label="a0: Confident Non-CT", color="#2ca02c")
    axes[1].bar(x_pos, a1_vals, bottom=a0_vals, label="a1: Defer Spiro/FeNO", color="#ffbb78")
    axes[1].bar(x_pos, a2_vals, bottom=a0_vals + a1_vals, label="a2: Escalate Tier 2 CT", color="#d62728")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(regimes, fontweight="bold")
    axes[1].set_ylabel("Percentage of Patients (%)")
    axes[1].set_title("Mondrian RAPS 3-Action Clinical Routing\n(CT Escalation vs. Safe Avoidance)", fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=8)

    # Panel C: Decision Curve Analysis
    axes[2].plot(df_dca["threshold_pt"] * 100, df_dca["nb_gate"], marker="o", linewidth=2.2, color="#1f77b4", label="Tier 1 Conformal Gate")
    axes[2].plot(df_dca["threshold_pt"] * 100, df_dca["nb_ct_all"], linestyle="--", linewidth=1.8, color="#d62728", label="CT-All Strategy")
    axes[2].axhline(0.0, linestyle=":", color="gray", label="CT-None Strategy")
    axes[2].set_xlabel("Clinical Risk Threshold p_t (%)")
    axes[2].set_ylabel("Net Benefit")
    axes[2].set_title("Decision Curve Analysis (Tier 2 CT Utility)\nHigher Net Benefit = More CTs Safely Avoided", fontweight="bold")
    axes[2].legend(loc="lower left", fontsize=8.5)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    fig_path = FIGURES_DIR / "tier1_nhanes_validation.png"
    plt.savefig(fig_path, dpi=200)

    print(f"\n[*] Saved Conformal Gate -> {ckpt_gate}")
    print(f"[*] Saved Validation Reports -> {REPORTS_DIR}")
    print(f"[*] Saved Validation Figure  -> {fig_path}")
    print("=" * 104)


if __name__ == "__main__":
    main()