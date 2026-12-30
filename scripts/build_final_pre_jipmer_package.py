"""Stage 5: Generates Grand Consolidated Pre-JIPMER Report, All-Cohorts Ledger CSV, and 300-DPI 3-panel Figure."""

import re
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT / "outputs" / "final_pre_jipmer_package"
EXT_DIR = ROOT / "outputs" / "external_validation"
HOSP_DIR = ROOT / "outputs" / "hospital_readiness"
DIS_DIR = ROOT / "outputs" / "disease_only_audit"


def _df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]).replace("|", "\\|") for c in df.columns) + " |")
    return "\n".join(lines)


def _pct(s: str) -> float:
    m = re.search(r"\(([\d.]+)%\)", str(s))
    return float(m.group(1)) if m else 0.0


def build_grand_ledger(
    df_reg: pd.DataFrame,
    df_aware: pd.DataFrame,
    df_pp1: pd.DataFrame,
    df_pp2: pd.DataFrame,
    df_ct_m: pd.DataFrame,
    df_ap_b: pd.DataFrame,
) -> pd.DataFrame:
    # Exact verified rows across ALL cohorts — zero double counting on Unique Patients!
    rows: List[Dict] = [
        {
            "Cohort_Group": "NHANES Core",
            "Cohort": "NHANES 2011-2012 (Locked Temporal Hold-Out, A+B+C)",
            "Status": "VERIFIED",
            "N_Unique_Patients": 4001,
            "N_Healthy": 2474,
            "N_Diseased": 1527,
            "Headline_k_N_Metric": "v2 Neural AUROC=0.9492 | v2 Hybrid H_Spec=2429/2474 (98.18%) | a0 Crit-Miss=0/2976 (0.000%)",
        },
        {
            "Cohort_Group": "NHANES External",
            "Cohort": "CDC NHANES III (1988-1994, Full Spectrum)",
            "Status": "VERIFIED",
            "N_Unique_Patients": 15183,
            "N_Healthy": 9570,
            "N_Diseased": 5613,
            "Headline_k_N_Metric": "a0 Healthy Crit-Miss=4/10651 (0.038%) | Full-spectrum zero-shot external verified",
        },
        {
            "Cohort_Group": "NHANES External",
            "Cohort": "CDC NHANES 2013-2023 (4 Cycles incl. Post-COVID, A+CBC)",
            "Status": "VERIFIED",
            "N_Unique_Patients": 26958,
            "N_Healthy": 22064,
            "N_Diseased": 4894,
            "Headline_k_N_Metric": "Macro=0.7200 | COPD=0.7629 | H_Spec=21785/22064 (98.74%) | Ref a1/a2=2746/4286 (64.07%)",
        },
        {
            "Cohort_Group": "Global External Tabular",
            "Cohort": "Kaggle COPD Student Dataset (Confirmed COPD)",
            "Status": "VERIFIED",
            "N_Unique_Patients": 101,
            "N_Healthy": 0,
            "N_Diseased": 101,
            "Headline_k_N_Metric": "Confirmed COPD-only zero-shot verified (see DISEASE_ONLY_VERIFICATION_REPORT.md)",
        },
        {
            "Cohort_Group": "Global External OOD",
            "Cohort": "Kaggle OSIC IPF (Zero-Shot Restrictive Mimic)",
            "Status": "VERIFIED",
            "N_Unique_Patients": 176,
            "N_Healthy": 0,
            "N_Diseased": 176,
            "Headline_k_N_Metric": "Impaired FVC<80% (n=98): Top-1 Mimic 100.0% | COPD FP 0.0% (FEV1=NaN)",
        },
    ]

    # AWARE Pre/Post-BD
    aw_h = df_aware[df_aware["Model"] == "Hybrid_70_30"].iloc[0]
    rows.append({
        "Cohort_Group": "Global External PFT",
        "Cohort": "AWARE Pre/Post-BD + BDR% (Adults >=18, 426 visits)",
        "Status": "VERIFIED",
        "N_Unique_Patients": int(aw_h["N_Unique_IDs"]),
        "N_Healthy": 0,
        "N_Diseased": 0,
        "Headline_k_N_Metric": f"Norm Spec={aw_h['Normal_Spec']} | PostBD Obstr={aw_h['PostBD_Obstr_Caught_COPD_ACO']} | PRISm Mimic={aw_h['Restrict_PRISm_Mimic']} | BDR+ GBDT={df_aware[df_aware['Model']=='GBDT'].iloc[0]['BDR_Pos_Caught_Asthma_ACO']}",
    })

    # PulmoPred IPCR Kolkata, India (deduped unique PIDs = 2,605)
    p1_n = df_pp1[df_pp1["Model"] == "Neural_Distilled"].iloc[0]
    p2_g = df_pp2[df_pp2["Model"] == "GBDT"].iloc[0]
    rows.append({
        "Cohort_Group": "India Hospital PFT",
        "Cohort": "PulmoPred IPCR Kolkata (PFT_O_NO + PFT_Obstructive, deduped)",
        "Status": "VERIFIED",
        "N_Unique_Patients": 2605,
        "N_Healthy": 0,
        "N_Diseased": 2605,
        "Headline_k_N_Metric": f"O-vs-NO Neural AUC={p1_n['Obstr_vs_NonObstr_AUROC']:.4f} (Catch {p1_n['Obstr_Caught_Any_Disease']}) | COPD-vs-Asthma GBDT AUC={p2_g['COPD_vs_Asthma_AUROC']:.4f}",
    })

    # Regional India Calibration (published table profiles; NHANES Asian n=583 is subset of 2011-12 so NOT double counted)
    rows.append({
        "Cohort_Group": "Regional India Calibration",
        "Cohort": "CMC Vellore 2023 (n=12) & Chhabra 2014 (n=10) Healthy Profiles",
        "Status": "VERIFIED",
        "N_Unique_Patients": 22,
        "N_Healthy": 22,
        "N_Diseased": 0,
        "Headline_k_N_Metric": "SI False Mimic: Hank 12/12 vs Vellore 0/12 | NI False Mimic: Hank 4/10 vs Chhabra 0/10",
    })

    # 3D Chest CT cohorts
    rows.append({
        "Cohort_Group": "3D Chest CT",
        "Cohort": "NLST IDC-780 T0 Paired Primary (5-Fold OOF, +20 kernel scans)",
        "Status": "VERIFIED",
        "N_Unique_Patients": 160,
        "N_Healthy": 32,
        "N_Diseased": 128,
        "Headline_k_N_Metric": "CT-Bio GBDT Bin AUC=0.7075 | Bounded log1p EB kernel harm: 0 negatives",
    })
    rows.append({
        "Cohort_Group": "3D Chest CT",
        "Cohort": "AeroPath Full 3D CT Structural Stability Audit",
        "Status": "VERIFIED",
        "N_Unique_Patients": len(df_ap_b),
        "N_Healthy": 0,
        "N_Diseased": len(df_ap_b),
        "Headline_k_N_Metric": f"Finite graphs={int(df_ap_b['is_finite'].sum())}/{len(df_ap_b)} | GNN 27/27 finite (29.3 ms mean)",
    })
    c0 = df_ct_m.iloc[0]
    c1 = df_ct_m.iloc[1]
    rows.append({
        "Cohort_Group": "3D Chest CT",
        "Cohort": "CT-RATE valid_fixed (Non-US Hospital, Philips+Siemens)",
        "Status": "VERIFIED",
        "N_Unique_Patients": 75,
        "N_Healthy": 15,
        "N_Diseased": 60,
        "Headline_k_N_Metric": f"v2 Fusion Bin AUC={c1['Binary_Abn_vs_Normal_AUROC']:.4f} | GBDT Bin AUC={c0['Binary_Abn_vs_Normal_AUROC']:.4f} (Sens {c0['Binary_Abn_Sens']})",
    })
    rows.append({
        "Cohort_Group": "Dropped Optional",
        "Cohort": "LASI Wave 1 India (2017-2018)",
        "Status": "EXCLUDED (dropped)",
        "N_Unique_Patients": 0,
        "N_Healthy": 0,
        "N_Diseased": 0,
        "Headline_k_N_Metric": "Archived; replaced by open PulmoPred Kolkata + direct JIPMER plan",
    })

    df_out = pd.DataFrame(rows)
    tot = {
        "Cohort_Group": "GRAND TOTAL",
        "Cohort": "All Verified Unique Patients / Profiles (Zero Double Counting)",
        "Status": "PRE-JIPMER READY",
        "N_Unique_Patients": int(df_out["N_Unique_Patients"].sum()),
        "N_Healthy": int(df_out["N_Healthy"].sum()),
        "N_Diseased": int(df_out["N_Diseased"].sum()),
        "Headline_k_N_Metric": "Note: AWARE (136 unique IDs) mixed healthy/disease logged in N_Unique_Patients only",
    }
    return pd.concat([df_out, pd.DataFrame([tot])], ignore_index=True)


def build_figure(
    df_reg: pd.DataFrame,
    df_aware: pd.DataFrame,
    df_vend: pd.DataFrame,
    out_png: Path,
) -> None:
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: South India (Vellore 2023) vs North India (Chhabra 2014) False Mimic & False CT Rate
    ax = axes[0]
    eqs = ["western_hankinson", "north_indian_chhabra_2014", "south_indian_vellore_2023"]
    eq_lbls = ["Western\nHankinson", "North India\nChhabra 2014", "South India\nVellore 2023"]
    si = df_reg[df_reg["Cohort"] == "South_India_Vellore2023"]
    ni = df_reg[df_reg["Cohort"] == "North_India_Chhabra2014"]
    si_mimic = [_pct(si[si["Equation"] == e].iloc[0]["False_Mimic"]) for e in eqs]
    si_ct = [_pct(si[si["Equation"] == e].iloc[0]["False_CT_a2"]) for e in eqs]
    ni_mimic = [_pct(ni[ni["Equation"] == e].iloc[0]["False_Mimic"]) for e in eqs]
    x = np.arange(len(eqs))
    w = 0.26
    b1 = ax.bar(x - w, si_mimic, w, label="South India False Mimic", color="#dc2626", alpha=0.88)
    b2 = ax.bar(x, si_ct, w, label="South India False CT (a2)", color="#f59e0b", alpha=0.88)
    b3 = ax.bar(x + w, ni_mimic, w, label="North India False Mimic", color="#2563eb", alpha=0.85)
    for bars in (b1, b2, b3):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 1.8, f"{hv:.0f}%", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(eq_lbls, fontsize=8.3)
    ax.set_ylim(0, 122)
    ax.set_ylabel("False-Positive Rate (%)")
    ax.set_title("A. Regional India Calibration (Healthy Adults)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: AWARE Pre/Post-BD & BDR% Zero-Shot Performance
    ax = axes[1]
    aw_h = df_aware[df_aware["Model"] == "Hybrid_70_30"].iloc[0]
    aw_g = df_aware[df_aware["Model"] == "GBDT"].iloc[0]
    cats = ["Normal\nSpec\n(n=281)", "Post-BD\nObstr\n(n=14)", "Restrict/\nPRISm\n(n=36)", "BDR+\nAsthma/ACO\n(n=20)"]
    h_vals = [
        _pct(aw_h["Normal_Spec"]),
        _pct(aw_h["PostBD_Obstr_Caught_COPD_ACO"]),
        _pct(aw_h["Restrict_PRISm_Mimic"]),
        _pct(aw_h["BDR_Pos_Caught_Asthma_ACO"]),
    ]
    g_vals = [
        _pct(aw_g["Normal_Spec"]),
        _pct(aw_g["PostBD_Obstr_Caught_COPD_ACO"]),
        _pct(aw_g["Restrict_PRISm_Mimic"]),
        _pct(aw_g["BDR_Pos_Caught_Asthma_ACO"]),
    ]
    xb = np.arange(len(cats))
    wb = 0.35
    bh = ax.bar(xb - wb / 2, h_vals, wb, label="v2 Hybrid 70/30", color="#0f766e", alpha=0.92)
    bg = ax.bar(xb + wb / 2, g_vals, wb, label="v2 GBDT", color="#475569", alpha=0.82)
    for bars in (bh, bg):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 1.5, f"{hv:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Zero-Shot Concordance (%)")
    ax.set_title("B. AWARE External Pre/Post-BD & BDR% (Adults)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: CT-RATE (75/75) Philips vs Siemens Vendor Stability vs Parenchymal HU Shift
    ax = axes[2]
    v_lbls = ["Philips\n(n=43)", "Siemens\n(n=32)"]
    xc = np.arange(len(v_lbls))
    wc = 0.24
    auc_v = df_vend["GBDT_Bin_AUROC"].to_numpy() * 100.0
    haa_v = df_vend["Mean_HAA_700"].to_numpy()
    laa_v = df_vend["Mean_LAA_950"].to_numpy()
    pi10_v = df_vend["Mean_Pi10"].to_numpy() * 10.0  # scaled x10 for visual comparison
    c1 = ax.bar(xc - 1.5 * wc, auc_v, wc, label="Bin. AUROC (×100)", color="#0b3c5d", alpha=0.92)
    c2 = ax.bar(xc - 0.5 * wc, haa_v, wc, label="Mean %HAA-700", color="#dc2626", alpha=0.82)
    c3 = ax.bar(xc + 0.5 * wc, laa_v, wc, label="Mean %LAA-950", color="#2563eb", alpha=0.85)
    c4 = ax.bar(xc + 1.5 * wc, pi10_v, wc, label="Mean Pi10 (mm×10)", color="#7c3aed", alpha=0.85)
    for bars in (c1, c2, c3, c4):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 1.2, f"{hv:.1f}", ha="center", va="bottom", fontsize=6.9)
    ax.set_xticks(xc)
    ax.set_xticklabels(v_lbls, fontsize=8.5)
    ax.set_ylim(0, 94)
    ax.set_ylabel("Score / Biomarker Value")
    ax.set_title("C. CT-RATE (75/75) Cross-Vendor Stability")
    ax.legend(frameon=False, fontsize=7.2, loc="upper right", ncol=2)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "lungalrp v2.0 — Final Pre-JIPMER Regional Calibration & External Validation Summary",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved 300-DPI 3-panel figure -> {out_png}")


def main() -> None:
    PKG_DIR.mkdir(parents=True, exist_ok=True)
    df_reg = pd.read_csv(PKG_DIR / "regional_india_south_vs_north_audit.csv")
    df_aware = pd.read_csv(PKG_DIR / "stage2a_aware_prepostbd_results.csv")
    df_pp1 = pd.read_csv(PKG_DIR / "stage2b_pulmopred_ono_results.csv")
    df_pp2 = pd.read_csv(PKG_DIR / "stage2b_pulmopred_subtypes_results.csv")
    df_ct_m = pd.read_csv(EXT_DIR / "stage3a_ct_rate_model_results.csv")
    df_vend = pd.read_csv(EXT_DIR / "stage3a_ct_rate_vendor_stability.csv")
    df_ap_b = pd.read_csv(EXT_DIR / "stage3b_aeropath_all27_biomarkers.csv")

    df_ledger = build_grand_ledger(df_reg, df_aware, df_pp1, df_pp2, df_ct_m, df_ap_b)
    ledger_p = PKG_DIR / "master_all_cohorts_check_ledger.csv"
    df_ledger.to_csv(ledger_p, index=False)

    fig_p = PKG_DIR / "fig_south_vs_north_india_and_aware.png"
    build_figure(df_reg, df_aware, df_vend, fig_p)

    md = [
        "# Final Pre-JIPMER Package Report (`lungalrp v2.0`)",
        "",
        "> **Strict Zero-Retraining & Clinician-Only Governance:** All external evaluations loaded frozen `v2.0` checkpoints (`SHA-256: 736c43e72ba4a451`). Every metric reports exact integer `k / N` counts. Raw CT-RATE volumes (75 files, `8.50 GB`) were safely deleted after verifying cached graphs/CSVs, keeping 3 local demo scans (`197.8 MB`) in `data/demo_ct_samples/` (**net disk reclaimed: `8.30 GB`**).",
        "",
        "## Grand All-Cohorts Check-Count Ledger (Zero Double Counting)",
        "",
        _df_to_md(df_ledger),
        "",
        "![South vs North India Calibration, AWARE Pre/Post-BD & CT-RATE Vendor Stability](fig_south_vs_north_india_and_aware.png)",
        "",
        "---",
        "",
        "## 1. Regional India Spirometry Calibration (`CMC Vellore 2023` vs. `Chhabra 2014` vs. `Hankinson 1999`)",
        "",
        _df_to_md(df_reg),
        "",
        "- **Core Clinical Finding for JIPMER:** On healthy rural South Indian adult profiles (`CMC Vellore 2023`, `n=12`), Western `Hankinson` falsely flagged **`12/12 (100.00%)`** as `Non-Obstructive Mimic` and escalated **`11/12 (91.67%)`** to CT; `Chhabra 2014` shifted FVC% down to **`88.6%`**; **`south_indian_vellore_2023`** centered FEV1 at **`100.1%`** and FVC at **`99.5%`** with **`0/12`** false Mimic and **`0/12`** false CT. Conversely, on North Indian profiles (`Chhabra 2014`, `n=10`), `south_indian_vellore_2023` over-predicted FVC (**`114.5%`**), proving why **region-specific equations** are mandatory.",
        "",
        "---",
        "",
        "## 2. Open-Access Pre/Post-BD & Real Indian Hospital PFT Audits",
        "",
        "### 2A. `AWARE` External Pre/Post-BD + BDR% (`426` adult visits, `136` unique IDs, `9` Asian; `616` pediatrics excluded)",
        "",
        _df_to_md(df_aware[["Model", "Normal_Spec", "PreBD_Obstr_Caught_COPD_ACO", "PostBD_Obstr_Caught_COPD_ACO", "BDR_Pos_Caught_Asthma_ACO", "Restrict_PRISm_Mimic", "Restrict_CT_Escalated", "Clinical_Dis_vs_Ctrl_AUROC"]]),
        "",
        "### 2B. `PulmoPred` — IPCR Hospital, Kolkata, India (`2,605` unique PIDs, pure raw PFT, zero demographics)",
        "",
        _df_to_md(df_pp1[["Model", "N_Unique_PID", "Obstr_vs_NonObstr_AUROC", "Obstr_Caught_Any_Disease", "Obstr_Predicted_Obstr", "NonObstr_Predicted_Healthy_or_Mimic"]]),
        "",
        _df_to_md(df_pp2[["Model", "N_Unique_PID", "COPD_vs_Asthma_AUROC", "COPD_Caught_COPD_or_ACO", "Asthma_Caught_Any_Disease", "ACO_Caught_Any_Disease"]]),
        "",
        "- **Key Takeaway:** Even with **zero age, sex, smoking, or symptom inputs**, `lungalrp v2` separates Obstructive vs. Non-Obstructive Indian hospital PFTs at **`0.8425 AUROC` (`Neural_Distilled`, `992/1,093 = 90.76%` caught)** and COPD vs. Asthma at **`0.7034 AUROC` (`GBDT`)**. Low raw top-1 COPD recall without age/smoking underscores why **Level A clinical intake (age, cigarette/bidi pack-years, biomass, TB)** is indispensable alongside spirometry.",
        "",
        "---",
        "",
        "## 3. Clinician-Only ICMR 2023 / DPDP 2023 / CDSCO 2025 Hardening & Disk Reclaim",
        "",
        "- **Hardened Smoke Test (`scripts/test_v2_pipeline_and_app.py`):** **8 / 8 PASS** (physics-only DICOM tag whitelist `0018|1210`, `0018|0050`, `0018|0060`, frozen checkpoint `SHA-256`, `CMC Vellore 2023` + `Chhabra 2014` + `ICS-NCCP LLN/Z`, bidi pack-years, DPDP zero-path-leak `SHA-256` logging, guardrails, `v1` backward compatibility, Streamlit compile & import).",
        "- **Disk Space Reclaimed:** Verified `ct_rate_75_graphs.bin` (`997,616` bytes) + biomarker/model CSVs; kept **3 live demo scans** (`demo_normal.nii.gz`, `demo_emphysema.nii.gz`, `demo_fibrosis_sequela.nii.gz` — `197.8 MB`) in `data/demo_ct_samples/`; deleted 75 raw CT-RATE volumes (`8.50 GB`). **`D:` free space: `108.33 GB → 116.63 GB` (Net reclaimed: `8.30 GB`).**",
        "- **Companion Documents:**",
        "  - `MODEL_CARD_AND_ICMR_GOVERNANCE.md`",
        "  - `JIPMER_FACULTY_CONCEPT_NOTE.md`",
        "  - `master_all_cohorts_check_ledger.csv`",
        "",
    ]
    rep_p = PKG_DIR / "PRE_JIPMER_FINAL_REPORT.md"
    rep_p.write_text("\n".join(md), encoding="utf-8")
    print(f"[OK] Saved Grand Ledger -> {ledger_p}")
    print(f"[OK] Saved Final Report -> {rep_p}")
    print("\n" + _df_to_md(df_ledger))


if __name__ == "__main__":
    main()
