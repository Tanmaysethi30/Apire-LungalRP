import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clinical_schema import (
    LEVEL_A_FEATURES,
    LEVEL_B_FEATURES,
    LEVEL_C_FEATURES,
    evaluate_ct_red_flags,
)
from src.datasets_clinical import load_or_build_nhanes_tier1


def main() -> None:
    print("=" * 92)
    print("LUNGALRP PHASE 1: NHANES 2007-2012 REAL CLINICAL COHORT PREPARATION (ZERO-WAIT)")
    print("=" * 92)

    df = load_or_build_nhanes_tier1(force_rebuild="--rebuild" in sys.argv)

    print(f"\n[*] Total Adjudicated Adult Patients (2007-2012): {len(df):,}")
    print("\n--- 5-Class Clinical Distribution ---")
    counts = df["label_name"].value_counts()
    for cls_name, cnt in counts.items():
        pct = (cnt / len(df)) * 100.0
        print(f"  {cls_name:<24}: {cnt:6,d} ({pct:5.2f}%)")

    print("\n--- Cycle Split (Temporal Hold-Out Ready: Train 2007-2010 / External Test 2011-2012) ---")
    for cyc, grp in df.groupby("cycle"):
        print(f"  {cyc:<12}: {len(grp):6,d} patients")

    print("\n--- Feature Non-Null Coverage by Clinical Availability Tier ---")
    for tier_name, cols in [
        ("Level A (Zero-Equipment Intake)", LEVEL_A_FEATURES),
        ("Level B (Basic Clinic + CBC)", LEVEL_B_FEATURES),
        ("Level C (Spirometry + FeNO)", LEVEL_C_FEATURES),
    ]:
        present = [c for c in cols if df[c].notna().any()]
        avg_cov = df[present].notna().mean().mean() * 100.0 if present else 0.0
        print(f"  {tier_name:<34}: {len(present):2d}/{len(cols):2d} active features | Mean populated coverage: {avg_cov:5.1f}%")

    # Audit deterministic GOLD 2027 / GINA 2026 CT Red-Flag trigger rate across the cohort
    flags = df.apply(lambda r: evaluate_ct_red_flags(r.to_dict())[0], axis=1)
    print(f"\n[*] Deterministic GOLD/GINA CT Red-Flag Rate (Phi_CT = 1): {flags.mean()*100:.2f}% ({int(flags.sum()):,}/{len(df):,})")
    print("=" * 92)


if __name__ == "__main__":
    main()