from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROOT_DIR = PROJECT_ROOT  # Backwards-compatible alias

# Datasets & caches
DATA_DIR = PROJECT_ROOT / "data"
AEROPATH_DATA_DIR = DATA_DIR / "aeropath"
OSIC_DATA_DIR = DATA_DIR / "osic"
NHANES_DIR = DATA_DIR / "nhanes"
NHANES_RAW_DIR = NHANES_DIR / "raw_xpt"
NLST_DIR = DATA_DIR / "nlst"
CACHE_DIR = DATA_DIR / "cache"

# External reference repositories
EXTERNAL_DIR = PROJECT_ROOT / "external"
AEROPATH_REPO_DIR = EXTERNAL_DIR / "aeropath-repo"
ATM22_REPO_DIR = EXTERNAL_DIR / "atm22-related-work"

# Model checkpoints
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
BEST_MODEL_PATH = CHECKPOINTS_DIR / "best_airway_gnn.pth"
TIER1_CHECKPOINT_DIR = CHECKPOINTS_DIR / "tier1"
FUSION_CHECKPOINT_DIR = CHECKPOINTS_DIR / "fusion"

# Generated outputs
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
PAPER_RESULTS_DIR = OUTPUTS_DIR / "paper_results"
