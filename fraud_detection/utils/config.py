from __future__ import annotations

from pathlib import Path
from typing import Final


# =========================
# PATH CONFIGURATION
# =========================

BASE_DIR: Final[Path] = Path(__file__).resolve().parent

DATA_DIR: Final[Path] = BASE_DIR / "data"
RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"

MODEL_DIR: Final[Path] = BASE_DIR / "models"
MODEL_PATH: Final[Path] = MODEL_DIR / "model.pkl"


# =========================
# MODEL CONFIGURATION
# =========================

MODEL_NAME: Final[str] = "LogisticRegression"
MODEL_VERSION: Final[str] = "1.0.0"


# =========================
# FRAUD RISK THRESHOLDS
# =========================
# These thresholds reflect banking-style risk appetite

APPROVE_THRESHOLD: Final[float] = 0.30
REVIEW_THRESHOLD: Final[float] = 0.70

# score < APPROVE_THRESHOLD        -> APPROVE
# APPROVE_THRESHOLD <= score < REVIEW_THRESHOLD -> REVIEW
# score >= REVIEW_THRESHOLD        -> DECLINE


# =========================
# RULE-BASED HARD LIMITS
# =========================

# Transactions above this amount are always reviewed
HARD_AMOUNT_REVIEW_LIMIT: Final[float] = 4000.0

# Transactions above this amount are automatically declined
HARD_AMOUNT_DECLINE_LIMIT: Final[float] = 7000.0


# =========================
# SECURITY & VALIDATION
# =========================

# Enable basic model file existence check
ENABLE_MODEL_INTEGRITY_CHECK: Final[bool] = True
