from __future__ import annotations

from enum import Enum
from typing import Dict, Tuple

import pandas as pd

import sys
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from models.fraud_model import FraudModel
from services.feature_engineer import FeatureEngineer
from services.database import Database

from utils.logger import get_logger

logger = get_logger(__name__)


class Decision(Enum):
    ALLOW = "ALLOW"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


class FraudDetector:
    """
    Enterprise Fraud Decision Engine
    """

    def __init__(self) -> None:
        self.feature_engineer = FeatureEngineer()
        self.model = FraudModel()
        self.database = Database()

        self.asset_thresholds: Dict[str, Dict[str, float]] = {
            "payment": {"review": 0.40, "block": 0.75},
            "equity": {"review": 0.35, "block": 0.70},
            "fx": {"review": 0.45, "block": 0.80},
            "crypto": {"review": 0.30, "block": 0.65},
        }

    def evaluate(
        self, transaction: pd.DataFrame, asset_type: str
    ) -> Tuple[Decision, float]:
        logger.info(f"Evaluating transaction | asset={asset_type}")

        if asset_type not in self.asset_thresholds:
            raise ValueError("Unsupported asset type")

        features = self.feature_engineer.transform(transaction)
        risk_score = self.model.predict_risk(features)[0]

        decision = self._make_decision(transaction, asset_type, risk_score)

        #  AUDIT LOG (IMMUTABLE)
        self.database.insert_audit_record(
            transaction=transaction.iloc[0].to_dict(),
            asset_type=asset_type,
            risk_score=risk_score,
            decision=decision.value,
        )

        return decision, risk_score

    def _make_decision(
        self,
        transaction: pd.DataFrame,
        asset_type: str,
        risk_score: float,
    ) -> Decision:
        if self._rule_based_block(transaction):
            return Decision.BLOCK

        thresholds = self.asset_thresholds[asset_type]

        if risk_score >= thresholds["block"]:
            return Decision.BLOCK
        if risk_score >= thresholds["review"]:
            return Decision.REVIEW
        return Decision.ALLOW

    @staticmethod
    def _rule_based_block(transaction: pd.DataFrame) -> bool:
        row = transaction.iloc[0]

        if row["amount"] > 250_000:
            return True
        if row["location"] in {"IR", "KP"}:
            return True
        if row["merchant_category"] == "crypto" and row["amount"] > 100_000:
            return True

        return False
