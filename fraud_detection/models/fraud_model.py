from __future__ import annotations
import pickle
import sys
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Proje ana dizinini (fraud_detection) otomatik bulur
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from utils.logger import get_logger
logger = get_logger(__name__)

class FraudModel:
    def __init__(self, model_rel_path: str = "models/model.pkl") -> None:
        # Göreli yolu ana dizinle birleştirerek tam yol oluşturuyoruz
        self.model_path = BASE_DIR / model_rel_path
        self.model: Optional[LogisticRegression] = None

    # =====================
    # LOAD
    # =====================
    def load(self) -> None:
        # Kod artık her zaman /Users/cankurnaz/.../fraud_detection/models/model.pkl adresine bakacak
        if not self.model_path.exists():
            logger.error(f"Model dosyası bulunamadı: {self.model_path}")
            raise FileNotFoundError(f"Trained model not found at {self.model_path}")

        with open(self.model_path, "rb") as f:
            self.model = pickle.load(f)

        logger.info("Model loaded successfully")

    # Diğer metotların (train, predict_risk, _ensure_model_loaded) aynı kalabilir...
    
    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        self._ensure_model_loaded()
        risk_scores = self.model.predict_proba(X)[:, 1]
        logger.debug("Risk scoring completed")
        return risk_scores

    def save(self) -> None:
        self._ensure_model_loaded()
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump(self.model, f)
        logger.info(f"Model saved securely at {self.model_path}")

    def _ensure_model_loaded(self) -> None:
        if self.model is None:
            logger.warning("Model not loaded, loading from disk")
            self.load()

    @staticmethod
    def generate_fraud_label(df):
        fraud = (
            (df["amount"] > 200_000)
            | ((df["asset_type"] == "crypto") & (df["transaction_hour"].between(0, 5)))
            | ((df["velocity_1h"] > 8) & (df["country"].isin(["RU", "CN"])))
            | ((df["account_age_days"] < 30) & (df["amount"] > 50_000))
            | ((df["customer_segment"] == "corporate") & (df["velocity_1h"] > 10))
        )
        return fraud.astype(int)