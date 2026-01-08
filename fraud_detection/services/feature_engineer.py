from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List

# Python'a ana klasörü (fraud_detection) tanıtıyoruz
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from utils.logger import get_logger

logger = get_logger(__name__)

class FeatureEngineer:
    """
    Bankacılık varlık sınıfları için özellik mühendisliği:
    - Veriyi modelin anlayacağı sayısal değerlere dönüştürür.
    """

    def __init__(self) -> None:
        self.high_risk_countries = {"RU", "CN","TR","DE","NL",}
        self.device_risk_map = {"mobile": 1.0, "tablet": 0.6, "desktop": 0.2}

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Veriyi işleyip modele hazır hale getirir."""
        df = df.copy()

        # 1. Sayısal Dönüşümler (Logaritma)
        # Log dönüşümü, aşırı büyük değerlerin (outliers) etkisini azaltır
        df["amount_log"] = np.log1p(df["amount"])

        # 2. Zaman Özellikleri (Timestamp Kontrolü)
        if 'timestamp' in df.columns:
            df['transaction_date'] = pd.to_datetime(df['timestamp'])
            df['transaction_hour'] = df['transaction_date'].dt.hour
        
        # Gece yapılan işlemler (00:00 - 05:00 arası risklidir)
        if 'transaction_hour' in df.columns:
            df["night_tx"] = df["transaction_hour"].between(0, 5).astype(int)
        else:
            df["night_tx"] = 0

        # 3. Risk Bayrakları (Binary Flags)
        # 'country' veya 'location' kolonlarından hangisi varsa onu kullan
        country_col = "country" if "country" in df.columns else "location"
        
        if country_col in df.columns:
            df["high_risk_country"] = df[country_col].isin(self.high_risk_countries).astype(int)
        else:
            df["high_risk_country"] = 0

        df["young_account"] = (df["account_age_days"] < 30).astype(int) if "account_age_days" in df.columns else 0
        df["high_velocity"] = (df["velocity_1h"] > 8).astype(int) if "velocity_1h" in df.columns else 0

        # 4. Modele Girecek Sütunları Seç
        # Not: Model sadece sayısal (float/int) verileri kabul eder
        features = [
            "amount_log", "night_tx", "young_account", 
            "high_velocity", "high_risk_country"
        ]
        
        # Sadece var olan sütunları döndür
        return df[[col for col in features if col in df.columns]]

    @staticmethod
    def _validate_input(df: pd.DataFrame) -> None:
        # data_generator.py ile uyumlu olması için 'country' ekledik
        required_columns = {"amount", "asset_type", "country"}
        missing = required_columns - set(df.columns)
        if missing:
            raise ValueError(f"Eksik kolonlar: {missing}")

if __name__ == "__main__":
    # Test amaçlı küçük bir veri
    test_data = pd.DataFrame({
        "amount": [1000, 500000],
        "country": ["TR", "RU"],
        "account_age_days": [100, 10],
        "velocity_1h": [2, 12],
        "timestamp": ["2026-01-08 10:00:00", "2026-01-08 02:00:00"]
    })
    
    fe = FeatureEngineer()
    processed_df = fe.transform(test_data)
    print("--- İşlenmiş Veri (İlk 5 Satır) ---")
    print(processed_df.head())