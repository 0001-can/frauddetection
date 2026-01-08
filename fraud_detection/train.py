from __future__ import annotations
import pickle
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# ==========================================
# 1. YOL VE IMPORT AYARLARI
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

# Kendi yazdığın servisleri projeye dahil ediyoruz
from services.feature_engineer import FeatureEngineer

DATA_DIR = BASE_DIR / "data" / "raw"
MODEL_DIR = BASE_DIR / "models"
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

class FraudModel:
    """
    Bankacılık işlemleri için Dolandırıcılık Tespit Modeli
    """
    def __init__(self, model_path: str = "model.pkl") -> None:
        self.model_path = MODEL_DIR / model_path
        self.model: Optional[LogisticRegression] = None

    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        print("Model eğitimi başlatılıyor...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        self.model = LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=42
        )

        self.model.fit(X_train, y_train)

        preds = self.model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, preds)
        print(f"Eğitim tamamlandı | Test AUC Skoru: {auc:.4f}")

    def save(self) -> None:
        if self.model is None:
            raise ValueError("Eğitilmemiş model kaydedilemez!")
        with open(self.model_path, "wb") as f:
            pickle.dump(self.model, f)
        print(f" Model kaydedildi: {self.model_path}")

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model dosyası bulunamadı: {self.model_path}")
        with open(self.model_path, "rb") as f:
            self.model = pickle.load(f)
        print(" Model başarıyla yüklendi.")

    @staticmethod
    def generate_dummy_data(n_rows: int = 1000) -> pd.DataFrame:
        np.random.seed(42)
        data = {
            "amount": np.random.uniform(10, 500000, n_rows),
            "transaction_hour": np.random.randint(0, 24, n_rows),
            "velocity_1h": np.random.randint(1, 15, n_rows),
            "account_age_days": np.random.randint(1, 3650, n_rows),
            "asset_type": np.random.choice(["fiat", "crypto"], n_rows),
            "country": np.random.choice(["TR", "US", "RU", "CN", "DE"], n_rows),
            "customer_segment": np.random.choice(["retail", "corporate"], n_rows),
            "timestamp": pd.Timestamp.now().isoformat() # FeatureEngineer için eklendi
        }
        df = pd.DataFrame(data)
        df["is_fraud"] = (
            (df["amount"] > 250000) | 
            ((df["asset_type"] == "crypto") & (df["transaction_hour"].between(0, 5)))
        ).astype(int)
        return df

# ==========================================
# 2. ANA ÇALIŞTIRMA BLOĞU
# ==========================================
if __name__ == "__main__":
    csv_path = DATA_DIR / "transactions.csv"
    model_handler = FraudModel()

    # 1. Veriyi Oku
    if not csv_path.exists():
        print(f" {csv_path} bulunamadı, örnek veri oluşturuluyor...")
        df = model_handler.generate_dummy_data(2000)
        df.to_csv(csv_path, index=False)
    else:
        df = pd.read_csv(csv_path)
        print(" Mevcut veri dosyası yüklendi.")

    # Etiket Kontrolü
    if "is_fraud" not in df.columns:
        print(" 'is_fraud' sütunu oluşturuluyor...")
        df["is_fraud"] = (
            (df["amount"] > 250000) | 
            ((df.get("asset_type") == "crypto") & (df.get("transaction_hour", 12).between(0, 5)))
        ).astype(int)
        df.to_csv(csv_path, index=False)

    # ==========================================
    # 2. 🛠️ ENTEGRASYON: FEATURE ENGINEERING
    # ==========================================
    print(" FeatureEngineer uygulanıyor (main.py ile senkronize ediliyor)...")
    fe = FeatureEngineer()
    
    # Eskiden pd.get_dummies kullanıyorduk, ARTIK FeatureEngineer.transform() kullanıyoruz
    X = fe.transform(df) 
    y = df["is_fraud"]

    print(f" Modelin öğrendiği kolonlar: {X.columns.tolist()}")

    # 3. Eğit ve Kaydet
    model_handler.train(X, y)
    model_handler.save()

    # 4. Yükle ve Test Et
    model_handler.load()
    sample_prediction = model_handler.model.predict_proba(X.head(5))[:, 1]
    print(f" Örnek Tahmin Skorları: {sample_prediction}")