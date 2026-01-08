from __future__ import annotations

import time
import random
import sys
import pandas as pd
from pathlib import Path

#  Python'un 'services', 'models' ve 'utils' klasörlerini bulmasını sağlar.
# Bu blok, 'ModuleNotFoundError' hatasını kesin olarak çözer.
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

# Artık tüm modülleri güvenle içe aktarabiliriz
from services.fraud_detector import FraudDetector
from utils.logger import get_logger

logger = get_logger(__name__)

# Simülasyon için kullanılacak sabit veriler
ASSET_TYPES = ["payment", "equity", "fx", "crypto"]
MERCHANT_CATEGORIES = ["retail", "luxury", "crypto", "online_gaming"]
LOCATIONS = ["TR", "US", "DE", "RU", "CN"]
DEVICES = ["mobile", "desktop", "tablet"]

def generate_random_transaction() -> pd.DataFrame:
    """
    Sistemi test etmek için FeatureEngineer'ın beklediği tüm kolonları içeren 
    rastgele bir işlem (transaction) üretir.
    """
    loc = random.choice(LOCATIONS)
    
    return pd.DataFrame([{
        "amount": round(random.uniform(50, 300_000), 2),
        "merchant_category": random.choice(MERCHANT_CATEGORIES),
        "user_age": random.randint(18, 75),
        "timestamp": pd.Timestamp.now().isoformat(), # FeatureEngineer zamanı buradan okur
        "location": loc,      # Veritabanı (Database) için gerekli
        "country": loc,       # FeatureEngineer için gerekli
        "account_age_days": random.randint(1, 3650),
        "velocity_1h": random.randint(0, 20),
        "asset_code": "BTC", 
        "asset_type": random.choice(ASSET_TYPES),
        "device_type": random.choice(DEVICES),
    }])

def main() -> None:
    logger.info(" Fraud Detection System Started")

    try:
        # FraudDetector nesnesini oluştur (Bu aşamada model otomatik yüklenir)
        detector = FraudDetector()
    except Exception as e:
        logger.error(f" Sistem başlatılamadı: {e}")
        print(f"HATA: Modeli yükleyemedim. Lütfen önce 'python3 train.py' komutunu çalıştırın.")
        return

    print("\n" + "="*50)
    print("   CANLI İŞLEM İZLEME PANELİ (Durdurmak için Ctrl+C)")
    print("="*50 + "\n")
    
    try:
        while True:
            # 1. Rastgele bir varlık tipi ve işlem üret
            asset_type = random.choice(ASSET_TYPES).lower()
            transaction = generate_random_transaction()

            # 2. İşlemi değerlendir (Feature Engineering + Prediction + Database Log)
            decision, risk_score = detector.evaluate(transaction, asset_type)

            # 3. Sonuçları görsel olarak terminale yazdır
            amount = transaction['amount'].iloc[0]
            msg = (f"Varlık: {asset_type.upper():<7} | "
                   f"Tutar: {amount:>10.2f} TL | "
                   f"Risk Skoru: {risk_score:.3f} | "
                   f"KARAR: {decision.value}")
            
            if decision.value == "BLOCK":
                print(f"🔴 [ENGELLENDİ] {msg}")
            elif decision.value == "REVIEW":
                print(f"🟡 [İNCELENİYOR] {msg}")
            else:
                print(f"🟢 [ONAYLANDI]  {msg}")

            # 4. Yeni işlem gelmeden önce kısa bir mola
            time.sleep(2)
            
    except KeyboardInterrupt:
        print("\n Sistem kullanıcı tarafından güvenli bir şekilde kapatıldı.")
    except Exception as e:
        logger.error(f" Beklenmeyen bir çalışma zamanı hatası: {e}")

if __name__ == "__main__":
    main()