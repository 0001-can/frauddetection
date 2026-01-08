import random
import pandas as pd
from datetime import datetime
from pathlib import Path  # Klasör yönetimi için eklendi

ASSET_TYPES = ["payment", "equity", "fx", "crypto"]
MERCHANT_CATEGORIES = {
    "payment": ["retail", "luxury", "online_gaming"],
    "equity": ["stock_trade"],
    "fx": ["fx_exchange"],
    "crypto": ["crypto_exchange"],
}
COUNTRIES = ["TR", "US", "DE", "NL", "RU", "CN"]
DEVICES = ["mobile", "desktop", "tablet"]
CUSTOMER_SEGMENTS = ["retail", "premium", "corporate"]

def generate_transaction():
    asset = random.choice(ASSET_TYPES)
    return {
        "timestamp": datetime.utcnow().isoformat(),
        "asset_type": asset,
        "amount": round(random.uniform(20, 500_000), 2),
        "merchant_category": random.choice(MERCHANT_CATEGORIES[asset]),
        "user_age": random.randint(18, 75),
        "country": random.choice(COUNTRIES),
        "device_type": random.choice(DEVICES),
        "customer_segment": random.choice(CUSTOMER_SEGMENTS),
        "account_age_days": random.randint(1, 4000),
        "transaction_hour": random.randint(0, 23),
        "velocity_1h": random.randint(1, 15),
    }

def generate_dataset(n=5000):
    data = [generate_transaction() for _ in range(n)]
    return pd.DataFrame(data)

if __name__ == "__main__":
    # 1. Klasör yolunu belirle (Scriptin çalıştığı klasöre göre ayarlar)
    # BASE_DIR projenin ana klasörü (fraud_detection) olur
    BASE_DIR = Path(__file__).resolve().parent.parent
    output_dir = BASE_DIR / "data" / "raw"
    
    # 2. Klasörleri fiziksel olarak oluştur (Yoksa oluşturur, varsa hata vermez)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 3. Veriyi oluştur ve kaydet
    df = generate_dataset(2500)
    file_path = output_dir / "transactions.csv"
    
    df.to_csv(file_path, index=False)
    print(f"Başarılı: {file_path} adresi oluşturuldu ve veri kaydedildi.")