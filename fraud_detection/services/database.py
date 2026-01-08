from __future__ import annotations
import sys
import sqlite3
from pathlib import Path
from datetime import datetime
from typing import Any, Dict


# database.py -> services/ içindeyse, .parent.parent ana dizine (fraud_detection) ulaşır
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))


from utils.logger import get_logger

logger = get_logger(__name__)

class Database:
    """
    Bankacılık Standartlarında Denetim (Audit) Veritabanı
    """
    def __init__(self, db_path: str = "fraud_audit.db") -> None:
        # Veritabanını ana dizinde (fraud_detection/) oluşturması için yolu ayarla
        self.db_path = BASE_DIR / db_path
        self._initialize_db()

    def _initialize_db(self) -> None:
        logger.info("Audit veritabanı başlatılıyor...")
        # sqlite3 Path nesnesini doğrudan almayabilir, str() ile garantiye alalım
        with sqlite3.connect(str(self.db_path)) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS fraud_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    asset_type TEXT NOT NULL,
                    amount REAL NOT NULL,
                    merchant_category TEXT NOT NULL,
                    user_age INTEGER NOT NULL,
                    location TEXT NOT NULL,
                    device_type TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    decision TEXT NOT NULL
                )
                """
            )
            conn.commit()
        logger.info(f"Audit veritabanı hazır: {self.db_path}")

    def insert_audit_record(
        self,
        transaction: Dict[str, Any],
        asset_type: str,
        risk_score: float,
        decision: str,
    ) -> None:
        logger.info("Denetim kaydı işleniyor...")

        # Veri setinde 'location' yoksa 'country' kullan
        loc = transaction.get("location") or transaction.get("country", "UNKNOWN")

        with sqlite3.connect(str(self.db_path)) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO fraud_audit (
                    timestamp, asset_type, amount, merchant_category,
                    user_age, location, device_type, risk_score, decision
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.utcnow().isoformat(),
                    asset_type,
                    transaction["amount"],
                    transaction["merchant_category"],
                    transaction["user_age"],
                    loc, 
                    transaction["device_type"],
                    risk_score,
                    decision,
                ),
            )
            conn.commit()
        logger.info("Kayıt veritabanına başarıyla eklendi.")

    def fetch_recent_records(self, limit: int = 10):
        with sqlite3.connect(str(self.db_path)) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT timestamp, asset_type, amount, decision, risk_score
                FROM fraud_audit
                ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            )
            return cursor.fetchall()

if __name__ == "__main__":
    # Test etmek için:
    db = Database()
    print("Veritabanı başarıyla oluşturuldu ve test edildi.")