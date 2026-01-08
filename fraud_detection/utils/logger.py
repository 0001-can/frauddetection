from __future__ import annotations

import logging
import logging.config
from pathlib import Path
from datetime import datetime
from typing import Final


LOG_DIR: Final[Path] = Path("logs")
LOG_DIR.mkdir(exist_ok=True)


def get_logger(name: str) -> logging.Logger:
    """
    Returns a configured logger instance.

    This logger:
    - Uses Python 3 logging best practices
    - Logs to both console and rotating file
    - Prevents duplicate handlers
    """

    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    log_file = LOG_DIR / f"fraud_system_{datetime.now():%Y%m%d}.log"

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    logger.setLevel(logging.INFO)

    # File handler
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.propagate = False

    return logger
