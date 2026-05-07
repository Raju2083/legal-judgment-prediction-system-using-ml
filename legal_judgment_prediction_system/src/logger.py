# ============================================================
# Legal Judgment Prediction System - Logging Utility
# ============================================================
"""
Centralised logger using loguru.
Import `logger` from this module anywhere in the project.
"""

import sys
import os
from pathlib import Path
from loguru import logger

# Remove the default loguru sink so we can configure our own
logger.remove()
LOG_ENQUEUE = os.getenv("LOGURU_ENQUEUE", "false").lower() == "true"

# ── Console sink (pretty, coloured) ──────────────────────────
logger.add(
    sys.stdout,
    format=(
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> "
        "- <level>{message}</level>"
    ),
    level="DEBUG",
    colorize=True,
    enqueue=LOG_ENQUEUE,
)

# ── File sink (plain text, rotated daily) ────────────────────
_log_dir = Path(__file__).parent / "logs"
_log_dir.mkdir(parents=True, exist_ok=True)

logger.add(
    _log_dir / "app_{time:YYYY-MM-DD}.log",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
    level="INFO",
    rotation="00:00",   # new file every midnight
    retention="14 days",
    compression="zip",
    enqueue=LOG_ENQUEUE,
)

# Export the configured logger
__all__ = ["logger"]
