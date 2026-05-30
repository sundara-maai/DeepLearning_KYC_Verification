"""Centralized Loguru logging setup. Replaces all print() statements."""

import sys
from pathlib import Path

from loguru import logger as _logger

_initialized = False


def setup_logger(log_dir: str = "logs", log_level: str = "INFO") -> None:
    """Configure Loguru with stderr and rotating file sinks."""
    global _initialized
    if _initialized:
        return

    _logger.remove()

    # Stderr sink with color
    _logger.add(
        sys.stderr,
        level=log_level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
        colorize=True,
    )

    # Rotating file sink
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    _logger.add(
        str(log_path / "kyc_pipeline.log"),
        level=log_level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{function}:{line} - {message}",
        rotation="10 MB",
        retention="7 days",
        compression="zip",
    )

    _initialized = True


# Auto-initialize on import
setup_logger()

logger = _logger


def get_logger():
    """Get the configured logger instance."""
    return _logger
