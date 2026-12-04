"""Configurable package logger without configuring the application's root logger."""

import logging
from pathlib import Path


LOGGER_NAME = "universal_vision"


def configure_logging(level: str = "INFO", log_file: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    normalized_level = level.upper()
    numeric_level = logging.getLevelName(normalized_level)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Unknown logging level: {level!r}")
    logger.setLevel(numeric_level)
    logger.propagate = False
    if not logger.handlers:
        handler: logging.Handler
        if log_file is None:
            handler = logging.StreamHandler()
        else:
            handler = logging.FileHandler(Path(log_file), encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
    return logger
