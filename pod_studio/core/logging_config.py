"""Logging setup: console output plus a rotating file in storage/logs."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from pod_studio.core.config import Settings

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_logging(settings: Settings) -> None:
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    log_file: Path = settings.log_dir / "app.log"

    root = logging.getLogger()
    if getattr(root, "_pod_configured", False):
        return

    root.setLevel(settings.log_level)

    formatter = logging.Formatter(_LOG_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=settings.log_max_bytes,
        backupCount=settings.log_backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    root._pod_configured = True  # type: ignore[attr-defined]
    logging.getLogger("uvicorn.access").setLevel(settings.log_level)
