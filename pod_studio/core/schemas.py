"""Pydantic response models for the public API."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class StorageCheck(BaseModel):
    temp_dir: bool
    output_dir: bool
    model_cache_dir: bool
    log_dir: bool


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app: str
    version: str
    phase: int
    mode: Literal["hybrid"]
    timestamp: datetime
    storage: StorageCheck
