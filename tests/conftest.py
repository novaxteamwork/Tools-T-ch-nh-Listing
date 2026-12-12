from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pod_studio.core.config import Settings
from pod_studio.main import create_app


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings(
        max_image_dimension=2048,
        max_image_pixels=3_000_000,
        min_image_dimension=16,
        upscale_engine="lanczos",  # no model download in tests (the AI path has its own tests)
        upscale_prewarm=False,
    )


@pytest.fixture(scope="session")
def client(settings: Settings):
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def encode_png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def encode(image: Image.Image, fmt: str) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def make_plain_background(size: int = 384) -> Image.Image:
    image = Image.new("RGB", (size, size), (250, 248, 245))
    draw = ImageDraw.Draw(image)
    draw.ellipse(
        [size * 0.2, size * 0.18, size * 0.8, size * 0.82],
        fill=(28, 58, 120),
    )
    draw.rectangle(
        [size * 0.38, size * 0.38, size * 0.62, size * 0.62],
        fill=(214, 58, 45),
    )
    return image


def make_complex_background(size: int = 384) -> Image.Image:
    import numpy as np

    rng = np.random.default_rng(7)
    noise = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    image = Image.fromarray(noise, mode="RGB")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(
        [size * 0.18, size * 0.22, size * 0.82, size * 0.8],
        radius=36,
        fill=(242, 205, 52),
        outline=(15, 15, 15),
        width=7,
    )
    for x in range(0, size, 48):
        draw.line([(x, 0), (size - x, size)], fill=(90, 140, 200), width=3)
    return image


def make_detailed_artwork(size: int = 448) -> Image.Image:
    image = Image.new("RGB", (size, size), (246, 244, 240))
    draw = ImageDraw.Draw(image)
    colors = [
        (220, 42, 52),
        (245, 150, 32),
        (250, 205, 45),
        (60, 165, 92),
        (48, 98, 190),
        (128, 62, 168),
    ]
    for index, color in enumerate(colors):
        inset = 24 + index * 22
        draw.ellipse(
            [inset, inset, size - inset, size - inset],
            outline=color,
            width=5,
        )
    for x in range(size // 4, size, size // 8):
        draw.line([(x, size // 5), (size - x, size - size // 5)], fill=(20, 20, 20), width=2)
    draw.text((size * 0.34, size * 0.46), "POD", fill=(15, 15, 15))
    draw.rectangle([size * 0.44, size * 0.56, size * 0.56, size * 0.68], fill=(20, 20, 20))
    return image
