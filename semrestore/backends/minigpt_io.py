#!/usr/bin/env python3
"""Lightweight image helpers for the isolated MiniGPT-v2 reproduction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image


VQA_INSTRUCTION = "Answer the visual question with a single word or short phrase."


def open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as source:
        return source.convert("RGB")


def vqav2_image(record: dict[str, Any], root: Path) -> Path:
    path = root / str(record["coco_split"]) / str(record["image"])
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
