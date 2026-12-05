from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Union

import easyocr
import numpy as np
from PIL import Image, ImageOps

from config import settings


ImageInput = Union[str, Path, bytes, Image.Image]

_READER_CACHE: dict[tuple[tuple[str, ...], str], easyocr.Reader] = {}


def get_ocr_reader(
    languages: tuple[str, ...] | None = None,
    device: str | None = None,
) -> easyocr.Reader:
    """Lazy-load and cache an EasyOCR Reader for the target device."""
    langs = languages or settings.ocr_languages
    target_device = (device or settings.device).lower()
    use_gpu = target_device == "cuda"

    cache_key = (tuple(langs), "cuda" if use_gpu else "cpu")
    if cache_key not in _READER_CACHE:
        _READER_CACHE[cache_key] = easyocr.Reader(list(langs), gpu=use_gpu)
    return _READER_CACHE[cache_key]


def _load_rgb_image(source: ImageInput) -> Image.Image:
    """Normalize a path, raw bytes, or PIL Image into an RGB PIL Image."""
    if isinstance(source, Image.Image):
        img = source
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as opened:
            img = ImageOps.exif_transpose(opened).copy()
    elif isinstance(source, bytes):
        if not source:
            raise ValueError("Received empty image bytes.")
        with Image.open(BytesIO(source)) as opened:
            img = ImageOps.exif_transpose(opened).copy()
    else:
        raise TypeError(
            f"Unsupported image input type: {type(source).__name__}. "
            "Expected str, Path, bytes, or PIL.Image.Image."
        )

    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def extract_text_from_image(
    source: ImageInput,
    min_confidence: float | None = None,
    languages: tuple[str, ...] | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Extract text and bounding boxes from an image using EasyOCR."""
    threshold = (
        settings.ocr_min_confidence if min_confidence is None else float(min_confidence)
    )
    rgb_image = _load_rgb_image(source)

    if rgb_image.width == 0 or rgb_image.height == 0:
        return {
            "extracted_text": "",
            "blocks": [],
            "char_count": 0,
        }

    reader = get_ocr_reader(languages=languages, device=device)
    image_array = np.asarray(rgb_image, dtype=np.uint8)

    try:
        raw_results = reader.readtext(image_array)
    except Exception as exc:
        raise RuntimeError(f"EasyOCR failed during text detection: {exc}") from exc

    blocks: list[dict[str, Any]] = []
    lines: list[str] = []

    if raw_results:
        for item in raw_results:
            if not item or len(item) < 3:
                continue
            bbox_raw, text_raw, conf_raw = item[0], item[1], item[2]
            text = str(text_raw).strip()
            confidence = float(conf_raw)

            if not text or confidence < threshold:
                continue

            bbox = [
                [int(round(float(pt[0]))), int(round(float(pt[1])))]
                for pt in bbox_raw
            ]
            blocks.append(
                {
                    "text": text,
                    "confidence": round(confidence, 4),
                    "bbox": bbox,
                }
            )
            lines.append(text)

    extracted_text = " ".join(lines).strip()
    return {
        "extracted_text": extracted_text,
        "blocks": blocks,
        "char_count": len(extracted_text),
    }