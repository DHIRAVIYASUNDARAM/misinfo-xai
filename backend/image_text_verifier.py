from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Union

import numpy as np
import open_clip
import torch
from PIL import Image, ImageOps

from config import settings


ImageInput = Union[str, Path, bytes, Image.Image]

_CLIP_CACHE: dict[tuple[str, str, str], tuple[Any, Any, Any]] = {}


def _resolve_device(device: str | None = None) -> str:
    target = (device or settings.device).strip().lower()
    if target == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _get_clip_bundle(
    model_name: str | None = None,
    pretrained: str | None = None,
    device: str | None = None,
) -> tuple[Any, Any, Any, str]:
    """Lazy-load and cache OpenCLIP model, preprocess transform, and tokenizer."""
    target_model = (model_name or settings.clip_model_name).strip()
    target_pretrained = (pretrained or settings.clip_pretrained).strip()
    resolved_device = _resolve_device(device)

    cache_key = (target_model, target_pretrained, resolved_device)
    if cache_key not in _CLIP_CACHE:
        model, _, preprocess = open_clip.create_model_and_transforms(
            target_model,
            pretrained=target_pretrained,
            device=resolved_device,
        )
        tokenizer = open_clip.get_tokenizer(target_model)
        model.eval()
        _CLIP_CACHE[cache_key] = (model, preprocess, tokenizer)

    model, preprocess, tokenizer = _CLIP_CACHE[cache_key]
    return model, preprocess, tokenizer, resolved_device


def _load_rgb_image(source: ImageInput) -> Image.Image:
    """Normalize a file path, raw bytes, or PIL Image to RGB."""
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


def _similarity_to_mismatch(similarity: float) -> float:
    """Map CLIP cosine similarity to a normalized mismatch score in [0.0, 1.0]."""
    # sim >= 0.35 -> 0.0 (aligned); sim = 0.34 -> 0.04; sim = 0.22 -> 0.52; sim <= 0.10 -> 1.0
    high_sim = 0.35
    low_sim = 0.10
    score = (high_sim - similarity) / (high_sim - low_sim)
    return round(min(1.0, max(0.0, float(score))), 4)


def _derive_alignment_label(mismatch_score: float) -> str:
    if mismatch_score >= 0.65:
        return "HIGH_MISMATCH"
    if mismatch_score >= 0.40:
        return "MODERATE_MISMATCH"
    return "ALIGNED"


def verify_image_text_alignment(
    image: ImageInput,
    text: str,
    model_name: str | None = None,
    pretrained: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Compute image-text cosine similarity and normalized mismatch risk score."""
    target_model = (model_name or settings.clip_model_name).strip()
    target_pretrained = (pretrained or settings.clip_pretrained).strip()
    cleaned_text = " ".join((text or "").split()).strip()

    # Validate image input even if text is empty so bad image inputs fail early
    rgb_image = _load_rgb_image(image)

    if not cleaned_text:
        return {
            "alignment_label": "UNSCORED_NO_TEXT",
            "mismatch_score": 0.0,
            "similarity": 0.0,
            "model_name": target_model,
            "pretrained": target_pretrained,
        }

    model, preprocess, tokenizer, resolved_device = _get_clip_bundle(
        model_name=target_model,
        pretrained=target_pretrained,
        device=resolved_device_override if (resolved_device_override := device) else None,
    )

    image_tensor = preprocess(rgb_image).unsqueeze(0).to(resolved_device)
    text_tokens = tokenizer([cleaned_text]).to(resolved_device)

    with torch.no_grad():
        image_features = model.encode_image(image_tensor)
        text_features = model.encode_text(text_tokens)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        similarity_val = float((image_features * text_features).sum(dim=-1).squeeze(0).item())

    if not np.isfinite(similarity_val):
        similarity_val = 0.0

    similarity_rounded = round(min(1.0, max(-1.0, similarity_val)), 4)
    mismatch_score = _similarity_to_mismatch(similarity_rounded)
    alignment_label = _derive_alignment_label(mismatch_score)

    return {
        "alignment_label": alignment_label,
        "mismatch_score": mismatch_score,
        "similarity": similarity_rounded,
        "model_name": target_model,
        "pretrained": target_pretrained,
    }