from __future__ import annotations

from pathlib import Path
from typing import Any, Union

from PIL import Image

from config import settings
from image_text_verifier import verify_image_text_alignment
from ocr_service import extract_text_from_image
from text_classifier import classify_claim_text


ImageInput = Union[str, Path, bytes, Image.Image]


def _derive_risk_level(risk_score: float) -> str:
    if risk_score >= settings.high_risk_threshold:
        return "HIGH_RISK"
    if risk_score >= settings.medium_risk_threshold:
        return "MEDIUM_RISK"
    return "LOW_RISK"


def _combine_text_for_classifier(claim_text: str, ocr_text: str) -> str:
    """Merge user claim text and OCR-extracted text without duplicating identical text."""
    if claim_text and ocr_text:
        if ocr_text.lower() in claim_text.lower():
            return claim_text
        return f"{claim_text} | Image text: {ocr_text}"
    return claim_text or ocr_text


def _build_summary(
    input_mode: str,
    risk_level: str,
    risk_score: float,
    text_active: bool,
    image_active: bool,
    text_result: dict[str, Any],
    clip_result: dict[str, Any],
    ocr_result: dict[str, Any],
) -> str:
    if input_mode == "empty":
        return "No claim text or image was provided for analysis."

    if not text_active and not image_active:
        return (
            "An image was provided, but no readable text was detected via OCR and no claim text "
            "was supplied, so multimodal risk scoring could not be performed."
        )

    parts: list[str] = [f"Overall assessment is {risk_level.replace('_', ' ').lower()} ({risk_score:.2f})."]

    if text_active:
        t_score = text_result["misinformation_score"]
        t_label = text_result["label"]
        parts.append(f"Text classifier flagged '{t_label}' with a score of {t_score:.2f}.")

    if image_active:
        sim = clip_result["similarity"]
        m_score = clip_result["mismatch_score"]
        a_label = clip_result["alignment_label"]
        parts.append(
            f"Image-text verification returned '{a_label}' "
            f"(cosine similarity {sim:.2f}, mismatch score {m_score:.2f})."
        )

    if ocr_result["char_count"] > 0:
        parts.append(
            f"OCR extracted {ocr_result['char_count']} characters across "
            f"{len(ocr_result['blocks'])} text block(s)."
        )

    return " ".join(parts)


def analyze_multimodal_content(
    claim_text: str | None = None,
    image: ImageInput | None = None,
) -> dict[str, Any]:
    """Run OCR, BERT text classification, and OpenCLIP alignment, then fuse and explain."""
    cleaned_claim = " ".join((claim_text or "").split()).strip()
    has_claim = bool(cleaned_claim)
    has_image = image is not None

    if has_claim and has_image:
        input_mode = "multimodal"
    elif has_claim:
        input_mode = "text_only"
    elif has_image:
        input_mode = "image_only"
    else:
        input_mode = "empty"

    # 1. OCR extraction (when image is present)
    if has_image:
        ocr_result = extract_text_from_image(image)
    else:
        ocr_result = {"extracted_text": "", "blocks": [], "char_count": 0}

    ocr_text = ocr_result["extracted_text"]

    # 2. BERT claim classification (on combined claim + OCR text)
    combined_text = _combine_text_for_classifier(cleaned_claim, ocr_text)
    if combined_text:
        text_result = classify_claim_text(combined_text)
        text_active = True
    else:
        text_result = {
            "label": "EMPTY_INPUT",
            "misinformation_score": 0.0,
            "confidence": 0.0,
            "model_name": settings.text_model_name,
            "top_tokens": [],
        }
        text_active = False

    # 3. OpenCLIP image-text verification (prioritize user claim, fallback to OCR text)
    clip_compared_text = cleaned_claim or ocr_text
    if has_image and clip_compared_text:
        clip_result = verify_image_text_alignment(image, clip_compared_text)
        image_active = True
    else:
        clip_result = {
            "alignment_label": "UNSCORED_NO_IMAGE" if not has_image else "UNSCORED_NO_TEXT",
            "mismatch_score": 0.0,
            "similarity": 0.0,
            "model_name": settings.clip_model_name,
            "pretrained": settings.clip_pretrained,
        }
        image_active = False

    # 4. Weighted fusion with dynamic re-normalization for single-modality inputs
    if text_active and image_active:
        eff_text_weight = settings.text_misinfo_weight
        eff_image_weight = settings.image_mismatch_weight
    elif text_active:
        eff_text_weight = 1.0
        eff_image_weight = 0.0
    elif image_active:
        eff_text_weight = 0.0
        eff_image_weight = 1.0
    else:
        eff_text_weight = 0.0
        eff_image_weight = 0.0

    text_raw = float(text_result["misinformation_score"])
    image_raw = float(clip_result["mismatch_score"])

    text_contrib = round(text_raw * eff_text_weight, 4)
    image_contrib = round(image_raw * eff_image_weight, 4)
    risk_score = round(min(1.0, max(0.0, text_contrib + image_contrib)), 4)
    risk_level = _derive_risk_level(risk_score)

    # 5. Structured explainability payload
    ocr_snippet = (ocr_text[:160] + "...") if len(ocr_text) > 160 else ocr_text
    summary = _build_summary(
        input_mode=input_mode,
        risk_level=risk_level,
        risk_score=risk_score,
        text_active=text_active,
        image_active=image_active,
        text_result=text_result,
        clip_result=clip_result,
        ocr_result=ocr_result,
    )

    return {
        "input_mode": input_mode,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "ocr": ocr_result,
        "text_analysis": text_result,
        "image_text_alignment": clip_result,
        "explanation": {
            "summary": summary,
            "modality_contributions": {
                "text": {
                    "active": text_active,
                    "raw_score": text_raw,
                    "weight": round(eff_text_weight, 4),
                    "weighted_contribution": text_contrib,
                },
                "image_text_alignment": {
                    "active": image_active,
                    "raw_score": image_raw,
                    "weight": round(eff_image_weight, 4),
                    "weighted_contribution": image_contrib,
                },
            },
            "highlighted_tokens": text_result["top_tokens"],
            "ocr_summary": {
                "snippet": ocr_snippet,
                "char_count": ocr_result["char_count"],
                "block_count": len(ocr_result["blocks"]),
            },
            "alignment_details": {
                "similarity": clip_result["similarity"],
                "mismatch_score": clip_result["mismatch_score"],
                "alignment_label": clip_result["alignment_label"],
                "compared_text": clip_compared_text,
            },
        },
    }