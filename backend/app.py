from __future__ import annotations

import base64
import binascii
import os
from typing import Any

from flask import Flask, jsonify, request
from flask_cors import CORS

from config import settings
from fusion_explainer import analyze_multimodal_content


ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES + (256 * 1024)

    CORS(
        app,
        resources={
            r"/*": {
                "origins": [
                    "http://localhost:5173",
                    "http://127.0.0.1:5173",
                    "http://localhost:3000",
                    "http://127.0.0.1:3000",
                ],
                "methods": ["GET", "POST", "OPTIONS"],
                "allow_headers": ["Content-Type", "Authorization"],
            }
        },
    )

    @app.get("/health")
    def health() -> tuple[Any, int]:
        return (
            jsonify(
                {
                    "status": "ok",
                    "device": settings.device,
                    "models": {
                        "ocr_languages": list(settings.ocr_languages),
                        "text_model_name": settings.text_model_name,
                        "clip_model_name": settings.clip_model_name,
                        "clip_pretrained": settings.clip_pretrained,
                    },
                    "fusion": {
                        "text_misinfo_weight": settings.text_misinfo_weight,
                        "image_mismatch_weight": settings.image_mismatch_weight,
                        "high_risk_threshold": settings.high_risk_threshold,
                        "medium_risk_threshold": settings.medium_risk_threshold,
                    },
                }
            ),
            200,
        )

    @app.post("/api/analyze")
    @app.post("/analyze")
    def analyze() -> tuple[Any, int]:
        try:
            claim_text, image_bytes = _parse_request_inputs()
        except ValueError as exc:
            return jsonify({"error": str(exc), "code": "INVALID_INPUT"}), 400

        if not claim_text and image_bytes is None:
            return (
                jsonify(
                    {
                        "error": "Provide at least one of 'claim_text' or 'image' for analysis.",
                        "code": "EMPTY_PAYLOAD",
                    }
                ),
                400,
            )

        try:
            result = analyze_multimodal_content(
                claim_text=claim_text or None,
                image=image_bytes,
            )
            return jsonify(result), 200
        except (FileNotFoundError, ValueError, TypeError) as exc:
            return jsonify({"error": str(exc), "code": "VALIDATION_ERROR"}), 400
        except Exception as exc:
            app.logger.exception("Unexpected error during multimodal analysis")
            return (
                jsonify(
                    {
                        "error": f"Multimodal analysis failed: {exc}",
                        "code": "INTERNAL_ERROR",
                    }
                ),
                500,
            )

    @app.errorhandler(413)
    def payload_too_large(_err: Any) -> tuple[Any, int]:
        return (
            jsonify(
                {
                    "error": f"Uploaded payload exceeds maximum size of {MAX_IMAGE_BYTES // (1024 * 1024)} MB.",
                    "code": "PAYLOAD_TOO_LARGE",
                }
            ),
            413,
        )

    return app


def _decode_base64_image(raw_b64: str) -> bytes:
    payload = raw_b64.strip()
    if not payload:
        raise ValueError("Base64 image string is empty.")

    # Support data URLs such as "data:image/png;base64,..."
    if "," in payload and payload.split(",", 1)[0].startswith("data:"):
        payload = payload.split(",", 1)[1]

    try:
        decoded = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image data.") from exc

    if not decoded:
        raise ValueError("Decoded base64 image is empty.")
    if len(decoded) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds maximum allowed size of {MAX_IMAGE_BYTES} bytes.")
    return decoded


def _parse_request_inputs() -> tuple[str, bytes | None]:
    claim_text = ""
    image_bytes: bytes | None = None

    if request.content_type and request.content_type.startswith("multipart/form-data"):
        raw_text = request.form.get("claim_text") or request.form.get("text") or ""
        claim_text = " ".join(str(raw_text).split()).strip()

        uploaded_file = request.files.get("image")
        if uploaded_file is not None and uploaded_file.filename:
            ext = os.path.splitext(uploaded_file.filename)[1].lower()
            if ext and ext not in ALLOWED_IMAGE_EXTENSIONS:
                raise ValueError(
                    f"Unsupported image file extension '{ext}'. Allowed: {sorted(ALLOWED_IMAGE_EXTENSIONS)}"
                )
            data = uploaded_file.read()
            if not data:
                raise ValueError("Uploaded image file is empty.")
            if len(data) > MAX_IMAGE_BYTES:
                raise ValueError(f"Uploaded image exceeds maximum size of {MAX_IMAGE_BYTES} bytes.")
            image_bytes = data
        return claim_text, image_bytes

    data = request.get_json(silent=True)
    if data is None:
        # Fallback for plain form or empty body on POST
        if request.form:
            raw_text = request.form.get("claim_text") or request.form.get("text") or ""
            claim_text = " ".join(str(raw_text).split()).strip()
            return claim_text, None
        raise ValueError("Request must be multipart/form-data or valid JSON.")

    if not isinstance(data, dict):
        raise ValueError("JSON body must be an object.")

    raw_text = data.get("claim_text")
    if raw_text is None:
        raw_text = data.get("text")
    if raw_text is not None:
        if not isinstance(raw_text, str):
            raise ValueError("'claim_text' must be a string.")
        claim_text = " ".join(raw_text.split()).strip()

    raw_image = data.get("image_base64")
    if raw_image is None and isinstance(data.get("image"), str):
        raw_image = data.get("image")
    if raw_image is not None:
        if not isinstance(raw_image, str):
            raise ValueError("'image_base64' must be a base64 string.")
        image_bytes = _decode_base64_image(raw_image)

    return claim_text, image_bytes


app = create_app()

if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "0").strip() in {"1", "true", "yes"}
    app.run(host="0.0.0.0", port=port, debug=debug)