# misinfo-xai [Multimodal Explainable AI for Detecting Digital Misinformation]

A full-stack verification and explainability app combining **EasyOCR** text extraction, **BERT** claim classification with token salience, **OpenCLIP** (`ViT-B-32`) image-text alignment, a **Flask** REST API (`/health`, `/api/analyze`), and a **React (Vite)** dashboard to score and explain text, image, or multimodal posts.

## Overview

Digital misinformation often spreads through text claims paired with out-of-context images, memes, or screenshots containing embedded text. `misinfo-xai` evaluates text-only, image-only, and multimodal (claim text + image) inputs through a modular ML pipeline and surfaces transparent, human-readable explanations alongside raw model signals.

## Key Features

* **Multimodal Input Support:** Analyzes text-only claims, image-only uploads (including OCR on embedded text), or combined claim text + image posts through `POST /api/analyze` (`multipart/form-data` or JSON).
* **OCR Text Extraction (`backend/ocr_service.py`):** Uses **EasyOCR** with cached reader instances, RGB normalization, and confidence filtering to extract embedded text, confidence scores, and bounding boxes.
* **Claim Classification & Token Salience (`backend/text_classifier.py`):** Uses [Hugging Face Transformers](https://huggingface.co/docs/transformers) (`AutoTokenizer` and `AutoModelForSequenceClassification`, defaulting to `bert-base-uncased`) to estimate misinformation risk and rank salient tokens (`top_tokens`).
* **Image-Text Alignment Verification (`backend/image_text_verifier.py`):** Uses [OpenCLIP](https://github.com/mlfoundations/open_clip) (`ViT-B-32` with `laion2b_s34b_b79k`) to compute L2-normalized image-text cosine similarity, alignment labels, and calibrated mismatch scores.
* **Weighted Fusion & Explainability (`backend/fusion_explainer.py`):** Fuses text misinformation and visual-text mismatch scores with automatic weight renormalization for single-modality inputs and `LOW_RISK` / `MEDIUM_RISK` / `HIGH_RISK` tiers, returning a summary, modality contributions, highlighted tokens, OCR summary, and alignment details.
* **Flask REST API & React Dashboard (`backend/app.py`, `frontend/src/`):** Provides `/health` and `/api/analyze` with CORS enabled for local development and a [React](https://react.dev/) + [Vite](https://vite.dev/) dashboard (`HealthBadge`, `AnalysisForm`, and `ExplanationDashboard`).

## Project Structure

```text
misinfo-xai/
├── backend/
│   ├── config.py              # Device selection, model names, weights, and thresholds
│   ├── ocr_service.py         # Cached EasyOCR reader and RGB image text extraction
│   ├── text_classifier.py     # Hugging Face sequence classifier and token salience
│   ├── image_text_verifier.py # OpenCLIP similarity and mismatch verification
│   ├── fusion_explainer.py    # Multimodal score fusion and explanation builder
│   ├── app.py                 # Flask application (/health, /api/analyze, CORS, error handling)
│   └── requirements.txt       # Python backend dependencies
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── HealthBadge.jsx
│   │   │   ├── AnalysisForm.jsx
│   │   │   └── ExplanationDashboard.jsx
│   │   ├── services/
│   │   │   └── api.js
│   │   ├── App.jsx
│   │   └── App.css
│   └── package.json
├── samples/
│   ├── images/
│   └── texts/
└── .gitignore
