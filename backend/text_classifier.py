from __future__ import annotations

from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import settings


_MODEL_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


def _get_classifier(
    model_name: str | None = None,
    device: str | None = None,
) -> tuple[Any, Any, str]:
    """Lazy-load and cache tokenizer and sequence classification model in eval mode."""
    target_model = (model_name or settings.text_model_name).strip()
    target_device = (device or settings.device).strip().lower()
    resolved_device = "cuda" if (target_device == "cuda" and torch.cuda.is_available()) else "cpu"

    cache_key = (target_model, resolved_device)
    if cache_key not in _MODEL_CACHE:
        tokenizer = AutoTokenizer.from_pretrained(target_model)
        model = AutoModelForSequenceClassification.from_pretrained(target_model)
        model.to(resolved_device)
        model.eval()
        _MODEL_CACHE[cache_key] = (tokenizer, model)

    tokenizer, model = _MODEL_CACHE[cache_key]
    return tokenizer, model, resolved_device


def _resolve_misinfo_index(model: Any) -> tuple[int, bool]:
    """Identify which logit index represents misinformation/contradiction, if known."""
    id2label = getattr(model.config, "id2label", None) or {}
    misinfo_keywords = ("misinfo", "fake", "false", "rumor", "lie", "contradict", "unreliable")
    credible_keywords = ("real", "true", "credible", "reliable", "entail", "support")

    misinfo_idx: int | None = None
    credible_idx: int | None = None

    for raw_idx, raw_label in id2label.items():
        idx = int(raw_idx)
        label_lower = str(raw_label).strip().lower()
        if any(k in label_lower for k in misinfo_keywords):
            misinfo_idx = idx
        elif any(k in label_lower for k in credible_keywords):
            credible_idx = idx

    num_labels = int(getattr(model.config, "num_labels", 2) or 2)
    is_tuned_head = misinfo_idx is not None or credible_idx is not None

    if misinfo_idx is not None:
        return misinfo_idx, is_tuned_head
    if credible_idx is not None and num_labels == 2:
        return 1 - credible_idx, is_tuned_head

    # Default fallback for binary heads (e.g., bert-base-uncased with LABEL_0 / LABEL_1)
    default_idx = 1 if num_labels > 1 else 0
    return default_idx, is_tuned_head


def _merge_subword_tokens(
    tokens: list[str],
    scores: list[float],
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Aggregate WordPiece subword tokens into readable words and rank by salience."""
    merged: list[dict[str, Any]] = []
    special_tokens = {"[CLS]", "[SEP]", "[PAD]", "[UNK]", "<s>", "</s>", "<pad>", "<unk>"}

    for tok, score in zip(tokens, scores):
        if tok in special_tokens:
            continue
        clean_score = max(0.0, float(score))
        if tok.startswith("##") and merged:
            merged[-1]["token"] = merged[-1]["token"] + tok[2:]
            merged[-1]["score"] = max(merged[-1]["score"], clean_score)
        else:
            merged.append({"token": tok, "score": clean_score})

    # Deduplicate by token keeping highest salience score
    best_by_token: dict[str, float] = {}
    for item in merged:
        word = item["token"].strip()
        if not word or len(word) == 1 and not word.isalnum():
            continue
        if word not in best_by_token or item["score"] > best_by_token[word]:
            best_by_token[word] = item["score"]

    ranked = sorted(best_by_token.items(), key=lambda pair: pair[1], reverse=True)[:top_k]
    max_val = ranked[0][1] if ranked else 1.0
    denom = max_val if max_val > 1e-8 else 1.0

    return [
        {
            "token": word,
            "score": round(min(1.0, max(0.0, val / denom)), 4),
        }
        for word, val in ranked
    ]


def classify_claim_text(
    text: str,
    model_name: str | None = None,
    device: str | None = None,
    max_length: int | None = None,
    top_k_tokens: int = 8,
) -> dict[str, Any]:
    """Classify a text claim and return misinformation risk, confidence, and top tokens."""
    target_model = (model_name or settings.text_model_name).strip()
    max_len = int(max_length or settings.max_text_length)
    cleaned = (text or "").strip()

    if not cleaned:
        return {
            "label": "EMPTY_INPUT",
            "misinformation_score": 0.0,
            "confidence": 0.0,
            "model_name": target_model,
            "top_tokens": [],
        }

    tokenizer, model, resolved_device = _get_classifier(
        model_name=target_model,
        device=device,
    )

    encoded = tokenizer(
        cleaned,
        truncation=True,
        max_length=max_len,
        padding=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(resolved_device)
    attention_mask = encoded["attention_mask"].to(resolved_device)

    embeddings_layer = model.get_input_embeddings()
    inputs_embeds = embeddings_layer(input_ids).detach().requires_grad_(True)

    model.zero_grad(set_to_none=True)
    outputs = model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
    )
    logits = outputs.logits

    if torch.isnan(logits).any() or torch.isinf(logits).any():
        logits = torch.nan_to_num(logits, nan=0.0, posinf=10.0, neginf=-10.0)

    probs = torch.softmax(logits, dim=-1).detach().squeeze(0)
    misinfo_idx, is_tuned_head = _resolve_misinfo_index(model)

    if probs.ndim == 0 or probs.numel() == 1:
        raw_misinfo = float(torch.sigmoid(logits.squeeze()).detach().item())
        confidence = abs(raw_misinfo - 0.5) * 2.0
    else:
        raw_misinfo = float(probs[misinfo_idx].item())
        confidence = float(torch.max(probs).item())

    misinformation_score = round(min(1.0, max(0.0, raw_misinfo)), 4)
    confidence = round(min(1.0, max(0.0, confidence)), 4)

    # Compute lightweight gradient-norm salience on input embeddings
    target_logit = logits[0, misinfo_idx] if logits.ndim == 2 and logits.shape[-1] > misinfo_idx else logits.sum()
    target_logit.backward()

    token_scores: list[float]
    if inputs_embeds.grad is not None:
        grad_norms = torch.norm(inputs_embeds.grad.detach().squeeze(0), dim=-1)
        mask_vals = attention_mask.squeeze(0).float()
        token_scores = (grad_norms * mask_vals).cpu().tolist()
    else:
        token_scores = [0.0] * input_ids.shape[-1]

    tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0).cpu().tolist())
    top_tokens = _merge_subword_tokens(tokens, token_scores, top_k=top_k_tokens)

    if is_tuned_head:
        label = "LIKELY_MISLEADING" if misinformation_score >= settings.high_risk_threshold else (
            "UNCERTAIN_CLAIM" if misinformation_score >= settings.medium_risk_threshold else "LIKELY_CREDIBLE"
        )
    else:
        label = "UNVERIFIED_HEAD_HIGH" if misinformation_score >= settings.high_risk_threshold else (
            "UNVERIFIED_HEAD_MEDIUM" if misinformation_score >= settings.medium_risk_threshold else "UNVERIFIED_HEAD_LOW"
        )

    return {
        "label": label,
        "misinformation_score": misinformation_score,
        "confidence": confidence,
        "model_name": target_model,
        "top_tokens": top_tokens,
    }