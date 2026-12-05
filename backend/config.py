from dataclasses import dataclass, field
from pathlib import Path
import os
import torch


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SAMPLES_DIR = PROJECT_ROOT / "samples"
UPLOAD_DIR = BASE_DIR / "uploads"


def get_device() -> str:
    """Return 'cuda' when a GPU is available, otherwise 'cpu'."""
    override = os.getenv("DEVICE", "").strip().lower()
    if override in {"cuda", "cpu"}:
        return override
    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass(frozen=True)
class ModelConfig:
    device: str = field(default_factory=get_device)
    ocr_languages: tuple[str, ...] = ("en",)
    ocr_min_confidence: float = 0.35
    text_model_name: str = os.getenv("TEXT_MODEL_NAME", "bert-base-uncased")
    max_text_length: int = 256
    clip_model_name: str = os.getenv("CLIP_MODEL_NAME", "ViT-B-32")
    clip_pretrained: str = os.getenv("CLIP_PRETRAINED", "laion2b_s34b_b79k")
    text_misinfo_weight: float = 0.55
    image_mismatch_weight: float = 0.45
    high_risk_threshold: float = 0.65
    medium_risk_threshold: float = 0.40
    samples_dir: Path = SAMPLES_DIR
    upload_dir: Path = UPLOAD_DIR

    def validate(self) -> None:
        weight_sum = self.text_misinfo_weight + self.image_mismatch_weight
        if not abs(weight_sum - 1.0) < 1e-6:
            raise ValueError(f"Fusion weights must sum to 1.0, got {weight_sum:.4f}")
        if not (0.0 <= self.medium_risk_threshold < self.high_risk_threshold <= 1.0):
            raise ValueError("Invalid risk thresholds: require 0 <= medium < high <= 1.")


settings = ModelConfig()
settings.validate()