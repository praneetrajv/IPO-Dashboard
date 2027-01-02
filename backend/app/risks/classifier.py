"""Give each risk factor a category with the fine-tuned model from ml_training (see risk_model_dir in config.py).

The model is loaded once, on first use, and kept in memory. PyTorch and transformers are imported only then, so the
rest of the backend runs without them; classify() raises ClassifierUnavailable instead.
"""
import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.config import get_settings

logger = logging.getLogger(__name__)

MAX_LENGTH = 256  # word pieces, as in training
BATCH_SIZE = 16


class ClassifierUnavailable(Exception):
    """No model folder, or PyTorch / transformers are not installed. The message says which."""


@dataclass(frozen=True)
class Prediction:
    category: str
    confidence: float  # probability of that category, 0-1


@dataclass
class _Loaded:
    tokenizer: object
    model: object
    device: object
    name: str  # stored with every risk, so a result can be traced to the model that made it


@lru_cache(maxsize=1)
def _load(model_dir: Path, device_setting: str) -> _Loaded:
    if not (model_dir / "config.json").exists():
        raise ClassifierUnavailable(
            f"No risk classifier in {model_dir}. Train one with: "
            "backend\\.venv\\Scripts\\python ml_training\\risk_classifier\\transformer.py --save"
        )
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise ClassifierUnavailable(f"PyTorch and transformers are needed to classify risks ({exc})") from exc

    if device_setting == "auto":
        device_setting = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_setting)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    info_file = model_dir / "training.json"
    info = json.loads(info_file.read_text(encoding="utf8")) if info_file.exists() else {}
    name = f"{info.get('base_model', model_dir.name)} {info.get('trained_on', '')}".strip()
    logger.info("Loaded risk classifier %s on %s", name, device)
    return _Loaded(tokenizer, model, device, name)


def classifier_name() -> str:
    """The loaded model's name. Raises ClassifierUnavailable."""
    settings = get_settings()
    return _load(settings.risk_model_dir, settings.risk_model_device).name


def classify(texts: list[str]) -> list[Prediction]:
    """One prediction per text, in order. Raises ClassifierUnavailable."""
    settings = get_settings()
    loaded = _load(settings.risk_model_dir, settings.risk_model_device)
    import torch

    labels = loaded.model.config.id2label
    predictions = []
    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            inputs = loaded.tokenizer(
                batch, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
            ).to(loaded.device)
            probabilities = loaded.model(**inputs).logits.float().softmax(dim=1)
            best = probabilities.max(dim=1)
            predictions += [
                Prediction(labels[int(index)], round(float(p), 4)) for p, index in zip(best.values, best.indices)
            ]
    return predictions
