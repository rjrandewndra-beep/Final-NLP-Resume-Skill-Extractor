"""Clean prediction functions that Member 1 can call from the final application."""

from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np

from src.config import MODELS_DIR
from src.data_utils import simple_clean_text


@lru_cache(maxsize=1)
def load_svm_model():
    path = MODELS_DIR / "svm_model.pkl"
    if not path.exists():
        raise FileNotFoundError("Run python -m src.train_svm first.")
    return joblib.load(path)


def predict_svm(text: str, top_n: int = 3) -> dict:
    model = load_svm_model()
    cleaned = simple_clean_text(text)
    probabilities = model.predict_proba([cleaned])[0]
    labels = model.classes_
    order = np.argsort(probabilities)[::-1][:top_n]
    return {
        "predicted_category": str(labels[order[0]]),
        "confidence": float(probabilities[order[0]]),
        "top_predictions": [
            {"category": str(labels[i]), "confidence": float(probabilities[i])}
            for i in order
        ],
    }


@lru_cache(maxsize=1)
def load_gru_bundle():
    import torch

    from src.gru_model import GRUClassifier

    checkpoint_path = MODELS_DIR / "gru_model.pth"
    vocabulary_path = MODELS_DIR / "gru_vocab.json"
    labels_path = MODELS_DIR / "gru_labels.json"
    if not all(path.exists() for path in [checkpoint_path, vocabulary_path, labels_path]):
        raise FileNotFoundError("Run python -m src.train_gru first.")

    vocabulary = json.loads(vocabulary_path.read_text(encoding="utf-8"))
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = GRUClassifier(
        checkpoint["vocabulary_size"],
        checkpoint["number_of_classes"],
        checkpoint["embedding_dimension"],
        checkpoint["hidden_dimension"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, vocabulary, labels, checkpoint["max_length"]


def predict_gru(text: str, top_n: int = 3) -> dict:
    import torch

    from src.gru_model import encode_text

    model, vocabulary, labels, max_length = load_gru_bundle()
    sequence = encode_text(simple_clean_text(text), vocabulary, max_length)
    with torch.no_grad():
        probabilities = torch.softmax(model(torch.tensor([sequence])), dim=1)[0].numpy()
    order = np.argsort(probabilities)[::-1][:top_n]
    return {
        "predicted_category": labels[int(order[0])],
        "confidence": float(probabilities[order[0]]),
        "top_predictions": [
            {"category": labels[int(i)], "confidence": float(probabilities[i])}
            for i in order
        ],
    }

