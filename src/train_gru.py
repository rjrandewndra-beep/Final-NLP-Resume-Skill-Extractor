"""Train and evaluate Member 2's PyTorch GRU model."""

from __future__ import annotations

import argparse
import json
import platform
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import MODELS_DIR, RANDOM_STATE, RESULTS_DIR, ensure_output_folders
from src.data_utils import load_prepared_dataset, shared_train_test_split
from src.gru_model import GRUClassifier, build_vocabulary, encode_text

MAX_LENGTH = 256
EMBEDDING_DIMENSION = 96
HIDDEN_DIMENSION = 128
BATCH_SIZE = 64
LEARNING_RATE = 0.001


def set_seed() -> None:
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_STATE)


def make_loader(df, vocabulary, label_to_id, shuffle):
    sequences = [encode_text(t, vocabulary, MAX_LENGTH) for t in df["Model_Text"]]
    labels = [label_to_id[label] for label in df["Category"]]
    dataset = TensorDataset(
        torch.tensor(sequences, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)


def evaluate(model, loader, device):
    model.eval()
    predictions, actual, probabilities = [], [], []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            logits = model(x_batch.to(device))
            probs = torch.softmax(logits, dim=1)
            predictions.extend(probs.argmax(dim=1).cpu().tolist())
            actual.extend(y_batch.tolist())
            probabilities.extend(probs.max(dim=1).values.cpu().tolist())
    return np.array(actual), np.array(predictions), np.array(probabilities)


def train_gru(epochs: int = 8, patience: int = 2) -> dict:
    ensure_output_folders()
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = load_prepared_dataset()
    full_train_df, test_df = shared_train_test_split(df)
    train_df, validation_df = train_test_split(
        full_train_df,
        test_size=0.10,
        random_state=RANDOM_STATE,
        stratify=full_train_df["Category"],
    )
    train_df = train_df.reset_index(drop=True)
    validation_df = validation_df.reset_index(drop=True)

    labels = sorted(df["Category"].unique().tolist())
    label_to_id = {label: index for index, label in enumerate(labels)}
    vocabulary = build_vocabulary(train_df["Model_Text"].tolist())
    train_loader = make_loader(train_df, vocabulary, label_to_id, True)
    validation_loader = make_loader(validation_df, vocabulary, label_to_id, False)
    test_loader = make_loader(test_df, vocabulary, label_to_id, False)

    counts = train_df["Category"].value_counts()
    class_weights = torch.tensor(
        [len(train_df) / (len(labels) * counts[label]) for label in labels],
        dtype=torch.float32,
        device=device,
    )
    model = GRUClassifier(
        len(vocabulary),
        len(labels),
        EMBEDDING_DIMENSION,
        HIDDEN_DIMENSION,
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    best_validation_accuracy = -1.0
    best_state = None
    epochs_without_improvement = 0
    history = []
    started = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_batch), y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * len(x_batch)

        val_true, val_pred, _ = evaluate(model, validation_loader, device)
        validation_accuracy = accuracy_score(val_true, val_pred)
        epoch_result = {
            "epoch": epoch,
            "training_loss": total_loss / len(train_df),
            "validation_accuracy": validation_accuracy,
        }
        history.append(epoch_result)
        print(
            f"Epoch {epoch}/{epochs} - loss: {epoch_result['training_loss']:.4f} "
            f"- validation accuracy: {validation_accuracy:.4f}"
        )

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print("Early stopping activated")
                break

    model.load_state_dict(best_state)
    model.to(device)
    actual_ids, predicted_ids, confidences = evaluate(model, test_loader, device)
    actual_labels = [labels[i] for i in actual_ids]
    predicted_labels = [labels[i] for i in predicted_ids]

    weighted = precision_recall_fscore_support(
        actual_labels, predicted_labels, average="weighted", zero_division=0
    )
    macro = precision_recall_fscore_support(
        actual_labels, predicted_labels, average="macro", zero_division=0
    )
    metrics = {
        "model": "Bidirectional GRU",
        "dataset_rows": int(len(df)),
        "training_rows": int(len(train_df)),
        "validation_rows": int(len(validation_df)),
        "testing_rows": int(len(test_df)),
        "number_of_categories": len(labels),
        "vocabulary_size": len(vocabulary),
        "random_state": RANDOM_STATE,
        "accuracy": float(accuracy_score(actual_labels, predicted_labels)),
        "precision_weighted": float(weighted[0]),
        "recall_weighted": float(weighted[1]),
        "f1_weighted": float(weighted[2]),
        "precision_macro": float(macro[0]),
        "recall_macro": float(macro[1]),
        "f1_macro": float(macro[2]),
        "best_validation_accuracy": float(best_validation_accuracy),
        "epochs_completed": len(history),
        "training_seconds": float(time.time() - started),
        "device": str(device),
        "hyperparameters": {
            "max_length": MAX_LENGTH,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "hidden_dimension": HIDDEN_DIMENSION,
            "bidirectional": True,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "maximum_epochs": epochs,
            "early_stopping_patience": patience,
        },
        "software": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
        },
    }

    checkpoint = {
        "model_state_dict": best_state,
        "vocabulary_size": len(vocabulary),
        "number_of_classes": len(labels),
        "embedding_dimension": EMBEDDING_DIMENSION,
        "hidden_dimension": HIDDEN_DIMENSION,
        "max_length": MAX_LENGTH,
    }
    torch.save(checkpoint, MODELS_DIR / "gru_model.pth")
    (MODELS_DIR / "gru_vocab.json").write_text(
        json.dumps(vocabulary), encoding="utf-8"
    )
    (MODELS_DIR / "gru_labels.json").write_text(
        json.dumps(labels, indent=2), encoding="utf-8"
    )
    (RESULTS_DIR / "gru_results.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (RESULTS_DIR / "gru_training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        {
            "ID": test_df["ID"],
            "actual_category": actual_labels,
            "predicted_category": predicted_labels,
            "confidence": confidences,
        }
    ).to_csv(RESULTS_DIR / "gru_test_predictions.csv", index=False)
    pd.DataFrame(
        classification_report(
            actual_labels, predicted_labels, labels=labels, zero_division=0, output_dict=True
        )
    ).transpose().to_csv(RESULTS_DIR / "gru_classification_report.csv")

    cm = confusion_matrix(actual_labels, predicted_labels, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(
        RESULTS_DIR / "gru_confusion_matrix.csv"
    )
    plt.figure(figsize=(16, 13))
    sns.heatmap(cm, cmap="Purples", xticklabels=labels, yticklabels=labels)
    plt.title("GRU Confusion Matrix")
    plt.xlabel("Predicted category")
    plt.ylabel("Actual category")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "gru_confusion_matrix.png", dpi=200)
    plt.close()

    history_df = pd.DataFrame(history)
    plt.figure(figsize=(9, 5))
    plt.plot(history_df["epoch"], history_df["training_loss"], marker="o", label="Training loss")
    plt.plot(
        history_df["epoch"],
        history_df["validation_accuracy"],
        marker="o",
        label="Validation accuracy",
    )
    plt.xlabel("Epoch")
    plt.title("GRU Training History")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "gru_training_history.png", dpi=200)
    plt.close()

    print("GRU training complete")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=2)
    args = parser.parse_args()
    train_gru(args.epochs, args.patience)

