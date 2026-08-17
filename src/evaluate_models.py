"""Combine real model metrics and create the six-model comparison chart."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd

from src.config import RESULTS_DIR, ensure_output_folders

MODEL_FILES = {
    "Logistic Regression": "logistic_regression_results.json",
    "SVM": "svm_results.json",
    "Random Forest": "random_forest_results.json",
    "LSTM": "lstm_results.json",
    "GRU": "gru_results.json",
    "BERT": "bert_results.json",
}


def load_metric(path, key):
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get(key)


def create_comparison() -> pd.DataFrame:
    ensure_output_folders()
    rows = []
    for model, filename in MODEL_FILES.items():
        path = RESULTS_DIR / filename
        rows.append(
            {
                "Model": model,
                "Accuracy": load_metric(path, "accuracy"),
                "Precision": load_metric(path, "precision_weighted"),
                "Recall": load_metric(path, "recall_weighted"),
                "F1": load_metric(path, "f1_weighted"),
                "Status": "Completed" if path.exists() else "Waiting for team result",
            }
        )
    comparison = pd.DataFrame(rows)
    comparison.to_csv(RESULTS_DIR / "all_models_comparison.csv", index=False)

    completed = comparison.dropna(subset=["Accuracy", "Precision", "Recall", "F1"])
    if not completed.empty:
        plot_data = completed.set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]]
        ax = plot_data.plot(kind="bar", figsize=(11, 6), ylim=(0, 1), rot=20)
        ax.set_title("Model Performance Comparison (Real Completed Results Only)")
        ax.set_ylabel("Score")
        ax.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "model_comparison.png", dpi=200)
        plt.close()

    print(comparison.to_string(index=False))
    return comparison


if __name__ == "__main__":
    create_comparison()

