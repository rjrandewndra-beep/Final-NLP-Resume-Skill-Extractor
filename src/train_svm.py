"""Train and evaluate Member 2's TF-IDF + calibrated Linear SVM model."""

from __future__ import annotations

import json
import platform
import time

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import MODELS_DIR, RANDOM_STATE, RESULTS_DIR, ensure_output_folders
from src.data_utils import load_prepared_dataset, shared_train_test_split


def build_svm_pipeline() -> Pipeline:
    vectorizer = TfidfVectorizer(
        max_features=30_000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        sublinear_tf=True,
        stop_words="english",
    )
    base_svm = LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_STATE)
    classifier = CalibratedClassifierCV(base_svm, method="sigmoid", cv=3)
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def save_confusion_matrix(y_true, y_pred, labels) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(
        RESULTS_DIR / "svm_confusion_matrix.csv"
    )
    plt.figure(figsize=(16, 13))
    sns.heatmap(cm, cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("SVM Confusion Matrix")
    plt.xlabel("Predicted category")
    plt.ylabel("Actual category")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "svm_confusion_matrix.png", dpi=200)
    plt.close()


def train_svm() -> dict:
    ensure_output_folders()
    df = load_prepared_dataset()
    train_df, test_df = shared_train_test_split(df)
    model = build_svm_pipeline()

    started = time.time()
    model.fit(train_df["Model_Text"], train_df["Category"])
    training_seconds = time.time() - started
    predictions = model.predict(test_df["Model_Text"])
    probabilities = model.predict_proba(test_df["Model_Text"])

    labels = sorted(df["Category"].unique().tolist())
    weighted = precision_recall_fscore_support(
        test_df["Category"], predictions, average="weighted", zero_division=0
    )
    macro = precision_recall_fscore_support(
        test_df["Category"], predictions, average="macro", zero_division=0
    )
    metrics = {
        "model": "TF-IDF + Calibrated Linear SVM",
        "dataset_rows": int(len(df)),
        "training_rows": int(len(train_df)),
        "testing_rows": int(len(test_df)),
        "number_of_categories": int(len(labels)),
        "random_state": RANDOM_STATE,
        "test_size": 0.20,
        "accuracy": float(accuracy_score(test_df["Category"], predictions)),
        "precision_weighted": float(weighted[0]),
        "recall_weighted": float(weighted[1]),
        "f1_weighted": float(weighted[2]),
        "precision_macro": float(macro[0]),
        "recall_macro": float(macro[1]),
        "f1_macro": float(macro[2]),
        "training_seconds": float(training_seconds),
        "hyperparameters": {
            "tfidf_max_features": 30000,
            "tfidf_ngram_range": [1, 2],
            "svm_C": 1.0,
            "class_weight": "balanced",
            "calibration": "sigmoid, 3-fold",
        },
        "software": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
        },
    }

    joblib.dump(model, MODELS_DIR / "svm_model.pkl")
    (RESULTS_DIR / "svm_results.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    report = classification_report(
        test_df["Category"], predictions, labels=labels, zero_division=0, output_dict=True
    )
    pd.DataFrame(report).transpose().to_csv(RESULTS_DIR / "svm_classification_report.csv")
    prediction_table = pd.DataFrame(
        {
            "ID": test_df["ID"],
            "actual_category": test_df["Category"],
            "predicted_category": predictions,
            "confidence": probabilities.max(axis=1),
        }
    )
    prediction_table.to_csv(RESULTS_DIR / "svm_test_predictions.csv", index=False)
    save_confusion_matrix(test_df["Category"], predictions, labels)

    print("SVM training complete")
    print(json.dumps(metrics, indent=2))
    print(f"Saved model: {MODELS_DIR / 'svm_model.pkl'}")
    return metrics


if __name__ == "__main__":
    train_svm()

