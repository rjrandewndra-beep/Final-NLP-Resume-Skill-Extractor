"""Exploratory Data Analysis for Member 2."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import DATA_PATH, RESULTS_DIR, ensure_output_folders
from src.data_utils import load_prepared_dataset

sns.set_theme(style="whitegrid")


def save_category_plot(df: pd.DataFrame) -> None:
    counts = df["Category"].value_counts().sort_values()
    plt.figure(figsize=(11, 9))
    ax = sns.barplot(x=counts.values, y=counts.index, hue=counts.index, legend=False)
    ax.set_title("Resume Category Distribution")
    ax.set_xlabel("Number of resumes")
    ax.set_ylabel("Category")
    for container in ax.containers:
        ax.bar_label(container, padding=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "category_distribution.png", dpi=200)
    plt.close()


def save_length_plot(df: pd.DataFrame) -> None:
    lengths = df["Model_Text"].str.split().str.len()
    upper = max(1, int(lengths.quantile(0.99)))
    plt.figure(figsize=(10, 5))
    sns.histplot(lengths.clip(upper=upper), bins=40, color="#2563eb")
    plt.title("Processed Resume Length Distribution (99th percentile capped)")
    plt.xlabel("Number of words")
    plt.ylabel("Number of resumes")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "resume_length_distribution.png", dpi=200)
    plt.close()


def run_eda() -> dict:
    ensure_output_folders()
    raw = pd.read_csv(DATA_PATH)
    df = load_prepared_dataset(DATA_PATH)

    resume_lengths = raw["Resume_str"].fillna("").astype(str).str.split().str.len()
    processed_source = raw.get("Processed_Text", pd.Series(dtype=str))
    processed_lengths = processed_source.fillna("").astype(str).str.split().str.len()
    category_counts = df["Category"].value_counts().sort_values(ascending=False)

    summary = {
        "raw_shape": list(raw.shape),
        "usable_shape": list(df.shape),
        "columns": raw.columns.tolist(),
        "data_types": {k: str(v) for k, v in raw.dtypes.items()},
        "missing_values": {k: int(v) for k, v in raw.isna().sum().items()},
        "duplicate_ids": int(raw["ID"].duplicated().sum()),
        "number_of_categories": int(df["Category"].nunique()),
        "category_counts": {k: int(v) for k, v in category_counts.items()},
        "resume_word_length": {
            k: float(v) for k, v in resume_lengths.describe().round(2).items()
        },
        "processed_word_length": {
            k: float(v) for k, v in processed_lengths.describe().round(2).items()
        },
    }

    (RESULTS_DIR / "eda_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    category_counts.rename("count").to_csv(RESULTS_DIR / "category_counts.csv")
    save_category_plot(df)
    save_length_plot(df)

    print("EDA complete")
    print(f"Raw dataset: {raw.shape[0]} rows, {raw.shape[1]} columns")
    print(f"Usable unique resumes: {len(df)}")
    print(f"Categories: {df['Category'].nunique()}")
    print(f"Missing values: {summary['missing_values']}")
    print(f"Duplicate IDs: {summary['duplicate_ids']}")
    print(f"Saved results to: {RESULTS_DIR}")
    return summary


if __name__ == "__main__":
    run_eda()

