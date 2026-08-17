"""Shared dataset helpers used by EDA, SVM and GRU."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_PATH,
    FALLBACK_TEXT_COLUMN,
    LABEL_COLUMN,
    RANDOM_STATE,
    TEST_SIZE,
    TEXT_COLUMN,
)


def simple_clean_text(text: object) -> str:
    """Lowercase text and keep letters, numbers and useful programming symbols."""
    text = "" if pd.isna(text) else str(text)
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9+#.\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_prepared_dataset(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the shared prepared dataset without creating another duplicate file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Put prepared_resume_dataset.csv in dataset/processed/."
        )

    df = pd.read_csv(path)
    required = {"ID", LABEL_COLUMN}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    if TEXT_COLUMN in df.columns:
        text = df[TEXT_COLUMN]
    elif FALLBACK_TEXT_COLUMN in df.columns:
        text = df[FALLBACK_TEXT_COLUMN]
    elif "Resume_str" in df.columns:
        text = df["Resume_str"]
    else:
        raise ValueError("No usable resume text column was found.")

    df = df.copy()
    df["Model_Text"] = text.map(simple_clean_text)
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(str).str.strip().str.upper()
    df = df[(df["Model_Text"].str.len() > 0) & (df[LABEL_COLUMN].str.len() > 0)]
    df = df.drop_duplicates(subset=["ID"], keep="first").reset_index(drop=True)
    return df


def shared_train_test_split(df: pd.DataFrame):
    """Return the same stratified 80/20 split for SVM and GRU."""
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[LABEL_COLUMN],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)

