"""Transparent candidate-ranking support for the final Streamlit application."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_utils import simple_clean_text
from src.inference import predict_gru, predict_svm

SKILLS = [
    "python", "java", "javascript", "typescript", "c++", "c#", "sql", "r",
    "html", "css", "react", "angular", "vue", "node.js", "django", "flask",
    "fastapi", "spring", "git", "github", "docker", "kubernetes", "aws",
    "azure", "gcp", "linux", "pandas", "numpy", "scikit-learn", "tensorflow",
    "pytorch", "machine learning", "deep learning", "nlp", "data analysis",
    "data visualization", "power bi", "tableau", "excel", "spark", "hadoop",
    "mongodb", "postgresql", "mysql", "firebase", "rest api", "agile",
    "communication", "leadership", "teamwork", "project management",
    "accounting", "finance", "sales", "marketing", "recruitment", "teaching",
]


def extract_skills(text: str) -> list[str]:
    cleaned = f" {simple_clean_text(text)} "
    return sorted({skill for skill in SKILLS if f" {skill} " in cleaned})


def job_skills(job_description: str) -> list[str]:
    return extract_skills(job_description)


def rank_candidates(
    candidates: list[dict],
    job_description: str,
    target_category: str | None = None,
    model_name: str = "SVM",
    top_k: int = 10,
) -> pd.DataFrame:
    """Rank candidates using explainable signals, not model confidence alone.

    Score = 55% category relevance + 35% job-skill coverage + 10% confidence.
    This is a demonstration shortlist score, not a claim of candidate quality.
    """
    required_skills = set(job_skills(job_description))
    rows = []
    prediction_function = predict_gru if model_name.upper() == "GRU" else predict_svm

    for candidate in candidates:
        prediction = prediction_function(candidate["text"])
        found_skills = set(extract_skills(candidate["text"]))
        matched = sorted(required_skills.intersection(found_skills))
        skill_coverage = len(matched) / len(required_skills) if required_skills else 0.0
        category_relevance = (
            1.0
            if target_category
            and prediction["predicted_category"].upper() == target_category.upper()
            else 0.0
        )
        if not target_category:
            category_relevance = prediction["confidence"]

        score = 100 * (
            0.55 * category_relevance
            + 0.35 * skill_coverage
            + 0.10 * prediction["confidence"]
        )
        rows.append(
            {
                "Candidate": candidate.get("name", Path(candidate.get("filename", "Resume")).stem),
                "File": candidate.get("filename", ""),
                "Predicted Category": prediction["predicted_category"],
                "Model Confidence": round(100 * prediction["confidence"], 2),
                "Matched Skills": ", ".join(matched) if matched else "None found",
                "Skill Coverage": round(100 * skill_coverage, 2),
                "Shortlist Score": round(score, 2),
            }
        )

    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .sort_values("Shortlist Score", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
        .assign(Rank=lambda frame: range(1, len(frame) + 1))[
            [
                "Rank", "Candidate", "File", "Predicted Category",
                "Model Confidence", "Matched Skills", "Skill Coverage", "Shortlist Score",
            ]
        ]
    )

