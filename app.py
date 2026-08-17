"""Small integration demonstration for Member 2's SVM and GRU models."""

from __future__ import annotations

import streamlit as st

from src.config import MODELS_DIR
from src.ranking import rank_candidates
from src.text_extraction import extract_text

st.set_page_config(page_title="Resume Candidate Shortlist", page_icon="📄", layout="wide")
st.title("Intelligent Resume Candidate Shortlist")
st.caption("Member 2 integration demonstration: SVM, GRU, skills and transparent ranking")

with st.sidebar:
    st.header("Settings")
    available_models = []
    if (MODELS_DIR / "svm_model.pkl").exists():
        available_models.append("SVM")
    if (MODELS_DIR / "gru_model.pth").exists():
        available_models.append("GRU")
    if not available_models:
        st.error("Train at least one model first.")
        st.stop()
    model_name = st.selectbox("Classification model", available_models)
    target_category = st.text_input("Target resume category", placeholder="INFORMATION-TECHNOLOGY")
    top_k = st.slider("Number of candidates", 1, 10, 10)

job_description = st.text_area(
    "Job description",
    height=150,
    placeholder="Paste the job requirements and important skills here.",
)
files = st.file_uploader(
    "Upload multiple resumes",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
)

if st.button("Analyze and rank candidates", type="primary"):
    if not files:
        st.warning("Please upload at least one resume.")
    elif not job_description.strip():
        st.warning("Please enter a job description.")
    else:
        candidates, errors = [], []
        with st.spinner("Reading and analyzing resumes..."):
            for file in files:
                try:
                    text = extract_text(file.name, file.getvalue())
                    if text.strip():
                        candidates.append({"filename": file.name, "text": text})
                    else:
                        errors.append(f"{file.name}: no readable text")
                except Exception as exc:
                    errors.append(f"{file.name}: {exc}")

            ranking = rank_candidates(
                candidates,
                job_description,
                target_category.strip() or None,
                model_name,
                top_k,
            )

        if errors:
            st.warning("Some files could not be processed:\n" + "\n".join(errors))
        if ranking.empty:
            st.error("No usable resumes were found.")
        else:
            st.subheader("Top Candidate Shortlist")
            st.dataframe(ranking, use_container_width=True, hide_index=True)
            st.download_button(
                "Download results as CSV",
                ranking.to_csv(index=False).encode("utf-8"),
                "candidate_ranking.csv",
                "text/csv",
            )
            st.info(
                "This score supports HR review. It does not prove candidate quality and should not "
                "replace human assessment. It combines category relevance, matched skills and "
                "model confidence using visible weights."
            )

