"""Extract plain text from PDF, DOCX and TXT resumes."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path


def extract_text(filename: str, file_bytes: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        import fitz

        document = fitz.open(stream=file_bytes, filetype="pdf")
        return "\n".join(page.get_text() for page in document)
    if suffix == ".docx":
        from docx import Document

        document = Document(BytesIO(file_bytes))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
    if suffix == ".txt":
        return file_bytes.decode("utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {suffix}")

