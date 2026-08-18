"""Check the project setup before starting Streamlit."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REQUIRED_MODULES = {
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "joblib": "joblib",
    "streamlit": "streamlit",
    "pypdf": "pypdf",
    "docx": "python-docx",
    "torch": "torch",
    "transformers": "transformers",
    "numpy": "numpy",
}
REQUIRED_FILES = [
    ROOT / "src" / "app.py",
    ROOT / "models" / "random_forest_model.pkl",
    ROOT / "models" / "tfidf_vectorizer.pkl",
    ROOT / "models" / "label_encoder.pkl",
    ROOT / "models" / "bert_resume_classifier" / "config.json",
    ROOT / "models" / "bert_resume_classifier" / "model.safetensors",
]


def main() -> int:
    problems: list[str] = []
    print(f"Python: {sys.version.split()[0]}")
    print(f"Project folder: {ROOT}")

    for module_name, package_name in REQUIRED_MODULES.items():
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "installed")
            print(f"[OK] {package_name}: {version}")
        except Exception as exc:
            problems.append(f"{package_name}: {exc}")
            print(f"[MISSING] {package_name}")

    for path in REQUIRED_FILES:
        if path.exists():
            print(f"[OK] {path.relative_to(ROOT)}")
        else:
            problems.append(f"Missing file: {path.relative_to(ROOT)}")
            print(f"[MISSING] {path.relative_to(ROOT)}")

    try:
        sklearn = importlib.import_module("sklearn")
        if sklearn.__version__ != "1.9.0":
            problems.append(
                "scikit-learn must be 1.9.0 because the saved model was trained with 1.9.0"
            )
    except Exception:
        pass

    if problems:
        print("\nSetup is not ready:")
        for problem in problems:
            print(f"- {problem}")
        print("\nFix command: python -m pip install -r requirements.txt")
        return 1

    print("\nProject setup is ready.")
    print("Run: python -m streamlit run src\\app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
