from src.data_utils import simple_clean_text
from src.ranking import extract_skills


def test_simple_clean_text():
    assert simple_clean_text("Python!!!  SQL\nGit") == "python sql git"


def test_skill_extraction():
    skills = extract_skills("Python developer with SQL, Git and teamwork")
    assert {"python", "sql", "git", "teamwork"}.issubset(set(skills))

