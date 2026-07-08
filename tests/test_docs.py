from pathlib import Path


def test_required_docs_exist_and_explain_resume_value():
    root = Path(__file__).resolve().parents[1]
    docs = [
        root / "README.md",
        root / "docs" / "prd.md",
        root / "docs" / "evaluation_report.md",
        root / "docs" / "resume_and_interview.md",
    ]

    for path in docs:
        assert path.exists(), f"{path} should exist"

    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "RAG" in readme
    assert "tool-call" in readme.lower()
    assert "evaluation" in readme.lower()
