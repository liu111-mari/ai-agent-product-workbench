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


def test_readme_documents_model_modes_and_file_limits():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")

    assert "本地演示模式" in readme
    assert "OpenAI-compatible" in readme
    assert "OPENAI_API_KEY" in readme
    assert "TXT、Markdown、PDF、DOCX" in readme
    assert "单文件最大 10MB" in readme
    assert "扫描 PDF" in readme
