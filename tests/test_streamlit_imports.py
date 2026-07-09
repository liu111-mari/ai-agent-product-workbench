from pathlib import Path


def test_streamlit_pages_exist():
    root = Path(__file__).resolve().parents[1]
    expected = [
        root / "app" / "产品工作台.py",
        root / "app" / "pages" / "1_知识库.py",
        root / "app" / "pages" / "2_Agent_评测.py",
        root / "app" / "pages" / "3_项目报告.py",
    ]

    for path in expected:
        assert path.exists(), f"{path} should exist"
