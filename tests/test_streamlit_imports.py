from pathlib import Path


def test_streamlit_pages_exist():
    root = Path(__file__).resolve().parents[1]
    expected = [
        root / "app" / "Home.py",
        root / "app" / "pages" / "1_Knowledge_Base.py",
        root / "app" / "pages" / "2_Evaluation.py",
        root / "app" / "pages" / "3_Reports.py",
    ]

    for path in expected:
        assert path.exists(), f"{path} should exist"
