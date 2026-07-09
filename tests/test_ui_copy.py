from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_home_exposes_chinese_mode_and_file_controls():
    source = (ROOT / "app" / "Home.py").read_text(encoding="utf-8")

    assert 'st.title("AI Agent 产品研发工作台")' in source
    assert "st.file_uploader" in source
    assert "模型模式" in source
    assert "本地演示模式" in source
    assert "OpenAI-compatible 模型" in source
    assert "材料类型" in source
    assert "当前结果来自" in source
