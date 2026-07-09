from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_home_exposes_chinese_mode_and_file_controls():
    source = (ROOT / "app" / "产品工作台.py").read_text(encoding="utf-8")

    assert 'st.title("AI Agent 产品研发工作台")' in source
    assert "st.file_uploader" in source
    assert "模型模式" in source
    assert "本地演示模式" in source
    assert "OpenAI-compatible 模型" in source
    assert "材料类型" in source
    assert "当前结果来自" in source


def test_supporting_streamlit_pages_have_chinese_titles():
    expected = {
        "1_知识库.py": "知识库",
        "2_Agent_评测.py": "Agent 评测",
        "3_项目报告.py": "项目报告",
    }
    for filename, title in expected.items():
        source = (ROOT / "app" / "pages" / filename).read_text(encoding="utf-8")
        assert title in source
