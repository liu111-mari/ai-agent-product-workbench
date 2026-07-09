from __future__ import annotations

import streamlit as st


st.set_page_config(page_title="项目报告", layout="wide")
st.title("项目报告")

st.subheader("当前已实现")
st.markdown(
    """
- 支持中文需求与多份产品材料输入。
- 使用统一 Schema 输出需求卡、置信度和来源证据。
- 区分本地演示模式与 OpenAI-compatible 真实模型。
- 生成产品、研发、测试任务及中文 PRD 草稿。
"""
)

st.subheader("后续建设")
st.markdown(
    """
- 混合 RAG、重排、引用和检索评测。
- 状态化 Agent、失败恢复和人工确认。
- Benchmark、自动评测和 Bad Case 回归。
"""
)

st.subheader("面试叙事")
st.markdown(
    """
项目重点不是生成一段流畅文本，而是把真实产品材料转为有来源、
可校验、可继续评测的结构化输入。阶段 A 先解决中文输入、模型透明度
和证据契约，再用后续阶段验证 RAG 与 Agent 的效果。
"""
)
