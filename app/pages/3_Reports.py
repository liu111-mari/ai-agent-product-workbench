from __future__ import annotations

import streamlit as st


st.set_page_config(page_title="Reports", layout="wide")
st.title("Reports")

st.subheader("Resume Bullets")
st.markdown(
    """
- Built a Python and Streamlit AI Agent workbench for product-to-engineering collaboration, covering requirement understanding, RAG evidence, task planning, tool-call traces, PRD drafts, test cases, and evaluation.
- Designed evaluation dimensions for requirement understanding, retrieval relevance, task decomposition, risk identification, test-case completeness, and PRD usefulness, with bad-case labels for workflow iteration.
"""
)

st.subheader("Interview Narrative")
st.markdown(
    """
The project is not a generic chatbot. It decomposes a real product workflow into router, retriever, planner, writer, and evaluator stages, then exposes traces so the output can be inspected and improved.
"""
)
