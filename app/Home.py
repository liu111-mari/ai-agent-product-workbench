from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from workbench.core.analyzer import RequirementAnalyzer
from workbench.core.models import RequirementInput
from workbench.core.workflow import ProductWorkbenchWorkflow
from workbench.llm.providers import MockLLMProvider
from workbench.rag.retriever import LocalTfidfRetriever
from workbench.tools.catalog import WorkbenchTools


ROOT = Path(__file__).resolve().parents[1]


@st.cache_resource
def build_workflow() -> ProductWorkbenchWorkflow:
    documents = json.loads((ROOT / "data" / "seed" / "knowledge_documents.json").read_text(encoding="utf-8"))
    retriever = LocalTfidfRetriever(documents)
    return ProductWorkbenchWorkflow(
        analyzer=RequirementAnalyzer(MockLLMProvider()),
        tools=WorkbenchTools(retriever),
    )


st.set_page_config(page_title="AI Agent Product Workbench", layout="wide")
st.title("AI Agent Product Workbench")

example = "Buyers say expired coupon error messages are unclear during checkout, causing repeated coupon submissions and support tickets."
title = st.text_input("Requirement title", value="Coupon checkout feedback")
content = st.text_area("Requirement or user feedback", value=example, height=180)

if st.button("Run workflow", type="primary"):
    workflow = build_workflow()
    result = workflow.run(RequirementInput(title=title, source_type="user_feedback", content=content))
    st.session_state["latest_result"] = result.model_dump()

if "latest_result" in st.session_state:
    result = st.session_state["latest_result"]
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Requirement Card")
        st.json(result["analysis"])
        st.subheader("Task Breakdown")
        st.json(result["task_breakdown"])
    with right:
        st.subheader("Retrieved Evidence")
        st.dataframe(result["retrieved_documents"], use_container_width=True)
        st.subheader("Tool Calls")
        st.dataframe(result["tool_calls"], use_container_width=True)
    st.subheader("Generated Artifacts")
    for artifact in result["artifacts"]:
        with st.expander(artifact["title"], expanded=artifact["kind"] == "prd_draft"):
            st.markdown(artifact["content"])
