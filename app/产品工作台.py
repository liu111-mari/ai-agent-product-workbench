from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from workbench.core.analyzer import RequirementAnalyzer
from workbench.core.models import RequirementInput
from workbench.core.workflow import ProductWorkbenchWorkflow
from workbench.exceptions import WorkbenchError
from workbench.ingestion import parse_document, validate_document_batch
from workbench.llm.providers import MockLLMProvider, OpenAICompatibleProvider
from workbench.rag.retriever import LocalTfidfRetriever
from workbench.tools.catalog import WorkbenchTools


ROOT = Path(__file__).resolve().parents[1]
SOURCE_TYPE_OPTIONS = {
    "用户反馈": "user_feedback",
    "PRD": "prd",
    "接口文档": "api_document",
    "事故复盘": "postmortem",
}
CATEGORY_LABELS = {
    "new_feature": "新功能",
    "experience_optimization": "体验优化",
    "bug_fix": "缺陷修复",
    "data_request": "数据需求",
    "operations_campaign": "运营活动",
    "risk_or_compliance": "风险与合规",
}
MODE_LABELS = {"mock": "本地演示模式", "llm": "真实 LLM"}


@st.cache_resource
def build_workflow(mode: str) -> ProductWorkbenchWorkflow:
    documents = json.loads(
        (ROOT / "data" / "seed" / "knowledge_documents.json").read_text(
            encoding="utf-8"
        )
    )
    provider = (
        MockLLMProvider()
        if mode == "mock"
        else OpenAICompatibleProvider()
    )
    return ProductWorkbenchWorkflow(
        analyzer=RequirementAnalyzer(provider),
        tools=WorkbenchTools(LocalTfidfRetriever(documents)),
    )


st.set_page_config(page_title="AI Agent 产品研发工作台", layout="wide")
st.title("AI Agent 产品研发工作台")

mode_label = st.segmented_control(
    "模型模式",
    ["本地演示模式", "OpenAI-compatible 模型"],
    default="本地演示模式",
)
mode = "mock" if mode_label == "本地演示模式" else "llm"
st.caption(
    "本地演示模式使用确定性规则，不代表真实模型效果。"
    if mode == "mock"
    else "真实模型模式读取 OPENAI_API_KEY、OPENAI_BASE_URL 和 OPENAI_MODEL。"
)

title = st.text_input("需求标题", value="产品需求与研发效能工作台")
content = st.text_area(
    "需求或用户反馈",
    value="运营人员希望上传需求文档和接口文档，自动整理风险并生成测试用例。",
    height=180,
)
uploaded_files = st.file_uploader(
    "上传产品材料",
    type=["txt", "md", "pdf", "docx"],
    accept_multiple_files=True,
)

source_documents = []
upload_error = None
try:
    for index, uploaded in enumerate(uploaded_files):
        label = st.selectbox(
            f"{uploaded.name} 材料类型",
            list(SOURCE_TYPE_OPTIONS),
            key=f"source-type-{index}-{uploaded.name}",
        )
        source_documents.append(
            parse_document(
                uploaded.name,
                uploaded.getvalue(),
                SOURCE_TYPE_OPTIONS[label],
            )
        )
    validate_document_batch(source_documents)
except WorkbenchError as exc:
    upload_error = str(exc)
    st.error(upload_error)

if source_documents:
    st.dataframe(
        [
            {
                "文件名": document.filename,
                "材料类型": next(
                    label
                    for label, value in SOURCE_TYPE_OPTIONS.items()
                    if value == document.source_type
                ),
                "字符数": len(document.content),
            }
            for document in source_documents
        ],
        use_container_width=True,
    )

run_clicked = st.button(
    "运行工作流",
    type="primary",
    disabled=upload_error is not None,
)
if run_clicked:
    try:
        workflow = build_workflow(mode)
        result = workflow.run(
            RequirementInput(
                title=title,
                source_type="user_feedback",
                content=content,
                source_documents=source_documents,
            )
        )
    except WorkbenchError as exc:
        st.error(str(exc))
    except ValueError as exc:
        st.error(f"输入校验失败：{exc}")
    else:
        st.session_state["latest_result"] = result.model_dump()

if "latest_result" in st.session_state:
    result = st.session_state["latest_result"]
    analysis = result["analysis"]
    st.info(f"当前结果来自：{MODE_LABELS[analysis['analysis_mode']]}")

    st.subheader("需求分析卡")
    st.write(
        {
            "需求类型": CATEGORY_LABELS[analysis["category"]],
            "用户角色": analysis["user_role"],
            "使用场景": analysis["scenario"],
            "用户痛点": analysis["pain_point"],
            "期望结果": analysis["expected_outcome"],
            "成功指标": analysis["success_metric"],
            "置信度": f"{analysis['confidence']:.0%}",
        }
    )
    st.subheader("来源证据")
    st.dataframe(analysis["evidence_spans"], use_container_width=True)

    st.subheader("任务拆解")
    product_col, engineering_col, qa_col = st.columns(3)
    with product_col:
        st.markdown("**产品任务**")
        for item in result["task_breakdown"]["product_tasks"]:
            st.write(f"- {item}")
    with engineering_col:
        st.markdown("**研发任务**")
        for item in result["task_breakdown"]["engineering_tasks"]:
            st.write(f"- {item}")
    with qa_col:
        st.markdown("**测试任务**")
        for item in result["task_breakdown"]["qa_tasks"]:
            st.write(f"- {item}")

    st.markdown("**风险**")
    for item in result["task_breakdown"]["risks"]:
        st.write(f"- {item}")

    st.subheader("检索证据")
    st.dataframe(
        [
            {
                "文档": item["title"],
                "类型": item["doc_type"],
                "片段": item["snippet"],
                "相关分": item["score"],
            }
            for item in result["retrieved_documents"]
        ],
        use_container_width=True,
    )

    st.subheader("工具调用")
    st.dataframe(
        [
            {
                "工具": item["tool_name"],
                "输入摘要": item["input_summary"],
                "输出摘要": item["output_summary"],
                "状态": "成功" if item["status"] == "success" else "失败",
            }
            for item in result["tool_calls"]
        ],
        use_container_width=True,
    )

    st.subheader("生成产物")
    for artifact in result["artifacts"]:
        with st.expander(
            artifact["title"],
            expanded=artifact["kind"] == "prd_draft",
        ):
            st.markdown(artifact["content"])
