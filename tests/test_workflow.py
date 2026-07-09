from workbench.core.analyzer import RequirementAnalyzer
from workbench.core.models import RequirementInput, SourceDocument
from workbench.core.workflow import ProductWorkbenchWorkflow
from workbench.llm.providers import MockLLMProvider
from workbench.rag.retriever import LocalTfidfRetriever
from workbench.tools.catalog import WorkbenchTools


def _build_chinese_workflow() -> ProductWorkbenchWorkflow:
    retriever = LocalTfidfRetriever(
        [
            {
                "document_id": "doc-prd-requirement",
                "title": "需求整理 PRD",
                "doc_type": "prd",
                "content": "需求整理流程需要记录角色、场景、痛点和验收条件。",
            },
            {
                "document_id": "doc-api-requirement",
                "title": "需求创建接口",
                "doc_type": "api",
                "content": "POST /requirements 返回 INVALID_SOURCE。",
            },
            {
                "document_id": "doc-metric-efficiency",
                "title": "需求整理指标",
                "doc_type": "metric",
                "content": "需求整理平均耗时用于衡量工作台效率。",
            },
            {
                "document_id": "doc-postmortem-evidence",
                "title": "接口幻觉复盘",
                "doc_type": "postmortem",
                "content": "历史版本未绑定接口证据，生成了不存在的错误码。",
            },
        ]
    )
    return ProductWorkbenchWorkflow(
        analyzer=RequirementAnalyzer(MockLLMProvider()),
        tools=WorkbenchTools(retriever),
    )


def test_workflow_generates_retrieval_tasks_artifacts_and_tool_calls():
    result = _build_chinese_workflow().run(
        RequirementInput(
            title="需求材料整理",
            source_type="user_feedback",
            content="运营人员希望自动整理需求和测试用例。",
        )
    )

    assert result.analysis.category == "new_feature"
    assert len(result.retrieved_documents) >= 3
    assert result.task_breakdown.product_tasks
    assert result.task_breakdown.engineering_tasks
    assert result.task_breakdown.qa_tasks
    assert result.task_breakdown.risks
    assert {artifact.kind for artifact in result.artifacts} >= {
        "prd_draft",
        "test_cases",
        "weekly_summary",
    }
    assert {call.tool_name for call in result.tool_calls} >= {
        "search_api_documents",
        "generate_prd_draft",
    }


def test_workflow_uses_uploaded_api_document_for_query_and_risk():
    requirement = RequirementInput(
        title="需求材料整理",
        source_type="user_feedback",
        content="运营人员希望自动整理需求和测试用例。",
        source_documents=[
            SourceDocument(
                filename="api.md",
                source_type="api_document",
                content="POST /requirements 返回 INVALID_SOURCE。",
            )
        ],
    )

    result = _build_chinese_workflow().run(requirement)

    assert result.analysis.user_role == "运营人员"
    assert any("接口" in risk for risk in result.task_breakdown.risks)
    assert all(
        any("\u4e00" <= char <= "\u9fff" for char in task)
        for task in result.task_breakdown.product_tasks
    )
    assert all(
        any("\u4e00" <= char <= "\u9fff" for char in artifact.content)
        for artifact in result.artifacts
    )
