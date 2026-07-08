from workbench.core.analyzer import RequirementAnalyzer
from workbench.core.models import RequirementInput
from workbench.core.workflow import ProductWorkbenchWorkflow
from workbench.llm.providers import MockLLMProvider
from workbench.rag.retriever import LocalTfidfRetriever
from workbench.tools.catalog import WorkbenchTools


def test_workflow_generates_retrieval_tasks_artifacts_and_tool_calls():
    retriever = LocalTfidfRetriever(
        [
            {
                "document_id": "doc-prd-coupon",
                "title": "Coupon PRD",
                "doc_type": "prd",
                "content": "Coupon checkout error PRD with backend mapping risk.",
            },
            {
                "document_id": "doc-api-coupon",
                "title": "Coupon API",
                "doc_type": "api",
                "content": "POST /coupons/validate returns COUPON_EXPIRED.",
            },
            {
                "document_id": "doc-metric-coupon",
                "title": "Coupon Metric",
                "doc_type": "metric",
                "content": "Coupon retry rate measures repeated coupon submissions after error.",
            },
            {
                "document_id": "doc-postmortem-coupon",
                "title": "Coupon Postmortem",
                "doc_type": "postmortem",
                "content": "Expired coupon boundary case was missed in launch testing.",
            },
        ]
    )
    workflow = ProductWorkbenchWorkflow(
        analyzer=RequirementAnalyzer(MockLLMProvider()),
        tools=WorkbenchTools(retriever),
    )

    result = workflow.run(
        RequirementInput(
            title="Coupon checkout feedback",
            source_type="user_feedback",
            content="Buyers say expired coupon error messages are unclear during checkout.",
        )
    )

    assert result.analysis.category == "experience_optimization"
    assert len(result.retrieved_documents) >= 3
    assert result.task_breakdown.product_tasks
    assert result.task_breakdown.engineering_tasks
    assert result.task_breakdown.qa_tasks
    assert result.task_breakdown.risks
    assert {artifact.kind for artifact in result.artifacts} >= {"prd_draft", "test_cases", "weekly_summary"}
    assert {call.tool_name for call in result.tool_calls} >= {"search_api_documents", "generate_prd_draft"}
