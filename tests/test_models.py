import pytest
from pydantic import ValidationError

from workbench.core.models import EvidenceSpan, RequirementInput, SourceDocument
from workbench.core.models import (
    Artifact,
    EvaluationScore,
    RequirementAnalysis,
    RetrievedDocument,
    TaskBreakdown,
    ToolCall,
)


def test_requirement_input_requires_title_and_content():
    item = RequirementInput(
        title="Checkout conversion feedback",
        source_type="user_feedback",
        content="Users say coupon errors are unclear during checkout.",
    )

    assert item.title == "Checkout conversion feedback"
    assert item.source_type == "user_feedback"
    assert "coupon" in item.content


def test_requirement_input_accepts_uploaded_documents_without_pasted_text():
    document = SourceDocument(
        filename="feedback.md",
        source_type="user_feedback",
        content="运营人员反馈需求整理耗时较长。",
    )

    item = RequirementInput(
        title="需求整理助手",
        source_type="user_feedback",
        content="",
        source_documents=[document],
    )

    assert item.source_documents[0].filename == "feedback.md"
    assert "运营人员" in item.combined_content


def test_requirement_input_rejects_empty_text_and_empty_documents():
    with pytest.raises(ValidationError):
        RequirementInput(
            title="空需求",
            source_type="user_feedback",
            content="",
        )


def test_requirement_analysis_contains_interview_relevant_fields():
    evidence = EvidenceSpan(
        field_name="user_role",
        source_name="用户直接输入",
        quote="buyer",
    )
    analysis = RequirementAnalysis(
        category="experience_optimization",
        user_role="buyer",
        scenario="checkout",
        pain_point="coupon error is unclear",
        expected_outcome="reduce failed coupon submissions",
        success_metric="coupon retry rate decreases",
        acceptance_criteria=["Show actionable coupon error message"],
        open_questions=["Which coupon error codes are most common?"],
        confidence=0.86,
        evidence_spans=[evidence],
        inference_notes=["Metric baseline needs confirmation."],
        analysis_mode="mock",
    )

    assert analysis.category == "experience_optimization"
    assert analysis.acceptance_criteria == ["Show actionable coupon error message"]
    assert analysis.confidence == 0.86
    assert analysis.analysis_mode == "mock"


def test_evaluation_score_rejects_score_outside_one_to_five():
    with pytest.raises(ValidationError):
        EvaluationScore(
            case_id="case-001",
            workflow_version="v1",
            requirement_understanding=6,
            retrieval_relevance=4,
            task_decomposition_quality=4,
            risk_identification=3,
            test_case_completeness=4,
            prd_usefulness=4,
            bad_case_labels=["weak_success_metric"],
            notes="Score outside range must fail.",
        )


def test_workflow_supporting_models_have_stable_shapes():
    retrieved = RetrievedDocument(
        document_id="doc-api-coupon",
        title="Coupon API",
        doc_type="api",
        snippet="POST /coupons/validate returns COUPON_EXPIRED.",
        score=0.82,
    )
    breakdown = TaskBreakdown(
        product_tasks=["Clarify coupon error copy"],
        engineering_tasks=["Map coupon error code to frontend message"],
        qa_tasks=["Test expired coupon copy"],
        risks=["Missing metric definition for coupon retry rate"],
    )
    artifact = Artifact(kind="prd_draft", title="Coupon Error PRD", content="## Goal")
    tool_call = ToolCall(
        tool_name="search_api_documents",
        input_summary="coupon error",
        output_summary="Coupon API found",
        status="success",
    )

    assert retrieved.score == 0.82
    assert "frontend" in breakdown.engineering_tasks[0]
    assert artifact.kind == "prd_draft"
    assert tool_call.status == "success"
