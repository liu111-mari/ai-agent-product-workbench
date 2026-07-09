from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, model_validator


RequirementCategory = Literal[
    "new_feature",
    "experience_optimization",
    "bug_fix",
    "data_request",
    "operations_campaign",
    "risk_or_compliance",
]

DocumentType = Literal["prd", "api", "metric", "postmortem", "faq"]
ArtifactKind = Literal["prd_draft", "task_list", "test_cases", "weekly_summary", "risk_checklist"]
ToolStatus = Literal["success", "failure"]
SourceType = Literal["user_feedback", "prd", "api_document", "postmortem"]
AnalysisMode = Literal["mock", "llm"]


class SourceDocument(BaseModel):
    document_id: str = Field(default_factory=lambda: f"src-{uuid.uuid4().hex[:8]}")
    filename: str = Field(min_length=1)
    source_type: SourceType
    content: str = Field(min_length=1)


class EvidenceSpan(BaseModel):
    field_name: str = Field(min_length=1)
    source_name: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    location: str | None = None


class RequirementInput(BaseModel):
    title: str = Field(min_length=1)
    source_type: str = Field(min_length=1)
    content: str = ""
    source_documents: list[SourceDocument] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_content_or_documents(self) -> "RequirementInput":
        if not self.content.strip() and not self.source_documents:
            raise ValueError("需求正文和上传材料不能同时为空")
        return self

    @property
    def combined_content(self) -> str:
        parts = []
        if self.content.strip():
            parts.append(f"[来源: 用户直接输入]\n{self.content.strip()}")
        parts.extend(
            f"[来源: {document.filename}]\n{document.content.strip()}"
            for document in self.source_documents
        )
        return "\n\n".join(parts)


class RequirementAnalysis(BaseModel):
    category: RequirementCategory
    user_role: str
    scenario: str
    pain_point: str
    expected_outcome: str
    success_metric: str
    acceptance_criteria: list[str]
    open_questions: list[str]
    confidence: float = Field(ge=0, le=1)
    evidence_spans: list[EvidenceSpan]
    inference_notes: list[str]
    analysis_mode: AnalysisMode


class RetrievedDocument(BaseModel):
    document_id: str
    title: str
    doc_type: DocumentType
    snippet: str
    score: float = Field(ge=0)


class TaskBreakdown(BaseModel):
    product_tasks: list[str]
    engineering_tasks: list[str]
    qa_tasks: list[str]
    risks: list[str]


class Artifact(BaseModel):
    kind: ArtifactKind
    title: str
    content: str


class ToolCall(BaseModel):
    tool_name: str
    input_summary: str
    output_summary: str
    status: ToolStatus
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class WorkflowResult(BaseModel):
    requirement: RequirementInput
    analysis: RequirementAnalysis
    retrieved_documents: list[RetrievedDocument]
    task_breakdown: TaskBreakdown
    artifacts: list[Artifact]
    tool_calls: list[ToolCall]
    workflow_version: str = "v1"


class EvaluationScore(BaseModel):
    case_id: str
    workflow_version: str
    requirement_understanding: int = Field(ge=1, le=5)
    retrieval_relevance: int = Field(ge=1, le=5)
    task_decomposition_quality: int = Field(ge=1, le=5)
    risk_identification: int = Field(ge=1, le=5)
    test_case_completeness: int = Field(ge=1, le=5)
    prd_usefulness: int = Field(ge=1, le=5)
    bad_case_labels: list[str]
    notes: str

    @property
    def average_score(self) -> float:
        values = [
            self.requirement_understanding,
            self.retrieval_relevance,
            self.task_decomposition_quality,
            self.risk_identification,
            self.test_case_completeness,
            self.prd_usefulness,
        ]
        return round(sum(values) / len(values), 2)
