from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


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


class RequirementInput(BaseModel):
    title: str = Field(min_length=1)
    source_type: str = Field(min_length=1)
    content: str = Field(min_length=1)


class RequirementAnalysis(BaseModel):
    category: RequirementCategory
    user_role: str
    scenario: str
    pain_point: str
    expected_outcome: str
    success_metric: str
    acceptance_criteria: list[str]
    open_questions: list[str]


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
