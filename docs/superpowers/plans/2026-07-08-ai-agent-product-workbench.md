# AI Agent Product Workbench Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local Streamlit AI Agent Product Workbench that turns product feedback or requirement drafts into structured analysis, RAG evidence, tool traces, tasks, risks, test cases, PRD drafts, weekly summaries, and evaluation records.

**Architecture:** The MVP uses small Python modules with explicit boundaries: domain models, SQLite repositories, deterministic LLM adapter, local TF-IDF retrieval, tool functions, workflow orchestration, evaluation, and Streamlit pages. The first version avoids heavy agent frameworks so the workflow remains observable, testable, and easy to explain in interviews.

**Tech Stack:** Python 3.11+, Streamlit, SQLite, pytest, pydantic, scikit-learn TF-IDF retrieval, optional OpenAI-compatible HTTP provider through environment variables.

---

## File Structure

- Create: `pyproject.toml` - package metadata, dependencies, pytest config.
- Create: `.gitignore` - Python, local database, environment, and Streamlit cache ignores.
- Create: `README.md` - setup, demo flow, architecture, evaluation method, resume usage.
- Create: `app/Home.py` - Streamlit entry page for the workbench.
- Create: `app/pages/1_Knowledge_Base.py` - seeded documents and retrieval inspection.
- Create: `app/pages/2_Evaluation.py` - scoring and bad-case entry.
- Create: `app/pages/3_Reports.py` - generated artifacts and interview narrative.
- Create: `src/workbench/__init__.py` - package marker.
- Create: `src/workbench/core/models.py` - pydantic domain models.
- Create: `src/workbench/core/analyzer.py` - requirement classification and extraction.
- Create: `src/workbench/core/workflow.py` - router, retriever, planner, writer orchestration.
- Create: `src/workbench/llm/providers.py` - provider protocol, mock provider, OpenAI-compatible provider.
- Create: `src/workbench/rag/retriever.py` - local TF-IDF retriever.
- Create: `src/workbench/storage/database.py` - SQLite schema and connection helpers.
- Create: `src/workbench/storage/repositories.py` - requirement, document, workflow, artifact, tool-call, and evaluation repositories.
- Create: `src/workbench/tools/catalog.py` - callable tool functions.
- Create: `src/workbench/evaluation/scoring.py` - score validation, labels, and report aggregation.
- Create: `scripts/seed_data.py` - loads realistic seed documents and evaluation cases.
- Create: `data/seed/knowledge_documents.json` - historical PRD, API, metric, postmortem, FAQ examples.
- Create: `data/seed/evaluation_cases.json` - evaluation case examples.
- Create: `docs/prd.md` - concise product PRD for resume storytelling.
- Create: `docs/evaluation_report.md` - static explanation of evaluation dimensions and bad-case taxonomy.
- Create: `docs/resume_and_interview.md` - resume bullets and interview script.
- Create: `tests/test_models.py`
- Create: `tests/test_analyzer.py`
- Create: `tests/test_retriever.py`
- Create: `tests/test_storage.py`
- Create: `tests/test_tools.py`
- Create: `tests/test_workflow.py`
- Create: `tests/test_evaluation.py`

## Task 1: Project Skeleton and Test Harness

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/workbench/__init__.py`
- Create: `tests/test_models.py`

- [ ] **Step 1: Write the failing package smoke test**

```python
# tests/test_models.py
from workbench.core.models import RequirementInput


def test_requirement_input_requires_title_and_content():
    item = RequirementInput(
        title="Checkout conversion feedback",
        source_type="user_feedback",
        content="Users say coupon errors are unclear during checkout.",
    )

    assert item.title == "Checkout conversion feedback"
    assert item.source_type == "user_feedback"
    assert "coupon" in item.content
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_models.py::test_requirement_input_requires_title_and_content -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'workbench'`.

- [ ] **Step 3: Add package config and package marker**

```toml
# pyproject.toml
[project]
name = "ai-agent-product-workbench"
version = "0.1.0"
description = "AI Agent workbench for product requirements, RAG, tool traces, and evaluation."
requires-python = ">=3.11"
dependencies = [
  "pydantic>=2.8",
  "streamlit>=1.36",
  "scikit-learn>=1.5",
  "pandas>=2.2",
  "requests>=2.32",
]

[project.optional-dependencies]
dev = [
  "pytest>=8.2",
]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
```

```text
# .gitignore
.venv/
__pycache__/
*.pyc
.pytest_cache/
.streamlit/
data/*.db
data/vector_store/
.env
```

```python
# src/workbench/__init__.py
__all__ = ["__version__"]

__version__ = "0.1.0"
```

- [ ] **Step 4: Run test to verify the failure moves to the missing model**

Run: `pytest tests/test_models.py::test_requirement_input_requires_title_and_content -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'workbench.core'`.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml .gitignore src/workbench/__init__.py tests/test_models.py
git commit -m "chore: initialize python project"
```

## Task 2: Domain Models

**Files:**
- Create: `src/workbench/core/models.py`
- Modify: `tests/test_models.py`

- [ ] **Step 1: Extend failing model tests**

```python
# tests/test_models.py
import pytest
from pydantic import ValidationError

from workbench.core.models import (
    Artifact,
    EvaluationScore,
    RequirementAnalysis,
    RequirementInput,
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


def test_requirement_analysis_contains_interview_relevant_fields():
    analysis = RequirementAnalysis(
        category="experience_optimization",
        user_role="buyer",
        scenario="checkout",
        pain_point="coupon error is unclear",
        expected_outcome="reduce failed coupon submissions",
        success_metric="coupon retry rate decreases",
        acceptance_criteria=["Show actionable coupon error message"],
        open_questions=["Which coupon error codes are most common?"],
    )

    assert analysis.category == "experience_optimization"
    assert analysis.acceptance_criteria == ["Show actionable coupon error message"]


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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_models.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'workbench.core'`.

- [ ] **Step 3: Implement domain models**

```python
# src/workbench/core/models.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_models.py -v`

Expected: PASS for 4 tests.

- [ ] **Step 5: Commit**

```bash
git add src/workbench/core/models.py tests/test_models.py
git commit -m "feat: add workbench domain models"
```

## Task 3: Requirement Analyzer and Mock LLM Provider

**Files:**
- Create: `src/workbench/llm/providers.py`
- Create: `src/workbench/core/analyzer.py`
- Create: `tests/test_analyzer.py`

- [ ] **Step 1: Write failing analyzer tests**

```python
# tests/test_analyzer.py
from workbench.core.analyzer import RequirementAnalyzer
from workbench.core.models import RequirementInput
from workbench.llm.providers import MockLLMProvider


def test_analyzer_classifies_bug_fix_from_error_feedback():
    analyzer = RequirementAnalyzer(MockLLMProvider())
    requirement = RequirementInput(
        title="Checkout coupon error",
        source_type="user_feedback",
        content="Many buyers report that expired coupon error messages are unclear at checkout.",
    )

    analysis = analyzer.analyze(requirement)

    assert analysis.category == "experience_optimization"
    assert analysis.user_role == "buyer"
    assert analysis.scenario == "checkout"
    assert "coupon" in analysis.pain_point
    assert analysis.acceptance_criteria


def test_analyzer_classifies_metric_request():
    analyzer = RequirementAnalyzer(MockLLMProvider())
    requirement = RequirementInput(
        title="Need dashboard metric",
        source_type="requirement",
        content="Operations team needs daily conversion rate by traffic source for campaign review.",
    )

    analysis = analyzer.analyze(requirement)

    assert analysis.category == "data_request"
    assert "conversion" in analysis.success_metric
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_analyzer.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'workbench.core.analyzer'`.

- [ ] **Step 3: Implement provider and analyzer**

```python
# src/workbench/llm/providers.py
from __future__ import annotations

import os
from typing import Protocol

import requests


class LLMProvider(Protocol):
    def complete(self, prompt: str) -> str:
        """Return model text for a prompt."""


class MockLLMProvider:
    def complete(self, prompt: str) -> str:
        lower = prompt.lower()
        if "conversion" in lower or "dashboard" in lower or "metric" in lower:
            return "data_request"
        if "permission" in lower or "compliance" in lower or "risk" in lower:
            return "risk_or_compliance"
        if "campaign" in lower or "operation" in lower:
            return "operations_campaign"
        if "bug" in lower or "crash" in lower:
            return "bug_fix"
        if "optimize" in lower or "unclear" in lower or "slow" in lower:
            return "experience_optimization"
        return "new_feature"


class OpenAICompatibleProvider:
    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.model = model
        self.api_key = os.getenv("OPENAI_API_KEY", "")
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    def complete(self, prompt: str) -> str:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAICompatibleProvider.")
        response = requests.post(
            f"{self.base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
            },
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        return payload["choices"][0]["message"]["content"]
```

```python
# src/workbench/core/analyzer.py
from __future__ import annotations

from workbench.core.models import RequirementAnalysis, RequirementInput
from workbench.llm.providers import LLMProvider


class RequirementAnalyzer:
    def __init__(self, llm_provider: LLMProvider) -> None:
        self.llm_provider = llm_provider

    def analyze(self, requirement: RequirementInput) -> RequirementAnalysis:
        category = self.llm_provider.complete(
            f"Classify requirement category for: {requirement.title}\n{requirement.content}"
        ).strip()
        text = requirement.content.lower()
        user_role = self._extract_user_role(text)
        scenario = self._extract_scenario(text)
        metric = self._extract_metric(text)
        pain_point = self._extract_pain_point(requirement.content)
        return RequirementAnalysis(
            category=category,
            user_role=user_role,
            scenario=scenario,
            pain_point=pain_point,
            expected_outcome=f"Improve {scenario} experience for {user_role}.",
            success_metric=metric,
            acceptance_criteria=[
                f"{user_role.title()} can complete the {scenario} flow with clear feedback.",
                "Generated tasks include product, engineering, QA, and risk review items.",
            ],
            open_questions=[
                "Which user segment is most affected?",
                "What baseline metric should be used before launch?",
            ],
        )

    def _extract_user_role(self, text: str) -> str:
        if "seller" in text or "merchant" in text:
            return "seller"
        if "operation" in text or "ops" in text:
            return "operations"
        if "qa" in text or "tester" in text:
            return "qa engineer"
        return "buyer"

    def _extract_scenario(self, text: str) -> str:
        if "checkout" in text or "coupon" in text:
            return "checkout"
        if "campaign" in text:
            return "campaign review"
        if "dashboard" in text or "metric" in text:
            return "analytics dashboard"
        if "permission" in text:
            return "permission management"
        return "product workflow"

    def _extract_metric(self, text: str) -> str:
        if "conversion" in text:
            return "conversion rate by traffic source"
        if "coupon" in text:
            return "coupon retry rate decreases"
        if "permission" in text:
            return "permission error rate decreases"
        return "task completion rate improves"

    def _extract_pain_point(self, content: str) -> str:
        clean = " ".join(content.strip().split())
        return clean[:160]
```

- [ ] **Step 4: Run analyzer tests**

Run: `pytest tests/test_analyzer.py -v`

Expected: PASS for 2 tests.

- [ ] **Step 5: Commit**

```bash
git add src/workbench/llm/providers.py src/workbench/core/analyzer.py tests/test_analyzer.py
git commit -m "feat: add requirement analyzer"
```

## Task 4: Seed Data and Local Retrieval

**Files:**
- Create: `data/seed/knowledge_documents.json`
- Create: `src/workbench/rag/retriever.py`
- Create: `tests/test_retriever.py`

- [ ] **Step 1: Write failing retrieval test**

```python
# tests/test_retriever.py
from workbench.rag.retriever import LocalTfidfRetriever


def test_retriever_returns_coupon_api_for_checkout_coupon_query():
    documents = [
        {
            "document_id": "doc-api-coupon",
            "title": "Coupon Validation API",
            "doc_type": "api",
            "content": "POST /coupons/validate returns COUPON_EXPIRED and COUPON_LIMIT_REACHED for checkout coupon validation.",
        },
        {
            "document_id": "doc-metric-search",
            "title": "Search Conversion Metrics",
            "doc_type": "metric",
            "content": "Search result click-through rate and search conversion are tracked by query.",
        },
    ]
    retriever = LocalTfidfRetriever(documents)

    results = retriever.search("checkout coupon error", top_k=1)

    assert results[0].document_id == "doc-api-coupon"
    assert results[0].doc_type == "api"
    assert results[0].score > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_retriever.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'workbench.rag'`.

- [ ] **Step 3: Add seed documents and retriever**

```json
[
  {
    "document_id": "doc-prd-coupon-v1",
    "title": "Coupon Error Copy Optimization PRD",
    "doc_type": "prd",
    "content": "Previous checkout PRD improved expired coupon and limit reached copy. Key risk was inconsistent backend error code mapping."
  },
  {
    "document_id": "doc-api-coupon",
    "title": "Coupon Validation API",
    "doc_type": "api",
    "content": "POST /coupons/validate returns COUPON_EXPIRED, COUPON_LIMIT_REACHED, and COUPON_NOT_ELIGIBLE during checkout coupon validation."
  },
  {
    "document_id": "doc-metric-conversion",
    "title": "Checkout Conversion Metric",
    "doc_type": "metric",
    "content": "Checkout conversion rate equals paid orders divided by checkout page visits. Coupon retry rate measures repeated coupon submissions after an error."
  },
  {
    "document_id": "doc-postmortem-coupon",
    "title": "Coupon Launch Postmortem",
    "doc_type": "postmortem",
    "content": "A prior coupon launch missed boundary tests for expired coupons and new-user-only coupons, causing support tickets to increase."
  },
  {
    "document_id": "doc-faq-agent-eval",
    "title": "Agent Evaluation FAQ",
    "doc_type": "faq",
    "content": "Agent outputs are scored by requirement understanding, retrieval relevance, task decomposition, risk identification, test-case completeness, and PRD usefulness."
  }
]
```

```python
# src/workbench/rag/retriever.py
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from workbench.core.models import RetrievedDocument


class LocalTfidfRetriever:
    def __init__(self, documents: list[dict[str, str]]) -> None:
        self.documents = documents
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([doc["content"] for doc in documents])

    def search(self, query: str, top_k: int = 3, doc_type: str | None = None) -> list[RetrievedDocument]:
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix).flatten()
        ranked_indexes = scores.argsort()[::-1]
        results: list[RetrievedDocument] = []
        for index in ranked_indexes:
            doc = self.documents[int(index)]
            if doc_type is not None and doc["doc_type"] != doc_type:
                continue
            if scores[index] <= 0:
                continue
            results.append(
                RetrievedDocument(
                    document_id=doc["document_id"],
                    title=doc["title"],
                    doc_type=doc["doc_type"],
                    snippet=doc["content"][:240],
                    score=round(float(scores[index]), 4),
                )
            )
            if len(results) >= top_k:
                break
        return results
```

- [ ] **Step 4: Run retrieval test**

Run: `pytest tests/test_retriever.py -v`

Expected: PASS for 1 test.

- [ ] **Step 5: Commit**

```bash
git add data/seed/knowledge_documents.json src/workbench/rag/retriever.py tests/test_retriever.py
git commit -m "feat: add local rag retrieval"
```

## Task 5: SQLite Storage and Seed Script

**Files:**
- Create: `src/workbench/storage/database.py`
- Create: `src/workbench/storage/repositories.py`
- Create: `scripts/seed_data.py`
- Create: `data/seed/evaluation_cases.json`
- Create: `tests/test_storage.py`

- [ ] **Step 1: Write failing storage test**

```python
# tests/test_storage.py
from pathlib import Path

from workbench.core.models import RequirementInput, ToolCall
from workbench.storage.database import initialize_database
from workbench.storage.repositories import WorkbenchRepository


def test_repository_persists_requirement_and_tool_call(tmp_path: Path):
    db_path = tmp_path / "workbench.db"
    initialize_database(db_path)
    repo = WorkbenchRepository(db_path)

    requirement_id = repo.save_requirement(
        RequirementInput(
            title="Coupon issue",
            source_type="user_feedback",
            content="Checkout coupon expired copy is unclear.",
        )
    )
    repo.save_tool_call(
        workflow_run_id="run-001",
        tool_call=ToolCall(
            tool_name="search_api_documents",
            input_summary="coupon",
            output_summary="Coupon Validation API",
            status="success",
        ),
    )

    assert requirement_id.startswith("req-")
    assert repo.list_requirements()[0]["title"] == "Coupon issue"
    assert repo.list_tool_calls("run-001")[0]["tool_name"] == "search_api_documents"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_storage.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'workbench.storage'`.

- [ ] **Step 3: Implement database schema and repository**

```python
# src/workbench/storage/database.py
from __future__ import annotations

import sqlite3
from pathlib import Path


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database(db_path: str | Path) -> None:
    with connect(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS requirements (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                source_type TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS knowledge_documents (
                document_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                content TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS workflow_runs (
                id TEXT PRIMARY KEY,
                requirement_id TEXT NOT NULL,
                workflow_version TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS tool_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workflow_run_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                input_summary TEXT NOT NULL,
                output_summary TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS generated_artifacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workflow_run_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS evaluation_cases (
                case_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                input_text TEXT NOT NULL,
                expected_focus TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS evaluation_scores (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id TEXT NOT NULL,
                workflow_version TEXT NOT NULL,
                requirement_understanding INTEGER NOT NULL,
                retrieval_relevance INTEGER NOT NULL,
                task_decomposition_quality INTEGER NOT NULL,
                risk_identification INTEGER NOT NULL,
                test_case_completeness INTEGER NOT NULL,
                prd_usefulness INTEGER NOT NULL,
                bad_case_labels TEXT NOT NULL,
                notes TEXT NOT NULL
            );
            """
        )
```

```python
# src/workbench/storage/repositories.py
from __future__ import annotations

import json
import uuid
from pathlib import Path

from workbench.core.models import Artifact, EvaluationScore, RequirementInput, ToolCall
from workbench.storage.database import connect


class WorkbenchRepository:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = db_path

    def save_requirement(self, requirement: RequirementInput) -> str:
        requirement_id = f"req-{uuid.uuid4().hex[:8]}"
        with connect(self.db_path) as connection:
            connection.execute(
                "INSERT INTO requirements (id, title, source_type, content) VALUES (?, ?, ?, ?)",
                (requirement_id, requirement.title, requirement.source_type, requirement.content),
            )
        return requirement_id

    def list_requirements(self) -> list[dict[str, str]]:
        with connect(self.db_path) as connection:
            rows = connection.execute("SELECT * FROM requirements ORDER BY created_at DESC").fetchall()
        return [dict(row) for row in rows]

    def save_tool_call(self, workflow_run_id: str, tool_call: ToolCall) -> None:
        with connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO tool_calls
                (workflow_run_id, tool_name, input_summary, output_summary, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    workflow_run_id,
                    tool_call.tool_name,
                    tool_call.input_summary,
                    tool_call.output_summary,
                    tool_call.status,
                    tool_call.created_at.isoformat(),
                ),
            )

    def list_tool_calls(self, workflow_run_id: str) -> list[dict[str, str]]:
        with connect(self.db_path) as connection:
            rows = connection.execute(
                "SELECT * FROM tool_calls WHERE workflow_run_id = ? ORDER BY id",
                (workflow_run_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_artifact(self, workflow_run_id: str, artifact: Artifact) -> None:
        with connect(self.db_path) as connection:
            connection.execute(
                "INSERT INTO generated_artifacts (workflow_run_id, kind, title, content) VALUES (?, ?, ?, ?)",
                (workflow_run_id, artifact.kind, artifact.title, artifact.content),
            )

    def save_evaluation_score(self, score: EvaluationScore) -> None:
        with connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO evaluation_scores
                (case_id, workflow_version, requirement_understanding, retrieval_relevance,
                 task_decomposition_quality, risk_identification, test_case_completeness,
                 prd_usefulness, bad_case_labels, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    score.case_id,
                    score.workflow_version,
                    score.requirement_understanding,
                    score.retrieval_relevance,
                    score.task_decomposition_quality,
                    score.risk_identification,
                    score.test_case_completeness,
                    score.prd_usefulness,
                    json.dumps(score.bad_case_labels),
                    score.notes,
                ),
            )
```

```json
[
  {
    "case_id": "case-001",
    "title": "Coupon error copy",
    "input_text": "Buyers say expired coupon error copy is unclear during checkout.",
    "expected_focus": "Classify as experience optimization, retrieve coupon API, identify boundary tests."
  },
  {
    "case_id": "case-002",
    "title": "Campaign conversion dashboard",
    "input_text": "Operations needs daily conversion rate by traffic source for campaign review.",
    "expected_focus": "Classify as data request, retrieve metric definition, flag data口径 risk."
  }
]
```

```python
# scripts/seed_data.py
from __future__ import annotations

import json
from pathlib import Path

from workbench.storage.database import connect, initialize_database


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "workbench.db"


def load_json(path: Path) -> list[dict[str, str]]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    initialize_database(DB_PATH)
    documents = load_json(ROOT / "data" / "seed" / "knowledge_documents.json")
    cases = load_json(ROOT / "data" / "seed" / "evaluation_cases.json")
    with connect(DB_PATH) as connection:
        connection.executemany(
            """
            INSERT OR REPLACE INTO knowledge_documents (document_id, title, doc_type, content)
            VALUES (:document_id, :title, :doc_type, :content)
            """,
            documents,
        )
        connection.executemany(
            """
            INSERT OR REPLACE INTO evaluation_cases (case_id, title, input_text, expected_focus)
            VALUES (:case_id, :title, :input_text, :expected_focus)
            """,
            cases,
        )
    print(f"Seeded {len(documents)} documents and {len(cases)} evaluation cases into {DB_PATH}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run storage test**

Run: `pytest tests/test_storage.py -v`

Expected: PASS for 1 test.

- [ ] **Step 5: Run seed script**

Run: `python scripts/seed_data.py`

Expected: output includes `Seeded 5 documents and 2 evaluation cases`.

- [ ] **Step 6: Commit**

```bash
git add src/workbench/storage/database.py src/workbench/storage/repositories.py scripts/seed_data.py data/seed/evaluation_cases.json tests/test_storage.py
git commit -m "feat: add sqlite storage and seed data"
```

## Task 6: Tool Catalog and Tool-Call Logging

**Files:**
- Create: `src/workbench/tools/catalog.py`
- Create: `tests/test_tools.py`

- [ ] **Step 1: Write failing tool tests**

```python
# tests/test_tools.py
from workbench.rag.retriever import LocalTfidfRetriever
from workbench.tools.catalog import WorkbenchTools


def test_tools_search_api_documents_and_return_logged_call():
    retriever = LocalTfidfRetriever(
        [
            {
                "document_id": "doc-api-coupon",
                "title": "Coupon API",
                "doc_type": "api",
                "content": "POST /coupons/validate returns coupon validation errors.",
            }
        ]
    )
    tools = WorkbenchTools(retriever)

    results, call = tools.search_api_documents("coupon validation")

    assert results[0].document_id == "doc-api-coupon"
    assert call.tool_name == "search_api_documents"
    assert call.status == "success"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tools.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'workbench.tools'`.

- [ ] **Step 3: Implement tools**

```python
# src/workbench/tools/catalog.py
from __future__ import annotations

from workbench.core.models import Artifact, RetrievedDocument, ToolCall
from workbench.rag.retriever import LocalTfidfRetriever


class WorkbenchTools:
    def __init__(self, retriever: LocalTfidfRetriever) -> None:
        self.retriever = retriever

    def search_historical_requirements(self, query: str) -> tuple[list[RetrievedDocument], ToolCall]:
        return self._search(query, "prd", "search_historical_requirements")

    def search_api_documents(self, query: str) -> tuple[list[RetrievedDocument], ToolCall]:
        return self._search(query, "api", "search_api_documents")

    def search_metric_definitions(self, query: str) -> tuple[list[RetrievedDocument], ToolCall]:
        return self._search(query, "metric", "search_metric_definitions")

    def search_postmortems(self, query: str) -> tuple[list[RetrievedDocument], ToolCall]:
        return self._search(query, "postmortem", "search_postmortems")

    def generate_test_cases(self, scenario: str, risks: list[str]) -> tuple[Artifact, ToolCall]:
        risk_lines = "\n".join(f"- Verify {risk.lower()}." for risk in risks)
        content = f"## Test Cases for {scenario}\n- Happy path for {scenario}.\n- Empty or invalid input.\n{risk_lines}"
        artifact = Artifact(kind="test_cases", title=f"{scenario.title()} Test Cases", content=content)
        return artifact, ToolCall(
            tool_name="generate_test_cases",
            input_summary=scenario,
            output_summary=artifact.title,
            status="success",
        )

    def generate_prd_draft(self, title: str, scenario: str, metric: str) -> tuple[Artifact, ToolCall]:
        content = f"# {title}\n\n## Scenario\n{scenario}\n\n## Success Metric\n{metric}\n\n## Acceptance\n- Product, engineering, and QA tasks are reviewed."
        artifact = Artifact(kind="prd_draft", title=f"{title} PRD Draft", content=content)
        return artifact, ToolCall(
            tool_name="generate_prd_draft",
            input_summary=title,
            output_summary=artifact.title,
            status="success",
        )

    def generate_weekly_summary(self, title: str, risks: list[str]) -> tuple[Artifact, ToolCall]:
        content = f"## Weekly Summary\n- Requirement: {title}\n- Main risks: {', '.join(risks) if risks else 'No critical risk found'}"
        artifact = Artifact(kind="weekly_summary", title=f"{title} Weekly Summary", content=content)
        return artifact, ToolCall(
            tool_name="generate_weekly_summary",
            input_summary=title,
            output_summary=artifact.title,
            status="success",
        )

    def _search(self, query: str, doc_type: str, tool_name: str) -> tuple[list[RetrievedDocument], ToolCall]:
        results = self.retriever.search(query, top_k=3, doc_type=doc_type)
        return results, ToolCall(
            tool_name=tool_name,
            input_summary=query[:120],
            output_summary=f"{len(results)} {doc_type} documents found",
            status="success",
        )
```

- [ ] **Step 4: Run tool tests**

Run: `pytest tests/test_tools.py -v`

Expected: PASS for 1 test.

- [ ] **Step 5: Commit**

```bash
git add src/workbench/tools/catalog.py tests/test_tools.py
git commit -m "feat: add workbench tool catalog"
```

## Task 7: Workflow Orchestration and Generated Artifacts

**Files:**
- Create: `src/workbench/core/workflow.py`
- Create: `tests/test_workflow.py`

- [ ] **Step 1: Write failing workflow test**

```python
# tests/test_workflow.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_workflow.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'workbench.core.workflow'`.

- [ ] **Step 3: Implement workflow**

```python
# src/workbench/core/workflow.py
from __future__ import annotations

from workbench.core.analyzer import RequirementAnalyzer
from workbench.core.models import RequirementInput, TaskBreakdown, WorkflowResult
from workbench.tools.catalog import WorkbenchTools


class ProductWorkbenchWorkflow:
    def __init__(self, analyzer: RequirementAnalyzer, tools: WorkbenchTools) -> None:
        self.analyzer = analyzer
        self.tools = tools

    def run(self, requirement: RequirementInput) -> WorkflowResult:
        analysis = self.analyzer.analyze(requirement)
        query = f"{requirement.title} {requirement.content} {analysis.scenario} {analysis.success_metric}"

        prd_docs, prd_call = self.tools.search_historical_requirements(query)
        api_docs, api_call = self.tools.search_api_documents(query)
        metric_docs, metric_call = self.tools.search_metric_definitions(query)
        postmortem_docs, postmortem_call = self.tools.search_postmortems(query)
        retrieved_documents = prd_docs + api_docs + metric_docs + postmortem_docs

        risks = [
            "Data metric definition must be confirmed before launch",
            "Backend interface error codes must match frontend copy",
            "Boundary cases from historical postmortems must be covered",
        ]
        task_breakdown = TaskBreakdown(
            product_tasks=[
                f"Clarify {analysis.user_role} scenario and success metric",
                "Confirm acceptance criteria with engineering and QA",
            ],
            engineering_tasks=[
                "Map related API behavior to the requirement",
                "Expose traceable status and error states for QA",
            ],
            qa_tasks=[
                f"Test happy path and failure path for {analysis.scenario}",
                "Verify historical boundary cases from retrieved postmortems",
            ],
            risks=risks,
        )

        test_cases, test_call = self.tools.generate_test_cases(analysis.scenario, risks)
        prd_draft, prd_draft_call = self.tools.generate_prd_draft(
            requirement.title,
            analysis.scenario,
            analysis.success_metric,
        )
        weekly_summary, weekly_call = self.tools.generate_weekly_summary(requirement.title, risks)

        return WorkflowResult(
            requirement=requirement,
            analysis=analysis,
            retrieved_documents=retrieved_documents,
            task_breakdown=task_breakdown,
            artifacts=[prd_draft, test_cases, weekly_summary],
            tool_calls=[
                prd_call,
                api_call,
                metric_call,
                postmortem_call,
                test_call,
                prd_draft_call,
                weekly_call,
            ],
        )
```

- [ ] **Step 4: Run workflow test**

Run: `pytest tests/test_workflow.py -v`

Expected: PASS for 1 test.

- [ ] **Step 5: Commit**

```bash
git add src/workbench/core/workflow.py tests/test_workflow.py
git commit -m "feat: orchestrate product workbench workflow"
```

## Task 8: Evaluation Scoring

**Files:**
- Create: `src/workbench/evaluation/scoring.py`
- Create: `tests/test_evaluation.py`

- [ ] **Step 1: Write failing evaluation tests**

```python
# tests/test_evaluation.py
from workbench.core.models import EvaluationScore
from workbench.evaluation.scoring import BAD_CASE_LABELS, summarize_scores


def test_summarize_scores_returns_average_and_bad_case_counts():
    scores = [
        EvaluationScore(
            case_id="case-001",
            workflow_version="v1",
            requirement_understanding=4,
            retrieval_relevance=3,
            task_decomposition_quality=4,
            risk_identification=3,
            test_case_completeness=4,
            prd_usefulness=4,
            bad_case_labels=["weak_success_metric"],
            notes="Metric needs baseline.",
        ),
        EvaluationScore(
            case_id="case-002",
            workflow_version="v1",
            requirement_understanding=5,
            retrieval_relevance=4,
            task_decomposition_quality=4,
            risk_identification=4,
            test_case_completeness=3,
            prd_usefulness=4,
            bad_case_labels=["missing_boundary_case"],
            notes="Needs more QA detail.",
        ),
    ]

    summary = summarize_scores(scores)

    assert summary["case_count"] == 2
    assert summary["average_score"] == 3.83
    assert summary["bad_case_counts"]["weak_success_metric"] == 1
    assert "hallucinated_interface" in BAD_CASE_LABELS
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_evaluation.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'workbench.evaluation'`.

- [ ] **Step 3: Implement evaluation scoring**

```python
# src/workbench/evaluation/scoring.py
from __future__ import annotations

from collections import Counter

from workbench.core.models import EvaluationScore


BAD_CASE_LABELS = [
    "retrieval_miss",
    "wrong_requirement_classification",
    "hallucinated_interface",
    "missing_boundary_case",
    "overly_coarse_task_breakdown",
    "weak_success_metric",
    "unsupported_assumption",
]


def summarize_scores(scores: list[EvaluationScore]) -> dict[str, object]:
    if not scores:
        return {"case_count": 0, "average_score": 0.0, "bad_case_counts": {}}
    average = round(sum(score.average_score for score in scores) / len(scores), 2)
    bad_cases = Counter(label for score in scores for label in score.bad_case_labels)
    return {
        "case_count": len(scores),
        "average_score": average,
        "bad_case_counts": dict(sorted(bad_cases.items())),
    }
```

- [ ] **Step 4: Run evaluation tests**

Run: `pytest tests/test_evaluation.py -v`

Expected: PASS for 1 test.

- [ ] **Step 5: Commit**

```bash
git add src/workbench/evaluation/scoring.py tests/test_evaluation.py
git commit -m "feat: add evaluation scoring"
```

## Task 9: Streamlit Workbench Pages

**Files:**
- Create: `app/Home.py`
- Create: `app/pages/1_Knowledge_Base.py`
- Create: `app/pages/2_Evaluation.py`
- Create: `app/pages/3_Reports.py`

- [ ] **Step 1: Add a lightweight import smoke test**

```python
# tests/test_streamlit_imports.py
from pathlib import Path


def test_streamlit_pages_exist():
    root = Path(__file__).resolve().parents[1]
    expected = [
        root / "app" / "Home.py",
        root / "app" / "pages" / "1_Knowledge_Base.py",
        root / "app" / "pages" / "2_Evaluation.py",
        root / "app" / "pages" / "3_Reports.py",
    ]

    for path in expected:
        assert path.exists(), f"{path} should exist"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_streamlit_imports.py -v`

Expected: FAIL because the Streamlit files do not exist.

- [ ] **Step 3: Implement Streamlit pages**

```python
# app/Home.py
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
```

```python
# app/pages/1_Knowledge_Base.py
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
documents = json.loads((ROOT / "data" / "seed" / "knowledge_documents.json").read_text(encoding="utf-8"))

st.set_page_config(page_title="Knowledge Base", layout="wide")
st.title("Knowledge Base")
st.dataframe(pd.DataFrame(documents), use_container_width=True)
```

```python
# app/pages/2_Evaluation.py
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from workbench.core.models import EvaluationScore
from workbench.evaluation.scoring import BAD_CASE_LABELS, summarize_scores


ROOT = Path(__file__).resolve().parents[2]
cases = json.loads((ROOT / "data" / "seed" / "evaluation_cases.json").read_text(encoding="utf-8"))

st.set_page_config(page_title="Evaluation", layout="wide")
st.title("Evaluation")
case = st.selectbox("Evaluation case", cases, format_func=lambda item: item["title"])
st.caption(case["expected_focus"])

scores = {
    "requirement_understanding": st.slider("Requirement understanding", 1, 5, 4),
    "retrieval_relevance": st.slider("Retrieval relevance", 1, 5, 4),
    "task_decomposition_quality": st.slider("Task decomposition quality", 1, 5, 4),
    "risk_identification": st.slider("Risk identification", 1, 5, 4),
    "test_case_completeness": st.slider("Test-case completeness", 1, 5, 4),
    "prd_usefulness": st.slider("PRD usefulness", 1, 5, 4),
}
bad_cases = st.multiselect("Bad-case labels", BAD_CASE_LABELS)
notes = st.text_area("Evaluation notes", value="Record one concrete improvement for the next workflow version.")

if st.button("Preview score"):
    score = EvaluationScore(
        case_id=case["case_id"],
        workflow_version="v1",
        bad_case_labels=bad_cases,
        notes=notes,
        **scores,
    )
    st.json(score.model_dump())
    st.json(summarize_scores([score]))
```

```python
# app/pages/3_Reports.py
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
```

- [ ] **Step 4: Run Streamlit page test**

Run: `pytest tests/test_streamlit_imports.py -v`

Expected: PASS for 1 test.

- [ ] **Step 5: Run all unit tests**

Run: `pytest -v`

Expected: all tests pass.

- [ ] **Step 6: Commit**

```bash
git add app tests/test_streamlit_imports.py
git commit -m "feat: add streamlit workbench pages"
```

## Task 10: Product Docs, README, and Final Verification

**Files:**
- Create: `README.md`
- Create: `docs/prd.md`
- Create: `docs/evaluation_report.md`
- Create: `docs/resume_and_interview.md`

- [ ] **Step 1: Write documentation smoke test**

```python
# tests/test_docs.py
from pathlib import Path


def test_required_docs_exist_and_explain_resume_value():
    root = Path(__file__).resolve().parents[1]
    docs = [
        root / "README.md",
        root / "docs" / "prd.md",
        root / "docs" / "evaluation_report.md",
        root / "docs" / "resume_and_interview.md",
    ]

    for path in docs:
        assert path.exists(), f"{path} should exist"

    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "RAG" in readme
    assert "tool-call" in readme.lower()
    assert "evaluation" in readme.lower()
```

- [ ] **Step 2: Run docs test to verify it fails**

Run: `pytest tests/test_docs.py -v`

Expected: FAIL because the docs do not exist.

- [ ] **Step 3: Add README**

```markdown
# AI Agent Product Workbench

A local AI Agent workbench for product requirement analysis and engineering efficiency. It turns user feedback or rough requirement drafts into structured requirement cards, RAG evidence, tool-call traces, product tasks, engineering tasks, QA test cases, PRD drafts, weekly summaries, and evaluation records.

## Why This Project Exists

Generic customer-service RAG demos are too shallow for big-company AI application, AI product, AI Agent, RAG, and evaluation roles. This project focuses on a realistic internal workflow: product requirements move through understanding, retrieval, planning, writing, and evaluation.

## Quick Start

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -e ".[dev]"
python scripts/seed_data.py
streamlit run app/Home.py
```

## Architecture

- Requirement analyzer: classifies demand type and extracts role, scenario, pain point, metric, acceptance criteria, and open questions.
- RAG retriever: uses local TF-IDF retrieval over seeded PRD, API, metric, postmortem, and FAQ documents.
- Tool catalog: models search and generation tools as traceable Python functions.
- Workflow: runs router, retriever, planner, writer, and evaluation-ready output stages.
- Evaluation: scores requirement understanding, retrieval relevance, task decomposition, risk identification, test-case completeness, and PRD usefulness.

## Demo Flow

1. Open the Streamlit workbench.
2. Run the seeded coupon checkout feedback example.
3. Inspect the structured requirement card, retrieved evidence, task breakdown, tool-call trace, and generated artifacts.
4. Open the evaluation page and score a seeded case with bad-case labels.
5. Use the reports page for resume bullets and interview narrative.
```

- [ ] **Step 4: Add PRD, evaluation report, and resume docs**

```markdown
# Product Requirement Document

## Background

Product and engineering teams spend repeated manual effort converting scattered feedback into clear requirements, execution tasks, QA coverage, and review notes.

## Goal

Create a local AI Agent workbench that assists requirement understanding, RAG retrieval, task planning, risk analysis, test-case generation, PRD drafting, and evaluation.

## Users

- Product manager
- Engineering lead
- QA engineer
- AI product or evaluation interviewer

## MVP Scope

- Text requirement input
- Structured requirement card
- Local RAG evidence
- Tool-call trace
- Product, engineering, and QA task breakdown
- Risk checklist
- PRD draft
- Test cases
- Weekly summary
- Evaluation scoring

## Success Metrics

- A demo requirement produces all core artifacts in one run.
- Evaluation cases can be scored with bad-case labels.
- The system can run offline through the mock provider.
```

```markdown
# Evaluation Report

## Dimensions

- Requirement understanding
- Retrieval relevance
- Task decomposition quality
- Risk identification
- Test-case completeness
- PRD usefulness

## Bad-Case Labels

- Retrieval miss
- Wrong requirement classification
- Hallucinated interface
- Missing boundary case
- Overly coarse task breakdown
- Weak success metric
- Unsupported assumption

## Iteration Use

Scores and bad-case labels are used to compare workflow versions. A lower score should lead to a concrete prompt, retrieval, tool, or workflow change.
```

```markdown
# Resume and Interview Notes

## AI Product Version

Designed an AI Agent product workbench for product-to-engineering collaboration, covering demand intake, scenario extraction, PRD drafting, workflow design, evaluation dimensions, and bad-case analysis.

## AI Application Development Version

Built a Python and Streamlit AI Agent workflow with RAG retrieval, provider-agnostic LLM abstraction, tool-call tracing, SQLite persistence, generated PRD/task/test artifacts, and evaluation reporting.

## AI Evaluation Version

Created an evaluation dataset and scoring workflow for requirement understanding, retrieval relevance, task decomposition, risk identification, test-case completeness, and PRD usefulness, with bad-case labels for iteration.

## Interview Script

I did not build a generic chatbot. I decomposed a realistic product workflow into requirement understanding, retrieval, planning, writing, and evaluation. The important part is that the system exposes evidence and traces, so bad cases can be diagnosed instead of hidden behind fluent generated text.
```

- [ ] **Step 5: Run docs test**

Run: `pytest tests/test_docs.py -v`

Expected: PASS for 1 test.

- [ ] **Step 6: Run final verification**

Run: `pytest -v`

Expected: all tests pass.

Run: `python scripts/seed_data.py`

Expected: output includes `Seeded 5 documents and 2 evaluation cases`.

Run: `python -m streamlit run app/Home.py --server.headless true`

Expected: Streamlit starts and prints a local URL. Stop the process after confirming startup.

- [ ] **Step 7: Commit**

```bash
git add README.md docs/prd.md docs/evaluation_report.md docs/resume_and_interview.md tests/test_docs.py
git commit -m "docs: add product and interview materials"
```

## Self-Review Checklist

- Spec coverage: requirement intake is covered by Tasks 2, 3, 7, and 9.
- Spec coverage: RAG retrieval is covered by Task 4 and shown in Task 9.
- Spec coverage: tool calls are covered by Task 6 and included in Task 7.
- Spec coverage: generated PRD, test cases, and weekly summary are covered by Tasks 6, 7, and 9.
- Spec coverage: evaluation scoring and bad-case taxonomy are covered by Task 8 and Task 10.
- Spec coverage: resume and interview narrative are covered by Task 10.
- Type consistency: `RequirementInput`, `RequirementAnalysis`, `RetrievedDocument`, `TaskBreakdown`, `Artifact`, `ToolCall`, `WorkflowResult`, and `EvaluationScore` are introduced before use.
- Scope control: Chroma, MCP, full codebase parsing, cloud deployment, and multi-agent frameworks remain outside the first implementation.

