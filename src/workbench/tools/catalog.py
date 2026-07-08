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
