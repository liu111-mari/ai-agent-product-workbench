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
        risk_lines = "\n".join(f"- 验证：{risk}" for risk in risks)
        content = (
            f"## {scenario}测试用例\n"
            f"- 正常流程：用户完成{scenario}。\n"
            "- 异常流程：输入为空、格式错误或依赖失败。\n"
            "- 边界流程：重复提交、权限不足和超时。\n"
            f"{risk_lines}"
        )
        artifact = Artifact(
            kind="test_cases",
            title=f"{scenario}测试用例",
            content=content,
        )
        return artifact, ToolCall(
            tool_name="generate_test_cases",
            input_summary=scenario,
            output_summary=artifact.title,
            status="success",
        )

    def generate_prd_draft(self, title: str, scenario: str, metric: str) -> tuple[Artifact, ToolCall]:
        content = (
            f"# {title}\n\n"
            "## 使用场景\n"
            f"{scenario}\n\n"
            "## 成功指标\n"
            f"{metric}\n\n"
            "## 验收要求\n"
            "- 产品、研发和测试共同评审任务、风险与验收条件。"
        )
        artifact = Artifact(
            kind="prd_draft",
            title=f"{title} PRD 草稿",
            content=content,
        )
        return artifact, ToolCall(
            tool_name="generate_prd_draft",
            input_summary=title,
            output_summary=artifact.title,
            status="success",
        )

    def generate_weekly_summary(self, title: str, risks: list[str]) -> tuple[Artifact, ToolCall]:
        risk_text = "；".join(risks) if risks else "暂未发现关键风险"
        content = f"## 项目周报\n- 当前需求：{title}\n- 主要风险：{risk_text}"
        artifact = Artifact(
            kind="weekly_summary",
            title=f"{title}项目周报",
            content=content,
        )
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
            output_summary=f"找到 {len(results)} 篇 {doc_type} 文档",
            status="success",
        )
