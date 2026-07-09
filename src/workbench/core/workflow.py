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
        query = (
            f"{requirement.title} {requirement.combined_content} "
            f"{analysis.scenario} {analysis.success_metric}"
        )

        prd_docs, prd_call = self.tools.search_historical_requirements(query)
        api_docs, api_call = self.tools.search_api_documents(query)
        metric_docs, metric_call = self.tools.search_metric_definitions(query)
        postmortem_docs, postmortem_call = self.tools.search_postmortems(query)
        retrieved_documents = prd_docs + api_docs + metric_docs + postmortem_docs

        risks = [f"需确认指标基线与统计口径：{analysis.success_metric}"]
        if any(
            document.source_type == "api_document"
            for document in requirement.source_documents
        ):
            risks.append("需核对接口字段、错误码和前后端提示的一致性")
        else:
            risks.append("尚未提供接口文档，研发拆解前需确认接口依赖")
        if analysis.open_questions:
            risks.append(f"待澄清问题：{analysis.open_questions[0]}")

        task_breakdown = TaskBreakdown(
            product_tasks=[
                f"确认{analysis.user_role}在“{analysis.scenario}”中的目标与范围",
                f"确认成功指标及验收条件：{analysis.success_metric}",
            ],
            engineering_tasks=[
                "梳理相关接口、依赖系统和异常状态",
                "记录可供测试验证的状态、错误码和日志",
            ],
            qa_tasks=[
                f"覆盖“{analysis.scenario}”的正常、异常和边界流程",
                "验证历史事故和接口异常场景",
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
