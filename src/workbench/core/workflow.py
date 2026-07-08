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
