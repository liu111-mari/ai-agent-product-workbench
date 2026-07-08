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
