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
