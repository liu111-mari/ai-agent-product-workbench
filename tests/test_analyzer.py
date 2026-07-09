import json

import pytest

from workbench.core.analyzer import RequirementAnalyzer
from workbench.core.models import RequirementInput, SourceDocument
from workbench.exceptions import AnalysisError
from workbench.llm.providers import MockLLMProvider


def valid_payload(
    source_name: str = "用户直接输入",
    quote: str = "真实输入",
) -> dict[str, object]:
    return {
        "category": "risk_or_compliance",
        "user_role": "产品经理",
        "scenario": "接口风险识别",
        "pain_point": "接口错误码可能遗漏",
        "expected_outcome": "覆盖接口异常",
        "success_metric": "接口异常覆盖率提升",
        "acceptance_criteria": ["识别接口错误码"],
        "open_questions": ["是否还有其他错误码？"],
        "confidence": 0.9,
        "evidence_spans": [
            {
                "field_name": "pain_point",
                "source_name": source_name,
                "quote": quote,
            }
        ],
        "inference_notes": [],
        "analysis_mode": "llm",
    }


class RecordingProvider:
    def __init__(self) -> None:
        self.prompt = ""

    def complete(self, prompt: str) -> str:
        self.prompt = prompt
        return json.dumps(
            valid_payload("api.md", "ORDER_LOCKED"),
            ensure_ascii=False,
        )


class StaticProvider:
    def __init__(self, output: str) -> None:
        self.output = output

    def complete(self, prompt: str) -> str:
        return self.output


def test_mock_analyzer_understands_chinese_and_returns_evidence():
    analyzer = RequirementAnalyzer(MockLLMProvider())
    requirement = RequirementInput(
        title="需求材料整理",
        source_type="user_feedback",
        content="运营人员希望上传需求文档，自动整理风险和测试用例。",
    )

    analysis = analyzer.analyze(requirement)

    assert analysis.category == "new_feature"
    assert analysis.user_role == "运营人员"
    assert analysis.scenario == "需求材料整理"
    assert analysis.analysis_mode == "mock"
    assert analysis.confidence > 0
    assert analysis.evidence_spans[0].source_name == "用户直接输入"
    assert analysis.evidence_spans[0].quote in requirement.content


def test_mock_analyzer_returns_evidence_for_uploaded_sources():
    requirement = RequirementInput(
        title="多来源需求整理",
        source_type="user_feedback",
        content="运营人员希望自动整理需求。",
        source_documents=[
            SourceDocument(
                filename="feedback.md",
                source_type="user_feedback",
                content="每天手动合并需求平均耗时两小时。",
            )
        ],
    )

    analysis = RequirementAnalyzer(MockLLMProvider()).analyze(requirement)

    assert {item.source_name for item in analysis.evidence_spans} == {
        "用户直接输入",
        "feedback.md",
    }


def test_analyzer_includes_uploaded_sources_in_prompt():
    provider = RecordingProvider()
    analyzer = RequirementAnalyzer(provider)
    requirement = RequirementInput(
        title="接口风险识别",
        source_type="requirement",
        content="识别上线风险。",
        source_documents=[
            SourceDocument(
                filename="api.md",
                source_type="api_document",
                content="POST /orders 可能返回 ORDER_LOCKED。",
            )
        ],
    )

    analyzer.analyze(requirement)

    assert "[来源: api.md]" in provider.prompt
    assert "api.md: api_document" in provider.prompt
    assert "ORDER_LOCKED" in provider.prompt


def test_analyzer_accepts_json_code_fence():
    raw = (
        "```json\n"
        + json.dumps(
            valid_payload("用户直接输入", "真实输入"),
            ensure_ascii=False,
        )
        + "\n```"
    )
    analysis = RequirementAnalyzer(StaticProvider(raw)).analyze(
        RequirementInput(
            title="接口风险",
            source_type="requirement",
            content="真实输入",
        )
    )

    assert analysis.analysis_mode == "llm"


def test_analyzer_rejects_invalid_json_and_schema():
    requirement = RequirementInput(
        title="需求",
        source_type="requirement",
        content="真实输入",
    )
    with pytest.raises(AnalysisError, match="合法 JSON"):
        RequirementAnalyzer(StaticProvider("not-json")).analyze(requirement)

    with pytest.raises(AnalysisError, match="字段校验失败"):
        RequirementAnalyzer(StaticProvider("{}")).analyze(requirement)


def test_analyzer_rejects_unknown_or_unquoted_evidence():
    requirement = RequirementInput(
        title="需求",
        source_type="requirement",
        content="真实输入",
    )
    payload = valid_payload()
    payload["evidence_spans"][0]["source_name"] = "不存在.md"
    with pytest.raises(AnalysisError, match="证据来源不存在"):
        RequirementAnalyzer(
            StaticProvider(json.dumps(payload, ensure_ascii=False))
        ).analyze(requirement)

    payload = valid_payload(quote="不存在的原文")
    with pytest.raises(AnalysisError, match="证据未在来源中找到"):
        RequirementAnalyzer(
            StaticProvider(json.dumps(payload, ensure_ascii=False))
        ).analyze(requirement)
