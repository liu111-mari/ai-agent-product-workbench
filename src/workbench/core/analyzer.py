from __future__ import annotations

import json
import re

from pydantic import ValidationError

from workbench.core.models import RequirementAnalysis, RequirementInput
from workbench.exceptions import AnalysisError
from workbench.llm.providers import LLMProvider


class RequirementAnalyzer:
    def __init__(self, llm_provider: LLMProvider) -> None:
        self.llm_provider = llm_provider

    def analyze(self, requirement: RequirementInput) -> RequirementAnalysis:
        response = self.llm_provider.complete(self._build_prompt(requirement))
        payload = self._extract_payload(response)

        try:
            analysis = RequirementAnalysis.model_validate(payload)
        except ValidationError as exc:
            raise AnalysisError(f"模型输出字段校验失败：{exc.errors()}") from exc

        self._validate_evidence(requirement, analysis)
        return analysis

    @staticmethod
    def _build_prompt(requirement: RequirementInput) -> str:
        schema = json.dumps(
            RequirementAnalysis.model_json_schema(),
            ensure_ascii=False,
        )
        source_types = "\n".join(
            f"- {document.filename}: {document.source_type}"
            for document in requirement.source_documents
        ) or "- 用户直接输入: user_feedback"

        return f"""你是产品需求分析助手。请仅返回 JSON，不要添加解释。
内部枚举 category 只能是：
new_feature, experience_optimization, bug_fix, data_request,
operations_campaign, risk_or_compliance。
analysis_mode 必须是 llm。
所有面向用户的文本字段使用中文。
每条 evidence_spans 必须逐字引用下方来源，source_name 必须匹配来源名称。

JSON Schema：
{schema}

来源类型：
{source_types}

需求标题：{requirement.title}

{requirement.combined_content}
"""

    @staticmethod
    def _extract_payload(response: str) -> dict:
        cleaned = response.strip()
        fenced = re.fullmatch(
            r"```(?:json)?\s*(.*?)\s*```",
            cleaned,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if fenced:
            cleaned = fenced.group(1)

        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise AnalysisError("模型未返回合法 JSON。") from exc

        if not isinstance(payload, dict):
            raise AnalysisError("模型返回结果必须是 JSON 对象。")
        return payload

    @staticmethod
    def _validate_evidence(
        requirement: RequirementInput,
        analysis: RequirementAnalysis,
    ) -> None:
        sources = {"用户直接输入": requirement.content}
        sources.update(
            {
                document.filename: document.content
                for document in requirement.source_documents
            }
        )

        for evidence in analysis.evidence_spans:
            source = sources.get(evidence.source_name)
            if source is None:
                raise AnalysisError(f"证据来源不存在：{evidence.source_name}")
            if evidence.quote not in source:
                raise AnalysisError(
                    f"证据未在来源中找到：{evidence.source_name}"
                )
