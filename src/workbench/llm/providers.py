from __future__ import annotations

import json
import os
import re
from typing import Protocol

import requests

from workbench.exceptions import ProviderError


class LLMProvider(Protocol):
    def complete(self, prompt: str) -> str:
        """Return model text for a prompt."""


class MockLLMProvider:
    def complete(self, prompt: str) -> str:
        sources = dict(
            re.findall(
                r"\[来源: (.+?)\]\n(.*?)(?=\n\n\[来源: |\Z)",
                prompt,
                flags=re.DOTALL,
            )
        )
        if not sources:
            sources = {"用户直接输入": prompt}
        source_excerpts = {
            name: source.strip()[:80]
            for name, source in sources.items()
        }
        compact_sources = {
            name: " ".join(source.split()).strip()
            for name, source in sources.items()
        }
        title_match = re.search(r"需求标题：(.*)", prompt)
        title = title_match.group(1).strip() if title_match else ""
        normalized = (
            f"{title}\n{' '.join(compact_sources.values())}"
        ).lower()

        if any(keyword in normalized for keyword in ("报错", "崩溃", "bug")):
            category = "bug_fix"
        elif any(
            keyword in normalized
            for keyword in ("希望", "新增", "支持", "上传", "自动生成")
        ):
            category = "new_feature"
        elif any(keyword in normalized for keyword in ("指标", "看板", "数据分析")):
            category = "data_request"
        elif any(keyword in normalized for keyword in ("权限", "合规", "风险")):
            category = "risk_or_compliance"
        elif any(keyword in normalized for keyword in ("优化", "不清晰", "耗时")):
            category = "experience_optimization"
        else:
            category = "new_feature"

        if "运营" in normalized:
            user_role = "运营人员"
        elif "测试" in normalized or "qa" in normalized:
            user_role = "测试工程师"
        elif "研发" in normalized or "开发" in normalized:
            user_role = "研发工程师"
        else:
            user_role = "产品经理"

        if "接口" in normalized and "风险" in normalized:
            scenario = "接口风险识别"
        elif "需求" in normalized:
            scenario = "需求材料整理"
        else:
            scenario = "产品需求分析"

        payload = {
            "category": category,
            "user_role": user_role,
            "scenario": scenario,
            "pain_point": "需求信息分散，人工整理和判断成本较高。",
            "expected_outcome": "缩短需求分析时间，并提升交付信息的完整性。",
            "success_metric": "需求分析平均耗时下降",
            "acceptance_criteria": [
                "输出结构化需求分析",
                "给出可追溯的原文证据",
            ],
            "open_questions": ["业务影响范围和上线时限是什么？"],
            "confidence": 0.82,
            "evidence_spans": [
                {
                    "field_name": "pain_point",
                    "source_name": source_name,
                    "quote": source_excerpts[source_name],
                }
                for source_name in compact_sources
            ],
            "inference_notes": ["优先级需要结合业务影响进一步确认"],
            "analysis_mode": "mock",
        }
        return json.dumps(payload, ensure_ascii=False)


class OpenAICompatibleProvider:
    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.api_key = os.getenv("OPENAI_API_KEY", "")
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    def complete(self, prompt: str) -> str:
        if not self.api_key:
            raise ProviderError("真实模型模式需要设置 OPENAI_API_KEY")
        try:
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
            content = payload["choices"][0]["message"]["content"]
        except requests.Timeout as exc:
            raise ProviderError("真实模型请求超时，请稍后重试") from exc
        except requests.RequestException as exc:
            raise ProviderError("真实模型请求失败，请检查地址、模型和网络") from exc
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            raise ProviderError("真实模型响应结构不符合预期") from exc

        if not isinstance(content, str) or not content.strip():
            raise ProviderError("真实模型返回了空内容")
        return content
