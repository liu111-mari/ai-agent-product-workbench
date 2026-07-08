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
