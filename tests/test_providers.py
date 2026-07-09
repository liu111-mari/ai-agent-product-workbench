import pytest
import requests

from workbench.exceptions import ProviderError
from workbench.llm.providers import OpenAICompatibleProvider


def test_provider_reads_model_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")

    provider = OpenAICompatibleProvider()

    assert provider.model == "test-model"
    assert provider.base_url == "https://example.test/v1"


def test_provider_rejects_missing_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        OpenAICompatibleProvider().complete("prompt")


def test_provider_returns_content_and_sends_json_request(monkeypatch):
    captured = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": '{"ok": true}'}}]}

    def fake_post(url, headers, json, timeout):
        captured.update(
            {"url": url, "headers": headers, "json": json, "timeout": timeout}
        )
        return Response()

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("workbench.llm.providers.requests.post", fake_post)

    result = OpenAICompatibleProvider(model="demo-model").complete("中文提示")

    assert result == '{"ok": true}'
    assert captured["json"]["model"] == "demo-model"
    assert captured["timeout"] == 30


def test_provider_converts_timeout_and_invalid_payload(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def timeout_post(*args, **kwargs):
        raise requests.Timeout()

    monkeypatch.setattr("workbench.llm.providers.requests.post", timeout_post)
    with pytest.raises(ProviderError, match="超时"):
        OpenAICompatibleProvider().complete("prompt")

    class InvalidResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": []}

    monkeypatch.setattr(
        "workbench.llm.providers.requests.post",
        lambda *args, **kwargs: InvalidResponse(),
    )
    with pytest.raises(ProviderError, match="响应结构"):
        OpenAICompatibleProvider().complete("prompt")
