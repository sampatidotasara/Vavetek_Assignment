import json
import urllib.error

import pytest

from agent.llm_agent import (
    LLMProviderError,
    OllamaProvider,
    OpenAICompatProvider,
)


class FakeResponse:
    def __init__(self, payload):
        self._data = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_openai_provider_request_and_tool_call_parsing(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_abc",
                                    "type": "function",
                                    "function": {
                                        "name": "plan_routes",
                                        "arguments": json.dumps({"request": "go"}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = OpenAICompatProvider(
        base_url="http://localhost:9999/v1",
        api_key="test-placeholder",
        model="test-model",
        timeout=5,
    )
    messages = [
        {"role": "user", "content": "Find routes"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "name": "update_constraints", "arguments": {"preference": "shortest"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "update_constraints",
            "content": "{\"ok\": true}",
        },
    ]
    response = provider.chat(messages, tools=[{"type": "function"}])
    assert captured["url"] == "http://localhost:9999/v1/chat/completions"
    assert captured["body"]["model"] == "test-model"
    assert captured["body"]["tool_choice"] == "auto"
    assert captured["headers"].get("Authorization") == "Bearer test-placeholder"
    converted_tool = captured["body"]["messages"][1]["tool_calls"][0]
    assert converted_tool["function"]["name"] == "update_constraints"
    assert json.loads(converted_tool["function"]["arguments"]) == {"preference": "shortest"}
    assert response["tool_calls"][0]["name"] == "plan_routes"
    assert response["tool_calls"][0]["arguments"] == {"request": "go"}


def test_ollama_provider_request_and_tool_call_parsing(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return FakeResponse(
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "update_constraints",
                                "arguments": {"max_altitude": 4},
                            }
                        }
                    ],
                }
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = OllamaProvider(
        base_url="http://localhost:11434",
        model="test-ollama",
        timeout=5,
    )
    response = provider.chat(
        [{"role": "user", "content": "Limit altitude to 4 m"}],
        tools=[{"type": "function"}],
    )
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["body"]["model"] == "test-ollama"
    assert captured["body"]["stream"] is False
    assert response["tool_calls"][0]["name"] == "update_constraints"
    assert response["tool_calls"][0]["arguments"] == {"max_altitude": 4}


def test_provider_http_error_raises_llm_provider_error(monkeypatch):
    def fake_urlopen(request, timeout=None):
        raise urllib.error.HTTPError(
            request.full_url, 500, "Server Error", hdrs={}, fp=None
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = OpenAICompatProvider(
        base_url="http://localhost:9999/v1",
        api_key="",
        model="test-model",
        timeout=5,
    )
    with pytest.raises(LLMProviderError):
        provider.chat([{"role": "user", "content": "hi"}], tools=[])
