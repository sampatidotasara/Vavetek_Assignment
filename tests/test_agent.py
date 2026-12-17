import pytest

from agent.llm_agent import (
    LLMProviderError,
    MockLLMProvider,
    NavigationAgent,
    OllamaProvider,
    OpenAICompatProvider,
    create_llm_provider,
)
from agent.state import SessionState
from core.planner import plan_routes
from core.scene_loader import load_scene


def test_mock_llm_tool_calling_case_a_and_events():
    scene = load_scene("datasets/case_a.json")
    state = SessionState(scene, scene_path="datasets/case_a.json", scene_dir="datasets")
    events = []
    agent = NavigationAgent(
        state=state,
        llm_provider=MockLLMProvider(),
        logger=events.append,
    )
    result = agent.run("Find three routes and recommend the shortest.")
    assert result["status"] == "ok"
    assert len(result["routes"]) == 3
    tool_names = [e["tool"] for e in events if e.get("event") == "tool_call"]
    assert "plan_routes" in tool_names
    assert any(e.get("event") == "validation" for e in events)
    assert state.history[-1]["status"] == "ok"


def test_session_sequence_case_b_and_clearance_preserves_constraints():
    scene = load_scene("datasets/case_a.json")
    state = SessionState(scene, scene_path="datasets/case_a.json", scene_dir="datasets")
    agent = NavigationAgent(state=state, llm_provider=MockLLMProvider())

    result_a = agent.run("Find three routes and recommend the shortest.")
    assert result_a["status"] == "ok"

    result_b = agent.run("Use case B obstacles and limit altitude to 4 m.")
    assert result_b["status"] == "ok"
    assert result_b["scene_id"] == "B"
    assert result_b["constraints_applied"]["max_altitude"] == 4
    assert result_b["constraints_applied"]["obstacle_ids"] == ["O1", "O2"]
    # Other A constraints retained (max distance, clearance, start, goal).
    assert result_b["constraints_applied"]["max_distance"] == scene["max_distance"]
    assert result_b["constraints_applied"]["clearance"] == scene["clearance"]

    result_c = agent.run(
        "Now find the route with the greatest clearance among the feasible routes."
    )
    assert result_c["status"] == "ok"
    assert result_c["preference"] == "clearance"
    # Changing only preference must not overwrite earlier constraints.
    assert result_c["constraints_applied"]["max_altitude"] == 4
    assert result_c["constraints_applied"]["obstacle_ids"] == ["O1", "O2"]
    assert result_c["constraints_applied"]["max_distance"] == scene["max_distance"]
    assert result_c["routes"][0]["min_clearance_m"] >= 2.9


class ScriptedLLM:
    """Minimal stub provider selecting tools based on conversation state."""

    name = "scripted"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, tools):
        self.calls += 1
        tool_messages = [m for m in messages if m.get("role") == "tool"]
        if not tool_messages:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "name": "update_constraints",
                        "arguments": {"max_altitude": 4},
                    }
                ],
            }
        if len(tool_messages) == 1:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_2",
                        "name": "plan_routes",
                        "arguments": {"request": "scripted request"},
                    }
                ],
            }
        return {"role": "assistant", "content": "Done", "tool_calls": []}


def test_stub_llm_tool_selection_and_plan_result_used():
    scene = load_scene("datasets/case_a.json")
    state = SessionState(scene, scene_path="datasets/case_a.json", scene_dir="datasets")
    llm = ScriptedLLM()
    agent = NavigationAgent(state=state, llm_provider=llm)
    result = agent.run("Limit altitude to 4 m and plan.")
    assert llm.calls >= 3
    assert result["constraints_applied"]["max_altitude"] == 4
    assert result["status"] == "ok"
    assert result["request"] == "scripted request"


def test_provider_selection_from_environment(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:12345")
    monkeypatch.setenv("OLLAMA_MODEL", "test-model")
    provider = create_llm_provider()
    assert isinstance(provider, OllamaProvider)
    assert provider.base_url == "http://localhost:12345"
    assert provider.model == "test-model"

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:9999/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = create_llm_provider()
    assert isinstance(provider, OpenAICompatProvider)
    assert provider.base_url == "http://localhost:9999/v1"
    assert provider.model == "test-openai"
    assert provider.api_key == ""

    monkeypatch.setenv("LLM_PROVIDER", "mock")
    assert isinstance(create_llm_provider(), MockLLMProvider)
    monkeypatch.setenv("LLM_PROVIDER", "unknown-provider")
    with pytest.raises(ValueError):
        create_llm_provider()


def test_llm_failure_is_bounded_and_returns_error_result():
    scene = load_scene("datasets/case_a.json")
    state = SessionState(scene, scene_path="datasets/case_a.json", scene_dir="datasets")

    class FailingLLM:
        name = "failing"

        def __init__(self):
            self.calls = 0

        def chat(self, messages, tools):
            self.calls += 1
            raise LLMProviderError("simulated LLM outage")

    llm = FailingLLM()
    agent = NavigationAgent(state=state, llm_provider=llm)
    result = agent.run("Find routes")
    assert result["status"] == "error"
    assert result["error"]["code"] == "LLM_FAILURE"
    assert llm.calls == 4  # initial call + 3 retries


def test_simulated_tool_failure_retry_and_recovery():
    scene = load_scene("datasets/case_a.json")
    state = SessionState(scene, scene_path="datasets/case_a.json", scene_dir="datasets")
    events = []
    calls = {"count": 0}

    def flaky_planner(scene_arg, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("simulated planner failure")
        return plan_routes(scene_arg, **kwargs)

    agent = NavigationAgent(
        state=state,
        llm_provider=MockLLMProvider(),
        planner_func=flaky_planner,
        logger=events.append,
    )
    result = agent.run("Find three routes and recommend the shortest.")
    assert result["status"] == "ok"
    assert calls["count"] == 2
    assert any(e.get("event") == "tool_failure" for e in events)


def test_persistent_tool_failure_returns_error_after_retries():
    scene = load_scene("datasets/case_a.json")
    state = SessionState(scene, scene_path="datasets/case_a.json", scene_dir="datasets")
    calls = {"count": 0}

    def broken_planner(scene_arg, **kwargs):
        calls["count"] += 1
        raise RuntimeError("permanent failure")

    agent = NavigationAgent(
        state=state,
        llm_provider=MockLLMProvider(),
        planner_func=broken_planner,
    )
    result = agent.run("Find routes")
    assert result["status"] == "error"
    assert result["error"]["code"] == "TOOL_FAILURE"
    assert calls["count"] == 4  # initial call + 3 retries
