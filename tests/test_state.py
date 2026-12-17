import json

import pytest

from agent.state import SessionState, resolve_case_path
from core.scene_loader import load_scene


def test_update_only_preference_preserves_all_other_constraints():
    scene = load_scene("datasets/case_a.json")
    state = SessionState(scene, scene_path="datasets/case_a.json")
    state.update_constraints({"max_altitude": 4, "clearance": 0.7})
    state.update_constraints({"preference": "clearance"})
    assert state.scene["preference"] == "clearance"
    assert state.scene["max_altitude"] == 4
    assert state.scene["clearance"] == 0.7
    assert state.scene["max_distance"] == scene["max_distance"]
    assert state.scene["start"] == scene["start"]
    assert state.scene["goal"] == scene["goal"]


def test_apply_case_preserves_other_constraints_and_session_roundtrip(tmp_path):
    scene = load_scene("datasets/case_a.json")
    state = SessionState(scene, scene_path="datasets/case_a.json", scene_dir="datasets")
    state.update_constraints({"max_distance": 25, "clearance": 0.6})
    state.resolve_case("B", fields=["id", "obstacles"])
    assert state.scene["id"] == "B"
    assert [o["id"] for o in state.scene["obstacles"]] == ["O1", "O2"]
    assert state.scene["max_distance"] == 25
    assert state.scene["clearance"] == 0.6

    session_path = tmp_path / "session.json"
    state.record_result("request", {"status": "ok", "routes": [], "attempts": 1})
    state.save(session_path)
    loaded = SessionState.load(session_path)
    assert loaded.scene["id"] == "B"
    assert loaded.scene["max_distance"] == 25
    assert len(loaded.history) == 1
    assert loaded.last_result["status"] == "ok"


def test_add_and_remove_obstacle_and_invalid_updates():
    scene = load_scene("datasets/case_a.json")
    state = SessionState(scene, scene_path="datasets/case_a.json")
    state.add_obstacle({"id": "O2", "min": [0, 0, 0], "max": [1, 1, 1]})
    assert len(state.scene["obstacles"]) == 2
    state.remove_obstacle("O2")
    assert len(state.scene["obstacles"]) == 1
    with pytest.raises(ValueError):
        state.update_constraints({"preference": "invalid"})
    with pytest.raises(ValueError):
        state.update_constraints({"unknown_field": 1})
    # Failed update must not corrupt existing state.
    assert state.scene["preference"] == "shortest"


def test_resolve_case_path_and_malformed_session(tmp_path):
    path = resolve_case_path("datasets/case_a.json", "B")
    assert path.name == "case_b.json"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"not_a_session": True}), encoding="utf-8")
    with pytest.raises(ValueError):
        SessionState.load(bad)
