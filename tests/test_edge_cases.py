"""Additional edge-case coverage for geometry, planning, CLI and agent boundaries."""

import copy
import itertools
import json
from pathlib import Path

import pytest

from agent.llm_agent import NavigationAgent
from agent.state import SessionState
from core.planner import check_infeasible, plan_routes
from core.result_writer import validate_result
from core.scene_loader import load_scene
from run import main as cli_main
from tools.geometry import segment_box_distance
from tools.route_generator import generate_routes
from tools.route_validator import validate_route

ROOT = Path(__file__).resolve().parent.parent


def test_start_or_goal_inside_obstacle_is_proven_infeasible():
    scene = load_scene(ROOT / "datasets/case_a.json")
    bad_start = copy.deepcopy(scene)
    bad_start["start"] = [5, 5, 2]
    proof = check_infeasible(bad_start)
    assert proof["kind"] == "proven"
    assert proof["code"] == "START_OR_GOAL_INVALID"
    assert "start" in proof["reason"].lower()
    assert "O1" in proof["reason"]

    result = plan_routes(bad_start, request="Find routes")
    assert result["status"] == "infeasible"
    assert result["shortfall"]["kind"] == "proven"
    assert result["shortfall"]["code"] == "START_OR_GOAL_INVALID"
    assert result["routes"] == []
    assert result["recommended_route_id"] is None
    assert result["attempts"] == 0

    bad_goal = copy.deepcopy(scene)
    bad_goal["goal"] = [5, 5, 2]
    goal_proof = check_infeasible(bad_goal)
    assert goal_proof["kind"] == "proven"
    assert goal_proof["code"] == "START_OR_GOAL_INVALID"
    assert "goal" in goal_proof["reason"].lower()

    validation = validate_route([[5, 5, 2], [9, 5, 2]], bad_start)
    assert validation["valid"] is False
    assert validation["checks"]["obstacle_clearance"] is False


def test_route_touching_obstacle_and_clearance_boundary():
    scene = load_scene(ROOT / "datasets/case_a.json")
    obstacle = scene["obstacles"][0]

    touching = [[1, 5, 2], [3, 5, 5], [7, 5, 5], [9, 5, 2]]
    touching_validation = validate_route(touching, scene)
    assert touching_validation["valid"] is False
    assert touching_validation["checks"]["obstacle_clearance"] is False
    assert segment_box_distance([3, 5, 5], [7, 5, 5], obstacle) < 1e-6

    # Segment at y=7.5 is exactly clearance=0.5 from O1's y max of 7.
    at_boundary = [[1, 5, 2], [3.3, 7.5, 2], [6.7, 7.5, 2], [9, 5, 2]]
    boundary_validation = validate_route(at_boundary, scene)
    assert boundary_validation["valid"] is True
    assert boundary_validation["min_clearance_m"] == pytest.approx(0.5, abs=1e-4)

    # Slightly closer than required clearance must be rejected.
    inside_boundary = [[1, 5, 2], [3.3, 7.499, 2], [6.7, 7.499, 2], [9, 5, 2]]
    inside_validation = validate_route(inside_boundary, scene)
    assert inside_validation["valid"] is False
    assert inside_validation["checks"]["obstacle_clearance"] is False


def narrow_passage_scene(gap_bottom=2.0, gap_top=3.0):
    return {
        "id": "narrow",
        "bounds": {"min": [0, 0, 0], "max": [10, 10, 5]},
        "start": [1, 5, 2],
        "goal": [9, 5, 2],
        "max_altitude": 4,
        "max_distance": 30,
        "clearance": 0.5,
        "obstacles": [
            {"id": "O1", "min": [4, 0, 0], "max": [6, gap_bottom, 5]},
            {"id": "O2", "min": [4, gap_top, 0], "max": [6, 10, 5]},
        ],
        "preference": "shortest",
    }


def test_narrow_passage_at_exact_clearance_width_is_usable():
    scene = narrow_passage_scene()
    candidates = generate_routes(scene)
    valid_candidates = [
        route for route in candidates if validate_route(route, scene)["valid"]
    ]
    assert valid_candidates, "expected a route through the 1.0 m gap"

    result = plan_routes(scene, request="Find routes through the gap")
    assert result["status"] in ("ok", "partial")
    assert len(result["routes"]) >= 1
    for route in result["routes"]:
        validation = validate_route(route["waypoints"], scene)
        assert validation["valid"] is True
        assert validation["min_clearance_m"] >= 0.5 - 1e-6
        # The route must cross the gap x in [4, 6] with y in [2, 3].
        crosses_gap = False
        for a, b in zip(route["waypoints"], route["waypoints"][1:]):
            if (a[0] - 5) * (b[0] - 5) <= 0 and abs(a[0] - b[0]) > 1e-9:
                t = (5 - a[0]) / (b[0] - a[0]) if a[0] != b[0] else 0.0
                y = a[1] + t * (b[1] - a[1])
                if 2.0 - 1e-6 <= y <= 3.0 + 1e-6:
                    crosses_gap = True
        assert crosses_gap


def test_too_narrow_passage_is_unproven_search_exhaustion():
    scene = narrow_passage_scene(gap_bottom=2.1, gap_top=2.9)
    assert check_infeasible(scene) is None
    result = plan_routes(scene, request="Find routes through the gap")
    assert result["status"] == "not_found"
    assert result["shortfall"]["kind"] == "budget_exhausted"
    assert result["shortfall"]["code"] == "SEARCH_BUDGET_EXHAUSTED"
    assert result["routes"] == []
    assert result["attempts"] == 12


def test_altitude_boundary_is_inclusive_and_above_is_rejected():
    scene = load_scene(ROOT / "datasets/case_b.json")
    at_limit = [
        [1, 5, 2],
        [3.3, 7.5, 4],
        [6.7, 7.5, 4],
        [9, 5, 2],
    ]
    validation = validate_route(at_limit, scene)
    assert validation["valid"] is True
    assert validation["checks"]["altitude"] is True

    above_limit = copy.deepcopy(at_limit)
    above_limit[1][2] = 4.01
    above_limit[2][2] = 4.01
    above_validation = validate_route(above_limit, scene)
    assert above_validation["valid"] is False
    assert above_validation["checks"]["altitude"] is False


def test_max_distance_boundary_is_inclusive_and_slight_overflow_rejected():
    scene = copy.deepcopy(load_scene(ROOT / "datasets/case_a.json"))
    scene["obstacles"] = []
    direct = [[1, 5, 2], [9, 5, 2]]

    scene["max_distance"] = 8.0
    validation = validate_route(direct, scene)
    assert validation["valid"] is True
    assert validation["length_m"] == pytest.approx(8.0, abs=1e-6)
    assert validation["checks"]["distance"] is True
    assert check_infeasible(scene) is None

    scene["max_distance"] = 7.999
    overflow = validate_route(direct, scene)
    assert overflow["valid"] is False
    assert overflow["checks"]["distance"] is False
    assert "distance" in overflow["failed_checks"]

    proof = check_infeasible(scene)
    assert proof["kind"] == "proven"
    assert proof["code"] == "DISTANCE_LIMIT"
    result = plan_routes(scene, request="Find route")
    assert result["status"] == "infeasible"
    assert result["shortfall"]["code"] == "DISTANCE_LIMIT"


def test_duplicate_routes_do_not_count_as_distinct_alternatives():
    scene = load_scene(ROOT / "datasets/case_a.json")
    route_top = [[1, 5, 2], [3.4, 7.6, 2], [6.6, 7.6, 2], [9, 5, 2]]
    route_bottom = [[1, 5, 2], [3.4, 2.4, 2], [6.6, 2.4, 2], [9, 5, 2]]
    assert validate_route(route_top, scene)["valid"] is True
    assert validate_route(route_bottom, scene)["valid"] is True

    def duplicates_generator(scene_arg, strategy="primary"):
        return [
            copy.deepcopy(route_top),
            copy.deepcopy(route_top),
            copy.deepcopy(route_bottom),
            copy.deepcopy(route_bottom),
        ]

    result = plan_routes(
        scene,
        request="Find three routes",
        generator_func=duplicates_generator,
    )
    assert result["status"] == "partial"
    assert len(result["routes"]) == 2
    assert len({json.dumps(r["waypoints"]) for r in result["routes"]}) == 2
    assert [r["rank"] for r in result["routes"]] == [1, 2]
    assert result["recommended_route_id"] == "R1"
    assert result["shortfall"]["kind"] == "budget_exhausted"
    assert result["shortfall"]["code"] == "FEWER_DISTINCT_ROUTES_EXIST"
    assert result["attempts"] == 12


def test_shortest_and_clearance_preference_pick_actual_best_without_constraint_changes():
    scene_short = load_scene(ROOT / "datasets/case_b.json")
    scene_clear = copy.deepcopy(scene_short)
    scene_clear["preference"] = "clearance"

    shortest = plan_routes(scene_short, request="Find three routes")
    clearance = plan_routes(scene_clear, request="Find three routes")
    assert shortest["status"] == "ok"
    assert clearance["status"] == "ok"
    assert shortest["preference"] == "shortest"
    assert clearance["preference"] == "clearance"
    assert shortest["constraints_applied"] == clearance["constraints_applied"]

    shortest_lengths = [r["length_m"] for r in shortest["routes"]]
    for a, b in itertools.pairwise(shortest_lengths):
        assert a <= b + 0.001
    clearance_values = [r["min_clearance_m"] for r in clearance["routes"]]
    for a, b in itertools.pairwise(clearance_values):
        assert a >= b - 0.001
    assert clearance["routes"][0]["min_clearance_m"] >= shortest["routes"][0][
        "min_clearance_m"
    ]


def test_malformed_scene_and_session_files_return_schema_valid_input_errors(tmp_path):
    out_scene = tmp_path / "malformed_scene.json"
    bad_scene = tmp_path / "bad_scene.json"
    bad_scene.write_text("{not json", encoding="utf-8")
    code = cli_main(
        [
            "--scene", str(bad_scene),
            "--request", "Find routes",
            "--out", str(out_scene),
            "--provider", "mock",
            "--log-file", str(tmp_path / "scene_log.jsonl"),
        ]
    )
    assert code == 0
    scene_result = json.loads(out_scene.read_text(encoding="utf-8"))
    assert scene_result["status"] == "error"
    assert scene_result["error"]["code"] == "MALFORMED_INPUT"
    assert validate_result(scene_result) == []

    missing_field_scene = tmp_path / "missing_field.json"
    missing_field_scene.write_text(json.dumps({"id": "X"}), encoding="utf-8")
    out_missing = tmp_path / "missing_field_result.json"
    code = cli_main(
        [
            "--scene", str(missing_field_scene),
            "--request", "Find routes",
            "--out", str(out_missing),
            "--provider", "mock",
            "--log-file", str(tmp_path / "missing_log.jsonl"),
        ]
    )
    assert code == 0
    missing_result = json.loads(out_missing.read_text(encoding="utf-8"))
    assert missing_result["status"] == "error"
    assert missing_result["error"]["code"] == "MALFORMED_INPUT"
    assert validate_result(missing_result) == []

    bad_session = tmp_path / "bad_session.json"
    bad_session.write_text("{broken session", encoding="utf-8")
    out_session = tmp_path / "session_error_result.json"
    code = cli_main(
        [
            "--scene", str(ROOT / "datasets/case_a.json"),
            "--session", str(bad_session),
            "--request", "Find routes",
            "--out", str(out_session),
            "--provider", "mock",
            "--log-file", str(tmp_path / "session_log.jsonl"),
        ]
    )
    assert code == 0
    session_result = json.loads(out_session.read_text(encoding="utf-8"))
    assert session_result["status"] == "error"
    assert session_result["error"]["code"] == "MALFORMED_INPUT"
    assert validate_result(session_result) == []


def test_session_persistence_preference_changes_and_case_switching(tmp_path):
    scene_a = load_scene(ROOT / "datasets/case_a.json")
    state = SessionState(
        scene_a,
        scene_path=str(ROOT / "datasets/case_a.json"),
        scene_dir=str(ROOT / "datasets"),
    )
    state.update_constraints({"max_altitude": 4, "max_distance": 25})
    state.update_constraints({"preference": "clearance"})
    state.record_result("first request", {"status": "ok", "routes": [], "attempts": 1})

    session_path = tmp_path / "session.json"
    state.save(session_path)
    loaded = SessionState.load(
        session_path,
        fallback_scene_path=str(ROOT / "datasets/case_a.json"),
    )
    assert loaded.scene["preference"] == "clearance"
    assert loaded.scene["max_altitude"] == 4
    assert loaded.scene["max_distance"] == 25
    assert loaded.history == state.history
    assert loaded.last_result == state.last_result

    loaded.resolve_case("B", fields=["id", "obstacles"])
    assert loaded.scene["id"] == "B"
    assert [o["id"] for o in loaded.scene["obstacles"]] == ["O1", "O2"]
    assert loaded.scene["max_altitude"] == 4
    assert loaded.scene["max_distance"] == 25
    assert loaded.scene["preference"] == "clearance"
    assert loaded.scene["start"] == scene_a["start"]
    assert loaded.scene["goal"] == scene_a["goal"]

    # Preference-only update must not reset case B obstacles/constraints.
    loaded.update_constraints({"preference": "shortest"})
    assert loaded.scene["preference"] == "shortest"
    assert loaded.scene["max_altitude"] == 4
    assert [o["id"] for o in loaded.scene["obstacles"]] == ["O1", "O2"]

    loaded.resolve_case("A", fields=["id", "obstacles"])
    assert loaded.scene["id"] == "A"
    assert [o["id"] for o in loaded.scene["obstacles"]] == ["O1"]
    assert loaded.scene["max_altitude"] == 4
    assert loaded.scene["max_distance"] == 25


class OneShotLLM:
    name = "one-shot"

    def __init__(self, tool_name, arguments):
        self.tool_name = tool_name
        self.arguments = arguments
        self.calls = 0

    def chat(self, messages, tools):
        self.calls += 1
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "name": self.tool_name,
                    "arguments": self.arguments,
                }
            ],
        }


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("update_constraints", {"unknown_field": 1}),
        ("update_constraints", {"max_altitude": "high"}),
        ("plan_routes", {"request": 123}),
        ("add_obstacle", {"id": "X", "min": [0, 0, 0]}),
        ("switch_case", {"case_reference": "Z"}),
        ("get_session_constraints", [1, 2, 3]),
    ],
)
def test_invalid_tool_arguments_are_rejected_without_retry(tool_name, arguments):
    scene = load_scene(ROOT / "datasets/case_a.json")
    state = SessionState(
        scene,
        scene_path=str(ROOT / "datasets/case_a.json"),
        scene_dir=str(ROOT / "datasets"),
    )
    llm = OneShotLLM(tool_name, arguments)
    agent = NavigationAgent(state=state, llm_provider=llm)
    result = agent.run("Find routes")
    assert result["status"] == "error"
    assert result["error"]["code"] == "MALFORMED_INPUT"
    assert result["routes"] == []
    assert llm.calls == 1
    assert validate_result(result) == []


def test_proven_infeasibility_versus_unproven_budget_exhaustion():
    case_c = load_scene(ROOT / "datasets/case_c.json")
    proof = check_infeasible(case_c)
    assert proof["kind"] == "proven"
    assert proof["code"] == "WALL_SEPARATES_START_GOAL"
    proven = plan_routes(case_c, request="Find three routes")
    assert proven["status"] == "infeasible"
    assert proven["shortfall"]["kind"] == "proven"
    assert proven["routes"] == []
    assert proven["recommended_route_id"] is None

    case_a = load_scene(ROOT / "datasets/case_a.json")
    assert check_infeasible(case_a) is None

    def empty_generator(scene_arg, strategy="primary"):
        return []

    unproven = plan_routes(
        case_a,
        request="Find three routes",
        generator_func=empty_generator,
    )
    assert unproven["status"] == "not_found"
    assert unproven["shortfall"]["kind"] == "budget_exhausted"
    assert unproven["shortfall"]["code"] == "SEARCH_BUDGET_EXHAUSTED"
    assert unproven["routes"] == []
    assert unproven["attempts"] == 12
