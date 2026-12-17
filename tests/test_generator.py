from core.scene_loader import load_scene
from tools.metrics import routes_distinct
from tools.route_generator import generate_routes, segment_clear
from tools.route_validator import validate_route


def test_case_a_generates_three_distinct_valid_routes():
    scene = load_scene("datasets/case_a.json")
    candidates = generate_routes(scene)
    valid = []
    for waypoints in candidates:
        validation = validate_route(waypoints, scene)
        assert len(waypoints) <= 30
        if validation["valid"]:
            valid.append(waypoints)
    distinct = []
    for waypoints in valid:
        if all(routes_distinct(waypoints, other) for other in distinct):
            distinct.append(waypoints)
    assert len(distinct) >= 3


def test_case_b_handles_multiple_obstacles_and_feasible_gap():
    scene = load_scene("datasets/case_b.json")
    candidates = generate_routes(scene)
    valid = [
        waypoints
        for waypoints in candidates
        if validate_route(waypoints, scene)["valid"]
    ]
    assert len(valid) >= 2
    for waypoints in valid:
        assert len(waypoints) <= 30
        assert validate_route(waypoints, scene)["min_clearance_m"] >= 0.5 - 1e-6


def test_case_c_generates_no_valid_route():
    scene = load_scene("datasets/case_c.json")
    candidates = generate_routes(scene)
    assert all(not validate_route(waypoints, scene)["valid"] for waypoints in candidates)


def test_segment_clearance_and_bounds_altitude_checks():
    scene = load_scene("datasets/case_a.json")
    assert not segment_clear([1, 5, 2], [9, 5, 2], scene)
    assert segment_clear([1, 5, 2], [3.4, 7.6, 2], scene)
    assert not segment_clear([1, 5, 2], [5, 5, 10], scene)
    assert not segment_clear([1, 5, 2], [11, 5, 2], scene)


def test_validator_enforces_waypoint_limit_format_and_finite_values():
    scene = load_scene("datasets/case_a.json")
    too_many = [[1, 5, 2]] + [[2 + i * 0.1, 5, 2] for i in range(30)] + [[9, 5, 2]]
    assert validate_route(too_many, scene)["valid"] is False
    assert validate_route([[1, 5, 2], [9, 5, 2], [float("nan"), 0, 0]], scene)["valid"] is False
    assert validate_route([[1, 5, 2]], scene)["valid"] is False
    assert validate_route([[1, 5, 2], [9, 5, "x"]], scene)["valid"] is False


def test_clearance_preference_generates_high_clearance_route():
    scene = load_scene("datasets/case_b.json")
    scene["preference"] = "clearance"
    candidates = generate_routes(scene)
    valid = [
        validate_route(w, scene)
        for w in candidates
        if validate_route(w, scene)["valid"]
    ]
    assert max(v["min_clearance_m"] for v in valid) >= 1.5


def test_wide_and_tight_strategies_work_without_hardcoding():
    scene = load_scene("datasets/case_a.json")
    for strategy in ("tight", "wide", "clearance"):
        candidates = generate_routes(scene, strategy=strategy)
        assert any(validate_route(w, scene)["valid"] for w in candidates)
