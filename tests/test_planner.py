from core.planner import check_infeasible, plan_routes
from core.scene_loader import load_scene


def test_planner_public_cases():
    scene_a = load_scene("datasets/case_a.json")
    result_a = plan_routes(scene_a, request="Find three routes and recommend the shortest.")
    assert result_a["status"] == "ok"
    assert result_a["attempts"] <= 12
    assert len(result_a["routes"]) == 3
    assert [r["rank"] for r in result_a["routes"]] == [1, 2, 3]
    assert result_a["recommended_route_id"] == "R1"
    assert 10.0 <= result_a["routes"][0]["length_m"] <= 10.5

    scene_b = load_scene("datasets/case_b.json")
    result_b = plan_routes(scene_b, request="Replan around restrictions.")
    assert result_b["status"] == "ok"
    assert len(result_b["routes"]) == 3
    assert result_b["constraints_applied"]["obstacle_ids"] == ["O1", "O2"]

    scene_c = load_scene("datasets/case_c.json")
    result_c = plan_routes(scene_c, request="Find routes.")
    assert result_c["status"] == "infeasible"
    assert result_c["shortfall"]["kind"] == "proven"
    assert result_c["shortfall"]["code"] == "WALL_SEPARATES_START_GOAL"
    assert result_c["routes"] == []
    assert result_c["recommended_route_id"] is None


def test_clearance_ranking_case_b():
    scene = load_scene("datasets/case_b.json")
    scene["preference"] = "clearance"
    result = plan_routes(scene, request="greatest clearance")
    assert result["status"] == "ok"
    clearances = [r["min_clearance_m"] for r in result["routes"]]
    assert clearances == sorted(clearances, reverse=True)
    assert clearances[0] >= 2.9


def test_max_attempts_and_not_found_status():
    scene = load_scene("datasets/case_a.json")
    calls = {"count": 0}

    def bad_generator(scene_arg, strategy="primary"):
        calls["count"] += 1
        return [[[1, 5, 2], [9, 5, 2]]]

    result = plan_routes(scene, request="find route", generator_func=bad_generator)
    assert result["status"] == "not_found"
    assert result["attempts"] == 12
    assert result["max_attempts"] == 12
    assert result["shortfall"]["kind"] == "budget_exhausted"
    assert calls["count"] == 12
    assert result["rejected_routes"]


def test_partial_when_fewer_than_three_distinct_routes():
    scene = load_scene("datasets/case_a.json")
    valid = [[1, 5, 2], [3.4, 7.6, 2], [6.6, 7.6, 2], [9, 5, 2]]

    def one_route_generator(scene_arg, strategy="primary"):
        return [valid]

    result = plan_routes(scene, request="find routes", generator_func=one_route_generator)
    assert result["status"] == "partial"
    assert len(result["routes"]) == 1
    assert result["shortfall"]["kind"] == "budget_exhausted"
    assert result["attempts"] == 12


def test_tool_failure_bounded_retries_and_recovery():
    scene = load_scene("datasets/case_a.json")
    state = {"calls": 0}

    def flaky_generator(scene_arg, strategy="primary"):
        state["calls"] += 1
        if state["calls"] == 1:
            raise RuntimeError("simulated tool failure")
        from tools.route_generator import generate_routes

        return generate_routes(scene_arg, strategy=strategy)

    recovered = plan_routes(scene, request="find", generator_func=flaky_generator)
    assert recovered["status"] == "ok"
    assert recovered["attempts"] == 2

    def always_fail(scene_arg, strategy="primary"):
        raise RuntimeError("persistent simulated failure")

    failed = plan_routes(scene, request="find", generator_func=always_fail)
    assert failed["status"] == "error"
    assert failed["error"]["code"] == "TOOL_FAILURE"
    assert failed["attempts"] == 4  # initial call + 3 retries


def test_infeasibility_proofs_for_invalid_endpoint_and_distance():
    scene = load_scene("datasets/case_a.json")
    bad = dict(scene, start=[5, 5, 2])
    proof = check_infeasible(bad)
    assert proof["code"] == "START_OR_GOAL_INVALID"

    short = dict(scene, max_distance=1)
    result = plan_routes(short, request="find")
    assert result["status"] == "infeasible"
    assert result["shortfall"]["code"] == "DISTANCE_LIMIT"
