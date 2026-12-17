from tools.metrics import routes_distinct, sample_route
from tools.route_ranker import rank_routes

VALID_CHECKS = {
    "obstacle_clearance": True,
    "bounds": True,
    "altitude": True,
    "distance": True,
}


def route(waypoints, length, clearance, valid=True):
    item = {
        "waypoints": waypoints,
        "length_m": length,
        "min_clearance_m": clearance,
        "validation": {
            "status": "valid" if valid else "invalid",
            "checks": dict(VALID_CHECKS) if valid else {k: False for k in VALID_CHECKS},
        },
    }
    if not valid:
        item["validation"]["status"] = "invalid"
    return item


def test_shortest_prefers_shorter_and_excludes_invalid():
    routes = [
        route([[0, 0, 0], [1, 0, 0]], 5.0, 0.5),
        route([[0, 0, 0], [2, 0, 0]], 4.0, 0.5),
        route([[0, 0, 0], [3, 0, 0]], 1.0, 2.0, valid=False),
    ]
    ranked = rank_routes(routes, preference="shortest")
    assert [r["length_m"] for r in ranked] == [4.0, 5.0]
    assert [r["rank"] for r in ranked] == [1, 2]


def test_tie_breaking_shortest_then_clearance_then_waypoints_then_lexicographic():
    routes = [
        route([[0, 0, 0], [5, 0, 0]], 10.0, 0.5),
        route([[0, 0, 0], [5, 0, 0]], 10.0004, 0.8),
        route([[0, 0, 0], [4, 0, 0], [5, 0, 0]], 10.0002, 0.8),
        route([[0, 0, 0], [4.5, 0, 0], [5, 0, 0]], 10.0001, 0.8),
        route([[0, 0, 0], [3, 0, 0], [5, 0, 0]], 10.0003, 0.8),
    ]
    ranked = rank_routes(routes, preference="shortest")
    # Primary within 0.001 is a tie, then clearance desc, then fewer
    # waypoints, then lexicographic waypoint order.
    assert ranked[0]["waypoints"] == [[0, 0, 0], [5, 0, 0]]
    assert ranked[0]["min_clearance_m"] == 0.8
    assert ranked[0]["length_m"] == 10.0004
    assert [r["waypoints"][1][0] for r in ranked[1:4]] == [3, 4, 4.5]
    assert ranked[-1]["min_clearance_m"] == 0.5


def test_clearance_preference_and_metric_preservation():
    routes = [
        route([[0, 0, 0], [1, 0, 0], [2, 0, 0]], 15.0, 1.0),
        route([[0, 0, 0], [4, 0, 0]], 12.0, 1.0005),
        route([[0, 0, 0], [3, 0, 0]], 11.0, 0.8),
    ]
    ranked = rank_routes(routes, preference="clearance")
    # 1.0005 and 1.0 tie within 0.001 -> shorter length wins.
    assert ranked[0]["min_clearance_m"] == 1.0005
    assert ranked[0]["length_m"] == 12.0
    assert ranked[1]["min_clearance_m"] == 1.0
    assert ranked[1]["length_m"] == 15.0
    assert ranked[2]["min_clearance_m"] == 0.8
    assert ranked[2]["length_m"] == 11.0


def test_distinctness_requires_1_5m_separation_both_directions():
    a = [[0, 0, 0], [10, 0, 0]]
    b = [[0, 1, 0], [10, 1, 0]]
    c = [[0, 2.0, 0], [10, 2.0, 0]]
    assert not routes_distinct(a, b)
    assert routes_distinct(a, c)
    assert routes_distinct(a, a) is False
    sampled = sample_route(a, step=0.02)
    assert len(sampled) >= 501
    assert sampled[0] == [0.0, 0.0, 0.0]
    assert sampled[-1] == [10.0, 0.0, 0.0]
