
from core.scene_loader import load_scene
from tools.route_validator import validate_route


def test_valid_route():
    scene = load_scene("datasets/case_a.json")

    route = [
        [1, 5, 2],
        [3.4, 7.6, 2],
        [6.6, 7.6, 2],
        [9, 5, 2]
    ]

    result = validate_route(route, scene)

    assert result["valid"] is True
    assert result["failed_checks"] == []


def test_direct_route_through_obstacle():
    scene = load_scene("datasets/case_a.json")

    route = [
        [1, 5, 2],
        [9, 5, 2]
    ]

    result = validate_route(route, scene)

    assert result["valid"] is False
    assert "obstacle_clearance" in result["failed_checks"]


def test_altitude_violation():
    scene = load_scene("datasets/case_a.json")

    route = [
        [1, 5, 2],
        [5, 8, 10],
        [9, 5, 2]
    ]

    result = validate_route(route, scene)

    assert result["valid"] is False
    assert "altitude" in result["failed_checks"]


def test_distance_violation():
    scene = load_scene("datasets/case_a.json")
    scene["max_distance"] = 5

    route = [
        [1, 5, 2],
        [3.4, 7.6, 2],
        [6.6, 7.6, 2],
        [9, 5, 2]
    ]

    result = validate_route(route, scene)

    assert result["valid"] is False
    assert "distance" in result["failed_checks"]


def test_bounds_violation():
    scene = load_scene("datasets/case_a.json")

    route = [
        [1, 5, 2],
        [3, 11, 2],
        [9, 5, 2]
    ]

    result = validate_route(route, scene)

    assert result["valid"] is False
    assert "bounds" in result["failed_checks"]
