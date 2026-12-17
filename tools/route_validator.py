import math

from tools.geometry import (
    euclidean_distance,
    route_length,
    segment_box_distance,
)

TOLERANCE = 1e-6


def validate_route(waypoints, scene):
    """
    Validate a complete 3D route against scene constraints.

    Returns:
        Dictionary containing validity, failed checks,
        computed length and minimum clearance.
    """

    checks = {
        "obstacle_clearance": True,
        "bounds": True,
        "altitude": True,
        "distance": True
    }

    errors = []

    # Check waypoint count
    if not isinstance(waypoints, list) or not (2 <= len(waypoints) <= 30):
        return {
            "valid": False,
            "checks": {key: False for key in checks},
            "failed_checks": ["bounds"],
            "errors": ["Route must contain between 2 and 30 waypoints"],
            "length_m": 0.0,
            "min_clearance_m": 0.0
        }

    # Validate waypoint format
    for point in waypoints:
        if (
            not isinstance(point, (list, tuple))
            or len(point) != 3
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                for v in point
            )
        ):
            return {
                "valid": False,
                "checks": {key: False for key in checks},
                "failed_checks": ["bounds"],
                "errors": ["Invalid waypoint format"],
                "length_m": 0.0,
                "min_clearance_m": 0.0
            }

    # Check route endpoints
    if (
        euclidean_distance(waypoints[0], scene["start"]) > TOLERANCE
        or euclidean_distance(waypoints[-1], scene["goal"]) > TOLERANCE
    ):
        checks["bounds"] = False
        errors.append("Route must begin at start and end at goal")

    lower = scene["bounds"]["min"]
    upper = scene["bounds"]["max"]
    max_altitude = scene["max_altitude"]
    required_clearance = scene["clearance"]

    # Check all waypoints against boundaries and altitude
    for index, point in enumerate(waypoints):

        for axis in range(3):
            if (
                point[axis] < lower[axis] - TOLERANCE
                or point[axis] > upper[axis] + TOLERANCE
            ):
                checks["bounds"] = False
                errors.append(
                    f"Waypoint {index} violates environment bounds"
                )
                break

        if point[2] > max_altitude + TOLERANCE:
            checks["altitude"] = False
            errors.append(
                f"Waypoint {index} exceeds maximum altitude"
            )

    # Calculate complete route length
    total_length = route_length(waypoints)

    if total_length > scene["max_distance"] + TOLERANCE:
        checks["distance"] = False
        errors.append("Route exceeds maximum distance")

    # Calculate minimum clearance across EVERY segment
    minimum_clearance = float("inf")

    for index in range(len(waypoints) - 1):

        a = waypoints[index]
        b = waypoints[index + 1]

        for obstacle in scene["obstacles"]:

            distance = segment_box_distance(a, b, obstacle)

            minimum_clearance = min(
                minimum_clearance,
                distance
            )

            if distance + TOLERANCE < required_clearance:
                checks["obstacle_clearance"] = False
                errors.append(
                    f"Segment {index} violates clearance "
                    f"from obstacle {obstacle['id']}"
                )

    if minimum_clearance == float("inf"):
        minimum_clearance = 0.0

    failed_checks = [
        name for name, passed in checks.items()
        if not passed
    ]

    return {
        "valid": all(checks.values()),
        "checks": checks,
        "failed_checks": failed_checks,
        "errors": errors,
        "length_m": round(total_length, 6),
        "min_clearance_m": round(minimum_clearance, 6)
    }
