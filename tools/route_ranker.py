"""Deterministic ranking of validated routes."""

from functools import cmp_to_key

TIE_TOLERANCE = 0.001


def _waypoint_key(waypoints):
    return tuple(tuple(float(value) for value in point) for point in waypoints)


def _is_valid(route):
    if not isinstance(route, dict):
        return False
    validation = route.get("validation")
    if not isinstance(validation, dict):
        return False
    if validation.get("status") != "valid":
        return False
    if validation.get("valid") is False:
        return False
    checks = validation.get("checks")
    if isinstance(checks, dict) and not all(checks.values()):
        return False
    if not route.get("waypoints"):
        return False
    return "length_m" in route and "min_clearance_m" in route


def compare_routes(a, b, preference="shortest"):
    """Comparator implementing the assignment ranking rules."""

    if preference not in ("shortest", "clearance"):
        raise ValueError(f"Unsupported preference: {preference}")

    length_a = float(a["length_m"])
    length_b = float(b["length_m"])
    clearance_a = float(a["min_clearance_m"])
    clearance_b = float(b["min_clearance_m"])

    if preference == "shortest":
        if length_a + TIE_TOLERANCE < length_b:
            return -1
        if length_b + TIE_TOLERANCE < length_a:
            return 1
        # Primary values tie: prefer more clearance.
        if abs(clearance_a - clearance_b) > 1e-12:
            return -1 if clearance_a > clearance_b else 1
    else:
        if clearance_a > clearance_b + TIE_TOLERANCE:
            return -1
        if clearance_b > clearance_a + TIE_TOLERANCE:
            return 1
        # Primary values tie: prefer shorter length.
        if abs(length_a - length_b) > 1e-12:
            return -1 if length_a < length_b else 1

    count_a = len(a["waypoints"])
    count_b = len(b["waypoints"])
    if count_a != count_b:
        return -1 if count_a < count_b else 1

    key_a = _waypoint_key(a["waypoints"])
    key_b = _waypoint_key(b["waypoints"])
    if key_a < key_b:
        return -1
    if key_a > key_b:
        return 1
    return 0


def rank_routes(routes, preference="shortest", limit=None):
    """Rank only valid routes, preserving validator metrics.

    Invalid routes are never included.  Returns new dict copies with rank
    assigned (1-based).  Metrics such as length_m and min_clearance_m are
    copied unchanged from the validator output.
    """

    valid_routes = [dict(route) for route in routes if _is_valid(route)]

    valid_routes.sort(
        key=cmp_to_key(lambda a, b: compare_routes(a, b, preference))
    )

    if limit is not None:
        valid_routes = valid_routes[:limit]

    for index, route in enumerate(valid_routes, start=1):
        route["rank"] = index
    return valid_routes
