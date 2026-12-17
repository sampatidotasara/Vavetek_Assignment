"""Deterministic planning pipeline.

Connects scene constraints, candidate generation, validation, distinctness
selection, ranking and infeasibility proofs.  At most 12 planning attempts are
used; one attempt is one call to the route generator plus validation of the
returned candidates.
"""

import logging
import time

from tools.geometry import euclidean_distance, point_box_distance
from tools.metrics import DISTINCT_THRESHOLD, routes_distinct
from tools.route_generator import generate_routes
from tools.route_ranker import rank_routes
from tools.route_validator import validate_route

MAX_ATTEMPTS = 12
MAX_TOOL_RETRIES = 3
TOLERANCE = 1e-6
DEFAULT_STRATEGIES = ["primary", "clearance", "wide", "tight"]


def _log(logger, event, **fields):
    if logger is None:
        return
    payload = {"event": event}
    payload.update(fields)
    try:
        logger(payload)
    except Exception as exc:  # noqa: BLE001 - logger callback is an external boundary
        logging.getLogger(__name__).warning("Logger callback failed: %s", exc)


def _constraints_applied(scene):
    return {
        "start": [float(v) for v in scene["start"]],
        "goal": [float(v) for v in scene["goal"]],
        "max_altitude": scene["max_altitude"],
        "max_distance": scene["max_distance"],
        "clearance": scene["clearance"],
        "obstacle_ids": [obstacle["id"] for obstacle in scene["obstacles"]],
    }


def _effective_domain(scene):
    lower = [float(v) for v in scene["bounds"]["min"]]
    upper = [float(v) for v in scene["bounds"]["max"]]
    upper[2] = min(upper[2], float(scene["max_altitude"]))
    return lower, upper


def _second_axis_rectangle_covered(rectangles, lo_b, hi_b, lo_c, hi_c):
    """Check whether closed rectangles cover the full 2D domain."""

    if not rectangles:
        return False
    edges_b = {lo_b, hi_b}
    edges_c = {lo_c, hi_c}
    clipped = []
    for rb_min, rb_max, rc_min, rc_max in rectangles:
        b0 = max(lo_b, rb_min)
        b1 = min(hi_b, rb_max)
        c0 = max(lo_c, rc_min)
        c1 = min(hi_c, rc_max)
        if b0 > b1 + TOLERANCE or c0 > c1 + TOLERANCE:
            continue
        clipped.append((b0, b1, c0, c1))
        edges_b.add(b0)
        edges_b.add(b1)
        edges_c.add(c0)
        edges_c.add(c1)
    if not clipped:
        return False
    bvals = sorted(edges_b)
    cvals = sorted(edges_c)
    if len(bvals) < 2 or len(cvals) < 2:
        return False
    for bi in range(len(bvals) - 1):
        if bvals[bi + 1] - bvals[bi] <= 1e-12:
            continue
        bm = (bvals[bi] + bvals[bi + 1]) / 2.0
        for ci in range(len(cvals) - 1):
            if cvals[ci + 1] - cvals[ci] <= 1e-12:
                continue
            cm = (cvals[ci] + cvals[ci + 1]) / 2.0
            covered = any(
                b0 - TOLERANCE <= bm <= b1 + TOLERANCE
                and c0 - TOLERANCE <= cm <= c1 + TOLERANCE
                for (b0, b1, c0, c1) in clipped
            )
            if not covered:
                return False
    return True


def find_separating_barrier(scene):
    """Prove separation when obstacle boxes span a full cross-section.

    Uses only the actual obstacle boxes (a subset of the clearance-forbidden
    region whenever clearance > 0), so the proof is conservative and sound.
    """

    clearance = float(scene["clearance"])
    if clearance <= TOLERANCE:
        return None
    lower, upper = _effective_domain(scene)
    start = scene["start"]
    goal = scene["goal"]
    obstacles = scene["obstacles"]
    if not obstacles:
        return None

    for axis in range(3):
        if abs(start[axis] - goal[axis]) <= TOLERANCE:
            continue
        s = float(start[axis])
        g = float(goal[axis])
        low_side, high_side = (s, g) if s < g else (g, s)
        breakpoints = {s, g}
        for obstacle in obstacles:
            breakpoints.add(float(obstacle["min"][axis]))
            breakpoints.add(float(obstacle["max"][axis]))
        coords = sorted(breakpoints)
        for index in range(len(coords) - 1):
            a0, a1 = coords[index], coords[index + 1]
            if a1 - a0 <= 1e-12:
                continue
            mid = (a0 + a1) / 2.0
            if not (low_side + TOLERANCE < mid < high_side - TOLERANCE):
                continue
            active = [
                obstacle
                for obstacle in obstacles
                if obstacle["min"][axis] - TOLERANCE
                <= mid
                <= obstacle["max"][axis] + TOLERANCE
            ]
            if not active:
                continue
            other = [a for a in range(3) if a != axis]
            b, c = other
            rectangles = [
                (
                    obstacle["min"][b],
                    obstacle["max"][b],
                    obstacle["min"][c],
                    obstacle["max"][c],
                )
                for obstacle in active
            ]
            if _second_axis_rectangle_covered(
                rectangles, lower[b], upper[b], lower[c], upper[c]
            ):
                return {
                    "code": "WALL_SEPARATES_START_GOAL",
                    "axis": axis,
                    "plane": mid,
                    "obstacle_ids": [o["id"] for o in active],
                    "reason": (
                        "Obstacle(s) "
                        + ", ".join(o["id"] for o in active)
                        + f" span the entire cross-section of the allowed space at "
                        f"axis {'xyz'[axis]}={mid:.3f} between start and goal, so no "
                        "continuous valid route can pass."
                    ),
                }
    return None


def check_infeasible(scene):
    """Return a proven shortfall dict if the scene is provably infeasible."""

    lower, upper = _effective_domain(scene)
    clearance = float(scene["clearance"])

    for label in ("start", "goal"):
        point = [float(v) for v in scene[label]]
        for axis in range(3):
            if point[axis] < lower[axis] - TOLERANCE or point[axis] > upper[axis] + TOLERANCE:
                return {
                    "kind": "proven",
                    "code": "START_OR_GOAL_INVALID",
                    "reason": f"{label} is outside the allowed bounds or altitude cap.",
                }
        for obstacle in scene["obstacles"]:
            if point_box_distance(point, obstacle) + TOLERANCE < clearance:
                return {
                    "kind": "proven",
                    "code": "START_OR_GOAL_INVALID",
                    "reason": (
                        f"{label} violates the required clearance from obstacle "
                        f"{obstacle['id']}."
                    ),
                }

    straight_line = euclidean_distance(scene["start"], scene["goal"])
    if straight_line > float(scene["max_distance"]) + TOLERANCE:
        return {
            "kind": "proven",
            "code": "DISTANCE_LIMIT",
            "reason": (
                f"Straight-line start-goal distance {straight_line:.3f} m exceeds "
                f"the maximum distance limit {scene['max_distance']} m."
            ),
        }

    barrier = find_separating_barrier(scene)
    if barrier is not None:
        return {
            "kind": "proven",
            "code": barrier["code"],
            "reason": barrier["reason"],
        }

    return None


def _schema_safe_waypoints(waypoints):
    if not isinstance(waypoints, list) or not (2 <= len(waypoints) <= 30):
        return False
    for point in waypoints:
        if not isinstance(point, (list, tuple)) or len(point) != 3:
            return False
        for value in point:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return False
    return True


def _route_record(waypoints, validation):
    return {
        "waypoints": [[round(float(v), 6) for v in p] for p in waypoints],
        "length_m": validation["length_m"],
        "min_clearance_m": validation["min_clearance_m"],
        "validation": {
            "status": "valid",
            "checks": dict(validation["checks"]),
        },
    }


def _base_result(scene, request, status, preference):
    return {
        "schema_version": "1.0",
        "scene_id": str(scene["id"]),
        "request": request,
        "status": status,
        "preference": preference,
        "constraints_applied": _constraints_applied(scene),
        "routes": [],
        "recommended_route_id": None,
        "rejected_routes": [],
        "attempts": 0,
        "max_attempts": MAX_ATTEMPTS,
        "explanation": "",
    }


def _explain_ok(routes, preference):
    best = routes[0]
    length = round(float(best["length_m"]), 3)
    clearance = round(float(best["min_clearance_m"]), 3)
    count = len(routes)
    if preference == "shortest":
        return (
            f"{best['id']} is the shortest of {count} distinct valid routes: "
            f"{length:.3f} m with a minimum clearance of {clearance:.3f} m."
        )
    return (
        f"{best['id']} has the greatest minimum clearance of {count} distinct "
        f"valid routes: {clearance:.3f} m with a length of {length:.3f} m."
    )


def plan_routes(
    scene,
    request="",
    logger=None,
    max_attempts=MAX_ATTEMPTS,
    strategies=None,
    generator_func=None,
    preference=None,
):
    """Run the deterministic planning pipeline for one request."""

    preference = preference or scene.get("preference", "shortest")
    if preference not in ("shortest", "clearance"):
        preference = "shortest"
    max_attempts = max(1, min(int(max_attempts), MAX_ATTEMPTS))
    generator = generator_func or generate_routes
    strategy_list = list(strategies or DEFAULT_STRATEGIES)
    if not strategy_list:
        strategy_list = ["primary"]

    result = _base_result(scene, request, "not_found", preference)

    # Deterministic infeasibility proof before searching.
    proof = check_infeasible(scene)
    if proof is not None:
        result["status"] = "infeasible"
        result["shortfall"] = proof
        result["explanation"] = "Infeasible: " + proof["reason"]
        _log(logger, "decision", status="infeasible", reason=proof["reason"])
        return result

    valid_records = []
    seen_valid_keys = set()
    rejected = []
    seen_rejected_keys = set()
    selected = []
    attempts = 0
    consecutive_tool_failures = 0

    for attempt in range(1, max_attempts + 1):
        strategy = strategy_list[(attempt - 1) % len(strategy_list)]
        attempts = attempt
        _log(
            logger,
            "tool_call",
            tool="generate_routes",
            attempt=attempt,
            strategy=strategy,
        )
        started = time.time()
        try:
            candidates = generator(scene, strategy=strategy)
            if candidates is None:
                candidates = []
        except Exception as exc:  # noqa: BLE001 - generator tool boundary, logged and bounded
            consecutive_tool_failures += 1
            _log(
                logger,
                "tool_failure",
                tool="generate_routes",
                attempt=attempt,
                error=str(exc),
                retry=consecutive_tool_failures,
            )
            if consecutive_tool_failures <= MAX_TOOL_RETRIES and attempt < max_attempts:
                continue
            result["status"] = "error"
            result["attempts"] = attempts
            result["error"] = {
                "code": "TOOL_FAILURE",
                "message": f"Route generator failed after bounded retries: {exc}",
            }
            result["explanation"] = (
                "Error: route generation failed after bounded retries; no route "
                "was returned."
            )
            _log(
                logger,
                "decision",
                status="error",
                reason=str(exc),
                attempts=attempts,
            )
            return result

        consecutive_tool_failures = 0
        _log(
            logger,
            "tool_result",
            tool="generate_routes",
            attempt=attempt,
            candidates=len(candidates),
            elapsed_ms=int((time.time() - started) * 1000),
        )

        new_valid = 0
        for candidate_index, waypoints in enumerate(candidates):
            validation = validate_route(waypoints, scene)
            if validation["valid"]:
                record = _route_record(waypoints, validation)
                waypoint_key = tuple(tuple(p) for p in record["waypoints"])
                if waypoint_key not in seen_valid_keys:
                    seen_valid_keys.add(waypoint_key)
                    valid_records.append(record)
                    new_valid += 1
                _log(
                    logger,
                    "validation",
                    attempt=attempt,
                    candidate=candidate_index,
                    valid=True,
                    length_m=validation["length_m"],
                    min_clearance_m=validation["min_clearance_m"],
                )
            else:
                _log(
                    logger,
                    "validation",
                    attempt=attempt,
                    candidate=candidate_index,
                    valid=False,
                    failed_checks=validation["failed_checks"],
                )
                if (
                    len(rejected) < 30
                    and _schema_safe_waypoints(waypoints)
                    and validation["failed_checks"]
                ):
                    rejected_key = (
                        tuple(tuple(round(float(v), 6) for v in p) for p in waypoints),
                        tuple(validation["failed_checks"]),
                    )
                    if rejected_key not in seen_rejected_keys:
                        seen_rejected_keys.add(rejected_key)
                        rejected.append(
                            {
                                "id": f"X{len(rejected) + 1}",
                                "waypoints": [
                                    [round(float(v), 6) for v in p] for p in waypoints
                                ],
                                "failed_checks": list(validation["failed_checks"]),
                            }
                        )

        # Rank all valid routes, then greedily choose up to 3 mutually
        # distinct routes in rank order.
        ranked = rank_routes(valid_records, preference=preference)
        selection = []
        for route in ranked:
            if all(
                routes_distinct(
                    route["waypoints"], existing["waypoints"],
                    threshold=DISTINCT_THRESHOLD,
                )
                for existing in selection
            ):
                selection.append(route)
            if len(selection) == 3:
                break

        _log(
            logger,
            "attempt_summary",
            attempt=attempt,
            strategy=strategy,
            new_valid=new_valid,
            total_valid=len(valid_records),
            distinct_selected=len(selection),
        )

        if len(selection) == 3:
            selected = selection
            break
        selected = selection

    result["attempts"] = attempts
    result["rejected_routes"] = rejected

    if len(selected) == 3:
        result["status"] = "ok"
        # Prepare output route records (ranked, stable ids, 3-decimal metrics).
        output_routes = []
        for index, route in enumerate(selected, start=1):
            output_routes.append(
                {
                    "id": f"R{index}",
                    "rank": index,
                    "waypoints": route["waypoints"],
                    "length_m": round(float(route["length_m"]), 3),
                    "min_clearance_m": round(float(route["min_clearance_m"]), 3),
                    "validation": route["validation"],
                }
            )
        result["routes"] = output_routes
        result["recommended_route_id"] = output_routes[0]["id"]
        result["explanation"] = _explain_ok(output_routes, preference)
        _log(
            logger,
            "decision",
            status="ok",
            recommended=output_routes[0]["id"],
            attempts=attempts,
            routes=len(output_routes),
        )
        return result

    if selected:
        result["status"] = "partial"
        output_routes = []
        for index, route in enumerate(selected, start=1):
            output_routes.append(
                {
                    "id": f"R{index}",
                    "rank": index,
                    "waypoints": route["waypoints"],
                    "length_m": round(float(route["length_m"]), 3),
                    "min_clearance_m": round(float(route["min_clearance_m"]), 3),
                    "validation": route["validation"],
                }
            )
        result["routes"] = output_routes
        result["recommended_route_id"] = output_routes[0]["id"]
        result["shortfall"] = {
            "kind": "budget_exhausted",
            "code": "FEWER_DISTINCT_ROUTES_EXIST",
            "reason": (
                f"Found {len(output_routes)} distinct valid route(s) after "
                f"{attempts} planning attempt(s); the search budget was exhausted "
                "and fewer than three distinct routes could be confirmed."
            ),
        }
        best = output_routes[0]
        result["explanation"] = (
            f"Only {len(output_routes)} distinct valid route(s) were found after "
            f"{attempts} attempts. {best['id']} is recommended with length "
            f"{round(float(best['length_m']), 3):.3f} m and minimum clearance "
            f"{round(float(best['min_clearance_m']), 3):.3f} m."
        )
        _log(
            logger,
            "decision",
            status="partial",
            attempts=attempts,
            routes=len(output_routes),
        )
        return result

    result["status"] = "not_found"
    result["shortfall"] = {
        "kind": "budget_exhausted",
        "code": "SEARCH_BUDGET_EXHAUSTED",
        "reason": (
            f"No valid route was found after {attempts} planning attempt(s) and "
            "no proof of infeasibility was established."
        ),
    }
    result["explanation"] = (
        f"No valid route was found after {attempts} planning attempts; "
        "infeasibility could not be proven."
    )
    _log(logger, "decision", status="not_found", attempts=attempts)
    return result


def make_error_result(scene, request, code, message):
    """Build a schema-compliant error result (constraints may be null)."""

    preference = None
    constraints = None
    scene_id = "unknown"
    if isinstance(scene, dict):
        scene_id = str(scene.get("id", "unknown") or "unknown")
        preference = scene.get("preference")
        if preference not in ("shortest", "clearance"):
            preference = None
        if all(
            key in scene
            for key in ("start", "goal", "max_altitude", "max_distance",
                        "clearance", "obstacles")
        ):
            constraints = _constraints_applied(scene)
    return {
        "schema_version": "1.0",
        "scene_id": scene_id,
        "request": request if isinstance(request, str) else "",
        "status": "error",
        "preference": preference,
        "constraints_applied": constraints,
        "routes": [],
        "recommended_route_id": None,
        "rejected_routes": [],
        "attempts": 0,
        "max_attempts": MAX_ATTEMPTS,
        "error": {"code": code, "message": message or "Unknown error"},
        "explanation": f"Error: {message or 'Unknown error'}",
    }
