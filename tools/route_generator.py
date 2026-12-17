"""Deterministic 3D route generation using a visibility roadmap.

The generator works for any scene matching the supplied schema.  It builds a
roadmap of free-space waypoints around axis-aligned obstacles (expanded by the
required clearance), searches it with Dijkstra, and produces diverse candidate
routes.  Validation is intentionally left to tools.route_validator so every
candidate is checked by the same deterministic rules.
"""

import heapq
import itertools
import math

from tools.geometry import (
    euclidean_distance,
    point_box_distance,
    segment_box_distance,
)

TOLERANCE = 1e-6
BOUNDS_TOL = 1e-9
ROUND_DIGITS = 6


def _round_point(point):
    return [round(float(value), ROUND_DIGITS) for value in point]


def _dedupe(values, tolerance=1e-7):
    result = []
    for value in sorted(values):
        if not result or abs(value - result[-1]) > tolerance:
            result.append(value)
    return result


def _effective_bounds(scene):
    lower = [float(v) for v in scene["bounds"]["min"]]
    upper = [float(v) for v in scene["bounds"]["max"]]
    upper[2] = min(upper[2], float(scene["max_altitude"]))
    return lower, upper


def point_free(point, scene, clearance=None):
    """True when a point is inside bounds/altitude and clear of obstacles."""

    if clearance is None:
        clearance = float(scene["clearance"])
    lower, upper = _effective_bounds(scene)
    for axis in range(3):
        if point[axis] < lower[axis] - BOUNDS_TOL:
            return False
        if point[axis] > upper[axis] + BOUNDS_TOL:
            return False
    for obstacle in scene["obstacles"]:
        if point_box_distance(point, obstacle) + TOLERANCE < clearance:
            return False
    return True


def _segment_intersects_aabb(a, b, box_min, box_max):
    """Slab test: does segment AB intersect an axis-aligned box?"""

    t_min = 0.0
    t_max = 1.0
    for axis in range(3):
        origin = a[axis]
        direction = b[axis] - a[axis]
        low = box_min[axis]
        high = box_max[axis]
        if abs(direction) < 1e-15:
            if origin < low or origin > high:
                return False
            continue
        inv = 1.0 / direction
        t1 = (low - origin) * inv
        t2 = (high - origin) * inv
        if t1 > t2:
            t1, t2 = t2, t1
        t_min = max(t_min, t1)
        t_max = min(t_max, t2)
        if t_min > t_max:
            return False
    return True


def segment_clear(a, b, scene, clearance=None):
    """Check a complete segment against obstacle clearance.

    Bounds and altitude are convex constraints, so endpoints being free
    implies every point of the segment is also inside them.
    """

    if clearance is None:
        clearance = float(scene["clearance"])

    if not point_free(a, scene, clearance) or not point_free(b, scene, clearance):
        return False

    for obstacle in scene["obstacles"]:
        # Expanded AABB is a superset of the forbidden rounded box.  If the
        # segment misses it entirely, clearance is guaranteed.
        box_min = [obstacle["min"][i] - clearance for i in range(3)]
        box_max = [obstacle["max"][i] + clearance for i in range(3)]
        if not _segment_intersects_aabb(a, b, box_min, box_max):
            continue
        distance = segment_box_distance(a, b, obstacle)
        if distance + TOLERANCE < clearance:
            return False
    return True


def _side_values(scene, obstacle, axis, lower, upper, clearance, strategy):
    """Candidate coordinates on the low/high sides of one obstacle axis."""

    margin = 0.1
    if strategy == "tight":
        margin = 0.001
    elif strategy == "wide":
        margin = 0.35

    d_min = lower[axis]
    d_max = upper[axis]
    o_min = obstacle["min"][axis]
    o_max = obstacle["max"][axis]

    low = []
    high = []

    # Low side: coordinates <= o_min - clearance.
    allowed_low = o_min - clearance
    if allowed_low >= d_min - TOLERANCE:
        tight = max(d_min, allowed_low - 1e-4)
        if tight <= allowed_low + TOLERANCE:
            low.append(tight)
        near = allowed_low - margin
        if d_min <= near < tight - 0.02:
            low.append(near)
        if d_min < allowed_low - 0.25:
            low.append(d_min)
        if strategy == "wide" and d_min + 0.25 < allowed_low:
            low.append((d_min + allowed_low) / 2.0)

    # High side: coordinates >= o_max + clearance.
    allowed_high = o_max + clearance
    if allowed_high <= d_max + TOLERANCE:
        tight = min(d_max, allowed_high + 1e-4)
        if tight >= allowed_high - TOLERANCE:
            high.append(tight)
        near = allowed_high + margin
        if tight + 0.02 < near <= d_max:
            high.append(near)
        if allowed_high + 0.25 < d_max:
            high.append(d_max)
        if strategy == "wide" and allowed_high + 0.25 < d_max:
            high.append((allowed_high + d_max) / 2.0)

    low = _dedupe([v for v in low if d_min - BOUNDS_TOL <= v <= d_max + BOUNDS_TOL])
    high = _dedupe([v for v in high if d_min - BOUNDS_TOL <= v <= d_max + BOUNDS_TOL])
    return low, high


def _build_nodes(scene, strategy="primary"):
    lower, upper = _effective_bounds(scene)
    clearance = float(scene["clearance"])
    start = [float(v) for v in scene["start"]]
    goal = [float(v) for v in scene["goal"]]

    nodes = []
    seen = set()

    def add(point):
        rounded = _round_point(point)
        key = tuple(rounded)
        if key in seen:
            return
        if not point_free(rounded, scene, clearance):
            return
        seen.add(key)
        nodes.append(rounded)

    add(start)
    add(goal)

    # Boundary anchors allow routes along the outer walls and are useful for
    # scenes without obstacles as well as greatest-clearance routes.
    for axis in range(3):
        for boundary in (lower[axis], upper[axis]):
            p = list(start)
            p[axis] = boundary
            add(p)
            q = list(goal)
            q[axis] = boundary
            add(q)

    free_values = {}
    for axis in range(3):
        vals = _dedupe([start[axis], goal[axis], (lower[axis] + upper[axis]) / 2.0])
        free_values[axis] = vals

    obstacles = scene["obstacles"]
    side_lookup = []
    for obstacle in obstacles:
        per_axis = {}
        for axis in range(3):
            low, high = _side_values(
                scene, obstacle, axis, lower, upper, clearance, strategy
            )
            per_axis[axis] = (low, high)
        side_lookup.append(per_axis)

        # Single-axis planes projected from start and goal.
        for axis in range(3):
            low, high = per_axis[axis]
            for value in low + high:
                for base in (start, goal):
                    p = list(base)
                    p[axis] = value
                    add(p)

        # Two-axis outside combinations with the third coordinate taken from
        # start/goal (edge/corner waypoints).
        for a in range(3):
            for b in range(a + 1, 3):
                c = 3 - a - b
                vals_a = list(per_axis[a][0]) + list(per_axis[a][1])
                vals_b = list(per_axis[b][0]) + list(per_axis[b][1])
                for va in vals_a:
                    for vb in vals_b:
                        for vc in free_values[c]:
                            p = [0.0, 0.0, 0.0]
                            p[a] = va
                            p[b] = vb
                            p[c] = vc
                            add(p)

    # Narrow-lane nodes between pairs of obstacles (e.g. a gap exactly equal
    # to 2 * clearance, as in case B).
    for i in range(len(obstacles)):
        for j in range(i + 1, len(obstacles)):
            obs_i = obstacles[i]
            obs_j = obstacles[j]
            for axis in range(3):
                if obs_i["max"][axis] <= obs_j["min"][axis]:
                    gap = obs_j["min"][axis] - obs_i["max"][axis]
                    lane = (obs_i["max"][axis] + obs_j["min"][axis]) / 2.0
                elif obs_j["max"][axis] <= obs_i["min"][axis]:
                    gap = obs_i["min"][axis] - obs_j["max"][axis]
                    lane = (obs_j["max"][axis] + obs_i["min"][axis]) / 2.0
                else:
                    continue
                if gap + TOLERANCE < 2.0 * clearance:
                    continue
                other_axes = [a for a in range(3) if a != axis]
                b, c = other_axes
                vals_b = list(free_values[b])
                vals_c = list(free_values[c])
                for obs in (obs_i, obs_j):
                    idx = obstacles.index(obs)
                    for oa in (b, c):
                        low, high = side_lookup[idx][oa]
                        if oa == b:
                            vals_b.extend(low + high)
                        else:
                            vals_c.extend(low + high)
                vals_b = _dedupe(vals_b)[:8]
                vals_c = _dedupe(vals_c)[:8]
                for vb in vals_b:
                    for vc in vals_c:
                        p = [0.0, 0.0, 0.0]
                        p[axis] = lane
                        p[b] = vb
                        p[c] = vc
                        add(p)

    return nodes


def _build_graph(nodes, scene, compute_capacity=False):
    count = len(nodes)
    adjacency = [[] for _ in range(count)]
    clearance = float(scene["clearance"])
    obstacles = scene["obstacles"]

    for i in range(count):
        a = nodes[i]
        for j in range(i + 1, count):
            b = nodes[j]
            if not segment_clear(a, b, scene, clearance):
                continue
            length = euclidean_distance(a, b)
            capacity = None
            if compute_capacity:
                if obstacles:
                    capacity = min(
                        segment_box_distance(a, b, obstacle)
                        for obstacle in obstacles
                    )
                else:
                    capacity = float("inf")
            adjacency[i].append((j, length, capacity))
            adjacency[j].append((i, length, capacity))
    return adjacency


def _dijkstra(adjacency, source, target, node_penalty=None, used_edges=None):
    count = len(adjacency)
    distances = [math.inf] * count
    previous = [-1] * count
    distances[source] = 0.0
    heap = [(0.0, source)]

    while heap:
        cost, node = heapq.heappop(heap)
        if cost > distances[node] + 1e-12:
            continue
        if node == target:
            break
        for neighbor, length, _capacity in adjacency[node]:
            factor = 1.0
            if node_penalty is not None:
                factor = max(node_penalty[node], node_penalty[neighbor])
            if used_edges is not None:
                edge_key = (node, neighbor) if node < neighbor else (neighbor, node)
                if edge_key in used_edges:
                    factor = max(factor, 25.0)
            new_cost = cost + length * factor
            if new_cost + 1e-12 < distances[neighbor]:
                distances[neighbor] = new_cost
                previous[neighbor] = node
                heapq.heappush(heap, (new_cost, neighbor))

    if math.isinf(distances[target]):
        return None
    path = []
    current = target
    while current != -1:
        path.append(current)
        if current == source:
            break
        current = previous[current]
    if not path or path[-1] != source:
        return None
    path.reverse()
    return path


def _widest_path(adjacency, source, target):
    """Maximum-bottleneck path (maximises minimum clearance)."""

    count = len(adjacency)
    capacity = [-1.0] * count
    previous = [-1] * count
    capacity[source] = math.inf
    heap = [(-math.inf, source)]

    while heap:
        neg_cap, node = heapq.heappop(heap)
        current_cap = -neg_cap
        if current_cap + 1e-12 < capacity[node]:
            continue
        if node == target:
            break
        for neighbor, _length, edge_cap in adjacency[node]:
            if edge_cap is None:
                continue
            candidate = min(current_cap, edge_cap)
            if candidate > capacity[neighbor] + 1e-12:
                capacity[neighbor] = candidate
                previous[neighbor] = node
                heapq.heappush(heap, (-candidate, neighbor))

    if previous[target] == -1 and target != source:
        return None
    path = []
    current = target
    while current != -1:
        path.append(current)
        if current == source:
            break
        current = previous[current]
    if not path or path[-1] != source:
        return None
    path.reverse()
    return path


def _point_to_segment_distance(point, a, b):
    ab = [b[i] - a[i] for i in range(3)]
    ap = [point[i] - a[i] for i in range(3)]
    denom = sum(v * v for v in ab)
    if denom <= 1e-18:
        return euclidean_distance(point, a)
    t = sum(ap[i] * ab[i] for i in range(3)) / denom
    t = max(0.0, min(1.0, t))
    closest = [a[i] + t * ab[i] for i in range(3)]
    return euclidean_distance(point, closest)


def _point_to_route_distance(point, waypoints):
    best = math.inf
    for index in range(len(waypoints) - 1):
        d = _point_to_segment_distance(point, waypoints[index], waypoints[index + 1])
        best = min(best, d)
    return best


def _simplify(waypoints, scene):
    """Remove duplicates/collinear points and greedily shortcut visible nodes."""

    cleaned = []
    for point in waypoints:
        if not cleaned or euclidean_distance(point, cleaned[-1]) > 1e-9:
            cleaned.append(point)

    # Collinear removal.
    collapsed = [cleaned[0]]
    for index in range(1, len(cleaned) - 1):
        a, b, c = collapsed[-1], cleaned[index], cleaned[index + 1]
        ab = [b[i] - a[i] for i in range(3)]
        bc = [c[i] - b[i] for i in range(3)]
        cross = [
            ab[1] * bc[2] - ab[2] * bc[1],
            ab[2] * bc[0] - ab[0] * bc[2],
            ab[0] * bc[1] - ab[1] * bc[0],
        ]
        dot = sum(ab[i] * bc[i] for i in range(3))
        if sum(v * v for v in cross) < 1e-16 and dot >= 0:
            continue
        collapsed.append(b)
    if len(cleaned) > 1:
        collapsed.append(cleaned[-1])

    if len(collapsed) <= 30:
        return collapsed

    # Only when over the waypoint limit, greedily shortcut visible nodes.
    result = [collapsed[0]]
    i = 0
    while i < len(collapsed) - 1:
        chosen = i + 1
        for j in range(len(collapsed) - 1, i + 1, -1):
            if segment_clear(collapsed[i], collapsed[j], scene):
                chosen = j
                break
        result.append(collapsed[chosen])
        i = chosen
    return result


def _path_to_waypoints(path, nodes, scene):
    waypoints = [nodes[index] for index in path]
    waypoints = _simplify(waypoints, scene)
    waypoints[0] = [float(v) for v in scene["start"]]
    waypoints[-1] = [float(v) for v in scene["goal"]]
    return [_round_point(point) for point in waypoints]


def generate_routes(scene, strategy="primary", max_candidates=18):
    """Generate distinct candidate routes (waypoint lists) for a scene.

    This function does not claim routes are valid; the planner must validate
    every returned candidate with tools.route_validator.validate_route.
    """

    if strategy not in ("primary", "tight", "wide", "clearance"):
        strategy = "primary"

    clearance = float(scene["clearance"])
    start = [float(v) for v in scene["start"]]
    goal = [float(v) for v in scene["goal"]]
    candidates = []

    def add_candidate(waypoints):
        if not waypoints or len(waypoints) < 2 or len(waypoints) > 30:
            return
        key = tuple(tuple(round(v, 6) for v in p) for p in waypoints)
        for existing in candidates:
            other_key = tuple(tuple(round(v, 6) for v in p) for p in existing)
            if key == other_key:
                return
        candidates.append(waypoints)

    # Always include the direct route so invalid scenes produce evidence that
    # the direct route was checked and rejected.
    add_candidate([start, goal])

    if not point_free(start, scene, clearance) or not point_free(goal, scene, clearance):
        return candidates

    nodes = _build_nodes(scene, strategy=strategy)
    if len(nodes) < 2:
        return candidates

    try:
        start_index = nodes.index([round(v, ROUND_DIGITS) for v in start])
        goal_index = nodes.index([round(v, ROUND_DIGITS) for v in goal])
    except ValueError:
        return candidates

    compute_capacity = (strategy == "clearance" or scene.get("preference") == "clearance")
    adjacency = _build_graph(nodes, scene, compute_capacity=compute_capacity)

    paths = []
    path_keys = set()

    def record_path(path):
        if path is None:
            return False
        key = tuple(path)
        if key in path_keys:
            return False
        path_keys.add(key)
        paths.append(path)
        add_candidate(_path_to_waypoints(path, nodes, scene))
        return True

    # Widest path candidate for clearance preference (or clearance strategy).
    if compute_capacity:
        widest = _widest_path(adjacency, start_index, goal_index)
        record_path(widest)

    shortest = _dijkstra(adjacency, start_index, goal_index)
    if shortest is None:
        return candidates
    record_path(shortest)

    # Diversified Dijkstra: penalise roadmap nodes close to already chosen
    # routes and previously used edges so subsequent searches prefer
    # different corridors/sides.
    current_paths = [p for p in paths]
    used_edges = set()
    for path in current_paths:
        for a, b in itertools.pairwise(path):
            used_edges.add((a, b) if a < b else (b, a))
    radius = 1.75
    max_rounds = max(4, max_candidates // 2)
    for _ in range(max_rounds):
        if len(candidates) >= max_candidates:
            break
        penalties = [1.0] * len(nodes)
        chosen_waypoints = [
            _path_to_waypoints(path, nodes, scene) for path in current_paths
        ]
        for index, node in enumerate(nodes):
            if index in (start_index, goal_index):
                continue
            nearest = min(
                (_point_to_route_distance(node, route) for route in chosen_waypoints),
                default=math.inf,
            )
            if nearest < radius:
                penalties[index] = 12.0
            elif nearest < 2.4:
                penalties[index] = 3.0
        path = _dijkstra(
            adjacency,
            start_index,
            goal_index,
            penalties,
            used_edges=used_edges,
        )
        if not record_path(path):
            # If penalisation did not change the path, widen the avoidance
            # radius for the next round by continuing with new penalties.
            radius += 0.5
        else:
            current_paths.append(path)
            for a, b in itertools.pairwise(path):
                used_edges.add((a, b) if a < b else (b, a))

    return candidates[:max_candidates]
