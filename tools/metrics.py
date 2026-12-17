"""Route metric helpers: sampling and distinctness checks."""

import math

import numpy as np

from tools.geometry import euclidean_distance, route_length

DISTINCT_THRESHOLD = 1.5
DEFAULT_SAMPLE_STEP = 0.02


def sample_route(waypoints, step=DEFAULT_SAMPLE_STEP):
    """Sample points along every straight segment at spacing <= step.

    The assignment specifies checking distinctness on points sampled every
    0.02 m in both directions.  Endpoints are included and duplicate points
    are avoided.
    """

    if not waypoints or len(waypoints) < 2:
        return [list(p) for p in waypoints or []]

    samples = []
    for index in range(len(waypoints) - 1):
        a = waypoints[index]
        b = waypoints[index + 1]
        length = euclidean_distance(a, b)
        if length <= 1e-12:
            if not samples:
                samples.append([float(a[0]), float(a[1]), float(a[2])])
            continue

        n_steps = max(1, math.ceil(length / step))
        start_k = 0 if index == 0 else 1
        for k in range(start_k, n_steps + 1):
            t = k / n_steps
            point = [
                float(a[i] + t * (b[i] - a[i]))
                for i in range(3)
            ]
            samples.append(point)

    if not samples:
        samples.append([float(waypoints[0][0]), float(waypoints[0][1]),
                        float(waypoints[0][2])])
    return samples


def _directed_separation(points_a, points_b):
    """max over a in A of min over b in B of distance(a, b)."""

    a = np.asarray(points_a, dtype=float)
    b = np.asarray(points_b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return 0.0

    best = 0.0
    chunk = 256
    for start in range(0, len(a), chunk):
        block = a[start:start + chunk]
        # Squared distances between block and all of b.
        diff = block[:, None, :] - b[None, :, :]
        dist_sq = np.einsum("ijk,ijk->ij", diff, diff)
        nearest = np.sqrt(np.min(dist_sq, axis=1))
        local = float(np.max(nearest))
        best = max(best, local)
    return best


def route_separation(route_a, route_b, step=DEFAULT_SAMPLE_STEP):
    """Return (a_to_b, b_to_a) directed sampled Hausdorff separations."""

    samples_a = sample_route(route_a, step=step)
    samples_b = sample_route(route_b, step=step)
    return (
        _directed_separation(samples_a, samples_b),
        _directed_separation(samples_b, samples_a),
    )


def routes_distinct(
    route_a,
    route_b,
    threshold=DISTINCT_THRESHOLD,
    step=DEFAULT_SAMPLE_STEP,
):
    """Two routes are distinct when they are >= threshold apart both ways."""

    if route_a == route_b:
        return False
    a_to_b, b_to_a = route_separation(route_a, route_b, step=step)
    # A tiny numerical tolerance avoids rejecting mathematically equal cases.
    return (
        a_to_b >= threshold - 1e-9
        and b_to_a >= threshold - 1e-9
    )


def compute_route_metrics(waypoints):
    """Convenience deterministic metrics (length only; clearance in validator)."""

    return {"length_m": round(route_length(waypoints), 6)}
