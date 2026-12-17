
import math


def euclidean_distance(a, b):
    """Euclidean distance between two 3D points."""
    return math.sqrt(
        sum((a[i] - b[i]) ** 2 for i in range(3))
    )


def point_box_distance(point, box):
    """Minimum Euclidean distance from point to an AABB."""

    distance_squared = 0.0

    for i in range(3):
        if point[i] < box["min"][i]:
            delta = box["min"][i] - point[i]
        elif point[i] > box["max"][i]:
            delta = point[i] - box["max"][i]
        else:
            delta = 0.0

        distance_squared += delta ** 2

    return math.sqrt(distance_squared)


def point_on_segment(a, b, t):
    """Return a point at parameter t on segment AB."""
    return [
        a[i] + t * (b[i] - a[i])
        for i in range(3)
    ]


def segment_box_distance(a, b, box):
    """
    Minimum distance between a complete line segment
    and an axis-aligned bounding box.

    Uses convex one-dimensional minimization.
    """

    def distance_at(t):
        point = point_on_segment(a, b, t)
        return point_box_distance(point, box)

    left, right = 0.0, 1.0

    # Distance along a line segment to a convex box
    # is a convex function of its parameter.
    for _ in range(120):
        m1 = left + (right - left) / 3
        m2 = right - (right - left) / 3

        if distance_at(m1) <= distance_at(m2):
            right = m2
        else:
            left = m1

    return min(
        distance_at(0.0),
        distance_at(1.0),
        distance_at((left + right) / 2)
    )


def route_length(waypoints):
    """Calculate total route length."""
    return sum(
        euclidean_distance(waypoints[i], waypoints[i + 1])
        for i in range(len(waypoints) - 1)
    )

