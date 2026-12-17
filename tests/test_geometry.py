from tools.geometry import (
    euclidean_distance,
    point_box_distance,
    route_length,
    segment_box_distance,
)

BOX = {
    "min": [4, 3, 0],
    "max": [6, 7, 5]
}


def test_euclidean_distance():
    assert euclidean_distance([0, 0, 0], [3, 4, 0]) == 5


def test_point_box_distance():
    assert point_box_distance([3, 5, 2], BOX) == 1


def test_segment_crossing_box():
    distance = segment_box_distance(
        [1, 5, 2],
        [9, 5, 2],
        BOX
    )
    assert distance < 1e-6


def test_segment_clearance():
    distance = segment_box_distance(
        [1, 2.5, 2],
        [9, 2.5, 2],
        BOX
    )
    assert abs(distance - 0.5) < 1e-6


def test_route_length():
    assert route_length([[0, 0, 0], [3, 4, 0]]) == 5
