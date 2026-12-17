from tools.geometry import (
    euclidean_distance,
    point_box_distance,
    route_length,
    segment_box_distance,
)

BOX = {"min": [4, 3, 0], "max": [6, 7, 5]}


def test_point_inside_and_on_box_has_zero_distance():
    assert point_box_distance([5, 5, 2], BOX) == 0
    assert point_box_distance([4, 3, 0], BOX) == 0


def test_segment_fully_inside_box_has_zero_distance():
    assert segment_box_distance([4.5, 4, 1], [5.5, 6, 4], BOX) < 1e-6


def test_segment_parallel_to_box_face_distance():
    distance = segment_box_distance([0, 0, 2], [10, 0, 2], BOX)
    assert abs(distance - 3.0) < 1e-6


def test_segment_diagonal_corner_distance():
    distance = segment_box_distance([3.5, 2.5, 2], [2.5, 2.5, 2], BOX)
    assert abs(distance - (0.5 ** 2 + 0.5 ** 2) ** 0.5) < 1e-5


def test_route_length_degenerate_cases():
    assert route_length([[1, 2, 3]]) == 0
    assert euclidean_distance([1, 2, 3], [1, 2, 3]) == 0
    assert abs(route_length([[0, 0, 0], [1, 0, 0], [1, 1, 0]]) - 2.0) < 1e-9
