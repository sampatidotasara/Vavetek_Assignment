import json

import pytest

from core.planner import make_error_result, plan_routes
from core.result_writer import (
    ResultSchemaError,
    validate_result,
    write_result,
)
from core.scene_loader import load_scene


def test_generated_results_validate_against_supplied_schema(tmp_path):
    for case in ("a", "b", "c"):
        scene = load_scene(f"datasets/case_{case}.json")
        result = plan_routes(scene, request=f"test {case}")
        assert validate_result(result) == []
        path = write_result(result, tmp_path / f"result_{case}.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["schema_version"] == "1.0"
        assert data["max_attempts"] == 12
        assert validate_result(data) == []


def test_error_result_is_schema_compliant_and_written(tmp_path):
    result = make_error_result(None, "bad request", "MALFORMED_INPUT", "bad scene")
    assert result["status"] == "error"
    assert result["constraints_applied"] is None
    assert validate_result(result) == []
    path = write_result(result, tmp_path / "error.json")
    assert path.exists()


def test_writer_rejects_invalid_result(tmp_path):
    bad = {"schema_version": "1.0", "status": "ok"}
    assert validate_result(bad)
    with pytest.raises(ResultSchemaError):
        write_result(bad, tmp_path / "invalid.json")
    assert not (tmp_path / "invalid.json").exists()


def test_partial_and_not_found_results_are_schema_valid():
    scene = load_scene("datasets/case_a.json")
    valid = [[1, 5, 2], [3.4, 7.6, 2], [6.6, 7.6, 2], [9, 5, 2]]
    partial = plan_routes(
        scene,
        request="one route",
        generator_func=lambda scene_arg, strategy="primary": [valid],
    )
    assert partial["status"] == "partial"
    assert validate_result(partial) == []

    not_found = plan_routes(
        scene,
        request="no route",
        generator_func=lambda scene_arg, strategy="primary": [
            [[1, 5, 2], [9, 5, 2]]
        ],
    )
    assert not_found["status"] == "not_found"
    assert validate_result(not_found) == []
