import json
import os
import subprocess
import sys
from pathlib import Path

from core.result_writer import validate_result

ROOT = Path(__file__).resolve().parent.parent


def run_cli(args, env=None):
    full_env = os.environ.copy()
    full_env["LLM_PROVIDER"] = "mock"
    if env:
        full_env.update(env)
    return subprocess.run(
        [sys.executable, "run.py", *args],
        cwd=ROOT,
        check=False,
        env=full_env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_public_cases_and_session_sequence(tmp_path):
    session = tmp_path / "session.json"
    log_file = tmp_path / "run.jsonl"

    commands = [
        (
            "datasets/case_a.json",
            "Find three routes and recommend the shortest.",
            tmp_path / "result_A.json",
            ["--session", str(session)],
        ),
        (
            "datasets/case_a.json",
            "Use case B obstacles and limit altitude to 4 m.",
            tmp_path / "result_B.json",
            ["--session", str(session)],
        ),
        (
            "datasets/case_a.json",
            "Now find the route with the greatest clearance among the feasible routes.",
            tmp_path / "result_B_clearance.json",
            ["--session", str(session)],
        ),
        (
            "datasets/case_c.json",
            "Find three routes and recommend the shortest.",
            tmp_path / "result_C.json",
            [],
        ),
    ]

    results = {}
    for scene, request, out_path, extra in commands:
        proc = run_cli(
            [
                "--scene", scene,
                "--request", request,
                "--out", str(out_path),
                "--log-file", str(log_file),
                *extra,
            ]
        )
        assert proc.returncode == 0, proc.stderr
        assert out_path.exists()
        data = json.loads(out_path.read_text(encoding="utf-8"))
        assert validate_result(data) == []
        results[out_path.name] = data

    assert results["result_A.json"]["status"] == "ok"
    assert results["result_B.json"]["status"] == "ok"
    assert results["result_B.json"]["constraints_applied"]["max_altitude"] == 4
    assert results["result_B.json"]["constraints_applied"]["obstacle_ids"] == ["O1", "O2"]
    assert results["result_B_clearance.json"]["preference"] == "clearance"
    assert results["result_B_clearance.json"]["constraints_applied"]["max_altitude"] == 4
    assert results["result_B_clearance.json"]["recommended_route_id"] == "R1"
    assert results["result_C.json"]["status"] == "infeasible"
    assert results["result_C.json"]["shortfall"]["kind"] == "proven"
    assert len(results["result_B.json"]["routes"]) == 3
    assert len(results["result_B_clearance.json"]["routes"]) == 3

    log_lines = [
        json.loads(line)
        for line in log_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    events = {line.get("event") for line in log_lines}
    assert "tool_call" in events
    assert "validation" in events
    assert "decision" in events


def test_cli_malformed_scene_writes_valid_error_and_exit_zero(tmp_path):
    bad_scene = tmp_path / "broken.json"
    bad_scene.write_text("{not valid json", encoding="utf-8")
    out_path = tmp_path / "result_error.json"
    proc = run_cli(
        [
            "--scene", str(bad_scene),
            "--request", "Find a route",
            "--out", str(out_path),
            "--log-file", str(tmp_path / "error.jsonl"),
        ]
    )
    assert proc.returncode == 0
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["status"] == "error"
    assert data["error"]["code"] == "MALFORMED_INPUT"
    assert validate_result(data) == []


def test_cli_missing_scene_file_and_llm_config_failure(tmp_path):
    out_path = tmp_path / "missing.json"
    proc = run_cli(
        [
            "--scene", str(tmp_path / "does_not_exist.json"),
            "--request", "Find a route",
            "--out", str(out_path),
            "--log-file", str(tmp_path / "missing.jsonl"),
        ]
    )
    assert proc.returncode == 0
    assert json.loads(out_path.read_text())["error"]["code"] == "MALFORMED_INPUT"

    out_llm = tmp_path / "llm_error.json"
    proc = run_cli(
        [
            "--scene", "datasets/case_a.json",
            "--request", "Find routes",
            "--out", str(out_llm),
            "--log-file", str(tmp_path / "llm.jsonl"),
        ],
        env={"LLM_PROVIDER": "not-a-provider"},
    )
    assert proc.returncode == 0
    data = json.loads(out_llm.read_text())
    assert data["status"] == "error"
    assert data["error"]["code"] == "LLM_FAILURE"
    assert validate_result(data) == []
