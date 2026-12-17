#!/usr/bin/env python3
"""Command-line entry point for the VAVETEK 3D navigation agent."""

import argparse
import json
import sys
from pathlib import Path

from agent.llm_agent import NavigationAgent, create_llm_provider
from agent.state import SessionState
from core.planner import make_error_result
from core.result_writer import ResultSchemaError, write_result


def make_json_line_logger(log_path):
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def logger(payload):
        line = json.dumps(payload, ensure_ascii=False, default=str)
        with path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    return logger


def _write_error(output_path, scene, request, code, message, schema_path):
    result = make_error_result(scene, request, code, message)
    write_result(result, output_path, schema_path=schema_path)
    return result


def build_parser():
    parser = argparse.ArgumentParser(
        description="Autonomous 3D navigation agent (VAVETEK assignment)"
    )
    parser.add_argument("--scene", required=True, help="Path to scene JSON")
    parser.add_argument("--request", required=True, help="Natural-language request")
    parser.add_argument("--out", required=True, help="Path to result JSON")
    parser.add_argument(
        "--session",
        default=None,
        help="Optional session JSON path for persisting constraints",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="Optional LLM provider override (mock|ollama|openai); default LLM_PROVIDER",
    )
    parser.add_argument(
        "--log-file",
        default="logs/agent.jsonl",
        help="JSON-lines log file (default logs/agent.jsonl)",
    )
    parser.add_argument(
        "--schema",
        default=None,
        help="Optional result schema path (default schema/result.schema.json)",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    log_path = args.log_file
    logger = make_json_line_logger(log_path) if log_path else None
    state = None
    scene = None

    if logger:
        logger(
            {
                "event": "request",
                "scene": args.scene,
                "request": args.request,
                "session": args.session,
            }
        )

    try:
        # Load previous session if supplied and present; otherwise load scene.
        if args.session and Path(args.session).exists():
            state = SessionState.load(args.session, fallback_scene_path=args.scene)
            if state is None:
                state = SessionState.from_scene_path(args.scene)
            else:
                # Case references resolve in the folder of --scene.
                state.scene_dir = str(Path(args.scene).resolve().parent)
                state.scene_path = str(Path(args.scene).resolve())
        else:
            state = SessionState.from_scene_path(args.scene)
        scene = state.scene
    except (OSError, ValueError, TypeError, KeyError) as exc:
        message = f"Malformed input while loading scene/session: {exc}"
        if logger:
            logger({"event": "error", "code": "MALFORMED_INPUT", "message": message})
        try:
            _write_error(
                args.out, None, args.request, "MALFORMED_INPUT", message, args.schema
            )
        except Exception as write_exc:  # noqa: BLE001 - CLI boundary: report write failure without crashing
            print(f"Failed to write result: {write_exc}", file=sys.stderr)
            return 1
        print(f"Error result written to {args.out}: {message}")
        return 0

    try:
        provider = create_llm_provider(provider=args.provider)
        agent = NavigationAgent(
            state=state,
            llm_provider=provider,
            logger=logger,
        )
        result = agent.run(args.request)
    except Exception as exc:  # noqa: BLE001 - CLI agent boundary: convert any failure to schema error
        message = f"Agent failed: {exc}"
        if logger:
            logger({"event": "error", "code": "LLM_FAILURE", "message": message})
        result = make_error_result(scene, args.request, "LLM_FAILURE", message)

    # Persist session state (including latest result/history).
    if args.session:
        try:
            state.save(args.session)
        except (OSError, TypeError, ValueError) as exc:
            if logger:
                logger({"event": "warning", "message": f"Could not save session: {exc}"})

    try:
        write_result(result, args.out, schema_path=args.schema)
    except ResultSchemaError as exc:
        if logger:
            logger({"event": "error", "code": "OTHER", "message": str(exc)})
        fallback = make_error_result(
            scene, args.request, "OTHER", f"Result schema validation failed: {exc}"
        )
        try:
            write_result(fallback, args.out, schema_path=args.schema)
            result = fallback
        except Exception as write_exc:  # noqa: BLE001 - CLI boundary: report fallback write failure
            print(f"Failed to write result: {write_exc}", file=sys.stderr)
            return 1
    except (OSError, ValueError) as exc:
        if logger:
            logger({"event": "error", "code": "OTHER", "message": str(exc)})
        print(f"Failed to write result: {exc}", file=sys.stderr)
        return 1

    if logger:
        logger(
            {
                "event": "final",
                "status": result.get("status"),
                "attempts": result.get("attempts"),
                "recommended_route_id": result.get("recommended_route_id"),
                "out": args.out,
            }
        )
    print(
        f"Wrote {args.out} (status={result.get('status')}, "
        f"routes={len(result.get('routes', []))}, attempts={result.get('attempts')})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
