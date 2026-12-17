# VAVETEK Autonomous 3D Navigation AI Agent

An autonomous 3D point-drone navigation agent that interprets natural-language
requests, calls deterministic Python tools to generate and validate routes
around axis-aligned box obstacles, rejects invalid routes, retries with
alternative strategies within the 12-attempt budget, and recommends the best
valid route according to the user's preference.

The project works for any scene in the supplied JSON format.  The public cases
A, B and C are used as examples/tests only; no solutions are hard-coded.

## Project overview

- **Input:** a scene JSON (`id`, `bounds`, `start`, `goal`, `max_altitude`,
  `max_distance`, `clearance`, `obstacles`, `preference`) and a natural-language
  request.
- **Core behaviour:**
  - interprets preference and constraint changes (altitude, distance,
    clearance, obstacle set, case switching) using an LLM tool-calling loop;
  - generates candidate routes on a deterministic free-space visibility
    roadmap around clearance-expanded obstacles;
  - validates every waypoint, segment, bound, altitude cap, clearance and
    total distance in deterministic Python;
  - rejects invalid candidates and records them in `rejected_routes`;
  - selects up to three mutually distinct valid routes (sampled every 0.02 m
    in both directions, `>= 1.5 m` separation);
  - ranks valid routes deterministically with the assignment tie-breaking
    rules;
  - reports proven infeasibility when justified, otherwise `not_found`;
  - persists scene/constraints/history with `--session`;
  - writes schema-validated result JSON.
- **Outputs required by the assignment:**
  - `results/result_A.json`
  - `results/result_B.json`
  - `results/result_B_clearance.json`
  - `results/result_C.json`

## Architecture

```mermaid
flowchart TD
    CLI[run.py CLI] -->|load scene/session| State[agent/state.py\nSessionState]
    CLI --> Agent[agent/llm_agent.py\nNavigationAgent]
    Agent <-->|tool calls| LLM[LLM Provider\nmock / ollama / openai]
    Agent --> Tools{Deterministic Tools}
    Tools --> Update[update_constraints /\nswitch_case / add/remove obstacle]
    Tools --> Plan[core/planner.py]
    Update --> State
    Plan --> Proof[Infeasibility proofs]
    Plan --> Gen[tools/route_generator.py\nvisibility roadmap + Dijkstra]
    Gen --> Val[tools/route_validator.py\nsegment-level checks]
    Val --> Metrics[tools/metrics.py\n0.02 m sampling + distinctness]
    Metrics --> Rank[tools/route_ranker.py\npreference + tie-breaks]
    Rank --> Writer[core/result_writer.py\njsonschema validation]
    Writer --> Out[(result.json)]
    Plan --> Logs[(logs/agent.jsonl)]
    State --> Session[(session.json)]
```

### Workflow

1. `run.py` loads the scene or an existing `--session`.  If the session exists,
   earlier constraints are retained; case references such as "Case B" resolve
   to `case_b.json` in the folder of `--scene`.
2. `NavigationAgent` gives the LLM the current request and tool schemas.
   The LLM selects tools; Python executes them.
3. Constraint tools update only the explicitly requested fields (unchanged
   constraints are preserved).
4. `plan_routes` first checks deterministic infeasibility proofs (invalid
   start/goal, straight-line distance limit, obstacle wall spanning the full
   cross-section).  It then repeatedly calls the generator, validates **every**
   candidate, collects rejected candidates, deduplicates and selects mutually
   distinct routes, and ranks them via `tools/route_ranker.py`.
5. Every successful/partial/infeasible/not_found/error result is validated
   against `schema/result.schema.json` and written by `core/result_writer.py`.

## Technologies

- Python 3.10+ (verified with Python 3.14.4 in `.venv`)
- Standard library: `argparse`, `json`, `math`, `heapq`, `urllib.request`
- `jsonschema` for Draft 2020-12 result validation
- `numpy` for fast sampled route distinctness checks
- `python-dotenv` for optional `.env` loading
- `pytest` for the test suite
- No external LLM SDK required: Ollama and OpenAI-compatible endpoints are
  called through their HTTP JSON APIs using environment configuration.

## Installation

```bash
cd ~/Desktop/Vavetek_Assignment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The existing `.venv` already contains the required packages.

## Environment configuration

Copy `.env.example` to `.env` and set `LLM_PROVIDER` (never commit real API
keys; no API keys are present in this repository):

```dotenv
# mock | ollama | openai
LLM_PROVIDER=mock

# Local Ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1

# OpenAI-compatible endpoint
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
LLM_TIMEOUT_SECONDS=60
```

- `LLM_PROVIDER=mock` (default): deterministic offline stub that drives the
  **same tool-calling protocol** for offline tests and the required public
  runs.  It does not need network access or keys.
- `LLM_PROVIDER=ollama`: calls `POST {OLLAMA_BASE_URL}/api/chat` with tool
  definitions and model `OLLAMA_MODEL`.
- `LLM_PROVIDER=openai`: calls `POST {OPENAI_BASE_URL}/chat/completions` with
  `Authorization: Bearer $OPENAI_API_KEY` when a key is set and model
  `OPENAI_MODEL`.  Works with any OpenAI-compatible server by changing
  `OPENAI_BASE_URL`.
- `LLM_TIMEOUT_SECONDS` controls HTTP request timeout.

The provider can also be overridden per invocation with
`--provider mock|ollama|openai`.

## How to run

From the project root (these commands use the default `mock` provider so they
work offline; add `--provider ollama` or `--provider openai` to use a real
provider):

```bash
# Start from a clean session file for the session sequence
rm -f /tmp/vavetek_session.json

# Case A (new session)
.venv/bin/python run.py \
  --scene datasets/case_a.json \
  --request "Find three routes and recommend the shortest." \
  --out results/result_A.json \
  --session /tmp/vavetek_session.json

# Same session: Case B obstacles + altitude cap 4 m, keeping other constraints
.venv/bin/python run.py \
  --scene datasets/case_a.json \
  --request "Use case B obstacles and limit altitude to 4 m." \
  --out results/result_B.json \
  --session /tmp/vavetek_session.json

# Same session: change only preference to greatest clearance
.venv/bin/python run.py \
  --scene datasets/case_a.json \
  --request "Now find the route with the greatest clearance among the feasible routes." \
  --out results/result_B_clearance.json \
  --session /tmp/vavetek_session.json

# Case C: proven infeasible wall
.venv/bin/python run.py \
  --scene datasets/case_c.json \
  --request "Find three routes and recommend the shortest." \
  --out results/result_C.json

# Optional direct Case B run (without relying on session/case switching)
.venv/bin/python run.py \
  --scene datasets/case_b.json \
  --request "Find three routes and recommend the shortest." \
  --out results/result_B_direct.json
```

Notes:
- Use a fresh session path (or delete an old session file) before re-running
  the sequence from Case A.
- `run.py` exits with code `0` whenever a result file was written, including
  `infeasible`, `not_found` and `error` results.
- Logs are appended as one JSON object per line to `logs/agent.jsonl` by
  default; use `--log-file` to change it.

## Verified case results

All files below were regenerated from a clean session and validated against
`schema/result.schema.json` (`validate_result(data) == []`), then independently
rechecked for endpoints, per-segment obstacle clearance, bounds, altitude,
distance, distinctness and ranking:

| Case / output | Status | Preference | Key constraints | Recommended | Metrics (length / min clearance) |
| --- | --- | --- | --- | --- | --- |
| `results/result_A.json` | `ok` | `shortest` | O1, max_alt 9, max_dist 30, clearance 0.5 | R1 | R1 10.071 m / 0.500 m; R2 10.071 m / 0.500 m; R3 11.603 m / 0.500 m |
| `results/result_B.json` | `ok` | `shortest` | O1+O2, max_alt 4, max_dist 30, clearance 0.5 | R1 | R1 10.071 m / 0.500 m; R2 10.071 m / 0.500 m; R3 13.023 m / 0.538 m |
| `results/result_B_direct.json` | `ok` | `shortest` | direct Case B scene: O1+O2, max_alt 4 | R1 | same as `result_B.json` |
| `results/result_B_clearance.json` | `ok` | `clearance` | O1+O2, max_alt 4, max_dist 30, clearance 0.5 | R1 | R1 18.000 m / 3.000 m; R2 10.071 m / 0.500 m; R3 10.071 m / 0.500 m |
| `results/result_C.json` | `infeasible` | `shortest` | wall spans full y/z cross-section | `null` | `shortfall.kind=proven`, `code=WALL_SEPARATES_START_GOAL`, 0 routes |

Route distinctness was also independently sampled every 0.02 m in both
directions and exceeded the 1.5 m threshold for every pair in every `ok`
output.

## How to test and verify

From the project root (all 71 tests pass offline; mock LLM, no network or API
key needed):

```bash
.venv/bin/python -m pytest -v
.venv/bin/python -m compileall -q agent core tools run.py
.venv/bin/ruff check .
```

Ruff 0.17.7 reports `All checks passed!` (0 errors), and `compileall` exits 0.

The suite includes geometry/scene-loader/validator tests plus tests for route
generation, multiple obstacles, infeasible scenes, ranking and tie-breaking,
maximum attempts, failed tool retries, LLM tool calling and provider
request/response handling, session persistence, JSON schema compliance, CLI
public cases, malformed input and error handling, and edge cases for
start/goal inside obstacles, obstacle touching, clearance boundaries, narrow
passages, altitude and distance boundaries, duplicate routes, insufficient
alternatives, malformed scene/session JSON, invalid tool arguments, proven
versus unproven infeasibility, preference changes and case switching.

## Tools exposed to the LLM

| Tool | Purpose |
| --- | --- |
| `get_session_constraints` | Return current start/goal/bounds/limits/obstacles/preference. |
| `switch_case(case_reference, fields?)` | Resolve `case_X.json` from the scene folder; by default copy only `id` and `obstacles`, preserving all other session constraints. |
| `update_constraints(...)` | Update only explicitly supplied fields (`max_altitude`, `max_distance`, `clearance`, `preference`, `start`, `goal`, `bounds`, `obstacles`); omitted fields are kept. |
| `add_obstacle(id, min, max)` | Add or replace one axis-aligned obstacle. |
| `remove_obstacle(id)` | Remove an obstacle by id. |
| `plan_routes(request?)` | Run deterministic generation, validation, rejection, distinctness selection, ranking and feasibility proofs; return the schema-ready result object. |

The application's final `result.json` is always built from the deterministic
`plan_routes` tool result, never from LLM-fabricated coordinates or metrics.

## Metric and validation rules implemented

- Straight segments between consecutive waypoints; first waypoint equals
  start, last equals goal; 2–30 waypoints inclusive.
- Every point of every segment checked: bounds inclusive, `z <= max_altitude`,
  Euclidean distance `>= clearance` from every obstacle box, total length
  `<= max_distance`; tolerance `1e-6 m` (touching clearance exactly is valid).
- `length_m` is the sum of segment lengths; `min_clearance_m` is the minimum
  segment-to-obstacle distance over all segments/obstacles.  Result metrics
  are reported to 3 decimals.
- Distinctness: points sampled every `0.02 m` along both routes; two routes are
  distinct only when sampled separation is `>= 1.5 m` in both directions.
- Ranking:
  - `shortest`: ascending length; values within `0.001 m` tie, then descending
    clearance, fewer waypoints, lexicographic waypoint order.
  - `clearance`: descending minimum clearance; values within `0.001 m` tie,
    then ascending length, fewer waypoints, lexicographic waypoint order.
- At most 12 planning attempts per request; one attempt is one generator call
  plus validation of its returned candidates.  Failed tool calls are retried at
  most 3 times before a bounded `TOOL_FAILURE`/`LLM_FAILURE` error result.

## Sample output

`results/result_A.json` (abridged):

```json
{
  "schema_version": "1.0",
  "scene_id": "A",
  "request": "Find three routes and recommend the shortest.",
  "status": "ok",
  "preference": "shortest",
  "constraints_applied": {
    "start": [1.0, 5.0, 2.0],
    "goal": [9.0, 5.0, 2.0],
    "max_altitude": 9,
    "max_distance": 30,
    "clearance": 0.5,
    "obstacle_ids": ["O1"]
  },
  "routes": [
    {
      "id": "R1",
      "rank": 1,
      "waypoints": [[1.0, 5.0, 2.0], [3.4999, 2.4999, 2.0], [6.5001, 2.4999, 2.0], [9.0, 5.0, 2.0]],
      "length_m": 10.071,
      "min_clearance_m": 0.5,
      "validation": {
        "status": "valid",
        "checks": {"obstacle_clearance": true, "bounds": true, "altitude": true, "distance": true}
      }
    }
  ],
  "recommended_route_id": "R1",
  "attempts": 1,
  "max_attempts": 12,
  "explanation": "R1 is the shortest of 3 distinct valid routes: 10.071 m with a minimum clearance of 0.500 m."
}
```

`results/result_C.json` reports `status: "infeasible"` with
`shortfall.kind: "proven"` and code `WALL_SEPARATES_START_GOAL` because the wall
obstacle spans the full allowed cross-section between start and goal.

Sample logs are in `logs/agent.jsonl` (the public run) and
`logs/sample_run.jsonl` (includes tool calls, validation outcomes and a
simulated transient tool failure with retry).

## Design decisions and assumptions

- **Point drone:** exactly as specified; no drone physics, attitude or
  dynamics are modelled.
- **Visibility roadmap:** candidate waypoints are deterministically generated
  around clearance-expanded obstacle shells, boundary anchors and narrow gaps
  between obstacle pairs (including gaps exactly equal to `2 * clearance`, as
  in Case B).  Edges are checked with exact segment-to-AABB distance.
- **Diversity:** after the shortest path, Dijkstra is rerun with penalties on
  nodes near existing routes and on previously used edges, yielding distinct
  corridors/sides without hard-coding cases.  Widest-bottleneck path search is
  used for greatest-clearance preference.
- **Infeasibility proofs:** deterministic, conservative proofs are implemented
  for (a) start/goal outside bounds, above altitude cap or inside required
  clearance; (b) straight-line start-goal distance exceeding `max_distance`;
  and (c) obstacle boxes whose union covers the full allowed cross-section at
  a plane strictly between start and goal (e.g. Case C).  When no proof exists
  and no valid route is found after attempts, the honest status is `not_found`
  with `budget_exhausted`, not `infeasible`.
- **Session semantics:** `update_constraints` only changes supplied fields.
  Switching case via `switch_case` copies the case id and obstacle set by
  default, preserving all other current constraints.
- **LLM usage:** the LLM performs request interpretation and tool selection
  through real function/tool-calling message formats.  All geometry,
  validation, ranking and final result fields come from deterministic Python.
  In `mock` mode a deterministic parser simulates the same tool-calling
  protocol for offline runs/tests.
- **Error handling:** malformed input, LLM failures and persistent tool
  failures still return schema-valid `error` results and exit code 0 once the
  result file is written.

## Known limitations

- Visibility-graph generation is complete and fast for typical axis-aligned
  box scenes, but it searches a finite deterministic roadmap; for contrived
  scenes with very many obstacles/tight non-axis-aligned passages it may report
  `partial` or `not_found` even if some exotic route exists.  It never labels
  an unvalidated route valid.
- General infeasibility proofs beyond the cases listed above are not attempted
  (for example, combined clearance-rounded corner effects or detour-distance
  infeasibility beyond straight-line distance are reported as `not_found`
  rather than falsely as proven).
- Real Ollama was tested locally at `http://localhost:11434` with the
  installed tool-capable model `qwen3:4b-instruct`; Case A completed through
  the real tool-calling loop with `status=ok` and 3 routes (identical metrics
  to the deterministic Python tool output). The default Ollama model name in
  `.env.example` (`llama3.1`) was not installed on this machine, so set
  `OLLAMA_MODEL` (for example `qwen3:4b-instruct`) to the model you have.
- A real OpenAI-compatible API was **not** tested because no credentials or
  endpoint were configured; the OpenAI-compatible request/response handling is
  verified with offline mocked transport tests. Never commit API keys. The
  required public result files use the deterministic offline `mock` provider.
- The mock LLM's natural-language parser intentionally supports common request
  phrasings (preference, numeric altitude/distance/clearance changes, case
  switching, add/remove obstacles, start/goal vectors); open-ended phrasing
  should be run with a real configured LLM provider.
# Vavetek_Assignment
cat >> README.md <<'EOF'

## Contributors

**Sampati Dotasra**  
Project Developer & Contributor

- GitHub: [@sampatidotasara](https://github.com/sampatidotasara)
- Contributions: Project development, 3D route planning, AI agent integration, route validation, Streamlit dashboard, and documentation.
EOF
