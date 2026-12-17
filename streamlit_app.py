"""VAVETEK 3D Navigation AI — Streamlit frontend.

This module is intentionally a presentation layer only. Route generation,
validation, ranking, planning, session state, infeasibility proofs and
schema-validated result writing are all delegated to the existing backend
modules in ``agent/``, ``core/`` and ``tools/``.
"""

from __future__ import annotations

import copy
import html
import json
import os
import platform
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import plotly
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from agent.llm_agent import NavigationAgent, create_llm_provider
from agent.state import SessionState
from core.planner import find_separating_barrier, make_error_result
from core.result_writer import validate_result, write_result
from core.scene_loader import load_scene

DATASETS_DIR = BASE_DIR / "datasets"
RESULTS_DIR = BASE_DIR / "results"
UI_RESULTS_DIR = RESULTS_DIR / "streamlit"
HISTORY_FILE = UI_RESULTS_DIR / "ui_history.json"
LOG_FILE = BASE_DIR / "logs" / "streamlit_agent.jsonl"
SCHEMA_PATH = BASE_DIR / "schema" / "result.schema.json"

CASE_KEYS = ("A", "B", "C")
PAGE_NAMES = [
    "Dashboard",
    "Route Planner",
    "Scene Explorer",
    "Route Comparison",
    "Session History",
    "System Information",
]
PREFERENCE_LABELS = {
    "shortest": "Shortest route",
    "clearance": "Maximum clearance",
}
CASE_TITLES = {
    "A": "Single-obstacle detour",
    "B": "Two-obstacle narrow passage",
    "C": "Full-wall barrier",
}
CASE_DESCRIPTIONS = {
    "A": "One central box obstacle; three distinct routes around either side or over the top.",
    "B": "A second low obstacle plus a 4 m altitude cap; requires threading the narrow gap or routing around.",
    "C": "A wall spans the full allowed cross-section; the planner proves that no valid route exists.",
}
STATUS_LABELS = {
    "ok": "OK",
    "partial": "Partial",
    "infeasible": "Infeasible",
    "not_found": "Not found",
    "error": "Error",
}
CHECK_LABELS = {
    "obstacle_clearance": "Obstacle clearance",
    "bounds": "Bounds & endpoints",
    "altitude": "Maximum altitude",
    "distance": "Maximum distance",
}
CHECK_EXPLANATIONS = {
    "obstacle_clearance": "A segment passes closer than the required clearance to an obstacle.",
    "bounds": "A waypoint is outside scene bounds or the route does not start/end at start/goal.",
    "altitude": "A waypoint exceeds the maximum altitude.",
    "distance": "The total route length exceeds the maximum distance.",
}
BACKEND_MODULES = [
    ("agent/llm_agent.py", "NavigationAgent tool-calling loop and LLM providers"),
    ("agent/state.py", "SessionState constraint merging and history"),
    ("core/planner.py", "Deterministic plan_routes pipeline and infeasibility proofs"),
    ("core/result_writer.py", "JSON Schema validation and result file writer"),
    ("core/scene_loader.py", "Scene JSON loader and validation"),
    ("tools/route_generator.py", "Visibility-roadmap candidate route generator"),
    ("tools/route_validator.py", "Segment-level deterministic route validator"),
    ("tools/route_ranker.py", "Deterministic preference ranking and tie-breaks"),
    ("tools/metrics.py", "Sampled route distinctness checks"),
    ("tools/geometry.py", "Point, segment and box geometry helpers"),
    ("schema/result.schema.json", "Result schema version 1.0"),
]
MAX_HISTORY_ENTRIES = 100

CLEARANCE_PREFERENCE_RE = re.compile(
    r"\b(?:greatest|max(?:imum)?|largest|most)\s+clearance\b"
    r"|\bprefer\s+(?:the\s+)?(?:greatest\s+|maximum\s+)?clearance\b"
    r"|\bclearance\s+preference\b",
    re.IGNORECASE,
)
SHORTEST_PREFERENCE_RE = re.compile(
    r"\bshortest\b|\bprefer\s+shortest\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

APP_CSS = """
<style>
:root {
  --vv-navy: #0f172a;
  --vv-slate: #334155;
  --vv-muted: #64748b;
  --vv-border: #e2e8f0;
  --vv-bg: #f1f5f9;
  --vv-card: #ffffff;
  --vv-blue: #2563eb;
  --vv-amber: #f59e0b;
  --vv-green: #10b981;
  --vv-red: #ef4444;
}

html, body, [class*="css"] {
  font-family: "Inter", "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
  background: linear-gradient(180deg, #f8fafc 0%, #eef2f7 100%);
}

.block-container {
  padding-top: 1.4rem;
  padding-bottom: 3rem;
  max-width: 1440px;
}

/* Sidebar */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0b1220 0%, #111c33 55%, #172554 100%);
  border-right: 1px solid rgba(148, 163, 184, 0.18);
}
[data-testid="stSidebar"] > div:first-child {
  padding-top: 1.2rem;
}
.vv-sidebar-brand {
  padding: 0.25rem 0.35rem 0.9rem 0.35rem;
}
.vv-sidebar-mark {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 38px;
  height: 38px;
  border-radius: 10px;
  background: linear-gradient(135deg, #38bdf8, #6366f1);
  color: #ffffff;
  font-weight: 800;
  font-size: 0.95rem;
  letter-spacing: 0.04em;
  margin-bottom: 0.65rem;
  box-shadow: 0 6px 18px rgba(56, 189, 248, 0.28);
}
.vv-sidebar-title {
  color: #f8fafc;
  font-size: 1.08rem;
  font-weight: 700;
  letter-spacing: -0.01em;
  line-height: 1.25;
}
.vv-sidebar-sub {
  color: #94a3b8;
  font-size: 0.74rem;
  margin-top: 0.2rem;
  letter-spacing: 0.01em;
}
[data-testid="stSidebar"] .stRadio > label {
  display: none;
}
[data-testid="stSidebar"] div[role="radiogroup"] {
  gap: 0.3rem;
}
[data-testid="stSidebar"] div[role="radiogroup"] label {
  padding: 0.55rem 0.65rem;
  border-radius: 9px;
  color: #cbd5e1 !important;
  font-size: 0.9rem;
  font-weight: 500;
  transition: background 0.15s ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
  background: rgba(148, 163, 184, 0.14);
}
[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(90deg, rgba(56, 189, 248, 0.24), rgba(99, 102, 241, 0.16));
  color: #ffffff !important;
  font-weight: 650;
}
[data-testid="stSidebar"] div[role="radiogroup"] label p {
  color: inherit !important;
  font-size: 0.9rem;
}
.vv-sidebar-divider {
  height: 1px;
  background: rgba(148, 163, 184, 0.2);
  margin: 1.0rem 0 0.9rem 0;
}
.vv-sidebar-meta {
  background: rgba(255, 255, 255, 0.05);
  border: 1px solid rgba(148, 163, 184, 0.18);
  border-radius: 11px;
  padding: 0.8rem 0.85rem;
  color: #cbd5e1;
  font-size: 0.78rem;
  line-height: 1.55;
}
.vv-sidebar-meta strong {
  color: #f8fafc;
}
.vv-sidebar-meta .vv-sidebar-label {
  color: #7dd3fc;
  font-size: 0.66rem;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  margin-bottom: 0.35rem;
}
.vv-sidebar-foot {
  color: #64748b;
  font-size: 0.7rem;
  line-height: 1.6;
  margin-top: 0.8rem;
  padding-left: 0.2rem;
}

/* Hero */
.vv-hero {
  background:
    radial-gradient(900px 280px at 88% -30%, rgba(56, 189, 248, 0.38), transparent 60%),
    radial-gradient(600px 260px at 5% 120%, rgba(99, 102, 241, 0.3), transparent 60%),
    linear-gradient(120deg, #0b1220 0%, #111c33 58%, #172554 100%);
  border-radius: 18px;
  padding: 1.55rem 1.9rem 1.6rem 1.9rem;
  color: #ffffff;
  margin-bottom: 1.5rem;
  box-shadow: 0 14px 34px rgba(15, 23, 42, 0.16);
}
.vv-hero-eyebrow {
  font-size: 0.68rem;
  letter-spacing: 0.17em;
  font-weight: 700;
  color: #7dd3fc;
  margin-bottom: 0.45rem;
}
.vv-hero h1 {
  margin: 0;
  padding: 0;
  font-size: 2.0rem;
  line-height: 1.15;
  font-weight: 750;
  letter-spacing: -0.025em;
  color: #ffffff;
}
.vv-hero p {
  margin: 0.4rem 0 0 0;
  color: #cbd5e1;
  font-size: 0.98rem;
}

/* Section headings */
.vv-section-title {
  font-size: 1.25rem;
  font-weight: 700;
  color: var(--vv-navy);
  letter-spacing: -0.015em;
  margin: 0.3rem 0 0.2rem 0;
}
.vv-section-sub {
  color: var(--vv-muted);
  font-size: 0.86rem;
  margin-bottom: 0.8rem;
}

/* Cards */
.vv-metric-card {
  position: relative;
  background: var(--vv-card);
  border: 1px solid var(--vv-border);
  border-radius: 14px;
  padding: 1rem 1.1rem 0.95rem 1.1rem;
  box-shadow: 0 6px 18px rgba(15, 23, 42, 0.045);
  min-height: 116px;
  overflow: hidden;
  margin-bottom: 0.75rem;
}
.vv-metric-card::before {
  content: "";
  position: absolute;
  left: 0;
  top: 0;
  bottom: 0;
  width: 4px;
  background: #3b82f6;
}
.vv-metric-card.vv-accent-green::before { background: var(--vv-green); }
.vv-metric-card.vv-accent-red::before { background: var(--vv-red); }
.vv-metric-card.vv-accent-amber::before { background: var(--vv-amber); }
.vv-metric-card.vv-accent-purple::before { background: #8b5cf6; }
.vv-metric-card.vv-accent-slate::before { background: #64748b; }
.vv-metric-label {
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.085em;
  text-transform: uppercase;
  color: var(--vv-muted);
  margin-bottom: 0.35rem;
}
.vv-metric-value {
  font-size: 1.8rem;
  font-weight: 750;
  line-height: 1.18;
  color: var(--vv-navy);
  letter-spacing: -0.02em;
  word-break: break-word;
}
.vv-metric-value-small {
  font-size: 1.28rem;
  padding-top: 0.15rem;
}
.vv-metric-sub {
  color: var(--vv-muted);
  font-size: 0.75rem;
  margin-top: 0.3rem;
  line-height: 1.35;
}

/* Status pills */
.vv-pill {
  display: inline-block;
  padding: 0.18rem 0.58rem;
  border-radius: 999px;
  font-size: 0.66rem;
  font-weight: 750;
  letter-spacing: 0.055em;
  text-transform: uppercase;
  white-space: nowrap;
}
.vv-pill-ok { background: #dcfce7; color: #166534; }
.vv-pill-partial { background: #fef3c7; color: #92400e; }
.vv-pill-infeasible { background: #fee2e2; color: #991b1b; }
.vv-pill-not_found { background: #e2e8f0; color: #334155; }
.vv-pill-error { background: #fecaca; color: #7f1d1d; }
.vv-pill-neutral { background: #e2e8f0; color: #475569; }

/* Case overview cards */
.vv-case-card {
  background: var(--vv-card);
  border: 1px solid var(--vv-border);
  border-radius: 14px;
  padding: 1.05rem 1.1rem 1rem 1.1rem;
  box-shadow: 0 6px 18px rgba(15, 23, 42, 0.045);
  height: 100%;
  margin-bottom: 0.75rem;
}
.vv-case-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.55rem;
}
.vv-case-badge {
  display: inline-block;
  background: #eff6ff;
  color: #1d4ed8;
  border-radius: 7px;
  padding: 0.18rem 0.5rem;
  font-size: 0.68rem;
  font-weight: 750;
  letter-spacing: 0.06em;
}
.vv-case-title {
  font-weight: 700;
  font-size: 0.98rem;
  color: var(--vv-navy);
  margin-bottom: 0.25rem;
}
.vv-case-desc {
  color: var(--vv-muted);
  font-size: 0.78rem;
  line-height: 1.45;
  min-height: 2.2rem;
  margin-bottom: 0.65rem;
}
.vv-case-rows {
  border-top: 1px solid #f1f5f9;
  padding-top: 0.55rem;
  display: grid;
  gap: 0.32rem;
}
.vv-case-rows > div {
  display: flex;
  justify-content: space-between;
  gap: 0.5rem;
  font-size: 0.76rem;
}
.vv-case-rows span { color: var(--vv-muted); }
.vv-case-rows strong { color: #1e293b; font-weight: 650; }
.vv-case-note {
  margin-top: 0.55rem;
  font-size: 0.72rem;
  color: #991b1b;
  background: #fef2f2;
  border: 1px solid #fecaca;
  border-radius: 8px;
  padding: 0.35rem 0.5rem;
}

/* Result banners */
.vv-result-banner {
  background: #ffffff;
  border: 1px solid var(--vv-border);
  border-left: 5px solid #3b82f6;
  border-radius: 12px;
  padding: 0.85rem 1rem;
  margin: 0.7rem 0 0.9rem 0;
  box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
  color: #1e293b;
  font-size: 0.9rem;
  line-height: 1.5;
}
.vv-result-banner.vv-banner-ok { border-left-color: var(--vv-green); }
.vv-result-banner.vv-banner-infeasible { border-left-color: var(--vv-red); }
.vv-result-banner.vv-banner-partial { border-left-color: var(--vv-amber); }
.vv-result-banner.vv-banner-error { border-left-color: var(--vv-red); }
.vv-result-banner.vv-banner-not_found { border-left-color: #64748b; }
.vv-banner-head {
  display: flex;
  align-items: center;
  gap: 0.55rem;
  flex-wrap: wrap;
  margin-bottom: 0.3rem;
  font-weight: 700;
  color: var(--vv-navy);
}

/* Small details */
.vv-check-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
  margin: 0.25rem 0 0.55rem 0;
}
.vv-check {
  display: inline-block;
  border-radius: 7px;
  padding: 0.22rem 0.5rem;
  font-size: 0.73rem;
  font-weight: 600;
}
.vv-check-ok { background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; }
.vv-check-fail { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }
.vv-control-label {
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--vv-muted);
  margin: 0.25rem 0 0.2rem 0;
}
.vv-pipeline {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  align-items: center;
  margin-top: 0.5rem;
}
.vv-pipeline-step {
  background: #ffffff;
  border: 1px solid var(--vv-border);
  border-radius: 9px;
  padding: 0.4rem 0.66rem;
  font-size: 0.76rem;
  font-weight: 600;
  color: #334155;
  box-shadow: 0 3px 10px rgba(15, 23, 42, 0.035);
}
.vv-pipeline-arrow { color: #94a3b8; font-weight: 700; }
.vv-muted { color: var(--vv-muted); font-size: 0.8rem; }

/* Streamlit widget polish */
div[data-testid="stExpander"] {
  background: #ffffff;
  border: 1px solid var(--vv-border);
  border-radius: 12px;
  box-shadow: 0 4px 14px rgba(15, 23, 42, 0.035);
}
div[data-testid="stExpander"] summary {
  font-weight: 600;
  color: var(--vv-navy);
}
[data-testid="stVerticalBlockBorderWrapper"] {
  background: rgba(255, 255, 255, 0.72);
  border-radius: 14px;
}
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] {
  background: linear-gradient(120deg, #1d4ed8, #4338ca);
  border: none;
  border-radius: 9px;
  font-weight: 650;
  box-shadow: 0 5px 14px rgba(37, 99, 235, 0.24);
}
.stButton > button[kind="primary"]:hover {
  background: linear-gradient(120deg, #1e40af, #3730a3);
}
.stButton > button, .stDownloadButton > button {
  border-radius: 9px;
  font-weight: 600;
}
[data-testid="stDataFrame"] {
  border-radius: 10px;
  overflow: hidden;
}
</style>
"""


def inject_css():
    st.markdown(APP_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def esc(value):
    return html.escape(str(value if value is not None else ""))


def fmt_number(value, digits=3):
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def fmt_compact(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number.is_integer():
        return str(int(number))
    return f"{number:g}"


def display_path(path):
    try:
        return str(Path(path).resolve().relative_to(BASE_DIR))
    except (ValueError, OSError):
        return str(path)


def status_pill(status):
    key = str(status or "").strip().lower()
    label = STATUS_LABELS.get(key, key.title() or "Unknown")
    css = key if key in STATUS_LABELS else "neutral"
    return f'<span class="vv-pill vv-pill-{css}">{esc(label)}</span>'


def metric_card_html(label, value, sub="", accent="blue", value_is_html=False, small=False):
    value_block = str(value) if value_is_html else esc(value)
    value_class = "vv-metric-value vv-metric-value-small" if small else "vv-metric-value"
    sub_html = f'<div class="vv-metric-sub">{esc(sub)}</div>' if sub else ""
    return (
        f'<div class="vv-metric-card vv-accent-{esc(accent)}">'
        f'<div class="vv-metric-label">{esc(label)}</div>'
        f'<div class="{value_class}">{value_block}</div>'
        f"{sub_html}</div>"
    )


def render_metric_grid(cards, columns=3):
    for start in range(0, len(cards), columns):
        row = cards[start:start + columns]
        cols = st.columns(len(row))
        for col, card in zip(cols, row, strict=False):
            with col:
                st.markdown(
                    metric_card_html(
                        card.get("label", ""),
                        card.get("value", ""),
                        card.get("sub", ""),
                        card.get("accent", "blue"),
                        card.get("value_is_html", False),
                        card.get("small", False),
                    ),
                    unsafe_allow_html=True,
                )


def format_timestamp(value):
    if not value:
        return "—"
    text = str(value)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(UTC)
            return parsed.strftime("%Y-%m-%d %H:%M:%S UTC")
        return parsed.strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return str(value)


def safe_read_json(path):
    try:
        with Path(path).open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError, TypeError, UnicodeDecodeError):
        return None


def is_result_dict(data):
    return (
        isinstance(data, dict)
        and "schema_version" in data
        and "status" in data
        and isinstance(data.get("routes"), list)
        and "explanation" in data
    )


def append_json_line(path, payload):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
    except (OSError, TypeError, ValueError):
        pass


def load_ui_history():
    data = safe_read_json(HISTORY_FILE)
    if isinstance(data, list):
        return [entry for entry in data if isinstance(entry, dict)]
    return []


def save_ui_history(entries):
    UI_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = HISTORY_FILE.with_suffix(".json.tmp")
    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(entries[:MAX_HISTORY_ENTRIES], file, indent=2, ensure_ascii=False)
        file.write("\n")
    temp_path.replace(HISTORY_FILE)


def iter_result_records():
    records = []
    if not RESULTS_DIR.exists():
        return records
    for path in sorted(RESULTS_DIR.rglob("*.json")):
        if path.name == "ui_history.json" or "meta" in path.parts:
            continue
        data = safe_read_json(path)
        if is_result_dict(data):
            try:
                modified = path.stat().st_mtime
            except OSError:
                modified = 0.0
            records.append((modified, path, data))
    records.sort(key=lambda item: item[0], reverse=True)
    return [(path, data) for _modified, path, data in records]


def result_meta_for_path(path):
    if not path:
        return None
    target = Path(path)
    for entry in load_ui_history():
        result_file = entry.get("result_file")
        if not result_file:
            continue
        candidate = Path(result_file)
        if not candidate.is_absolute():
            candidate = BASE_DIR / candidate
        if candidate.name == target.name or candidate.resolve() == target.resolve():
            return entry
    return None


def safe_load_case(case_key):
    try:
        return load_scene(DATASETS_DIR / f"case_{str(case_key).lower()}.json"), None
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        return None, str(exc)


def infer_scene_for_result(result, meta=None):
    if not isinstance(result, dict):
        return None
    if meta and isinstance(meta.get("scene"), dict):
        try:
            return SessionState(meta["scene"]).scene
        except (ValueError, TypeError, KeyError):
            pass
    constraints = result.get("constraints_applied")
    if not isinstance(constraints, dict):
        return None
    scene_id = str(result.get("scene_id") or "").strip()
    base_scene = None
    for case_key in CASE_KEYS:
        if scene_id.lower() == case_key.lower():
            base_scene, _error = safe_load_case(case_key)
            break
    if base_scene is None:
        for case_key in CASE_KEYS:
            candidate, _error = safe_load_case(case_key)
            if candidate and str(candidate.get("id")) == scene_id:
                base_scene = candidate
                break
    if base_scene is None:
        return None
    scene = copy.deepcopy(base_scene)
    if scene_id:
        scene["id"] = scene_id
    for key in ("start", "goal", "max_altitude", "max_distance", "clearance"):
        if key in constraints:
            scene[key] = constraints[key]
    preference = result.get("preference")
    if preference in ("shortest", "clearance"):
        scene["preference"] = preference
    obstacle_ids = constraints.get("obstacle_ids")
    if isinstance(obstacle_ids, list):
        wanted = {str(item) for item in obstacle_ids}
        known = {str(obs.get("id")) for obs in scene.get("obstacles", [])}
        if wanted.issubset(known):
            scene["obstacles"] = [
                obs for obs in scene.get("obstacles", [])
                if str(obs.get("id")) in wanted
            ]
    return scene


def load_result_with_scene(path):
    result = safe_read_json(path)
    if not is_result_dict(result):
        return None
    meta = result_meta_for_path(path)
    scene = infer_scene_for_result(result, meta)
    return result, scene, meta


def set_active_result(result, scene=None, result_path=None, meta=None):
    st.session_state["active_result"] = copy.deepcopy(result) if isinstance(result, dict) else None
    st.session_state["active_scene"] = copy.deepcopy(scene) if isinstance(scene, dict) else None
    st.session_state["active_result_path"] = str(result_path) if result_path else None
    st.session_state["active_request"] = result.get("request") if isinstance(result, dict) else None
    st.session_state["active_provider"] = (meta or {}).get("provider")
    st.session_state["active_events"] = []
    st.session_state["active_warning"] = None
    if isinstance(result, dict):
        st.session_state["active_case_key"] = (meta or {}).get("case_key") or str(result.get("scene_id") or "")


def init_state():
    defaults = {
        "active_result": None,
        "active_scene": None,
        "active_result_path": None,
        "active_case_key": None,
        "active_request": None,
        "active_provider": None,
        "active_events": [],
        "active_warning": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    if st.session_state.get("app_initialized"):
        return
    records = iter_result_records()
    if records:
        path, result = next(
            ((candidate_path, data) for candidate_path, data in records
             if data.get("status") == "ok"),
            records[0],
        )
        meta = result_meta_for_path(path)
        scene = infer_scene_for_result(result, meta)
        set_active_result(result, scene, path, meta)
    st.session_state["app_initialized"] = True


def collect_result_stats():
    records = iter_result_records()
    valid = 0
    rejected = 0
    ok_runs = 0
    for _path, data in records:
        valid += len(data.get("routes") or [])
        rejected += len(data.get("rejected_routes") or [])
        if data.get("status") == "ok":
            ok_runs += 1
    return {
        "runs": len(records),
        "valid": valid,
        "rejected": rejected,
        "total": valid + rejected,
        "ok_runs": ok_runs,
    }


def latest_result_for_scene(scene_id):
    target = str(scene_id)
    for path, data in iter_result_records():
        if str(data.get("scene_id")) == target:
            return path, data
    return None


# ---------------------------------------------------------------------------
# Backend invocation (reuses NavigationAgent + SessionState + result_writer)
# ---------------------------------------------------------------------------


def compose_request(instruction, preference):
    base = (instruction or "").strip()
    if not base:
        base = "Find three distinct valid routes and recommend the best one."
    if preference == "clearance":
        base = SHORTEST_PREFERENCE_RE.sub("best", base)
        if not CLEARANCE_PREFERENCE_RE.search(base):
            base = base.rstrip(". ") + ". Recommend the route with the greatest clearance."
    else:
        base = CLEARANCE_PREFERENCE_RE.sub("best", base)
        if not SHORTEST_PREFERENCE_RE.search(base):
            base = base.rstrip(". ") + ". Recommend the shortest route."
    return base


def run_planning(case_key, instruction, preference):
    """Run the existing agent + planner on the selected case and persist output."""

    scene_path = DATASETS_DIR / f"case_{str(case_key).lower()}.json"
    if not scene_path.exists():
        raise FileNotFoundError(f"Scene file not found: {scene_path}")
    load_scene(scene_path)

    state = SessionState.from_scene_path(str(scene_path))
    if preference in ("shortest", "clearance"):
        state.update_constraints({"preference": preference})

    request_text = compose_request(instruction, preference)
    events = []

    def logger(payload):
        events.append(payload)
        append_json_line(LOG_FILE, payload)

    provider = None
    provider_error = None
    try:
        provider = create_llm_provider()
    except (ValueError, TypeError, OSError) as exc:
        provider_error = exc

    if provider_error is not None:
        result = make_error_result(
            state.scene,
            request_text,
            "LLM_FAILURE",
            f"LLM provider configuration failed: {provider_error}",
        )
        state.record_result(request_text, result)
    else:
        agent = NavigationAgent(state=state, llm_provider=provider, logger=logger)
        result = agent.run(request_text)

    scene_snapshot = copy.deepcopy(state.scene)
    provider_name = getattr(provider, "name", "unavailable") if provider else "unavailable"

    now = datetime.now(UTC)
    timestamp = now.isoformat()
    scene_label = re.sub(r"[^A-Za-z0-9_-]+", "_", str(result.get("scene_id") or case_key))
    out_path = UI_RESULTS_DIR / (
        f"ui_result_{scene_label}_{preference}_{now.strftime('%Y%m%dT%H%M%S_%fZ')}.json"
    )
    warning = None
    try:
        write_result(result, out_path, schema_path=SCHEMA_PATH)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        warning = f"Result produced but could not be written: {exc}"
        out_path = None

    try:
        result_relative = display_path(out_path) if out_path else None
    except (ValueError, OSError):
        result_relative = str(out_path) if out_path else None

    entry = {
        "timestamp": timestamp,
        "case_key": case_key,
        "scene_id": result.get("scene_id"),
        "preference": preference,
        "request": request_text,
        "instruction": (instruction or "").strip(),
        "provider": provider_name,
        "result_file": result_relative,
        "status": result.get("status"),
        "routes_count": len(result.get("routes") or []),
        "rejected_count": len(result.get("rejected_routes") or []),
        "attempts": result.get("attempts"),
        "recommended_route_id": result.get("recommended_route_id"),
        "scene": scene_snapshot,
        "events_count": len(events),
    }
    try:
        history = load_ui_history()
        history.insert(0, entry)
        save_ui_history(history)
    except OSError as exc:
        warning = (warning + " " if warning else "") + f"History could not be saved: {exc}"

    set_active_result(result, scene_snapshot, out_path, entry)
    st.session_state["active_warning"] = warning
    st.session_state["active_events"] = events
    return result, scene_snapshot, out_path, warning, events


# ---------------------------------------------------------------------------
# Plotly 3D scene visualization (uses real scene + result coordinates)
# ---------------------------------------------------------------------------

BOX_FACES = (
    (0, 1, 2), (0, 2, 3),
    (4, 5, 6), (4, 6, 7),
    (0, 1, 5), (0, 5, 4),
    (3, 2, 6), (3, 6, 7),
    (0, 3, 7), (0, 7, 4),
    (1, 2, 6), (1, 6, 5),
)
BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
OTHER_ROUTE_COLORS = ("#2563eb", "#8b5cf6", "#0ea5e9", "#14b8a6")


def _obstacle_traces(obstacle, index):
    try:
        min_corner = [float(v) for v in obstacle["min"]]
        max_corner = [float(v) for v in obstacle["max"]]
    except (KeyError, TypeError, ValueError):
        return []
    if len(min_corner) != 3 or len(max_corner) != 3:
        return []
    x0, y0, z0 = min_corner
    x1, y1, z1 = max_corner
    vertices = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    zs = [v[2] for v in vertices]
    obstacle_id = obstacle.get("id", f"O{index + 1}")
    hover = (
        f"<b>Obstacle {esc(obstacle_id)}</b><br>"
        f"min ({x0:.3f}, {y0:.3f}, {z0:.3f})<br>"
        f"max ({x1:.3f}, {y1:.3f}, {z1:.3f})<extra></extra>"
    )
    mesh = go.Mesh3d(
        x=xs,
        y=ys,
        z=zs,
        i=[f[0] for f in BOX_FACES],
        j=[f[1] for f in BOX_FACES],
        k=[f[2] for f in BOX_FACES],
        color="#ef4444",
        opacity=0.22,
        flatshading=True,
        name=f"Obstacles ({obstacle_id})" if index == 0 else f"Obstacle {obstacle_id}",
        legendgroup="obstacles",
        showlegend=index == 0,
        hovertemplate=hover,
    )
    edge_x = []
    edge_y = []
    edge_z = []
    for a, b in BOX_EDGES:
        edge_x.extend([vertices[a][0], vertices[b][0], None])
        edge_y.extend([vertices[a][1], vertices[b][1], None])
        edge_z.extend([vertices[a][2], vertices[b][2], None])
    edges = go.Scatter3d(
        x=edge_x,
        y=edge_y,
        z=edge_z,
        mode="lines",
        line={"color": "#b91c1c", "width": 3},
        name=f"Obstacle {obstacle_id} edges",
        legendgroup="obstacles",
        showlegend=False,
        hoverinfo="skip",
    )
    label = go.Scatter3d(
        x=[(x0 + x1) / 2.0],
        y=[(y0 + y1) / 2.0],
        z=[z1 + max(0.12, (z1 - z0) * 0.04)],
        mode="text",
        text=[str(obstacle_id)],
        textfont={"color": "#991b1b", "size": 12},
        name=f"Obstacle {obstacle_id} label",
        showlegend=False,
        hoverinfo="skip",
    )
    return [mesh, edges, label]


def build_scene_figure(
    scene,
    result=None,
    visible_route_ids=None,
    show_rejected=True,
    show_waypoints=True,
    title=None,
):
    """Build the Plotly 3D figure directly from scene + result JSON data."""

    if not isinstance(scene, dict):
        raise TypeError("A scene dictionary is required for 3D visualization")
    bounds = scene.get("bounds") or {}
    lower = [float(v) for v in bounds.get("min", [0, 0, 0])]
    upper = [float(v) for v in bounds.get("max", [10, 10, 10])]
    if len(lower) != 3 or len(upper) != 3:
        raise ValueError("Scene bounds must contain 3 coordinates")
    scene_id = scene.get("id", "?")
    is_infeasible = isinstance(result, dict) and result.get("status") == "infeasible"

    if title is None:
        if is_infeasible:
            title = f"Scene {scene_id} — Infeasible: no valid route exists"
        elif isinstance(result, dict) and result.get("routes"):
            title = f"Scene {scene_id} — 3D Route Visualization"
        else:
            title = f"Scene {scene_id} — 3D Scene Explorer"

    fig = go.Figure()

    # Obstacles as translucent 3D cuboids with visible edges and labels.
    for index, obstacle in enumerate(scene.get("obstacles") or []):
        for trace in _obstacle_traces(obstacle, index):
            fig.add_trace(trace)

    # Altitude cap plane when it is lower than the outer bounds.
    try:
        max_altitude = float(scene.get("max_altitude", upper[2]))
    except (TypeError, ValueError):
        max_altitude = upper[2]
    if max_altitude < upper[2] - 1e-9:
        fig.add_trace(
            go.Surface(
                x=[[lower[0], upper[0]], [lower[0], upper[0]]],
                y=[[lower[1], lower[1]], [upper[1], upper[1]]],
                z=[[max_altitude, max_altitude], [max_altitude, max_altitude]],
                showscale=False,
                opacity=0.10,
                colorscale=[[0, "#64748b"], [1, "#64748b"]],
                name=f"Max altitude ({max_altitude:g} m)",
                showlegend=True,
                hovertemplate=(
                    f"<b>Maximum altitude</b><br>{max_altitude:.3f} m<extra></extra>"
                ),
            )
        )

    # Start and goal markers from the scene JSON.
    start = scene.get("start")
    goal = scene.get("goal")
    if isinstance(start, (list, tuple)) and len(start) == 3:
        sx, sy, sz = (float(v) for v in start)
        fig.add_trace(
            go.Scatter3d(
                x=[sx],
                y=[sy],
                z=[sz],
                mode="markers+text",
                text=["START"],
                textposition="top center",
                textfont={"color": "#047857", "size": 12},
                marker={
                    "size": 9,
                    "color": "#10b981",
                    "symbol": "diamond",
                    "line": {"color": "#ffffff", "width": 1.5},
                },
                name="Start",
                hovertemplate=(
                    f"<b>Start</b><br>({sx:.3f}, {sy:.3f}, {sz:.3f})<extra></extra>"
                ),
            )
        )
    if isinstance(goal, (list, tuple)) and len(goal) == 3:
        gx, gy, gz = (float(v) for v in goal)
        fig.add_trace(
            go.Scatter3d(
                x=[gx],
                y=[gy],
                z=[gz],
                mode="markers+text",
                text=["GOAL"],
                textposition="top center",
                textfont={"color": "#0e7490", "size": 12},
                marker={
                    "size": 9,
                    "color": "#06b6d4",
                    "symbol": "circle",
                    "line": {"color": "#ffffff", "width": 1.5},
                },
                name="Goal",
                hovertemplate=(
                    f"<b>Goal</b><br>({gx:.3f}, {gy:.3f}, {gz:.3f})<extra></extra>"
                ),
            )
        )

    routes = []
    rejected_routes = []
    recommended_id = None
    if isinstance(result, dict) and not is_infeasible:
        routes = result.get("routes") or []
        rejected_routes = result.get("rejected_routes") or []
        recommended_id = result.get("recommended_route_id")
    visible = {str(item) for item in visible_route_ids} if visible_route_ids is not None else None

    for idx, route in enumerate(routes):
        route_id = str(route.get("id", f"R{idx + 1}"))
        if visible is not None and route_id not in visible:
            continue
        waypoints = route.get("waypoints") or []
        if len(waypoints) < 2:
            continue
        xs = [float(point[0]) for point in waypoints]
        ys = [float(point[1]) for point in waypoints]
        zs = [float(point[2]) for point in waypoints]
        is_recommended = route_id == recommended_id
        color = "#f59e0b" if is_recommended else OTHER_ROUTE_COLORS[idx % len(OTHER_ROUTE_COLORS)]
        width = 9 if is_recommended else 6
        length = fmt_number(route.get("length_m"))
        clearance = fmt_number(route.get("min_clearance_m"))
        suffix = " · recommended" if is_recommended else ""
        line_trace = go.Scatter3d(
            x=xs,
            y=ys,
            z=zs,
            mode="lines",
            name=f"{route_id}{suffix} · {length} m",
            legendgroup=route_id,
            line={"color": color, "width": width},
            hovertemplate=(
                f"<b>{esc(route_id)}</b>{' ★' if is_recommended else ''}<br>"
                f"Length: {length} m<br>Min clearance: {clearance} m<extra></extra>"
            ),
        )
        line_trace.meta = {"route_id": route_id, "recommended": is_recommended}
        fig.add_trace(line_trace)

        if show_waypoints:
            hovertext = [
                f"{route_id} waypoint {i + 1}<br>({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f})"
                for i, point in enumerate(waypoints)
            ]
            waypoint_trace = go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="markers",
                name=f"{route_id} waypoints",
                legendgroup=route_id,
                showlegend=False,
                marker={
                    "size": 7 if is_recommended else 5,
                    "color": color,
                    "line": {"color": "#ffffff", "width": 1},
                },
                text=hovertext,
                hovertemplate="%{text}<extra></extra>",
            )
            waypoint_trace.meta = {"route_id": route_id, "waypoints": True}
            fig.add_trace(waypoint_trace)

    if show_rejected and not is_infeasible:
        for idx, route in enumerate(rejected_routes):
            waypoints = route.get("waypoints") or []
            if len(waypoints) < 2:
                continue
            route_id = str(route.get("id", f"X{idx + 1}"))
            xs = [float(point[0]) for point in waypoints]
            ys = [float(point[1]) for point in waypoints]
            zs = [float(point[2]) for point in waypoints]
            checks = ", ".join(route.get("failed_checks") or []) or "validation"
            rejected_trace = go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines+markers",
                name=f"{route_id} rejected",
                line={"color": "#94a3b8", "width": 3, "dash": "dash"},
                marker={"size": 3, "color": "#94a3b8"},
                hovertemplate=(
                    f"<b>{esc(route_id)} (rejected)</b><br>"
                    f"Failed: {esc(checks)}<extra></extra>"
                ),
            )
            rejected_trace.meta = {"rejected_id": route_id}
            fig.add_trace(rejected_trace)

    axis_style = {
        "backgroundcolor": "#f8fafc",
        "gridcolor": "#e2e8f0",
        "zerolinecolor": "#cbd5e1",
        "showbackground": True,
    }
    fig.update_layout(
        template="plotly_white",
        autosize=True,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        margin={"l": 0, "r": 0, "t": 50, "b": 0, "pad": 0},
        height=680,
        title={
            "text": title,
            "x": 0.008,
            "xanchor": "left",
            "y": 0.975,
            "yanchor": "top",
            "font": {"size": 15, "color": "#0f172a"},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.0,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(255,255,255,0.86)",
            "borderwidth": 0,
            "font": {"size": 11},
        },
        scene={
            "domain": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
            "xaxis": {"title": "X (m)", "range": [lower[0], upper[0]], **axis_style},
            "yaxis": {"title": "Y (m)", "range": [lower[1], upper[1]], **axis_style},
            "zaxis": {"title": "Z (m)", "range": [lower[2], upper[2]], **axis_style},
            "aspectmode": "data",
            "camera": {
                "eye": {"x": 1.28, "y": 1.28, "z": 0.95},
                "center": {"x": 0.0, "y": 0.0, "z": 0.0},
                "up": {"x": 0.0, "y": 0.0, "z": 1.0},
            },
            "dragmode": "orbit",
        },
        hovermode="closest",
    )
    return fig


# ---------------------------------------------------------------------------
# Route comparison table / charts / export helpers
# ---------------------------------------------------------------------------


def comparison_dataframe(result):
    rows = []
    if not isinstance(result, dict):
        return pd.DataFrame(
            columns=[
                "Route ID",
                "Route Length (m)",
                "Minimum Clearance (m)",
                "Waypoints",
                "Validation Status",
                "Rank",
                "Recommended",
            ]
        )
    recommended = result.get("recommended_route_id")
    for route in result.get("routes") or []:
        validation = route.get("validation") or {}
        route_id = route.get("id", "—")
        rows.append(
            {
                "Route ID": route_id,
                "Route Length (m)": round(float(route.get("length_m", 0.0)), 3),
                "Minimum Clearance (m)": round(
                    float(route.get("min_clearance_m", 0.0)), 3
                ),
                "Waypoints": len(route.get("waypoints") or []),
                "Validation Status": validation.get("status", "unknown"),
                "Rank": route.get("rank"),
                "Recommended": route_id == recommended,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "Route ID",
            "Route Length (m)",
            "Minimum Clearance (m)",
            "Waypoints",
            "Validation Status",
            "Rank",
            "Recommended",
        ],
    )


def comparison_display_dataframe(result):
    df = comparison_dataframe(result)
    display = df.copy()
    display["Recommended"] = display["Recommended"].map({True: "★ Yes", False: ""})
    return display


def highlight_recommended_row(row):
    is_recommended = row.get("Recommended") in (True, "★ Yes", "Yes")
    if is_recommended:
        return ["background-color: rgba(245, 158, 11, 0.22); font-weight: 650;"] * len(row)
    return [""] * len(row)


def build_comparison_charts(result):
    routes = result.get("routes") if isinstance(result, dict) else None
    if not routes:
        return None, None
    recommended = result.get("recommended_route_id")
    labels = []
    lengths = []
    clearances = []
    length_colors = []
    clearance_colors = []
    for idx, route in enumerate(routes):
        route_id = str(route.get("id", f"R{idx + 1}"))
        is_recommended = route_id == recommended
        labels.append(f"{route_id} ★" if is_recommended else route_id)
        lengths.append(float(route.get("length_m", 0.0)))
        clearances.append(float(route.get("min_clearance_m", 0.0)))
        length_colors.append("#f59e0b" if is_recommended else "#60a5fa")
        clearance_colors.append("#f59e0b" if is_recommended else "#a78bfa")

    length_fig = go.Figure(
        go.Bar(
            x=labels,
            y=lengths,
            marker_color=length_colors,
            marker_line_color="#ffffff",
            marker_line_width=1,
            text=[f"{value:.3f} m" for value in lengths],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>Length: %{y:.3f} m<extra></extra>",
        )
    )
    max_length = max(lengths) if lengths else 1.0
    length_fig.update_layout(
        title={"text": "Route Lengths", "x": 0.02, "font": {"size": 15}},
        template="plotly_white",
        height=350,
        margin={"l": 45, "r": 20, "t": 62, "b": 42},
        xaxis_title="Route",
        yaxis_title="Length (m)",
        yaxis={"range": [0, max_length * 1.22 if max_length > 0 else 1]},
        showlegend=False,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )

    clearance_fig = go.Figure(
        go.Bar(
            x=labels,
            y=clearances,
            marker_color=clearance_colors,
            marker_line_color="#ffffff",
            marker_line_width=1,
            text=[f"{value:.3f} m" for value in clearances],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>Min clearance: %{y:.3f} m<extra></extra>",
        )
    )
    max_clearance = max(clearances) if clearances else 1.0
    clearance_fig.update_layout(
        title={"text": "Minimum Clearances", "x": 0.02, "font": {"size": 15}},
        template="plotly_white",
        height=350,
        margin={"l": 45, "r": 20, "t": 62, "b": 42},
        xaxis_title="Route",
        yaxis_title="Minimum clearance (m)",
        yaxis={"range": [0, max(max_clearance * 1.25, 0.2)]},
        showlegend=False,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    constraints = result.get("constraints_applied") if isinstance(result, dict) else None
    if isinstance(constraints, dict):
        try:
            required = float(constraints.get("clearance"))
            clearance_fig.add_hline(
                y=required,
                line_dash="dot",
                line_color="#ef4444",
                line_width=1.5,
                annotation_text=f"Required clearance {required:.3f} m",
                annotation_position="top left",
                annotation_font_color="#b91c1c",
                annotation_font_size=11,
            )
        except (TypeError, ValueError):
            pass
    return length_fig, clearance_fig


# ---------------------------------------------------------------------------
# Shared UI renderers
# ---------------------------------------------------------------------------


def render_hero():
    st.markdown(
        """
        <div class="vv-hero">
          <div class="vv-hero-eyebrow">AUTONOMOUS DRONE ROUTE PLANNING</div>
          <h1>VAVETEK 3D Navigation AI</h1>
          <p>Autonomous Drone Route Planning and Validation</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title, subtitle=None):
    st.markdown(f'<div class="vv-section-title">{esc(title)}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="vv-section-sub">{esc(subtitle)}</div>', unsafe_allow_html=True)


def safe_validate_result(result):
    try:
        return validate_result(result, schema_path=SCHEMA_PATH)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return [f"Schema validation could not run: {exc}"]


def waypoint_dataframe(waypoints):
    rows = []
    for index, point in enumerate(waypoints or []):
        try:
            x, y, z = (float(point[0]), float(point[1]), float(point[2]))
        except (TypeError, ValueError, IndexError):
            continue
        rows.append(
            {
                "Waypoint": index + 1,
                "X (m)": round(x, 6),
                "Y (m)": round(y, 6),
                "Z (m)": round(z, 6),
            }
        )
    return pd.DataFrame(rows, columns=["Waypoint", "X (m)", "Y (m)", "Z (m)"])


def render_validation_checks(validation):
    checks = (validation or {}).get("checks") or {}
    badges = []
    for key, label in CHECK_LABELS.items():
        passed = bool(checks.get(key, False))
        css = "vv-check vv-check-ok" if passed else "vv-check vv-check-fail"
        mark = "✓" if passed else "✕"
        badges.append(f'<span class="{css}">{mark} {esc(label)}</span>')
    st.markdown(
        '<div class="vv-check-row">' + "".join(badges) + "</div>",
        unsafe_allow_html=True,
    )


def render_result_banner(result):
    status = str(result.get("status") or "unknown")
    preference = result.get("preference")
    preference_text = PREFERENCE_LABELS.get(preference, preference or "—")
    recommended = result.get("recommended_route_id")
    rec_html = f" · Recommended: {esc(recommended)}" if recommended else ""
    explanation = result.get("explanation") or "No explanation was provided."
    banner_class = f"vv-banner-{status}" if status in STATUS_LABELS else ""
    st.markdown(
        f"""
        <div class="vv-result-banner {banner_class}">
          <div class="vv-banner-head">
            {status_pill(status)}
            <span>Scene {esc(result.get("scene_id", "—"))}</span>
            <span>·</span>
            <span>{esc(preference_text)}</span>
            <span>{rec_html}</span>
          </div>
          <div>{esc(explanation)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result_metrics(result):
    status = str(result.get("status") or "unknown")
    accent_map = {
        "ok": "green",
        "partial": "amber",
        "infeasible": "red",
        "not_found": "slate",
        "error": "red",
    }
    cards = [
        {
            "label": "Status",
            "value": status_pill(status),
            "value_is_html": True,
            "accent": accent_map.get(status, "blue"),
            "sub": "Deterministic planner result",
        },
        {
            "label": "Recommended route",
            "value": result.get("recommended_route_id") or "—",
            "accent": "amber",
            "sub": "Rank-1 valid route",
        },
        {
            "label": "Attempts",
            "value": f"{result.get('attempts', '—')} / {result.get('max_attempts', '—')}",
            "accent": "purple",
            "sub": "Generator calls used",
        },
        {
            "label": "Valid routes",
            "value": len(result.get("routes") or []),
            "accent": "green",
            "sub": "Validated and distinct",
        },
        {
            "label": "Rejected candidates",
            "value": len(result.get("rejected_routes") or []),
            "accent": "red",
            "sub": "Failed validation checks",
        },
    ]
    render_metric_grid(cards, 5)


def render_shortfall_details(result, scene):
    status = result.get("status")
    shortfall = result.get("shortfall") or {}
    code = shortfall.get("code", "—")
    kind = shortfall.get("kind", "—")
    reason = shortfall.get("reason") or result.get("explanation") or "No reason supplied."
    if status == "infeasible":
        st.error("Infeasible — the deterministic planner proved that no valid route exists.")
        render_metric_grid(
            [
                {
                    "label": "Status",
                    "value": status_pill("infeasible"),
                    "value_is_html": True,
                    "accent": "red",
                    "sub": "Proven shortfall",
                },
                {
                    "label": "Shortfall code",
                    "value": code,
                    "accent": "red",
                    "sub": "From agent/planner output",
                    "small": True,
                },
                {
                    "label": "Proof kind",
                    "value": kind,
                    "accent": "slate",
                    "sub": "Deterministic infeasibility proof",
                },
            ],
            3,
        )
        st.markdown("**Why no valid route exists**")
        st.write(reason)

        barrier = None
        if isinstance(scene, dict):
            try:
                barrier = find_separating_barrier(scene)
            except (ValueError, TypeError, KeyError):
                barrier = None
        obstacle_ids = []
        if isinstance(barrier, dict):
            obstacle_ids = [str(item) for item in (barrier.get("obstacle_ids") or [])]
        scene_obstacles = (scene or {}).get("obstacles") or [] if isinstance(scene, dict) else []
        responsible = [
            obstacle for obstacle in scene_obstacles
            if str(obstacle.get("id")) in obstacle_ids
        ]

        st.markdown("**Obstacle responsible**")
        if isinstance(barrier, dict):
            try:
                axis = "xyz"[int(barrier.get("axis", 0))]
                plane = float(barrier.get("plane", 0.0))
                cross_section = f" at **{axis} = {plane:.3f} m**"
            except (IndexError, TypeError, ValueError):
                cross_section = ""
            ids_text = ", ".join(obstacle_ids) if obstacle_ids else "unknown"
            st.markdown(
                f"Obstacle(s) **{esc(ids_text)}** span the full allowed cross-section"
                f"{cross_section} between the start and goal, so no continuous route can pass."
            )
        if responsible:
            rows = []
            for obstacle in responsible:
                try:
                    box_min = [float(v) for v in obstacle.get("min", [])]
                    box_max = [float(v) for v in obstacle.get("max", [])]
                except (TypeError, ValueError):
                    box_min, box_max = [], []
                rows.append(
                    {
                        "Obstacle ID": obstacle.get("id", "—"),
                        "Min corner (x, y, z)": ", ".join(fmt_compact(v) for v in box_min),
                        "Max corner (x, y, z)": ", ".join(fmt_compact(v) for v in box_max),
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        elif not isinstance(barrier, dict):
            st.write(
                "The planner's shortfall explanation identifies the blocking condition above."
            )
        st.info("No route is displayed or fabricated for an infeasible scene.")
    elif status in ("partial", "not_found"):
        label = "Partial result" if status == "partial" else "No valid route found"
        st.warning(f"{label}: {reason}")
        st.caption(f"Shortfall code: {code} · kind: {kind}")


def route_visibility_controls(result, key_prefix):
    routes = result.get("routes") or []
    if not routes:
        return [], True, True
    st.markdown(
        '<div class="vv-control-label">Visualization layers — show or hide individual routes</div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(len(routes) + 2)
    visible = []
    recommended = result.get("recommended_route_id")
    for col, route in zip(cols[: len(routes)], routes, strict=False):
        route_id = str(route.get("id", "?"))
        label = f"{route_id} ★ recommended" if route_id == recommended else route_id
        with col:
            checked = st.checkbox(
                label,
                value=True,
                key=f"{key_prefix}_show_route_{route_id}",
            )
        if checked:
            visible.append(route_id)
    with cols[len(routes)]:
        show_waypoints = st.checkbox(
            "Waypoints",
            value=True,
            key=f"{key_prefix}_show_waypoints",
        )
    with cols[len(routes) + 1]:
        show_rejected = st.checkbox(
            "Rejected candidates",
            value=bool(result.get("rejected_routes")),
            key=f"{key_prefix}_show_rejected",
        )
    return visible, show_waypoints, show_rejected


def render_route_3d(result, scene, key_prefix, allow_controls=True, title=None):
    if not isinstance(scene, dict):
        st.info(
            "3D visualization is unavailable for this result because its scene geometry "
            "could not be resolved."
        )
        return
    visible_ids = None
    show_waypoints = True
    show_rejected = True
    if allow_controls and isinstance(result, dict) and result.get("routes"):
        visible_ids, show_waypoints, show_rejected = route_visibility_controls(
            result, key_prefix
        )
    try:
        fig = build_scene_figure(
            scene,
            result if isinstance(result, dict) else None,
            visible_route_ids=visible_ids,
            show_waypoints=show_waypoints,
            show_rejected=show_rejected,
            title=title,
        )
    except (ValueError, TypeError, KeyError) as exc:
        st.error(f"Could not build the 3D visualization: {exc}")
        return
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        key=f"{key_prefix}_plotly",
        config={"displaylogo": False, "responsive": True, "scrollZoom": True},
    )


def render_recommended_route(result):
    st.markdown("### Recommended Route")
    recommended_id = result.get("recommended_route_id")
    route = None
    for candidate in result.get("routes") or []:
        if candidate.get("id") == recommended_id:
            route = candidate
            break
    if route is None:
        st.info("No valid route was recommended for this result.")
        return
    render_metric_grid(
        [
            {
                "label": "Route ID",
                "value": route.get("id", "—"),
                "accent": "amber",
                "sub": f"Rank {route.get('rank', '—')}",
            },
            {
                "label": "Route length",
                "value": f"{fmt_number(route.get('length_m'))} m",
                "accent": "blue",
                "sub": "Total path length",
            },
            {
                "label": "Minimum clearance",
                "value": f"{fmt_number(route.get('min_clearance_m'))} m",
                "accent": "purple",
                "sub": "Across all segments",
            },
            {
                "label": "Waypoints",
                "value": len(route.get("waypoints") or []),
                "accent": "green",
                "sub": "Start to goal inclusive",
            },
        ],
        4,
    )
    render_validation_checks(route.get("validation"))
    st.dataframe(
        waypoint_dataframe(route.get("waypoints") or []),
        hide_index=True,
        width="stretch",
    )


def render_all_routes(result):
    st.markdown("### All Generated Routes")
    routes = result.get("routes") or []
    if not routes:
        st.info("No valid routes were generated for this result.")
        return
    recommended = result.get("recommended_route_id")
    for route in routes:
        route_id = route.get("id", "—")
        is_recommended = route_id == recommended
        prefix = "★ Recommended · " if is_recommended else ""
        label = (
            f"{prefix}{route_id} · Rank {route.get('rank', '—')} · "
            f"{fmt_number(route.get('length_m'))} m · "
            f"clearance {fmt_number(route.get('min_clearance_m'))} m"
        )
        with st.expander(label, expanded=is_recommended):
            render_metric_grid(
                [
                    {
                        "label": "Rank",
                        "value": route.get("rank", "—"),
                        "accent": "amber" if is_recommended else "slate",
                        "sub": "Preference ranking",
                    },
                    {
                        "label": "Route length",
                        "value": f"{fmt_number(route.get('length_m'))} m",
                        "accent": "blue",
                        "sub": "Total length",
                    },
                    {
                        "label": "Min clearance",
                        "value": f"{fmt_number(route.get('min_clearance_m'))} m",
                        "accent": "purple",
                        "sub": "Minimum to any obstacle",
                    },
                    {
                        "label": "Waypoints",
                        "value": len(route.get("waypoints") or []),
                        "accent": "green",
                        "sub": "Including start and goal",
                    },
                ],
                4,
            )
            render_validation_checks(route.get("validation"))
            st.dataframe(
                waypoint_dataframe(route.get("waypoints") or []),
                hide_index=True,
                width="stretch",
            )


def render_rejected_routes(result):
    st.markdown("### Rejected Routes & Validation Failures")
    rejected = result.get("rejected_routes") or []
    if not rejected:
        st.info("No rejected candidate routes were recorded for this result.")
        return
    rows = []
    for item in rejected:
        checks = item.get("failed_checks") or []
        why = " ".join(
            CHECK_EXPLANATIONS.get(check, f"Failed check: {check}") for check in checks
        )
        rows.append(
            {
                "ID": item.get("id", "—"),
                "Waypoints": len(item.get("waypoints") or []),
                "Failed checks": ", ".join(checks) or "—",
                "Why rejected": why or "Failed deterministic validation.",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Rejected candidates are recorded by the deterministic validator and are "
        "never included in valid routes or the recommendation."
    )
    for item in rejected:
        route_id = item.get("id", "—")
        checks = item.get("failed_checks") or []
        why = " ".join(
            CHECK_EXPLANATIONS.get(check, f"Failed check: {check}") for check in checks
        )
        with st.expander(f"{route_id} · failed: {', '.join(checks) or 'validation'}"):
            st.write(why or "Failed deterministic validation.")
            st.dataframe(
                waypoint_dataframe(item.get("waypoints") or []),
                hide_index=True,
                width="stretch",
            )


def result_json_text(result):
    return json.dumps(result, indent=2, ensure_ascii=False) + "\n"


def render_output_management(result, result_path, key_prefix):
    section_heading("Output Management", "Schema-validated result JSON and comparison exports.")
    json_text = result_json_text(result)
    path_obj = Path(result_path) if result_path else None
    default_name = (
        path_obj.name
        if path_obj
        else f"vavetek_result_{result.get('scene_id', 'unknown')}.json"
    )
    df = comparison_dataframe(result)
    cols = st.columns(3)
    with cols[0]:
        st.download_button(
            "Download result JSON",
            data=json_text.encode("utf-8"),
            file_name=default_name,
            mime="application/json",
            key=f"{key_prefix}_download_json",
            width="stretch",
        )
    with cols[1]:
        if not df.empty:
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export route comparison (CSV)",
                data=csv_bytes,
                file_name=default_name.replace(".json", "_comparison.csv"),
                mime="text/csv",
                key=f"{key_prefix}_download_csv",
                width="stretch",
            )
        else:
            st.caption("CSV export is unavailable because this result has no valid routes.")
    with cols[2]:
        errors = safe_validate_result(result)
        if errors:
            st.error(f"Schema validation: {len(errors)} issue(s)")
        else:
            st.success("Result schema v1.0 valid")
    with st.expander("View generated JSON", expanded=False):
        st.code(json_text, language="json")
        if path_obj:
            st.caption(f"Result file: `{display_path(path_obj)}`")
            if not path_obj.exists():
                st.caption(
                    "This result is held in the current session and was not written to disk."
                )


def render_previous_results_panel(key_prefix, allow_load=True, heading=None):
    if heading:
        st.markdown(f"#### {esc(heading)}")
    records = iter_result_records()
    if not records:
        st.info("No previous result files were found in the results directory.")
        return None
    labels = []
    path_map = {}
    for path, data in records:
        label = (
            f"{display_path(path)} · Scene {data.get('scene_id', '?')} · "
            f"{str(data.get('status', '?')).upper()} · "
            f"{len(data.get('routes') or [])} route(s)"
        )
        labels.append(label)
        path_map[label] = path
    chosen = st.selectbox(
        "Previous result file",
        labels,
        key=f"{key_prefix}_previous_file",
    )
    path = path_map[chosen]
    loaded = load_result_with_scene(path)
    if not loaded:
        st.error("Could not load the selected result file.")
        return None
    result, scene, meta = loaded
    render_metric_grid(
        [
            {
                "label": "Scene",
                "value": f"Scene {result.get('scene_id', '—')}",
                "accent": "blue",
                "sub": PREFERENCE_LABELS.get(result.get("preference"), "—"),
            },
            {
                "label": "Status",
                "value": status_pill(result.get("status")),
                "value_is_html": True,
                "accent": "green" if result.get("status") == "ok" else "slate",
                "sub": f"{result.get('attempts', '—')} attempt(s)",
            },
            {
                "label": "Valid routes",
                "value": len(result.get("routes") or []),
                "accent": "green",
                "sub": "Validated routes in file",
            },
            {
                "label": "Rejected",
                "value": len(result.get("rejected_routes") or []),
                "accent": "red",
                "sub": "Rejected candidates recorded",
            },
            {
                "label": "Recommended",
                "value": result.get("recommended_route_id") or "—",
                "accent": "amber",
                "sub": "Rank-1 route",
            },
        ],
        5,
    )
    st.caption(f"Request recorded in file: {result.get('request', '—')}")
    json_text = result_json_text(result)
    df = comparison_dataframe(result)
    cols = st.columns(3)
    with cols[0]:
        st.download_button(
            "Download selected JSON",
            data=json_text.encode("utf-8"),
            file_name=path.name,
            mime="application/json",
            key=f"{key_prefix}_previous_download_json",
            width="stretch",
        )
    with cols[1]:
        if not df.empty:
            st.download_button(
                "Export selected comparison (CSV)",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name=f"{path.stem}_comparison.csv",
                mime="text/csv",
                key=f"{key_prefix}_previous_download_csv",
                width="stretch",
            )
        else:
            st.caption("No valid routes to export as CSV for this result.")
    with cols[2]:
        if allow_load and st.button(
            "Load as active result",
            key=f"{key_prefix}_load_previous",
            width="stretch",
        ):
            set_active_result(result, scene, path, meta)
            st.rerun()
    with st.expander("Preview selected result JSON", expanded=False):
        st.code(json_text, language="json")
    return result, scene, path


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


def case_card_html(case_key, scene, latest_data):
    title = CASE_TITLES.get(case_key, "")
    description = CASE_DESCRIPTIONS.get(case_key, "")
    if not isinstance(scene, dict):
        return (
            '<div class="vv-case-card">'
            f'<div class="vv-case-head"><span class="vv-case-badge">CASE {esc(case_key)}</span></div>'
            '<div class="vv-case-desc">Scene file could not be loaded.</div>'
            "</div>"
        )
    latest_pill = (
        status_pill(latest_data.get("status"))
        if isinstance(latest_data, dict)
        else '<span class="vv-pill vv-pill-neutral">Not run yet</span>'
    )
    obstacles = ", ".join(
        str(obstacle.get("id", "?")) for obstacle in (scene.get("obstacles") or [])
    ) or "none"
    barrier = None
    try:
        barrier = find_separating_barrier(scene)
    except (ValueError, TypeError, KeyError):
        barrier = None
    barrier_html = ""
    if isinstance(barrier, dict):
        barrier_ids = ", ".join(str(item) for item in (barrier.get("obstacle_ids") or []))
        barrier_html = (
            f'<div class="vv-case-note">Barrier proof: {esc(barrier_ids)} spans the '
            "full cross-section</div>"
        )
    max_altitude = fmt_compact(scene.get("max_altitude"))
    max_distance = fmt_compact(scene.get("max_distance"))
    clearance = fmt_compact(scene.get("clearance"))
    preference = str(scene.get("preference", "—"))
    return (
        '<div class="vv-case-card">'
        '<div class="vv-case-head">'
        f'<span class="vv-case-badge">CASE {esc(case_key)}</span>{latest_pill}'
        "</div>"
        f'<div class="vv-case-title">{esc(title)}</div>'
        f'<div class="vv-case-desc">{esc(description)}</div>'
        '<div class="vv-case-rows">'
        f"<div><span>Obstacles</span><strong>{esc(obstacles)}</strong></div>"
        f"<div><span>Max altitude</span><strong>{esc(max_altitude)} m</strong></div>"
        f"<div><span>Max distance</span><strong>{esc(max_distance)} m</strong></div>"
        f"<div><span>Clearance</span><strong>{esc(clearance)} m</strong></div>"
        f"<div><span>Preference</span><strong>{esc(preference)}</strong></div>"
        "</div>"
        f"{barrier_html}"
        "</div>"
    )


def render_dashboard():
    records = iter_result_records()
    valid_total = 0
    rejected_total = 0
    ok_runs = 0
    for _path, data in records:
        valid_total += len(data.get("routes") or [])
        rejected_total += len(data.get("rejected_routes") or [])
        if data.get("status") == "ok":
            ok_runs += 1
    total_generated = valid_total + rejected_total

    active_result = st.session_state.get("active_result")
    active_scene = st.session_state.get("active_scene")
    if not isinstance(active_result, dict):
        active_result = None
    if active_result is not None and not isinstance(active_scene, dict):
        active_scene = infer_scene_for_result(
            active_result,
            result_meta_for_path(st.session_state.get("active_result_path")),
        )

    if active_result is not None:
        scene_value = f"Scene {active_result.get('scene_id', '—')}"
        scene_sub = CASE_TITLES.get(
            str(active_result.get("scene_id", "")), "Active planning scene"
        )
        preference = active_result.get("preference") or (
            active_scene.get("preference") if isinstance(active_scene, dict) else None
        )
        preference_value = PREFERENCE_LABELS.get(preference, preference or "—")
        preference_sub = "Ranking objective from result JSON"
        last_status = active_result.get("status")
        last_status_html = status_pill(last_status)
        active_meta = result_meta_for_path(st.session_state.get("active_result_path"))
        last_status_sub = format_timestamp(
            active_meta.get("timestamp") if isinstance(active_meta, dict) else None
        )
    else:
        scene_value = "—"
        scene_sub = "Run the planner or load a previous result"
        preference_value = "—"
        preference_sub = "No active result"
        last_status_html = '<span class="vv-pill vv-pill-neutral">No run yet</span>'
        last_status_sub = "Waiting for a planning run"

    section_heading(
        "Mission Dashboard",
        "Overview of planning outcomes, route validation and the active scene.",
    )
    render_metric_grid(
        [
            {
                "label": "Total routes generated",
                "value": total_generated,
                "sub": f"{len(records)} result file(s) · valid + rejected candidates",
                "accent": "blue",
            },
            {
                "label": "Valid routes",
                "value": valid_total,
                "sub": f"{ok_runs} complete OK result(s)",
                "accent": "green",
            },
            {
                "label": "Rejected routes",
                "value": rejected_total,
                "sub": "Candidates rejected by deterministic validation",
                "accent": "red",
            },
        ],
        3,
    )
    render_metric_grid(
        [
            {
                "label": "Current scene",
                "value": scene_value,
                "sub": scene_sub,
                "accent": "purple",
            },
            {
                "label": "Current planning preference",
                "value": preference_value,
                "sub": preference_sub,
                "accent": "amber",
                "small": True,
            },
            {
                "label": "Last planning status",
                "value": last_status_html,
                "value_is_html": True,
                "sub": last_status_sub,
                "accent": "slate",
            },
        ],
        3,
    )

    if active_result is not None:
        render_result_banner(active_result)
        recommended_route = None
        for route in active_result.get("routes") or []:
            if route.get("id") == active_result.get("recommended_route_id"):
                recommended_route = route
                break
        if recommended_route is not None:
            render_metric_grid(
                [
                    {
                        "label": f"Recommended route · {recommended_route.get('id')}",
                        "value": f"{fmt_number(recommended_route.get('length_m'))} m",
                        "sub": "Route length",
                        "accent": "amber",
                    },
                    {
                        "label": "Minimum clearance",
                        "value": f"{fmt_number(recommended_route.get('min_clearance_m'))} m",
                        "sub": "Across all segments",
                        "accent": "purple",
                    },
                    {
                        "label": "Waypoints",
                        "value": len(recommended_route.get("waypoints") or []),
                        "sub": "Including start and goal",
                        "accent": "green",
                    },
                ],
                3,
            )
    else:
        st.info(
            "No active planning result yet. Open **Route Planner** to run the existing "
            "VAVETEK agent and deterministic planner, or load a previous result file "
            "from **Session History**."
        )

    section_heading(
        "Case Overview",
        "Supplied scenes A, B and C loaded directly from datasets/*.json.",
    )
    case_cols = st.columns(3)
    for col, case_key in zip(case_cols, CASE_KEYS, strict=False):
        scene, error = safe_load_case(case_key)
        latest = latest_result_for_scene(case_key)
        latest_data = latest[1] if latest else None
        with col:
            if error:
                st.error(f"Case {case_key}: {error}")
            else:
                st.markdown(
                    case_card_html(case_key, scene, latest_data),
                    unsafe_allow_html=True,
                )

    st.markdown("")
    with st.container(border=True):
        st.markdown("**Deterministic planning pipeline**")
        st.markdown(
            """
            <div class="vv-pipeline">
              <span class="vv-pipeline-step">1 · Natural-language request</span>
              <span class="vv-pipeline-arrow">→</span>
              <span class="vv-pipeline-step">2 · NavigationAgent tool calls</span>
              <span class="vv-pipeline-arrow">→</span>
              <span class="vv-pipeline-step">3 · Route generator</span>
              <span class="vv-pipeline-arrow">→</span>
              <span class="vv-pipeline-step">4 · Segment validator</span>
              <span class="vv-pipeline-arrow">→</span>
              <span class="vv-pipeline-step">5 · Distinctness + ranker</span>
              <span class="vv-pipeline-arrow">→</span>
              <span class="vv-pipeline-step">6 · Schema-validated JSON</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    history = load_ui_history()
    if history:
        st.markdown("### Recent UI Planning Runs")
        rows = []
        for entry in history[:6]:
            rows.append(
                {
                    "Time (UTC)": format_timestamp(entry.get("timestamp")),
                    "Case": entry.get("case_key", "—"),
                    "Preference": PREFERENCE_LABELS.get(
                        entry.get("preference"), entry.get("preference", "—")
                    ),
                    "Status": entry.get("status", "—"),
                    "Routes": entry.get("routes_count", 0),
                    "Rejected": entry.get("rejected_count", 0),
                    "Attempts": entry.get("attempts", "—"),
                    "Recommended": entry.get("recommended_route_id") or "—",
                    "Request": entry.get("request", ""),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_error_box(result):
    error = result.get("error") or {}
    st.error(
        f"Planning error — {error.get('code', 'ERROR')}: "
        f"{error.get('message') or result.get('explanation') or 'Unknown error'}"
    )


def render_route_planner():
    section_heading(
        "Route Planner",
        "Configure a mission, then run the existing VAVETEK agent and deterministic planner.",
    )
    with st.container(border=True):
        col_case, col_pref = st.columns([1.25, 1])
        with col_case:
            case_key = st.selectbox(
                "Scene / Case",
                CASE_KEYS,
                format_func=lambda key: f"Case {key} — {CASE_TITLES.get(key, '')}",
                key="planner_case",
            )
        with col_pref:
            preference = st.selectbox(
                "Planning preference",
                ["shortest", "clearance"],
                format_func=lambda key: PREFERENCE_LABELS.get(key, key),
                key="planner_preference",
            )
        instruction = st.text_area(
            "Natural-language instruction",
            key="planner_instruction",
            height=100,
            placeholder=(
                "e.g. Find three distinct valid routes and recommend the best one."
            ),
        )
        st.caption(
            "Leave the instruction blank to use the default planning request for the "
            "selected case and preference. The selected preference is applied to the "
            "request; the agent can also apply explicit constraint changes in your "
            "instruction through its existing tools."
        )
        clicked = st.button(
            "Generate Routes",
            type="primary",
            key="generate_routes_btn",
            width="stretch",
        )

    if clicked:
        with st.spinner("Running the VAVETEK agent and deterministic planner..."):
            try:
                _result, _scene, _out_path, warning, _events = run_planning(
                    case_key, instruction, preference
                )
            except Exception as exc:  # noqa: BLE001 - UI boundary: surface errors without crashing
                st.error(f"Planning failed: {exc}")
            else:
                if warning:
                    st.warning(warning)

    active_result = st.session_state.get("active_result")
    active_scene = st.session_state.get("active_scene")
    active_path = st.session_state.get("active_result_path")
    active_warning = st.session_state.get("active_warning")
    if not isinstance(active_result, dict):
        st.info("No planning result yet. Configure a mission above and click **Generate Routes**.")
        with st.expander("Open a previous result file", expanded=False):
            render_previous_results_panel(
                "planner_previous", allow_load=True, heading="Previous Result Files"
            )
        return

    if not isinstance(active_scene, dict):
        active_scene = infer_scene_for_result(
            active_result, result_meta_for_path(active_path)
        )
        if isinstance(active_scene, dict):
            st.session_state["active_scene"] = active_scene
    if active_warning:
        st.warning(active_warning)

    selected_case = st.session_state.get("planner_case", case_key)
    if str(active_result.get("scene_id", "")) != str(selected_case):
        st.caption(
            f"Form selection is Case {selected_case}; showing the latest planning "
            f"result for Scene {active_result.get('scene_id', '—')}. Click **Generate "
            "Routes** to plan the selected case."
        )

    section_heading("Planning Result")
    render_result_banner(active_result)
    render_result_metrics(active_result)

    status = active_result.get("status")
    if status == "error":
        render_error_box(active_result)
    elif status in ("infeasible", "partial", "not_found"):
        render_shortfall_details(active_result, active_scene)

    if status in ("ok", "partial") and active_result.get("routes"):
        render_recommended_route(active_result)

    if status in ("infeasible", "partial", "not_found") and not active_result.get("routes"):
        st.info("No valid routes exist in this result, so no route table or route layer is shown.")

    render_all_routes(active_result)
    render_rejected_routes(active_result)

    section_heading(
        "Interactive 3D Visualization",
        "Scene geometry from the loaded scene JSON and route paths from the generated result JSON.",
    )
    render_route_3d(active_result, active_scene, key_prefix="planner", allow_controls=True)
    if status == "infeasible":
        st.caption(
            "Infeasible scene: only the scene, obstacles, start and goal are rendered. "
            "No route is fabricated or drawn."
        )
    else:
        st.caption(
            "Use the route checkboxes to show or hide individual routes. The recommended "
            "route is highlighted in amber with a thicker line. Use mouse drag to orbit "
            "and scroll to zoom."
        )

    active_request = st.session_state.get("active_request")
    active_events = st.session_state.get("active_events") or []
    if active_request or active_events:
        with st.expander("Agent execution details", expanded=False):
            if active_request:
                st.markdown(f"**Request sent to agent:** {active_request}")
            st.markdown(
                f"**Provider:** {st.session_state.get('active_provider') or 'configured provider'}"
            )
            if active_events:
                event_counts = {}
                for event in active_events:
                    if isinstance(event, dict):
                        name = str(event.get("event", "event"))
                        event_counts[name] = event_counts.get(name, 0) + 1
                st.markdown(
                    "**Logged events:** "
                    + ", ".join(f"{name} × {count}" for name, count in event_counts.items())
                )
            else:
                st.caption("Event trace is available for runs executed in this session.")

    render_output_management(active_result, active_path, key_prefix="planner")

    with st.expander("Open a previous result file", expanded=False):
        render_previous_results_panel(
            "planner_previous", allow_load=True, heading="Previous Result Files"
        )


def render_scene_explorer():
    section_heading(
        "Scene Explorer",
        "Inspect scene constraints, obstacle cuboids and 3D geometry from the real scene JSON.",
    )
    active_result = st.session_state.get("active_result")
    active_scene = st.session_state.get("active_scene")
    if not isinstance(active_scene, dict) and isinstance(active_result, dict):
        active_scene = infer_scene_for_result(
            active_result,
            result_meta_for_path(st.session_state.get("active_result_path")),
        )
        if isinstance(active_scene, dict):
            st.session_state["active_scene"] = active_scene

    options = []
    if isinstance(active_scene, dict):
        options.append(f"Active scene — Scene {active_scene.get('id', '?')}")
    options.extend(f"Case {key} — {CASE_TITLES.get(key, '')}" for key in CASE_KEYS)
    source = st.selectbox("Scene source", options, key="explorer_source")

    result_for_scene = None
    if source.startswith("Active scene") and isinstance(active_scene, dict):
        scene = active_scene
        result_for_scene = active_result if isinstance(active_result, dict) else None
    else:
        case_key = source.split("—")[0].replace("Case", "").strip()
        scene, error = safe_load_case(case_key)
        if error or not isinstance(scene, dict):
            st.error(f"Could not load Case {case_key}: {error or 'unknown error'}")
            return
        if (
            isinstance(active_result, dict)
            and str(active_result.get("scene_id")) == str(scene.get("id"))
        ):
            overlay = st.checkbox(
                f"Overlay active result routes (Scene {scene.get('id')})",
                value=True,
                key="explorer_overlay_active",
            )
            if overlay:
                result_for_scene = active_result

    bounds = scene.get("bounds") or {}
    lower = bounds.get("min", ["—", "—", "—"])
    upper = bounds.get("max", ["—", "—", "—"])
    bounds_text = (
        f"({', '.join(fmt_compact(v) for v in lower)}) → "
        f"({', '.join(fmt_compact(v) for v in upper)})"
    )
    render_metric_grid(
        [
            {
                "label": "Scene",
                "value": f"Scene {scene.get('id', '—')}",
                "sub": CASE_TITLES.get(str(scene.get("id", "")), "Loaded scene"),
                "accent": "blue",
            },
            {
                "label": "Obstacles",
                "value": len(scene.get("obstacles") or []),
                "sub": ", ".join(
                    str(obstacle.get("id", "?")) for obstacle in scene.get("obstacles") or []
                )
                or "No obstacles",
                "accent": "red",
            },
            {
                "label": "Preference",
                "value": PREFERENCE_LABELS.get(scene.get("preference"), scene.get("preference", "—")),
                "sub": "Scene planning preference",
                "accent": "amber",
                "small": True,
            },
            {
                "label": "Max altitude",
                "value": f"{fmt_compact(scene.get('max_altitude'))} m",
                "sub": "Altitude cap",
                "accent": "purple",
            },
            {
                "label": "Max distance",
                "value": f"{fmt_compact(scene.get('max_distance'))} m",
                "sub": "Route length limit",
                "accent": "green",
            },
            {
                "label": "Required clearance",
                "value": f"{fmt_compact(scene.get('clearance'))} m",
                "sub": "Minimum obstacle clearance",
                "accent": "slate",
            },
        ],
        3,
    )
    st.caption(
        f"Bounds: {bounds_text} · Start: {scene.get('start')} · Goal: {scene.get('goal')}"
    )

    barrier = None
    try:
        barrier = find_separating_barrier(scene)
    except (ValueError, TypeError, KeyError):
        barrier = None
    if isinstance(barrier, dict):
        obstacle_ids = ", ".join(str(item) for item in (barrier.get("obstacle_ids") or []))
        st.warning(
            "Backend barrier proof: obstacle(s) "
            f"{obstacle_ids} span the full allowed cross-section between start and goal "
            f"({barrier.get('reason', '')})"
        )

    section_heading(
        "3D Scene Visualization",
        "Obstacles are rendered as 3D cuboids from their min/max box coordinates.",
    )
    render_route_3d(
        result_for_scene,
        scene,
        key_prefix="explorer",
        allow_controls=bool(
            isinstance(result_for_scene, dict) and result_for_scene.get("routes")
        ),
    )
    if result_for_scene is None:
        st.caption(
            "No route overlay selected. Choose the active scene or overlay the active "
            "result to inspect generated routes in 3D."
        )
    else:
        st.caption(
            f"Overlay: Scene {result_for_scene.get('scene_id', '—')} result · "
            f"status {str(result_for_scene.get('status', '—')).upper()} · "
            f"{len(result_for_scene.get('routes') or [])} route(s)"
        )

    st.markdown("### Obstacle Catalogue")
    obstacles = scene.get("obstacles") or []
    if obstacles:
        rows = []
        for obstacle in obstacles:
            try:
                box_min = [float(v) for v in obstacle.get("min", [0, 0, 0])]
                box_max = [float(v) for v in obstacle.get("max", [0, 0, 0])]
            except (TypeError, ValueError):
                box_min, box_max = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
            rows.append(
                {
                    "Obstacle ID": obstacle.get("id", "—"),
                    "Min X": box_min[0],
                    "Min Y": box_min[1],
                    "Min Z": box_min[2],
                    "Max X": box_max[0],
                    "Max Y": box_max[1],
                    "Max Z": box_max[2],
                    "Size X": round(box_max[0] - box_min[0], 3),
                    "Size Y": round(box_max[1] - box_min[1], 3),
                    "Size Z": round(box_max[2] - box_min[2], 3),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info("This scene contains no obstacles.")

    scene_json = json.dumps(scene, indent=2, ensure_ascii=False) + "\n"
    cols = st.columns([1, 2])
    with cols[0]:
        st.download_button(
            "Download scene JSON",
            data=scene_json.encode("utf-8"),
            file_name=f"scene_{scene.get('id', 'unknown')}.json",
            mime="application/json",
            key="explorer_download_scene",
            width="stretch",
        )
    with cols[1]:
        st.caption(
            "Scene geometry is read from datasets/case_*.json or from the scene "
            "snapshot stored with a UI-generated result."
        )
    with st.expander("View scene JSON", expanded=False):
        st.code(scene_json, language="json")

    with st.expander("Open a previous result file", expanded=False):
        render_previous_results_panel(
            "explorer_previous", allow_load=True, heading="Previous Result Files"
        )


def render_route_comparison():
    section_heading(
        "Route Comparison",
        "Compare validated routes by length and minimum clearance. The recommended route is highlighted.",
    )
    active_result = st.session_state.get("active_result")
    active_scene = st.session_state.get("active_scene")
    active_path = st.session_state.get("active_result_path")
    if not isinstance(active_result, dict):
        st.info(
            "No active result to compare yet. Run the Route Planner or load a previous "
            "result file below."
        )
        with st.expander("Compare / load a previous result file", expanded=True):
            render_previous_results_panel(
                "comparison_previous", allow_load=True, heading="Previous Result Files"
            )
        return

    render_result_banner(active_result)
    routes = active_result.get("routes") or []
    if not routes:
        status = active_result.get("status")
        if status == "infeasible":
            st.warning(
                "This scene is provably infeasible. There are no valid routes to compare "
                "and no route has been fabricated."
            )
            render_shortfall_details(active_result, active_scene)
        elif status == "error":
            render_error_box(active_result)
        else:
            st.info("The active result contains no valid routes to compare.")
        render_output_management(active_result, active_path, key_prefix="comparison")
    else:
        recommended = active_result.get("recommended_route_id")
        recommended_route = next(
            (route for route in routes if route.get("id") == recommended), None
        )
        if recommended_route is not None:
            st.success(
                f"Recommended route: {recommended} — "
                f"{fmt_number(recommended_route.get('length_m'))} m length, "
                f"{fmt_number(recommended_route.get('min_clearance_m'))} m minimum clearance, "
                f"{len(recommended_route.get('waypoints') or [])} waypoints."
            )
        display_df = comparison_display_dataframe(active_result)
        try:
            styled_df = display_df.style.apply(highlight_recommended_row, axis=1)
            st.dataframe(styled_df, hide_index=True, width="stretch")
        except (ValueError, TypeError, AttributeError):
            st.dataframe(display_df, hide_index=True, width="stretch")

        length_fig, clearance_fig = build_comparison_charts(active_result)
        if length_fig is not None and clearance_fig is not None:
            chart_cols = st.columns(2)
            with chart_cols[0]:
                st.plotly_chart(
                    length_fig,
                    width="stretch",
                    key="comparison_length_chart",
                    config={"displaylogo": False},
                )
            with chart_cols[1]:
                st.plotly_chart(
                    clearance_fig,
                    width="stretch",
                    key="comparison_clearance_chart",
                    config={"displaylogo": False},
                )
            st.caption(
                "Amber bars highlight the recommended route. The dotted red line marks the "
                "minimum required clearance from constraints_applied."
            )

        render_output_management(active_result, active_path, key_prefix="comparison")

    with st.expander("Compare / load a previous result file", expanded=False):
        render_previous_results_panel(
            "comparison_previous", allow_load=True, heading="Previous Result Files"
        )


def render_session_history():
    section_heading(
        "Session History",
        "Planning runs executed from this interface and all previous result files.",
    )
    history = load_ui_history()
    st.markdown("### UI Planning History")
    if not history:
        st.info(
            "No planning runs have been executed from the Streamlit interface yet. "
            "Run a plan in Route Planner; results are stored in results/streamlit/ "
            "and listed below."
        )
    else:
        rows = []
        for entry in history:
            rows.append(
                {
                    "Time (UTC)": format_timestamp(entry.get("timestamp")),
                    "Case": entry.get("case_key", "—"),
                    "Scene": entry.get("scene_id", "—"),
                    "Preference": PREFERENCE_LABELS.get(
                        entry.get("preference"), entry.get("preference", "—")
                    ),
                    "Status": entry.get("status", "—"),
                    "Routes": entry.get("routes_count", 0),
                    "Rejected": entry.get("rejected_count", 0),
                    "Attempts": entry.get("attempts", "—"),
                    "Recommended": entry.get("recommended_route_id") or "—",
                    "Request": entry.get("request", ""),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        labels = []
        for index, entry in enumerate(history):
            request_preview = str(entry.get("request", ""))
            if len(request_preview) > 60:
                request_preview = request_preview[:57] + "..."
            labels.append(
                f"#{index + 1} · {format_timestamp(entry.get('timestamp'))} · "
                f"Case {entry.get('case_key', '?')} · {entry.get('status', '?')} · "
                f"{request_preview}"
            )
        selected = st.selectbox(
            "Inspect a recorded UI run",
            labels,
            key="history_entry_select",
        )
        entry = history[labels.index(selected)]
        render_metric_grid(
            [
                {
                    "label": "Status",
                    "value": status_pill(entry.get("status")),
                    "value_is_html": True,
                    "accent": "green" if entry.get("status") == "ok" else "slate",
                    "sub": format_timestamp(entry.get("timestamp")),
                },
                {
                    "label": "Scene",
                    "value": f"Scene {entry.get('scene_id', '—')}",
                    "accent": "blue",
                    "sub": PREFERENCE_LABELS.get(
                        entry.get("preference"), entry.get("preference", "—")
                    ),
                },
                {
                    "label": "Valid routes",
                    "value": entry.get("routes_count", 0),
                    "accent": "green",
                    "sub": f"Recommended: {entry.get('recommended_route_id') or '—'}",
                },
                {
                    "label": "Rejected",
                    "value": entry.get("rejected_count", 0),
                    "accent": "red",
                    "sub": "Validation failures recorded",
                },
                {
                    "label": "Attempts",
                    "value": entry.get("attempts", "—"),
                    "accent": "purple",
                    "sub": f"Provider: {entry.get('provider', '—')}",
                },
            ],
            5,
        )
        st.caption(f"Request sent to agent: {entry.get('request', '—')}")
        result_file = entry.get("result_file")
        result_path = None
        if result_file:
            candidate = Path(result_file)
            if not candidate.is_absolute():
                candidate = BASE_DIR / candidate
            if candidate.exists():
                result_path = candidate
        if result_path is not None:
            loaded = load_result_with_scene(result_path)
            if loaded:
                result, scene, meta = loaded
                json_text = result_json_text(result)
                cols = st.columns(3)
                with cols[0]:
                    st.download_button(
                        "Download run JSON",
                        data=json_text.encode("utf-8"),
                        file_name=result_path.name,
                        mime="application/json",
                        key="history_download_run_json",
                        width="stretch",
                    )
                with cols[1]:
                    df = comparison_dataframe(result)
                    if not df.empty:
                        st.download_button(
                            "Export run comparison (CSV)",
                            data=df.to_csv(index=False).encode("utf-8"),
                            file_name=f"{result_path.stem}_comparison.csv",
                            mime="text/csv",
                            key="history_download_run_csv",
                            width="stretch",
                        )
                    else:
                        st.caption("No valid routes to export for this run.")
                with cols[2]:
                    if st.button(
                        "Load this run as active result",
                        key="history_load_run",
                        width="stretch",
                    ):
                        set_active_result(result, scene, result_path, meta)
                        st.rerun()
                with st.expander("Preview run JSON", expanded=False):
                    st.code(json_text, language="json")
            else:
                st.warning("The recorded result file could not be parsed as a result JSON.")
        else:
            st.caption("No result file is associated with this history entry.")

    st.markdown("### Previous Result Files")
    st.caption(
        "All schema-valid result files found in results/ (including the original CLI "
        "results and Streamlit-generated results) can be viewed, downloaded and loaded."
    )
    render_previous_results_panel("history_previous", allow_load=True)


def render_system_information():
    section_heading(
        "System Information",
        "Frontend and backend integration details. API keys and secrets are never displayed.",
    )
    active_result = st.session_state.get("active_result")
    render_metric_grid(
        [
            {
                "label": "Application",
                "value": "VAVETEK 3D",
                "accent": "blue",
                "sub": "Streamlit frontend layer",
            },
            {
                "label": "Result schema",
                "value": "v1.0",
                "accent": "purple",
                "sub": "schema/result.schema.json",
            },
            {
                "label": "Active result schema check",
                "value": (
                    "Valid"
                    if isinstance(active_result, dict)
                    and not safe_validate_result(active_result)
                    else ("Invalid" if isinstance(active_result, dict) else "—")
                ),
                "accent": "green" if isinstance(active_result, dict) else "slate",
                "sub": (
                    "Validated with jsonschema"
                    if isinstance(active_result, dict)
                    else "No active result"
                ),
            },
        ],
        3,
    )

    st.markdown("### Backend Integration")
    st.caption(
        "All planning is delegated to the existing backend below. No separate route "
        "generation or validation algorithm exists in the Streamlit layer."
    )
    module_rows = []
    for relative_path, role in BACKEND_MODULES:
        module_rows.append(
            {
                "Module / File": relative_path,
                "Role": role,
                "Status": "Available" if (BASE_DIR / relative_path).exists() else "Missing",
            }
        )
    st.dataframe(pd.DataFrame(module_rows), hide_index=True, width="stretch")

    st.markdown("### LLM Provider Configuration")
    provider_name = (os.getenv("LLM_PROVIDER") or "mock").strip().lower()
    key_configured = bool(os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY"))
    timeout_value = os.getenv("LLM_TIMEOUT_SECONDS", "60")
    if provider_name in ("ollama", "local"):
        model_name = (
            os.getenv("OLLAMA_MODEL") or os.getenv("LLM_MODEL") or "llama3.1"
        )
        endpoint = (
            os.getenv("OLLAMA_BASE_URL")
            or os.getenv("LLM_BASE_URL")
            or "http://localhost:11434"
        )
        key_text = "Not required for Ollama"
    elif provider_name in ("openai", "openai-compatible", "openai_compatible", "compatible"):
        model_name = os.getenv("OPENAI_MODEL") or os.getenv("LLM_MODEL") or "gpt-4o-mini"
        endpoint = (
            os.getenv("OPENAI_BASE_URL")
            or os.getenv("LLM_BASE_URL")
            or "https://api.openai.com/v1"
        )
        key_text = "Configured" if key_configured else "Not configured"
    else:
        model_name = "Deterministic offline mock provider"
        endpoint = "No network endpoint"
        key_text = "Not required for mock"
    provider_rows = [
        {"Setting": "LLM_PROVIDER", "Value": provider_name},
        {"Setting": "Model", "Value": model_name},
        {"Setting": "Endpoint", "Value": endpoint},
        {"Setting": "API key status (value hidden)", "Value": key_text},
        {"Setting": "LLM_TIMEOUT_SECONDS", "Value": timeout_value},
    ]
    st.dataframe(pd.DataFrame(provider_rows), hide_index=True, width="stretch")
    st.caption(
        "Only provider configuration names and non-secret settings are shown. API key "
        "values are never read into the interface or displayed."
    )

    st.markdown("### Supplied Datasets")
    dataset_rows = []
    for case_key in CASE_KEYS:
        scene, error = safe_load_case(case_key)
        if error or not isinstance(scene, dict):
            dataset_rows.append(
                {"Case": case_key, "File": f"datasets/case_{case_key.lower()}.json", "Status": f"Error: {error}"}
            )
            continue
        barrier = None
        try:
            barrier = find_separating_barrier(scene)
        except (ValueError, TypeError, KeyError):
            barrier = None
        dataset_rows.append(
            {
                "Case": case_key,
                "File": f"datasets/case_{case_key.lower()}.json",
                "Obstacles": ", ".join(
                    str(obs.get("id", "?")) for obs in scene.get("obstacles") or []
                )
                or "none",
                "Max altitude (m)": scene.get("max_altitude"),
                "Max distance (m)": scene.get("max_distance"),
                "Clearance (m)": scene.get("clearance"),
                "Preference": scene.get("preference"),
                "Barrier proof": (
                    ", ".join(str(x) for x in barrier.get("obstacle_ids") or [])
                    if isinstance(barrier, dict)
                    else "None detected"
                ),
            }
        )
    st.dataframe(pd.DataFrame(dataset_rows), hide_index=True, width="stretch")

    st.markdown("### Output Locations & Runtime")
    records = iter_result_records()
    output_rows = [
        {"Item": "Project root", "Path / Value": str(BASE_DIR)},
        {"Item": "Results directory", "Path / Value": display_path(RESULTS_DIR)},
        {"Item": "Streamlit results", "Path / Value": display_path(UI_RESULTS_DIR)},
        {"Item": "UI history file", "Path / Value": display_path(HISTORY_FILE)},
        {"Item": "Agent log (Streamlit runs)", "Path / Value": display_path(LOG_FILE)},
        {"Item": "Result files discovered", "Path / Value": str(len(records))},
        {"Item": "Python", "Path / Value": platform.python_version()},
        {"Item": "Streamlit", "Path / Value": st.__version__},
        {"Item": "Plotly", "Path / Value": plotly.__version__},
        {"Item": "Pandas", "Path / Value": pd.__version__},
    ]
    st.dataframe(pd.DataFrame(output_rows), hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Navigation & entry point
# ---------------------------------------------------------------------------


def render_sidebar():
    with st.sidebar:
        st.markdown(
            """
            <div class="vv-sidebar-brand">
              <div class="vv-sidebar-mark">VV</div>
              <div class="vv-sidebar-title">VAVETEK 3D Navigation AI</div>
              <div class="vv-sidebar-sub">Autonomous Drone Route Planning and Validation</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation",
            PAGE_NAMES,
            key="nav_page",
            label_visibility="collapsed",
        )
        st.markdown('<div class="vv-sidebar-divider"></div>', unsafe_allow_html=True)
        active_result = st.session_state.get("active_result")
        if isinstance(active_result, dict):
            preference = active_result.get("preference")
            preference_text = PREFERENCE_LABELS.get(preference, preference or "—")
            sidebar_meta = (
                '<div class="vv-sidebar-meta">'
                '<div class="vv-sidebar-label">Active planning result</div>'
                f"<div><strong>Scene {esc(active_result.get('scene_id', '—'))}</strong></div>"
                f"<div>Status: {status_pill(active_result.get('status'))}</div>"
                f"<div>Preference: {esc(preference_text)}</div>"
                f"<div>Recommended: {esc(active_result.get('recommended_route_id') or '—')}</div>"
                "</div>"
            )
        else:
            sidebar_meta = (
                '<div class="vv-sidebar-meta">'
                '<div class="vv-sidebar-label">Active planning result</div>'
                "<div>No result loaded yet.</div>"
                "</div>"
            )
        st.markdown(sidebar_meta, unsafe_allow_html=True)
        st.markdown(
            '<div class="vv-sidebar-foot">'
            "Planner: existing VAVETEK agent + deterministic tools<br>"
            "Result schema v1.0 · Frontend layer only"
            "</div>",
            unsafe_allow_html=True,
        )
    return page


def main():
    st.set_page_config(
        page_title="VAVETEK 3D Navigation AI",
        page_icon="🛰️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()
    init_state()
    page = render_sidebar()
    render_hero()
    if page == "Dashboard":
        render_dashboard()
    elif page == "Route Planner":
        render_route_planner()
    elif page == "Scene Explorer":
        render_scene_explorer()
    elif page == "Route Comparison":
        render_route_comparison()
    elif page == "Session History":
        render_session_history()
    elif page == "System Information":
        render_system_information()


if __name__ == "__main__":
    main()
