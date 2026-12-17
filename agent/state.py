"""Session state persistence and constraint merging."""

import copy
import json
import re
from pathlib import Path

from core.scene_loader import load_scene

SESSION_VERSION = "1.0"


def _validate_scene(scene):
    if not isinstance(scene, dict):
        raise TypeError("Scene must be a JSON object")
    required = [
        "id", "bounds", "start", "goal", "max_altitude",
        "max_distance", "clearance", "obstacles", "preference",
    ]
    for key in required:
        if key not in scene:
            raise ValueError(f"Missing required field: {key}")
    if scene["preference"] not in ("shortest", "clearance"):
        raise ValueError("Invalid preference")
    if scene["max_altitude"] < 0:
        raise ValueError("max_altitude must be >= 0")
    if scene["max_distance"] <= 0:
        raise ValueError("max_distance must be > 0")
    if scene["clearance"] < 0:
        raise ValueError("clearance must be >= 0")
    if not isinstance(scene["obstacles"], list):
        raise TypeError("obstacles must be a list")
    for obstacle in scene["obstacles"]:
        if not all(k in obstacle for k in ("id", "min", "max")):
            raise ValueError("Invalid obstacle definition")
    return scene


def resolve_case_path(scene_path, case_reference):
    """Resolve a reference like 'B' or 'case_b.json' in the scene folder."""

    reference = str(case_reference).strip()
    match = re.fullmatch(r"(?:case[_\-\s]*)?([A-Za-z0-9]+?)(?:\.json)?", reference, re.IGNORECASE)
    if not match:
        raise ValueError(f"Invalid case reference: {case_reference}")
    token = match.group(1).lower()
    base_dir = Path(scene_path).resolve().parent
    candidate = base_dir / f"case_{token}.json"
    if not candidate.exists():
        raise FileNotFoundError(f"Case file not found: {candidate}")
    return candidate


class SessionState:
    """Mutable session holding the current scene constraints and history."""

    def __init__(
        self, scene, scene_path=None, history=None, last_result=None, scene_dir=None
    ):
        self.scene = _validate_scene(copy.deepcopy(scene))
        self.scene_path = str(scene_path) if scene_path else None
        if scene_dir is not None:
            self.scene_dir = str(scene_dir)
        elif scene_path:
            self.scene_dir = str(Path(scene_path).resolve().parent)
        else:
            self.scene_dir = None
        self.history = list(history or [])
        self.last_result = copy.deepcopy(last_result) if last_result else None

    @classmethod
    def from_scene_path(cls, scene_path):
        return cls(load_scene(scene_path), scene_path=scene_path)

    @classmethod
    def load(cls, session_path, fallback_scene_path=None):
        """Load a session file.  Returns None when the file does not exist."""

        path = Path(session_path)
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict) or "scene" not in data:
            raise ValueError("Malformed session file")
        scene = data["scene"]
        scene_path = data.get("scene_path") or fallback_scene_path
        scene_dir = data.get("scene_dir")
        state = cls(
            scene,
            scene_path=scene_path,
            history=data.get("history", []),
            last_result=data.get("last_result"),
        )
        if scene_dir:
            state.scene_dir = scene_dir
        elif fallback_scene_path:
            state.scene_dir = str(Path(fallback_scene_path).resolve().parent)
        return state

    def to_dict(self):
        return {
            "session_version": SESSION_VERSION,
            "scene": copy.deepcopy(self.scene),
            "scene_path": self.scene_path,
            "scene_dir": self.scene_dir,
            "history": copy.deepcopy(self.history),
            "last_result": copy.deepcopy(self.last_result),
        }

    def save(self, session_path):
        if not session_path:
            return None
        path = Path(session_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(path.suffix + ".tmp")
        with temp_path.open("w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, indent=2, ensure_ascii=False)
            file.write("\n")
        temp_path.replace(path)
        return path

    def update_constraints(self, updates):
        """Apply only the supplied constraint changes; keep all others."""

        if not updates:
            return self.scene
        allowed = {
            "start", "goal", "bounds", "max_altitude", "max_distance",
            "clearance", "obstacles", "preference", "id",
        }
        new_scene = copy.deepcopy(self.scene)
        for key, value in updates.items():
            if key not in allowed:
                raise ValueError(f"Unknown constraint field: {key}")
            if value is None:
                continue
            new_scene[key] = copy.deepcopy(value)
        _validate_scene(new_scene)
        # Validate the full geometry by writing through the scene validator
        # logic shape (bounds/start/goal checks).
        lower = new_scene["bounds"]["min"]
        upper = new_scene["bounds"]["max"]
        if len(lower) != 3 or len(upper) != 3:
            raise ValueError("Invalid bounds")
        for axis in range(3):
            if lower[axis] >= upper[axis]:
                raise ValueError("Invalid bounds")
        for point_name in ("start", "goal"):
            point = new_scene[point_name]
            if len(point) != 3:
                raise ValueError(f"Invalid {point_name}")
            if any(point[i] < lower[i] or point[i] > upper[i] for i in range(3)):
                raise ValueError(f"{point_name} is outside bounds")
        self.scene = new_scene
        return self.scene

    def apply_case(self, case_path, fields=None):
        """Merge a referenced case file's scene fields into the session.

        By default only obstacles and the scene id are taken from the case
        file, preserving all other current constraints.  Explicit fields can
        be requested by the caller.
        """

        case_scene = load_scene(case_path)
        if fields is None:
            fields = ("id", "obstacles")
        updates = {}
        for field in fields:
            if field not in case_scene:
                raise ValueError(f"Case scene missing field: {field}")
            updates[field] = case_scene[field]
        return self.update_constraints(updates)

    def resolve_case(self, case_reference, fields=None):
        if not self.scene_dir:
            raise ValueError("No scene directory available to resolve case reference")
        path = Path(self.scene_dir) / f"case_{str(case_reference).strip().lower()}.json"
        if not path.exists():
            # Try generic resolver for references like "case_b.json".
            path = resolve_case_path(
                Path(self.scene_dir) / "scene.json", case_reference
            )
        return self.apply_case(path, fields=fields)

    def add_obstacle(self, obstacle):
        obstacles = copy.deepcopy(self.scene["obstacles"])
        obstacles = [o for o in obstacles if o["id"] != obstacle["id"]]
        obstacles.append(copy.deepcopy(obstacle))
        return self.update_constraints({"obstacles": obstacles})

    def remove_obstacle(self, obstacle_id):
        obstacles = [
            copy.deepcopy(o)
            for o in self.scene["obstacles"]
            if o["id"] != obstacle_id
        ]
        return self.update_constraints({"obstacles": obstacles})

    def record_result(self, request, result):
        self.last_result = copy.deepcopy(result)
        entry = {
            "request": request,
            "status": result.get("status"),
            "preference": result.get("preference"),
            "attempts": result.get("attempts"),
            "constraints_applied": copy.deepcopy(result.get("constraints_applied")),
            "recommended_route_id": result.get("recommended_route_id"),
            "routes": copy.deepcopy(result.get("routes", [])),
            "rejected_routes": copy.deepcopy(result.get("rejected_routes", [])),
        }
        self.history.append(entry)
        return entry
