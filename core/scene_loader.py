
import json
from pathlib import Path


def load_scene(scene_path):
    """Load and validate a navigation scene."""

    path = Path(scene_path)

    if not path.exists():
        raise FileNotFoundError(f"Scene not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        scene = json.load(file)

    required = [
        "id", "bounds", "start", "goal",
        "max_altitude", "max_distance",
        "clearance", "obstacles", "preference"
    ]

    for key in required:
        if key not in scene:
            raise ValueError(f"Missing required field: {key}")

    def validate_vector(vector, name):
        if (
            not isinstance(vector, list)
            or len(vector) != 3
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                for v in vector
            )
        ):
            raise ValueError(f"{name} must contain 3 numbers")

    validate_vector(scene["start"], "start")
    validate_vector(scene["goal"], "goal")
    validate_vector(scene["bounds"]["min"], "bounds.min")
    validate_vector(scene["bounds"]["max"], "bounds.max")

    if scene["preference"] not in ("shortest", "clearance"):
        raise ValueError("Invalid preference")

    if scene["max_altitude"] < 0:
        raise ValueError("Invalid maximum altitude")

    if scene["max_distance"] <= 0 or scene["clearance"] < 0:
        raise ValueError("Invalid distance or clearance")

    lower = scene["bounds"]["min"]
    upper = scene["bounds"]["max"]

    for axis in range(3):
        if lower[axis] >= upper[axis]:
            raise ValueError("Invalid bounds")

    for name in ("start", "goal"):
        point = scene[name]
        if any(
            point[i] < lower[i] or point[i] > upper[i]
            for i in range(3)
        ):
            raise ValueError(f"{name} is outside bounds")

    for obstacle in scene["obstacles"]:
        if not all(k in obstacle for k in ("id", "min", "max")):
            raise ValueError("Invalid obstacle definition")

        validate_vector(obstacle["min"], "obstacle.min")
        validate_vector(obstacle["max"], "obstacle.max")

        for i in range(3):
            if obstacle["min"][i] > obstacle["max"][i]:
                raise ValueError("Invalid obstacle coordinates")

    return scene
