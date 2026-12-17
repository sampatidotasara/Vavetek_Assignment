"""Write result.json and validate it against schema/result.schema.json."""

import json
from pathlib import Path

from jsonschema import Draft202012Validator

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schema" / "result.schema.json"


class ResultSchemaError(ValueError):
    """Raised when a generated result does not match the supplied schema."""


def load_schema(schema_path=None):
    path = Path(schema_path) if schema_path else DEFAULT_SCHEMA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Result schema not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_result(result, schema_path=None):
    """Validate a result dictionary; return the list of error messages."""

    schema = load_schema(schema_path)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(result), key=lambda e: list(e.path))
    return [f"{'/'.join(map(str, error.path)) or '<root>'}: {error.message}" for error in errors]


def write_result(result, output_path, schema_path=None):
    """Validate and write result JSON.  Returns the written Path."""

    errors = validate_result(result, schema_path=schema_path)
    if errors:
        raise ResultSchemaError("Result failed schema validation: " + "; ".join(errors))

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)
        file.write("\n")
    return path
