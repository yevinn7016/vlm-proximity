"""Non-destructive schema v1.2 adapter for robot-human proximity metadata.

Usage:
  python dataset_schema/schema_v12.py INPUT.json --output OUTPUT.json
  python dataset_schema/schema_v12.py INPUT.json --validate-only
"""
import argparse
import copy
import json
import math
from pathlib import Path

SCHEMA_VERSION = "1.2"
DISTANCE_KEYS = (
    "distance_min_m",
    "distance_fcl_collision_m",
    "distance_capsule_m",
    "distance_rep_m",
)
SUPPORTED_TASKS = {"pick_place", "machine_tending", "palletizing"}


def _status(value):
    if value is True:
        return "pass"
    if value is False or value is None:
        return "unverified"
    if isinstance(value, str) and value.lower() in {"pass", "verified"}:
        return "pass"
    return "unverified"


def _geometry_status(data):
    distance = data.get("distance") or {}
    qc = data.get("qc_status")
    witness = distance.get("nearest_points_qc")
    if qc not in {"valid", "pass"} or witness not in {"pass", None}:
        return "fail" if qc not in {None, "valid", "pass"} or witness == "mismatch" else "unverified"
    if distance.get("distance_min_m") is None:
        return "unverified"
    return "pass" if witness == "pass" else "unverified"


def convert(data):
    """Return a new v1.2 dictionary, leaving input unchanged."""
    if not isinstance(data, dict):
        raise ValueError("Metadata root must be an object")
    result = copy.deepcopy(data)
    task = result.get("process") or result.get("process_type")
    payload = result.get("payload") or {}
    robot = result.get("robot") or {}
    gt_def = result.get("gt_definition") or {}

    # Preserve the original phase rather than guessing a task phase.
    phase = result.get("task_state", {}).get("phase") if isinstance(result.get("task_state"), dict) else None
    if phase is None:
        phase = result.get("phase")
    result["task_state"] = {
        **(result.get("task_state") if isinstance(result.get("task_state"), dict) else {}),
        "task_type": task,
        "phase": phase,
        "object_id": payload.get("payload_id"),
        "object_attached": payload.get("payload_attached"),
    }

    old_validation = result.get("validation_status")
    old_validation = old_validation if isinstance(old_validation, dict) else {}
    result["validation_status"] = {
        **old_validation,
        "geometry_gt": _geometry_status(result),
        "rgb_alignment": _status(gt_def.get("rgb_pixel_alignment_verified")),
        "sensor_sync": _status(gt_def.get("rgb_sensor_timestamp_sync_verified")),
        "tcp_calibration": robot.get("tcp_calibration_status") or "unknown",
    }
    result["schema_version"] = SCHEMA_VERSION
    return result


def validate(data):
    """Return list of errors. Unknown task-specific fields are allowed."""
    errors = []
    if not isinstance(data, dict):
        return ["metadata must be a JSON object"]
    if data.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version must be 1.2")
    for field in ("sample_id", "scene_id", "episode_id", "process", "seed", "frame_index", "split"):
        if data.get(field) is None:
            errors.append(f"missing {field}")
    if data.get("process") not in SUPPORTED_TASKS:
        errors.append(f"unsupported process: {data.get('process')!r}")
    distance = data.get("distance")
    if not isinstance(distance, dict):
        errors.append("distance must be an object")
        distance = {}
    for key in DISTANCE_KEYS:
        val = distance.get(key)
        if val is None:
            errors.append(f"missing distance.{key} (null is not accepted for validated samples)")
        elif isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
            errors.append(f"distance.{key} must be a finite nonnegative number")
    for field in ("robot", "human", "payload", "camera", "task_state", "validation_status"):
        if not isinstance(data.get(field), dict):
            errors.append(f"{field} must be an object")
    task_state = data.get("task_state") or {}
    if isinstance(task_state, dict) and task_state.get("task_type") != data.get("process"):
        errors.append("task_state.task_type must match process")
    validation = data.get("validation_status") or {}
    if isinstance(validation, dict):
        for key in ("geometry_gt", "rgb_alignment", "sensor_sync", "tcp_calibration"):
            if key not in validation:
                errors.append(f"missing validation_status.{key}")
    return errors


def main():
    parser = argparse.ArgumentParser(description="Convert and validate proximity metadata v1.2")
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, help="Write converted JSON to a NEW path")
    parser.add_argument("--validate-only", action="store_true", help="Validate input as v1.2 without conversion")
    args = parser.parse_args()
    if args.output and args.validate_only:
        parser.error("--output and --validate-only cannot be combined")
    data = json.loads(args.input.read_text(encoding="utf-8"))
    converted = data if args.validate_only else convert(data)
    errors = validate(converted)
    print(f"[SCHEMA-V12] {'PASS' if not errors else 'FAIL'} | errors={len(errors)}")
    for err in errors:
        print(" -", err)
    if errors:
        raise SystemExit(1)
    if args.output:
        if args.output.resolve() == args.input.resolve():
            parser.error("Refusing to overwrite the input JSON")
        if args.output.exists():
            parser.error("Refusing to overwrite an existing output JSON")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(converted, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("[SCHEMA-V12] saved:", args.output)


if __name__ == "__main__":
    main()
