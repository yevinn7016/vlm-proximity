#!/usr/bin/env python3
"""Compare two independently rendered raw runs of the same Isaac Sim seed."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def nested(data: dict, path: str):
    value = data
    for key in path.split("."):
        value = value[key]
    return value


def close(a, b, tolerance: float) -> bool:
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return all(close(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tolerance)
    return a == b


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    parser.add_argument("--numeric-tolerance", type=float, default=1e-8)
    args = parser.parse_args()

    meta_a = sorted((args.run_a / "metadata").glob("*.json"))
    meta_b = sorted((args.run_b / "metadata").glob("*.json"))
    if len(meta_a) != 1 or len(meta_b) != 1:
        raise RuntimeError("each run must contain exactly one accepted metadata JSON")
    a = json.loads(meta_a[0].read_text(encoding="utf-8"))
    b = json.loads(meta_b[0].read_text(encoding="utf-8"))

    exact_fields = (
        "seed", "process_stage_index", "payload.payload_attached",
        "distance.proximity_label", "v17_skinned_surface_audit.skinned_proximity_label",
        "reproduction.canonical_sha256",
    )
    numeric_fields = (
        "robot.joint_angles_rad", "robot.tcp_world_m", "human.world_xy_m",
        "human.visual_model_yaw_deg", "human.animation_time_code",
        "distance.distance_min_m", "distance.distance_robot_only_m",
        "v17_skinned_surface_audit.skinned_distance_m", "distance.boundary_margin_m",
    )
    failures = []
    for field in exact_fields:
        if nested(a, field) != nested(b, field): failures.append(field)
    for field in numeric_fields:
        if not close(nested(a, field), nested(b, field), args.numeric_tolerance):
            failures.append(field)

    file_groups = ("rgb", "masks/human", "masks/robot", "masks/reference/human", "masks/reference/robot")
    hashes = {}
    for group in file_groups:
        files_a = sorted((args.run_a / group).glob("*.png"))
        files_b = sorted((args.run_b / group).glob("*.png"))
        same = len(files_a) == len(files_b) and [sha256(p) for p in files_a] == [sha256(p) for p in files_b]
        hashes[group] = same
        if not same: failures.append(group + "_sha256")

    report = {"status": "pass" if not failures else "fail", "failures": failures, "exact_file_hashes": hashes}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
