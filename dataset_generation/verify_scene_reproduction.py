#!/usr/bin/env python3
"""Compare an original and replayed sample produced with the same scene seed."""
import argparse
import json
import math
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("original", type=Path)
parser.add_argument("replay", type=Path)
parser.add_argument("--distance-tolerance-m", type=float, default=1e-5)
args = parser.parse_args()


def load(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    reproduction = data.get("reproduction", {})
    if reproduction.get("verification", {}).get("status") != "pass":
        raise SystemExit(f"FAIL: invalid reproduction manifest: {path}")
    return data, reproduction


original, original_reproduction = load(args.original)
replay, replay_reproduction = load(args.replay)
failures = []
if original_reproduction.get("canonical_sha256") != replay_reproduction.get("canonical_sha256"):
    failures.append("scene_configuration_hash_mismatch")
if original.get("seed") != replay.get("seed"):
    failures.append("seed_mismatch")
if original.get("process_type") != replay.get("process_type"):
    failures.append("process_type_mismatch")

for field in ("distance_min_m", "distance_rep_m"):
    a = original.get("distance", {}).get(field)
    b = replay.get("distance", {}).get(field)
    if a is None or b is None or not math.isclose(float(a), float(b), abs_tol=args.distance_tolerance_m):
        failures.append(field + "_mismatch")
if (original.get("v17_skinned_surface_audit", {}).get("skinned_proximity_label")
        != replay.get("v17_skinned_surface_audit", {}).get("skinned_proximity_label")):
    failures.append("risk_label_mismatch")

result = {
    "status": "pass" if not failures else "fail",
    "original": str(args.original),
    "replay": str(args.replay),
    "scene_sha256": original_reproduction.get("canonical_sha256"),
    "distance_tolerance_m": args.distance_tolerance_m,
    "failure_reasons": failures,
}
print(json.dumps(result, ensure_ascii=False, indent=2))
raise SystemExit(0 if not failures else 2)
