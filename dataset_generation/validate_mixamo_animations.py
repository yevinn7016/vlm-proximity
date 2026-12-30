#!/usr/bin/env python3
"""Fail-closed structural and sampled-pose compatibility audit for Human/animation USDs."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from pxr import Usd, UsdSkel

P = argparse.ArgumentParser()
P.add_argument("--model-config", default="config/human_models.json")
P.add_argument("--animation-dir", default="assets/animations/mixamo")
P.add_argument("--phases", type=float, nargs="+", default=(0.1, 0.5, 0.9))
args = P.parse_args()

if any(not 0 <= phase <= 1 for phase in args.phases):
    P.error("phases must be in [0,1]")

def key(value):
    leaf = str(value).split("/")[-1].split(":")[-1]
    leaf = re.sub(r"^mixamorig\d*_?", "", leaf, flags=re.IGNORECASE)
    return "".join(ch.lower() for ch in leaf if ch.isalnum())

config = json.loads(Path(args.model_config).read_text(encoding="utf-8"))
models = [model for model in config["models"] if model.get("enabled", True) and model.get("joint_prefix")]
animations = sorted({path for pattern in ("*.usd", "*.usda", "*.usdc")
                     for path in Path(args.animation_dir).rglob(pattern)})
results = []

for model in models:
    model_stage = Usd.Stage.Open(str(Path(model["usd"]).resolve()))
    skeletons = [prim for prim in model_stage.Traverse() if prim.IsA(UsdSkel.Skeleton)]
    model_animations = [prim for prim in model_stage.Traverse() if prim.IsA(UsdSkel.Animation)]
    if len(skeletons) != 1 or len(model_animations) != 1:
        raise RuntimeError(f"{model['id']}: expected one skeleton and one embedded animation")
    target_joints = list(UsdSkel.Skeleton(skeletons[0]).GetJointsAttr().Get())
    embedded = UsdSkel.Animation(model_animations[0])
    translations = embedded.GetTranslationsAttr().Get()
    scales = embedded.GetScalesAttr().Get()
    for animation_path in animations:
        stage = Usd.Stage.Open(str(animation_path.resolve()))
        sources = [prim for prim in stage.Traverse() if prim.IsA(UsdSkel.Animation)]
        if len(sources) != 1:
            raise RuntimeError(f"{animation_path}: expected one SkelAnimation")
        source = UsdSkel.Animation(sources[0])
        source_joints = list(source.GetJointsAttr().Get())
        source_index = {key(joint): index for index, joint in enumerate(source_joints)}
        missing = [str(joint) for joint in target_joints if key(joint) not in source_index]
        times = source.GetRotationsAttr().GetTimeSamples()
        sampled_ok = not missing and bool(times) and len(translations or []) == len(target_joints) and len(scales or []) == len(target_joints)
        min_segment_m = None
        if sampled_ok:
            for phase in args.phases:
                time = min(times) + phase * (max(times)-min(times))
                rotations = source.GetRotationsAttr().Get(time)
                if not rotations or len(rotations) != len(source_joints):
                    sampled_ok = False
                    break
                # Rotation values and target rig local offsets must be finite and
                # every proxy-driving parent/child segment must remain nonzero.
                values = []
                for joint in target_joints:
                    q = rotations[source_index[key(joint)]]
                    values.extend([q.GetReal(), *q.GetImaginary()])
                if not np.isfinite(np.asarray(values, dtype=float)).all():
                    sampled_ok = False
                    break
                lengths = [float(np.linalg.norm(np.asarray(translations[i], dtype=float)))
                           for i in range(1, len(translations))]
                local_min = min((length for length in lengths if length > 1e-8), default=0.0)
                min_segment_m = local_min if min_segment_m is None else min(min_segment_m, local_min)
                if local_min <= 0:
                    sampled_ok = False
                    break
        results.append({
            "model_id": model["id"], "animation": animation_path.stem,
            "joint_count": len(target_joints), "source_joint_count": len(source_joints),
            "missing_joint_count": len(missing), "time_range": [min(times), max(times)] if times else None,
            "sampled_phases": list(args.phases), "minimum_nonzero_local_offset_m": min_segment_m,
            "status": "pass" if sampled_ok else "fail",
        })

report = {
    "model_count": len(models), "animation_count": len(animations),
    "pair_count": len(results), "passed": sum(item["status"] == "pass" for item in results),
    "failed": sum(item["status"] != "pass" for item in results), "pairs": results,
}
print(json.dumps(report, indent=2, ensure_ascii=False))
raise SystemExit(0 if report["failed"] == 0 and report["pair_count"] else 2)
