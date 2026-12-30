#!/usr/bin/env python3
"""Inspect a converted Human USD before enabling it in config/human_models.json."""
import argparse
import json
from pathlib import Path

from pxr import Usd, UsdSkel

P = argparse.ArgumentParser()
P.add_argument("usd")
args = P.parse_args()

path = Path(args.usd)
if not path.is_file():
    P.error(f"USD missing: {path}")
stage = Usd.Stage.Open(str(path.resolve()))
if stage is None:
    raise RuntimeError(f"Could not open USD: {path}")

skeletons = [prim for prim in stage.Traverse() if prim.IsA(UsdSkel.Skeleton)]
animations = [prim for prim in stage.Traverse() if prim.IsA(UsdSkel.Animation)]
skinned_meshes = []
for prim in stage.Traverse():
    if UsdSkel.BindingAPI(prim).GetSkeletonRel().GetTargets():
        skinned_meshes.append(str(prim.GetPath()))

report = {
    "usd": str(path.resolve()),
    "skeleton_count": len(skeletons),
    "animation_count": len(animations),
    "skinned_mesh_count": len(skinned_meshes),
    "skeletons": [
        {"path": str(prim.GetPath()),
         "joints": [str(value) for value in UsdSkel.Skeleton(prim).GetJointsAttr().Get()]}
        for prim in skeletons
    ],
    "animations": [
        {"path": str(prim.GetPath()),
         "joints": [str(value) for value in UsdSkel.Animation(prim).GetJointsAttr().Get()],
         "rotation_time_samples": UsdSkel.Animation(prim).GetRotationsAttr().GetTimeSamples(),
         "pose_storage": ("time_sampled" if UsdSkel.Animation(prim).GetRotationsAttr().GetTimeSamples()
                          else "default_static"),
         "default_trs_counts": {
             "translations": len(UsdSkel.Animation(prim).GetTranslationsAttr().Get() or []),
             "rotations": len(UsdSkel.Animation(prim).GetRotationsAttr().Get() or []),
             "scales": len(UsdSkel.Animation(prim).GetScalesAttr().Get() or []),
         }}
        for prim in animations
    ],
    "skinned_meshes": skinned_meshes,
    "compatible_structure": (
        len(skeletons) == 1 and len(animations) >= 1 and len(skinned_meshes) >= 1
        and all(len(UsdSkel.Animation(prim).GetRotationsAttr().Get() or []) > 0
                for prim in animations)
    ),
}
print(json.dumps(report, indent=2, ensure_ascii=False))
raise SystemExit(0 if report["compatible_structure"] else 2)
