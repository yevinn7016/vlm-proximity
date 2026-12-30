#!/usr/bin/env python3
"""Audit texture asset references in all local Mixamo Human USD files."""
import argparse
import json
from pathlib import Path

from pxr import Sdf, Usd, UsdShade

P = argparse.ArgumentParser()
P.add_argument("--human-root", default="assets/humans")
P.add_argument("--allow-missing", action="store_true")
args = P.parse_args()

root = Path(args.human_root)
models = sorted({path for pattern in ("*.usd", "*.usda", "*.usdc")
                 for path in root.glob(f"mixamo_worker_*/{pattern}")})
reports = []

for model_path in models:
    stage = Usd.Stage.Open(str(model_path.resolve()))
    if stage is None:
        raise RuntimeError(f"Could not open USD: {model_path}")
    references = set()
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Shader):
            continue
        shader = UsdShade.Shader(prim)
        for shader_input in shader.GetInputs():
            value = shader_input.Get()
            if isinstance(value, Sdf.AssetPath) and value.path:
                references.add(value.path)
    entries = []
    for authored in sorted(references):
        authored_path = Path(authored)
        resolved = (model_path.parent / authored_path).resolve() if not authored_path.is_absolute() else authored_path
        entries.append({
            "authored_path": authored,
            "resolved_path": str(resolved),
            "exists": resolved.is_file(),
        })
    reports.append({
        "model_id": model_path.parent.name,
        "usd": str(model_path),
        "textures_link": str(model_path.parent / "textures"),
        "textures_link_target": (str((model_path.parent / "textures").resolve())
                                 if (model_path.parent / "textures").exists() else None),
        "required_count": len(entries),
        "resolved_count": sum(item["exists"] for item in entries),
        "missing_count": sum(not item["exists"] for item in entries),
        "references": entries,
    })

missing = [
    {"model_id": report["model_id"], **item}
    for report in reports for item in report["references"] if not item["exists"]
]
summary = {
    "human_root": str(root),
    "model_count": len(reports),
    "required_reference_count": sum(report["required_count"] for report in reports),
    "resolved_reference_count": sum(report["resolved_count"] for report in reports),
    "missing_reference_count": len(missing),
    "models": reports,
    "missing": missing,
}
print(json.dumps(summary, indent=2, ensure_ascii=False))
raise SystemExit(0 if not missing or args.allow_missing else 2)
