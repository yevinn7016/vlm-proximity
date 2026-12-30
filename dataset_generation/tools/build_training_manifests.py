#!/usr/bin/env python3
"""Build leakage-safe train/val/test manifests without modifying source assets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def family_fields(row: dict[str, str], metadata: dict) -> tuple[str, str]:
    process = row.get("process_type") or metadata.get("process_type") or "unknown"
    stage = int(row.get("robot_task_stage_index") or metadata.get("process_stage_index"))
    human = row.get("human_model_id") or metadata.get("human", {}).get("model_id") or "unknown"
    animation = row.get("animation_name") or metadata.get("human", {}).get("animation_name") or "embedded"
    key = "|".join((process, "layout_a_v1", f"stage_{stage:02d}", human, animation))
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    return key, f"{process}_family_{digest}"


def stable_split(scene_family_id: str) -> str:
    bucket = int(hashlib.sha256(scene_family_id.encode("utf-8")).hexdigest(), 16) % 10
    return "val" if bucket == 8 else "test" if bucket == 9 else "train"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path)
    args = parser.parse_args()
    root = args.dataset_root
    with (root / "dataset.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    exclusion_path = root / "training_exclusions.json"
    excluded = set()
    if exclusion_path.is_file():
        excluded = {
            item["sample_id"]
            for item in json.loads(exclusion_path.read_text(encoding="utf-8"))["samples"]
        }

    output_rows = []
    family_splits: dict[str, str] = {}
    for row in rows:
        metadata_path = Path(row["metadata_path"])
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        key, family_id = family_fields(row, metadata)
        split = stable_split(family_id)
        previous = family_splits.setdefault(family_id, split)
        if previous != split:
            raise RuntimeError(f"scene family crosses splits: {family_id}")
        seed = int(row["seed"])
        stage = int(row.get("robot_task_stage_index") or metadata["process_stage_index"])
        row.update({
            "scene_id": f"pick_place_s{seed:06d}_p{stage:02d}",
            "episode_id": f"pick_place_s{seed:06d}_episode_001",
            "scene_family_id": family_id,
            "split": split,
            "training_eligible": str(row["sample_id"] not in excluded),
        })
        metadata.update({
            "scene_id": row["scene_id"], "episode_id": row["episode_id"],
            "scene_family_id": family_id, "split": split,
        })
        v19 = metadata.setdefault("v19_dataset", {})
        v19.update({
            "scene_family_key": key, "scene_family_id": family_id, "split": split,
            "training_eligible": row["sample_id"] not in excluded,
            "training_exclusion_reason": (
                "skinned_human_robot_penetration" if row["sample_id"] in excluded else None
            ),
        })
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        output_rows.append(row)

    fields = list(output_rows[0])
    eligible = [row for row in output_rows if row["training_eligible"] == "True"]
    for name, selected in [
        ("dataset_training.csv", eligible),
        *[(f"dataset_{split}.csv", [r for r in eligible if r["split"] == split])
          for split in ("train", "val", "test")],
    ]:
        with (root / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader(); writer.writerows(selected)

    overlap = defaultdict(set)
    for row in eligible:
        overlap[row["scene_family_id"]].add(row["split"])
    if any(len(splits) != 1 for splits in overlap.values()):
        raise RuntimeError("scene-family leakage detected")
    print("eligible", len(eligible), "excluded", len(output_rows) - len(eligible),
          "splits", dict(Counter(row["split"] for row in eligible)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
