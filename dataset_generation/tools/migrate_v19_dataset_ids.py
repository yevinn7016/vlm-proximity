#!/usr/bin/env python3
"""Migrate accepted V19 metadata from worker-local to runner-global IDs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--process-type", default="pick_place")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    csv_path = args.dataset_root / "dataset.csv"
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    changed = 0
    errors: list[str] = []
    seen: set[str] = set()
    for row in rows:
        sample_id = row["sample_id"]
        if sample_id in seen:
            errors.append(f"duplicate CSV sample_id: {sample_id}")
            continue
        seen.add(sample_id)
        seed = int(row["seed"])
        metadata_path = Path(row["metadata_path"])
        if not metadata_path.is_file():
            errors.append(f"missing metadata: {metadata_path}")
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        v19 = metadata.setdefault("v19_dataset", {})
        if v19.get("sample_id") not in (None, sample_id):
            errors.append(
                f"{metadata_path}: v19_dataset.sample_id={v19.get('sample_id')!r} "
                f"does not match CSV {sample_id!r}"
            )
            continue

        source_sample_id = v19.get("source_sample_id", metadata.get("sample_id"))
        source_image_id = v19.get("source_image_id", metadata.get("image_id"))
        source_scene_id = v19.get("source_scene_id", metadata.get("scene_id"))
        source_episode_id = v19.get("source_episode_id", metadata.get("episode_id"))
        scene_id = f"{args.process_type}_s{seed:06d}"
        episode_id = f"{scene_id}_episode_001"
        expected = {
            "sample_id": sample_id,
            "image_id": sample_id,
            "scene_id": scene_id,
            "episode_id": episode_id,
        }
        v19_expected = {
            "sample_id": sample_id,
            "source_sample_id": source_sample_id,
            "source_image_id": source_image_id,
            "source_scene_id": source_scene_id,
            "source_episode_id": source_episode_id,
        }
        needs_change = any(metadata.get(k) != v for k, v in expected.items()) or any(
            v19.get(k) != v for k, v in v19_expected.items()
        )
        if not needs_change:
            continue
        changed += 1
        if args.check:
            continue
        metadata.update(expected)
        v19.update(v19_expected)
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    action = "would update" if args.check else "updated"
    print(f"{action} {changed}/{len(rows)} metadata files; unique IDs={len(seen)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
