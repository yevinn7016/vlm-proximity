#!/usr/bin/env python3
"""Apply an approved scene-family split candidate and verify protected data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


SPLITS = ("train", "val", "test")
RISKS = ("danger", "caution", "safe")
STAGES = tuple(str(i) for i in range(8))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def protected_metadata(data: dict) -> str:
    clone = json.loads(json.dumps(data))
    clone.pop("split", None)
    clone.get("v19_dataset", {}).pop("split", None)
    blob = json.dumps(clone, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    workspace = args.workspace_root.resolve()
    report = root / "postprocess_review"
    candidate_path = report / "split_candidate.csv"
    backup_path = report / "split_backup.csv"
    if not candidate_path.is_file() or not backup_path.is_file():
        raise RuntimeError("Approved candidate or original split backup is missing")

    with (root / "dataset.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        rows = list(reader)
    with candidate_path.open(newline="", encoding="utf-8") as stream:
        candidate_rows = list(csv.DictReader(stream))
    candidate = {row["sample_id"]: row["candidate_split"] for row in candidate_rows}
    if len(candidate) != len(rows) or set(candidate) != {row["sample_id"] for row in rows}:
        raise RuntimeError("Candidate/sample mismatch")

    # Pre-application protected baselines.
    rgb_before = {row["sample_id"]: digest(workspace / row["image_path"]) for row in rows}
    payload_before = {}
    metadata_before = {}
    gt_before = {}
    csv_before = {}
    for row in rows:
        sid = row["sample_id"]
        csv_before[sid] = tuple((key, value) for key, value in row.items() if key != "split")
        metadata_path = workspace / row["metadata_path"]
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata_before[sid] = protected_metadata(data)
        gt_before[sid] = (
            data["v17_skinned_surface_audit"]["skinned_distance_m"],
            data["v17_skinned_surface_audit"]["skinned_proximity_label"],
            data["distance"]["boundary_margin_m"],
        )
        if data["payload"]["payload_attached"]:
            payload_path = workspace / data["visibility"]["payload_mask_path"]
            payload_before[sid] = digest(payload_path)

    stats_path = root / "generation_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    stats_backup = report / "scene_split_summary_backup.json"
    if not stats_backup.exists():
        stats_backup.write_text(
            json.dumps(stats["scene_split"], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    # Surgical JSON replacements preserve every non-split byte.
    for row in rows:
        sid = row["sample_id"]
        new_split = candidate[sid]
        if new_split not in SPLITS:
            raise RuntimeError(f"Invalid candidate split for {sid}: {new_split}")
        old_split = row["split"]
        metadata_path = workspace / row["metadata_path"]
        raw = metadata_path.read_text(encoding="utf-8")
        old_token = f'"split": "{old_split}"'
        new_token = f'"split": "{new_split}"'
        if raw.count(old_token) != 2:
            raise RuntimeError(f"Expected exactly two split fields for {sid}")
        if old_split != new_split:
            metadata_path.write_text(raw.replace(old_token, new_token), encoding="utf-8")
        row["split"] = new_split

    with (root / "dataset.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    family_splits = defaultdict(set)
    split_counts = Counter()
    family_counts = Counter()
    coverage = defaultdict(lambda: {"risk": set(), "stage": set(), "combo": set(), "human_model": set()})
    family_by_split = defaultdict(set)
    skinned_links = Counter()
    skinned_links_by_split = {split: Counter() for split in SPLITS}
    protected_ok = gt_ok = split_ok = True
    for row in rows:
        sid = row["sample_id"]
        split = row["split"]
        family = row["scene_family_id"]
        family_splits[family].add(split)
        family_by_split[split].add(family)
        split_counts[split] += 1
        coverage[split]["risk"].add(row["skin_label"])
        coverage[split]["stage"].add(row["robot_task_stage_index"])
        coverage[split]["combo"].add((row["skin_label"], row["robot_task_stage_index"]))
        coverage[split]["human_model"].add(row["human_model_id"])
        data = json.loads((workspace / row["metadata_path"]).read_text(encoding="utf-8"))
        split_ok &= data["split"] == split and data["v19_dataset"]["split"] == split
        protected_ok &= protected_metadata(data) == metadata_before[sid]
        gt_ok &= gt_before[sid] == (
            data["v17_skinned_surface_audit"]["skinned_distance_m"],
            data["v17_skinned_surface_audit"]["skinned_proximity_label"],
            data["distance"]["boundary_margin_m"],
        )
        link = data["v17_skinned_surface_audit"].get("skinned_closest_robot")
        skinned_links[link] += 1
        skinned_links_by_split[split][link] += 1

    family_counts.update({split: len(family_by_split[split]) for split in SPLITS})
    stats["scene_split"] = {
        "policy": "approved_stratified_scene_family_group_split_seed_20261202",
        "ratios": {"train": 8, "val": 1, "test": 1},
        "family_definition": "process+layout+robot_stage+human_model+animation; seed/camera/lighting/positions excluded",
        "sample_counts": dict(split_counts),
        "family_counts": dict(family_counts),
        "cross_split_family_overlap": any(len(value) > 1 for value in family_splits.values()),
        "all_risk_stage_combinations_per_split": {
            split: len(coverage[split]["combo"]) == 24 for split in SPLITS
        },
        "assignment_manifest": str(candidate_path.relative_to(workspace)),
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with (root / "dataset.csv").open(newline="", encoding="utf-8") as stream:
        post_rows = list(csv.DictReader(stream))
    csv_protected_ok = all(
        tuple((key, value) for key, value in row.items() if key != "split") == csv_before[row["sample_id"]]
        for row in post_rows
    )
    rgb_after = {row["sample_id"]: digest(workspace / row["image_path"]) for row in post_rows}
    payload_after = {}
    for row in post_rows:
        data = json.loads((workspace / row["metadata_path"]).read_text(encoding="utf-8"))
        if data["payload"]["payload_attached"]:
            payload_after[row["sample_id"]] = digest(workspace / data["visibility"]["payload_mask_path"])

    result = {
        "applied": True,
        "split_counts": dict(split_counts),
        "family_counts": dict(family_counts),
        "cross_split_family_overlap_count": sum(len(value) > 1 for value in family_splits.values()),
        "coverage": {
            split: {key: len(value) for key, value in coverage[split].items()} for split in SPLITS
        },
        "integrity": {
            "rgb_sha256_unchanged": rgb_before == rgb_after,
            "payload_sha256_unchanged": payload_before == payload_after,
            "payload_mask_count": len(payload_after),
            "distance_gt_and_risk_unchanged": gt_ok,
            "metadata_except_split_unchanged": protected_ok,
            "csv_except_split_unchanged": csv_protected_ok,
            "csv_json_split_consistent": split_ok,
        },
        "skinned_closest_robot_distribution": dict(skinned_links),
        "skinned_closest_robot_distribution_by_split": {
            split: dict(skinned_links_by_split[split]) for split in SPLITS
        },
    }
    required = [
        result["cross_split_family_overlap_count"] == 0,
        all(result["coverage"][split]["risk"] == 3 for split in SPLITS),
        all(result["coverage"][split]["stage"] == 8 for split in SPLITS),
        all(result["coverage"][split]["combo"] == 24 for split in SPLITS),
        all(result["integrity"].values()),
    ]
    if not all(required):
        raise RuntimeError(json.dumps(result, ensure_ascii=False))
    (report / "final_split_validation.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    comparison_path = report / "split_comparison.json"
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    comparison["candidate_applied"] = True
    comparison["applied_manifest"] = str(candidate_path.relative_to(workspace))
    comparison_path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
