#!/usr/bin/env python3
"""Repair archived payload masks and propose (but do not apply) a grouped split.

This tool deliberately leaves RGB, distance GT, risk labels, dataset.csv split values,
and metadata split values untouched.  Its only in-place metadata edit is the archived
payload mask path for samples with an attached payload.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


SPLITS = ("train", "val", "test")
RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
RISKS = ("danger", "caution", "safe")
STAGES = tuple(str(i) for i in range(8))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def mask_info(path: Path) -> dict:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        size = list(image.size)
        mode = image.mode
        nonzero = sum(1 for value in image.getdata() if value != 0)
    return {
        "sha256": sha256(path),
        "width": size[0],
        "height": size[1],
        "mode": mode,
        "nonzero_pixels": nonzero,
    }


def protected_metadata_digest(data: dict) -> str:
    clone = json.loads(json.dumps(data))
    clone.get("visibility", {}).pop("payload_mask_path", None)
    blob = json.dumps(clone, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def distributions(rows: list[dict], assignments: dict[str, str] | None = None) -> dict:
    out = {}
    for split in SPLITS:
        subset = [
            row for row in rows
            if (assignments.get(row["scene_family_id"], row["split"]) if assignments else row["split"])
            == split
        ]
        out[split] = {
            "count": len(subset),
            "ratio": len(subset) / len(rows),
            "family_count": len({row["scene_family_id"] for row in subset}),
            "risk": dict(Counter(row["skin_label"] for row in subset)),
            "stage": dict(Counter(row["robot_task_stage_index"] for row in subset)),
            "risk_stage": dict(Counter(
                f'{row["skin_label"]}|{row["robot_task_stage_index"]}' for row in subset
            )),
            "human_model": dict(Counter(row["human_model_id"] for row in subset)),
        }
    return out


def candidate_score(dist: dict, total: int, human_models: tuple[str, ...]) -> tuple:
    missing_risk = sum(r not in dist[s]["risk"] for s in SPLITS for r in RISKS)
    missing_stage = sum(st not in dist[s]["stage"] for s in SPLITS for st in STAGES)
    combos = tuple(f"{r}|{st}" for r in RISKS for st in STAGES)
    missing_combo = sum(c not in dist[s]["risk_stage"] for s in SPLITS for c in combos)
    missing_model = sum(m not in dist[s]["human_model"] for s in SPLITS for m in human_models)
    size_error = sum(abs(dist[s]["count"] - RATIOS[s] * total) for s in SPLITS)
    # After hard coverage, prefer balanced risk/stage/model counts within each split.
    balance = 0.0
    for s in SPLITS:
        n = dist[s]["count"]
        for r in RISKS:
            balance += abs(dist[s]["risk"].get(r, 0) - n / len(RISKS))
        for st in STAGES:
            balance += abs(dist[s]["stage"].get(st, 0) - n / len(STAGES))
        for model in human_models:
            balance += abs(dist[s]["human_model"].get(model, 0) - n / len(human_models))
    return (missing_risk, missing_stage, missing_combo, missing_model, size_error, balance)


def propose_split(rows: list[dict], seed: int, trials: int) -> tuple[dict[str, str], dict, tuple]:
    families = sorted({row["scene_family_id"] for row in rows})
    human_models = tuple(sorted({row["human_model_id"] for row in rows}))
    rng = random.Random(seed)
    best = None
    best_dist = None
    best_score = None
    # Deterministic Monte-Carlo stratified group search. Assignment is always at
    # scene_family_id granularity; samples are never assigned independently.
    for _ in range(trials):
        assignment = {}
        shuffled = families[:]
        rng.shuffle(shuffled)
        for family in shuffled:
            x = rng.random()
            assignment[family] = "train" if x < 0.8 else ("val" if x < 0.9 else "test")
        dist = distributions(rows, assignment)
        score = candidate_score(dist, len(rows), human_models)
        if best_score is None or score < best_score:
            best, best_dist, best_score = assignment, dist, score
    assert best is not None
    return best, best_dist, best_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--trials", type=int, default=100000)
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    workspace = args.workspace_root.resolve()
    report_dir = root / "postprocess_review"
    payload_dir = root / "masks" / "payload"
    report_dir.mkdir(parents=True, exist_ok=True)
    payload_dir.mkdir(parents=True, exist_ok=True)

    with (root / "dataset.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    # Immutable baseline and split backup.
    rgb_before = {row["sample_id"]: sha256(workspace / row["image_path"]) for row in rows}
    gt_before = {}
    metadata_before = {}
    with (report_dir / "split_backup.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["sample_id", "scene_family_id", "scene_id", "episode_id", "seed", "split"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fields})

    recovery_rows = []
    world_rows = []
    for row in rows:
        metadata_path = workspace / row["metadata_path"]
        raw = metadata_path.read_text(encoding="utf-8")
        data = json.loads(raw)
        metadata_before[row["sample_id"]] = protected_metadata_digest(data)
        gt_before[row["sample_id"]] = (
            data["v17_skinned_surface_audit"]["skinned_distance_m"],
            data["v17_skinned_surface_audit"]["skinned_proximity_label"],
            data["distance"]["boundary_margin_m"],
        )

        if data["distance"].get("closest_component") == "world":
            world_rows.append({
                "sample_id": row["sample_id"],
                "stage": row["robot_task_stage_index"],
                "payload_attached": data["payload"]["payload_attached"],
                "legacy_closest_component": "world",
                "skinned_closest_robot": data["v17_skinned_surface_audit"].get("skinned_closest_robot"),
                "interpretation": "fixed_robot_base_link_visual_mesh",
            })

        if not data["payload"]["payload_attached"]:
            continue
        old_value = data["visibility"].get("payload_mask_path")
        if not old_value:
            raise RuntimeError(f"Missing archived payload path: {row['sample_id']}")
        source = workspace / old_value
        target = payload_dir / f"{row['sample_id']}.png"
        source_info = mask_info(source)
        expected_pixels = int(data["visibility"]["payload_visible_pixels"])
        if source_info["nonzero_pixels"] != expected_pixels:
            raise RuntimeError(f"Payload pixel mismatch: {row['sample_id']}")
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
        target_info = mask_info(target)
        if source_info != target_info:
            raise RuntimeError(f"Payload copy mismatch: {row['sample_id']}")
        new_value = str(target.relative_to(workspace))
        # Surgical replacement preserves formatting and every unrelated value.
        old_json = json.dumps(old_value, ensure_ascii=False)
        new_json = json.dumps(new_value, ensure_ascii=False)
        if raw.count(old_json) != 1:
            raise RuntimeError(f"Expected one payload path occurrence: {row['sample_id']}")
        metadata_path.write_text(raw.replace(old_json, new_json, 1), encoding="utf-8")
        recovery_rows.append({
            "sample_id": row["sample_id"], "source_path": old_value,
            "target_path": new_value, "source_sha256": source_info["sha256"],
            "target_sha256": target_info["sha256"], "width": target_info["width"],
            "height": target_info["height"], "nonzero_pixels": target_info["nonzero_pixels"],
            "visible_pixels_recorded": expected_pixels, "verified": True,
        })

    with (report_dir / "payload_recovery_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(recovery_rows[0]))
        writer.writeheader(); writer.writerows(recovery_rows)
    with (report_dir / "world_component_audit.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(world_rows[0]))
        writer.writeheader(); writer.writerows(world_rows)

    candidate, candidate_dist, score = propose_split(rows, args.seed, args.trials)
    existing_dist = distributions(rows)
    with (report_dir / "split_candidate.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["sample_id", "scene_family_id", "old_split", "candidate_split"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "sample_id": row["sample_id"], "scene_family_id": row["scene_family_id"],
                "old_split": row["split"], "candidate_split": candidate[row["scene_family_id"]],
            })

    # Postconditions: RGB, protected metadata/GT and existing split remain unchanged.
    rgb_after = {row["sample_id"]: sha256(workspace / row["image_path"]) for row in rows}
    protected_ok = True
    gt_ok = True
    split_ok = True
    for row in rows:
        data = json.loads((workspace / row["metadata_path"]).read_text(encoding="utf-8"))
        protected_ok &= protected_metadata_digest(data) == metadata_before[row["sample_id"]]
        gt_ok &= gt_before[row["sample_id"]] == (
            data["v17_skinned_surface_audit"]["skinned_distance_m"],
            data["v17_skinned_surface_audit"]["skinned_proximity_label"],
            data["distance"]["boundary_margin_m"],
        )
        split_ok &= data["split"] == row["split"] and data["v19_dataset"]["split"] == row["split"]

    comparison = {
        "candidate_applied": False,
        "algorithm": "deterministic_scene_family_group_monte_carlo_stratification",
        "seed": args.seed,
        "trials_limit": args.trials,
        "score": list(score),
        "score_fields": ["missing_risk", "missing_stage", "missing_risk_stage_combo", "missing_human_model", "absolute_size_error", "balance_error"],
        "existing": existing_dist,
        "candidate": candidate_dist,
        "cross_split_family_overlap": False,
    }
    (report_dir / "split_comparison.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    integrity = {
        "rgb_count": len(rgb_before), "rgb_sha256_unchanged": rgb_before == rgb_after,
        "protected_metadata_unchanged": protected_ok, "distance_gt_and_risk_unchanged": gt_ok,
        "existing_split_unchanged": split_ok, "payload_masks_recovered": len(recovery_rows),
        "payload_all_verified": all(row["verified"] for row in recovery_rows),
        "world_component_samples": len(world_rows),
    }
    (report_dir / "integrity_report.json").write_text(
        json.dumps(integrity, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"integrity": integrity, "candidate_score": score, "candidate": candidate_dist}, ensure_ascii=False))


if __name__ == "__main__":
    main()
