#!/usr/bin/env python3
"""Create a CPU-only original-vs-crop VLM test set from an accepted V19 dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project_world(point, camera):
    if point is None:
        return None
    camera_to_world = np.asarray(camera["camera_pose_world"], dtype=np.float64).T
    world_to_camera = np.linalg.inv(camera_to_world)
    pc = world_to_camera @ np.r_[np.asarray(point, dtype=np.float64), 1.0]
    if pc[2] >= -1e-5:
        return None
    intr = camera["intrinsics"]
    u = float(intr["cx"] + intr["fx"] * pc[0] / -pc[2])
    v = float(intr["cy"] - intr["fy"] * pc[1] / -pc[2])
    return u, v


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", type=Path,
        default=Path("outputs/nvidia_pick_place/v62_stage_balanced_30"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("outputs/nvidia_pick_place/v62_crop_experiment"),
    )
    parser.add_argument("--margin-ratio", type=float, default=0.10)
    args = parser.parse_args()
    if not 0.0 <= args.margin_ratio <= 1.0:
        parser.error("--margin-ratio must be in [0,1]")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    with (args.source / "dataset.csv").open(newline="", encoding="utf-8") as stream:
        source_rows = list(csv.DictReader(stream))
    if len(source_rows) != 30:
        raise RuntimeError(f"expected 30 source samples, got {len(source_rows)}")

    original_dir = args.output / "test" / "original"
    cropped_dir = args.output / "test" / "cropped"
    annotation_dir = args.output / "test" / "annotations"
    for directory in (original_dir, cropped_dir, annotation_dir):
        directory.mkdir(parents=True, exist_ok=False)

    crop_rows: list[dict] = []
    manifest_rows: list[dict] = []
    validation_rows: list[dict] = []
    label_counts = Counter()
    nearest_status = Counter()

    for source_row in source_rows:
        sample_id = source_row["sample_id"]
        rgb_path = Path(source_row["image_path"])
        metadata_path = Path(source_row["metadata_path"])
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["sample_id"] != sample_id:
            raise RuntimeError(f"sample ID mismatch: {sample_id}")

        with Image.open(rgb_path) as image:
            rgb = image.convert("RGB")
            width, height = rgb.size
            masks = {}
            for actor, column in (("human", "mask_human_path"), ("robot", "mask_robot_path")):
                masks[actor] = np.asarray(Image.open(Path(source_row[column])).convert("L")) > 0
            payload_attached = metadata.get("payload", {}).get("payload_attached") is True
            if payload_attached:
                masks["payload"] = np.asarray(
                    Image.open(Path(source_row["mask_occluder_cube_path"])).convert("L")
                ) > 0
            if any(mask.shape != (height, width) for mask in masks.values()):
                raise RuntimeError(f"mask dimension mismatch: {sample_id}")
            if any(not mask.any() for mask in masks.values()):
                raise RuntimeError(f"empty required mask: {sample_id}")

            union = np.logical_or.reduce(list(masks.values()))
            ys, xs = np.nonzero(union)
            object_x0, object_y0 = int(xs.min()), int(ys.min())
            object_x1, object_y1 = int(xs.max()) + 1, int(ys.max()) + 1
            object_w, object_h = object_x1 - object_x0, object_y1 - object_y0
            margin_x = int(math.ceil(object_w * args.margin_ratio))
            margin_y = int(math.ceil(object_h * args.margin_ratio))
            crop_x0, crop_y0 = max(0, object_x0 - margin_x), max(0, object_y0 - margin_y)
            crop_x1, crop_y1 = min(width, object_x1 + margin_x), min(height, object_y1 + margin_y)
            crop_w, crop_h = crop_x1 - crop_x0, crop_y1 - crop_y0

            original_out = original_dir / f"{sample_id}.png"
            cropped_out = cropped_dir / f"{sample_id}.png"
            annotation_out = annotation_dir / f"{sample_id}.json"
            shutil.copy2(rgb_path, original_out)
            shutil.copy2(metadata_path, annotation_out)
            rgb.crop((crop_x0, crop_y0, crop_x1, crop_y1)).save(cropped_out)

        actor_validation = {}
        all_actors_included = True
        for actor, mask in masks.items():
            outside = mask.copy()
            outside[crop_y0:crop_y1, crop_x0:crop_x1] = False
            included = int(outside.sum()) == 0
            actor_validation[actor] = {
                "mask_pixels": int(mask.sum()),
                "pixels_outside_crop": int(outside.sum()),
                "fully_included": included,
            }
            all_actors_included &= included

        projected_points = {}
        all_available_points_inside = True
        for name, field in (
            ("robot_or_payload_proxy_witness", "nearest_point_robot_world_m"),
            ("human_proxy_witness", "nearest_point_human_world_m"),
        ):
            world = metadata.get("distance", {}).get(field)
            uv = project_world(world, metadata["camera"])
            if world is None:
                status, inside_original, inside_crop = "unavailable", None, None
            elif uv is None:
                status, inside_original, inside_crop = "behind_camera", False, False
                all_available_points_inside = False
            else:
                u, v = uv
                inside_original = 0.0 <= u < width and 0.0 <= v < height
                inside_crop = crop_x0 <= u < crop_x1 and crop_y0 <= v < crop_y1
                status = "inside_crop" if inside_crop else "outside_crop"
                all_available_points_inside &= inside_crop
            nearest_status[status] += 1
            projected_points[name] = {
                "world_m": world,
                "original_pixel_uv": None if uv is None else [uv[0], uv[1]],
                "crop_pixel_uv": None if uv is None else [uv[0] - crop_x0, uv[1] - crop_y0],
                "inside_original": inside_original,
                "inside_crop": inside_crop,
                "status": status,
            }

        # V17 stores closest mesh identities and distance, but not the final
        # skinned closest-point coordinates. Do not claim that unavailable audit.
        skinned_point_validation = {
            "status": "not_verifiable_missing_skinned_closest_point_coordinates",
            "note": "Available nearest-point coordinates are proxy/FCL witnesses, not V17 skinned witnesses.",
        }
        distance_gt = float(source_row["skinned_distance_m"])
        risk_label = source_row["skin_label"]
        label_counts[risk_label] += 1
        annotation_hash_match = sha256(metadata_path) == sha256(annotation_out)
        original_hash_match = sha256(rgb_path) == sha256(original_out)
        scale_x, scale_y = width / crop_w, height / crop_h

        crop_rows.append({
            "sample_id": sample_id,
            "split": "test",
            "distance_gt_m": distance_gt,
            "risk_label": risk_label,
            "payload_attached": payload_attached,
            "margin_rule": "10_percent_of_union_bbox_per_axis",
            "margin_ratio": args.margin_ratio,
            "object_bbox_x0": object_x0, "object_bbox_y0": object_y0,
            "object_bbox_x1_exclusive": object_x1, "object_bbox_y1_exclusive": object_y1,
            "crop_x0": crop_x0, "crop_y0": crop_y0,
            "crop_x1_exclusive": crop_x1, "crop_y1_exclusive": crop_y1,
            "original_width": width, "original_height": height,
            "crop_width": crop_w, "crop_height": crop_h,
            "resize_applied": False,
            "final_resize_width": "", "final_resize_height": "",
            "original_to_crop_linear_scale_x": scale_x,
            "original_to_crop_linear_scale_y": scale_y,
            "original_to_crop_area_ratio": (width * height) / (crop_w * crop_h),
            "original_image_path": str(original_out),
            "cropped_image_path": str(cropped_out),
            "annotation_path": str(annotation_out),
            "source_image_path": str(rgb_path),
            "source_metadata_path": str(metadata_path),
            "all_required_objects_fully_included": all_actors_included,
            "all_available_nearest_points_inside_crop": all_available_points_inside,
            "skinned_closest_point_validation": skinned_point_validation["status"],
            "original_sha256_match": original_hash_match,
            "annotation_sha256_match": annotation_hash_match,
        })
        for variant, image_path, image_width, image_height in (
            ("original", original_out, width, height),
            ("cropped", cropped_out, crop_w, crop_h),
        ):
            manifest_rows.append({
                "sample_id": sample_id, "split": "test", "variant": variant,
                "image_path": str(image_path), "annotation_path": str(annotation_out),
                "distance_gt_m": distance_gt, "risk_label": risk_label,
                "image_width": image_width, "image_height": image_height,
                "resize_applied": False,
            })
        validation_rows.append({
            "sample_id": sample_id,
            "actors": actor_validation,
            "all_required_objects_fully_included": all_actors_included,
            "proxy_nearest_points": projected_points,
            "all_available_proxy_nearest_points_inside_crop": all_available_points_inside,
            "skinned_nearest_point": skinned_point_validation,
            "original_sha256_match": original_hash_match,
            "annotation_sha256_match": annotation_hash_match,
        })

    write_csv(args.output / "crop_metadata.csv", crop_rows)
    write_csv(args.output / "test_manifest.csv", manifest_rows)
    crop_widths = [int(row["crop_width"]) for row in crop_rows]
    crop_heights = [int(row["crop_height"]) for row in crop_rows]
    area_ratios = [float(row["original_to_crop_area_ratio"]) for row in crop_rows]
    report = {
        "schema_version": "crop_validation_v1",
        "source_dataset": str(args.source),
        "output_dataset": str(args.output),
        "split_policy": "all_30_samples_test_only",
        "sample_count": len(crop_rows),
        "variant_image_count": len(manifest_rows),
        "label_counts": dict(label_counts),
        "crop_policy": {
            "actors": ["human", "robot", "attached_payload_if_present"],
            "margin_ratio_per_axis": args.margin_ratio,
            "uses_distance_or_risk_for_crop": False,
        },
        "resize": {
            "applied": False,
            "target_size": None,
            "reason": "No VLM model/processor input size is specified in the repository or request.",
            "aspect_ratio_preserved": True,
        },
        "validation": {
            "all_required_objects_fully_included_count": sum(
                row["all_required_objects_fully_included"] for row in validation_rows
            ),
            "all_available_proxy_nearest_points_inside_crop_count": sum(
                row["all_available_proxy_nearest_points_inside_crop"] for row in validation_rows
            ),
            "proxy_nearest_point_status_counts": dict(nearest_status),
            "skinned_nearest_point_validation": "not_verifiable_missing_coordinates",
            "original_sha256_match_count": sum(row["original_sha256_match"] for row in validation_rows),
            "annotation_sha256_match_count": sum(row["annotation_sha256_match"] for row in validation_rows),
        },
        "resolution": {
            "original": [1280, 720],
            "crop_width_min_max_mean": [min(crop_widths), max(crop_widths), sum(crop_widths)/len(crop_widths)],
            "crop_height_min_max_mean": [min(crop_heights), max(crop_heights), sum(crop_heights)/len(crop_heights)],
            "original_to_crop_area_ratio_min_max_mean": [min(area_ratios), max(area_ratios), sum(area_ratios)/len(area_ratios)],
        },
        "samples": validation_rows,
    }
    (args.output / "crop_validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "README.md").write_text(
        """# v62 Crop Experiment

This is a CPU-only post-processing dataset derived from
`outputs/nvidia_pick_place/v62_stage_balanced_30`. The source dataset and
generation code were not modified. All 30 samples are test-only.

## Crop policy

The crop is the union of Human and Robot segmentation masks, plus the payload
mask only when `payload_attached=true`. A 10% margin of the union bbox width
and height is added on each corresponding axis and clipped to the image.
Distance GT and risk labels are not used to choose the crop.

## Resize status

No target VLM model or processor input resolution was specified or discoverable.
No arbitrary resize was applied. Cropped PNGs retain their crop dimensions and
aspect ratios. Apply the selected model's official processor identically to both
original and cropped variants during evaluation.

## Nearest-point validation

The available proxy/FCL nearest-point world coordinates are projected with the
stored camera matrix and intrinsics and checked against each crop. V17 records the
authoritative skinned distance and closest mesh names but not its closest-point
coordinates, so the authoritative skinned closest point cannot be independently
tested for crop inclusion.

## Files

- `test/original/`: exact copies of 30 source RGB images
- `test/cropped/`: 30 mask-derived crops
- `test/annotations/`: exact copies of 30 source GT JSON files
- `crop_metadata.csv`: crop geometry, resolution, scale, paths, and GT mapping
- `test_manifest.csv`: 60 test rows (30 original + 30 cropped)
- `crop_validation_report.json`: per-sample and aggregate validation
""",
        encoding="utf-8",
    )
    print(json.dumps(report["validation"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
