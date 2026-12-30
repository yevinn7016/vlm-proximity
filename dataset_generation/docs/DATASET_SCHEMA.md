# Dataset schema notes

The existing tools consume dataset.csv plus per-sample metadata JSON and RGB,
visible/reference segmentation masks and optional review overlays.
Identifiers include sample_id, seed, scene_id, episode_id and scene_family_id.
Scene family groups structural factors; it is the unit for leakage-free splits.
Use process_type together with sample_id for future cross-process identifiers.

Distances are metres; absolute Proxy–Skinned error is centimetres.
Final proximity labels use the Skinned audit distance. Camera intrinsics,
resolution, pose and witness world coordinates are recorded in the raw metadata.
Attached Payload participates in GT; detached Payload is excluded.

The optional dataset_schema/schema_v12.py adapter is not the source generator's
native metadata schema. Do not silently convert archived per-image metadata.
