import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

root = Path("outputs/nvidia_pick_place/v19_schema_test")
out_dir = root / "alignment_review"
out_dir.mkdir(parents=True, exist_ok=True)

def project(point, camera):
    c2w = np.asarray(camera["camera_pose_world"], dtype=float).T
    w2c = np.linalg.inv(c2w)

    p = w2c @ np.array([*point, 1.0])
    if p[2] >= -1e-5:
        return None

    intr = camera["intrinsics"]
    z = -p[2]

    u = intr["cx"] + intr["fx"] * p[0] / z
    v = intr["cy"] - intr["fy"] * p[1] / z
    return (float(u), float(v))

count = 0

for meta_path in sorted((root / "metadata").glob("*.json")):
    with meta_path.open(encoding="utf-8") as f:
        d = json.load(f)

    image_path = Path(d["image_path"])
    if not image_path.is_file():
        image_path = root / "images" / (meta_path.stem + ".png")

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    human = d["human"]
    robot = d["robot"]
    camera = d["camera"]

    joints = human["skeleton_joint_world_m"]

    points = {
        "Pelvis": (human["pelvis_world_m"], "red"),
        "Head": (joints["Head"], "yellow"),
        "Left hand": (joints["L_Hand"], "lime"),
        "Right hand": (joints["R_Hand"], "cyan"),
        "Old TCP": (robot["tcp_world_m"], "magenta"),
    }

    print(f"\n[{meta_path.stem}]")

    for label, (xyz, color) in points.items():
        uv = project(xyz, camera)
        print(f"{label}: {uv}")

        if uv is None:
            continue

        x, y = uv
        if not (0 <= x < image.width and 0 <= y < image.height):
            continue

        r = 7
        draw.ellipse(
            (x-r, y-r, x+r, y+r),
            outline=color,
            width=3,
        )
        draw.text((x+10, y-10), label, fill=color)

    out_path = out_dir / (meta_path.stem + "_alignment.png")
    image.save(out_path)
    count += 1

print(f"\nCreated {count} alignment review images")
print("Output:", out_dir)
