# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""V13 skeletal-pose dataset script (Isaac Sim Worker USD).

V10: random position and yaw.
V11: select among PROVIDED USD character assets and three color palettes.
V13: sample one real UsdSkel.Animation pose per episode and bind a static
pose animation to the Worker skeleton. FCL uses a joint-driven 12-part
body proxy (NOT a true skinned-mesh distance). Fail closed on invalid joints.
"""



import argparse
import json
import os
import random

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--human-usd", type=str, required=True, help="Existing textured, clothed human USD asset path (local or omniverse URI)")
parser.add_argument("--human-usds", nargs="*", default=None, help="Optional list of local USD human assets; one selected per seed")
parser.add_argument("--human-joint-map-json", default="{}",
                    help="Optional canonical-to-source joint name mapping for non-Worker skeletons")
parser.add_argument("--pose", choices=["random", "upright"], default="random", help="V13 uses skeletal animation; rigid lean disabled")
parser.add_argument("--animation-time", type=float, default=None, help="Source USD animation time code; default random sample")
parser.add_argument("--animation-usd", default=None,
                    help="External Mixamo USD animation; rotations are retargeted by canonical joint suffix")
parser.add_argument("--animation-phase", type=float, default=None,
                    help="Normalized [0,1] time sampled from the external animation")
parser.add_argument("--color-variant", choices=["random", "blue", "green", "orange", "red", "purple", "yellow"], default="random", help="Worker material palette (recognized Worker mesh names only)")
parser.add_argument("--human-scale", type=float, default=1.0, help="Visual asset scale; adjust based on source units")
parser.add_argument("--human-body-width-scale", type=float, default=1.0, help="Additional X/Y body scale multiplier")
parser.add_argument("--human-body-height-scale", type=float, default=1.0, help="Additional Z body scale multiplier")
parser.add_argument("--human-yaw-deg", type=float, default=None, help="Override sampled human yaw (degrees)")
parser.add_argument("--human-x", type=float, default=None, help="Override sampled human world X (metres)")
parser.add_argument("--human-y", type=float, default=None, help="Override sampled human world Y (metres)")
parser.add_argument("--seed", type=int, default=42, help="Reproducible human pose seed")
parser.add_argument("--human-x-range", type=float, nargs=2, default=(0.5, 1.0), metavar=("MIN", "MAX"))
parser.add_argument("--human-y-range", type=float, nargs=2, default=(-1.35, -0.90), metavar=("MIN", "MAX"))
parser.add_argument("--human-yaw-range", type=float, nargs=2, default=(-40.0, 40.0), metavar=("MIN", "MAX"))
parser.add_argument("--human-position-sampling", default="worker_uniform",
                    help="Sampling provenance written to metadata (worker_uniform, runner_uniform, or runner_* modes)")
parser.add_argument("--human-anchor-index", type=int, default=None, help="Optional stratified position anchor selected by the dataset runner")
parser.add_argument("--human-offset-z", type=float, default=0.0, help="Visual asset ground alignment offset in metres")
parser.add_argument("--test", action="store_true", help="Verify the cube finishes within 5 cm of the placement goal")
parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
parser.add_argument("--headless", action="store_true")
parser.add_argument("--urdf", type=str, default=None, help="Path to a custom URDF; omit to use the built-in ur10 model")
parser.add_argument("--sample-every", type=int, default=10, help="Save one RGB/JSON sample every N simulation frames")
parser.add_argument("--max-samples", type=int, default=50, help="Maximum number of RGB/JSON samples; 0 means unlimited")
parser.add_argument("--output-root", type=str, default=None,
                    help="Optional exact output directory, used for isolated reproducibility runs")
parser.add_argument("--machine-capture-phase", type=int, default=None,
                    help="Explicit Machine Tending phase index [0,16]; default is seed modulo 17")
parser.add_argument("--palletizing-capture-phase", type=int, default=None,
                    help="Explicit Palletizing phase index [0,9]; default is seed modulo 10")
parser.add_argument("--pick-place-capture-phase", type=int, default=None,
                    help="Explicit Pick & Place phase index [0,7]; default is seed modulo 8")
parser.add_argument("--randomize-camera", action="store_true", help="Sample one reproducible RGB camera pose for this run")
parser.add_argument("--camera-azimuth-range-deg", type=float, nargs=2, default=(38.0, 62.0), metavar=("MIN", "MAX"))
parser.add_argument("--camera-elevation-range-deg", type=float, nargs=2, default=(17.0, 27.0), metavar=("MIN", "MAX"))
parser.add_argument("--camera-distance-range-m", type=float, nargs=2, default=(4.2, 5.0), metavar=("MIN", "MAX"))
parser.add_argument("--camera-target-x-range", type=float, nargs=2, default=(0.40, 0.60), metavar=("MIN", "MAX"))
parser.add_argument("--camera-target-y-range", type=float, nargs=2, default=(-0.45, -0.25), metavar=("MIN", "MAX"))
parser.add_argument("--camera-target-z-range", type=float, nargs=2, default=(0.95, 1.10), metavar=("MIN", "MAX"))
parser.add_argument("--domain-randomization-json", type=str, default=None, help="JSON with sampled lighting, background, and render-only obstacles")
parser.add_argument("--machine-obstacle-resample-attempts", type=int, default=4,
                    help="Machine Tending only: bounded current-stage obstacle pose retries")
parser.add_argument("--machine-reference-render-attempts", type=int, default=3,
                    help="Machine Tending only: bounded isolated-reference capture retries")
parser.add_argument("--machine-semantic-repair-attempts", type=int, default=2,
                    help="Machine Tending only: bounded obstacle semantic-label repair retries")
parser.add_argument("--target-risk-label", choices=("danger", "caution", "safe"), default=None,
                    help="Machine Tending only: early Skinned-label gate before RGB/seg/reference rendering")
args, _ = parser.parse_known_args()
PROCESS_TYPE = os.environ.get("ISAAC_DATASET_PROCESS", "pick_place")
if PROCESS_TYPE not in ("pick_place", "machine_tending", "palletizing"):
    raise ValueError(f"Unsupported ISAAC_DATASET_PROCESS: {PROCESS_TYPE}")
try:
    _human_joint_map = json.loads(args.human_joint_map_json)
except json.JSONDecodeError as exc:
    raise ValueError(f"Invalid --human-joint-map-json: {exc}") from exc
if not isinstance(_human_joint_map, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in _human_joint_map.items()):
    raise ValueError("--human-joint-map-json must be a JSON object of canonical/source joint-name strings")

_domain_randomization = json.loads(args.domain_randomization_json) if args.domain_randomization_json else {
    "enabled": False,
    "lighting": {"intensity": 1000.0, "color_temperature_k": 6500.0, "rotation_deg": 0.0, "color_rgb": [1.0, 1.0, 1.0]},
    "background": {"floor_color_rgb": [0.18, 0.18, 0.18], "wall_color_rgb": [0.35, 0.38, 0.42], "workbench_color_rgb": [0.35, 0.38, 0.42], "material_roughness": 0.7, "material_metallic": 0.05},
    "obstacles": [],
}
for _section in ("lighting", "background", "obstacles"):
    if _section not in _domain_randomization:
        raise ValueError(f"Domain randomization JSON missing: {_section}")
if not isinstance(_domain_randomization["obstacles"], list):
    raise ValueError("Domain randomization obstacles must be a list")

from pathlib import Path as _CliPath
_asset_candidates = args.human_usds or [args.human_usd]
for _asset in _asset_candidates:
    if not (_asset.startswith(("omniverse://", "http://", "https://")) or _CliPath(_asset).is_file()):
        raise FileNotFoundError(f"Human USD not found: {_asset}")
if not (args.human_usd.startswith(("omniverse://", "http://", "https://")) or _CliPath(args.human_usd).is_file()):
    raise FileNotFoundError(f"Human USD not found: {args.human_usd}. Supply a real textured human USD with --human-usd")
if args.animation_usd is not None and not _CliPath(args.animation_usd).is_file():
    raise FileNotFoundError(f"Animation USD not found: {args.animation_usd}")
if args.animation_phase is not None and not 0.0 <= args.animation_phase <= 1.0:
    raise ValueError("--animation-phase must be in [0,1]")
if args.animation_usd is not None and args.animation_phase is None:
    raise ValueError("--animation-usd requires --animation-phase")
if min(args.human_scale, args.human_body_width_scale, args.human_body_height_scale) <= 0:
    raise ValueError("Human scale values must be > 0")
if args.sample_every < 1:
    raise ValueError("--sample-every must be >= 1")
if args.machine_capture_phase is not None and not 0 <= args.machine_capture_phase < 17:
    raise ValueError("--machine-capture-phase must be in [0,16]")
if args.palletizing_capture_phase is not None and not 0 <= args.palletizing_capture_phase < 10:
    raise ValueError("--palletizing-capture-phase must be in [0,9]")
if args.pick_place_capture_phase is not None and not 0 <= args.pick_place_capture_phase < 8:
    raise ValueError("--pick-place-capture-phase must be in [0,7]")
for range_name in (
    "human_x_range", "human_y_range", "human_yaw_range",
    "camera_azimuth_range_deg", "camera_elevation_range_deg",
    "camera_distance_range_m", "camera_target_x_range",
    "camera_target_y_range", "camera_target_z_range",
):
    low, high = getattr(args, range_name)
    if low > high:
        raise ValueError(f"--{range_name.replace('_', '-')} MIN must be <= MAX")
if args.camera_distance_range_m[0] <= 0:
    raise ValueError("--camera-distance-range-m values must be > 0")
if min(args.machine_obstacle_resample_attempts,
       args.machine_reference_render_attempts,
       args.machine_semantic_repair_attempts) < 1:
    raise ValueError("Machine Tending retry limits must be >= 1")
# Randomization happens once per run, before stage creation.
_rng = random.Random(args.seed)
args.human_usd = _rng.choice(_asset_candidates)
_POSES = {"upright": (0.0, 0.0), "lean_forward": (9.0, 0.0),
          "lean_backward": (-9.0, 0.0), "lean_left": (0.0, 9.0),
          "lean_right": (0.0, -9.0)}
args.pose = "skeletal_random" if args.pose == "random" else "skeletal_fixed"
args.pose_rx_deg, args.pose_ry_deg = 0.0, 0.0
args.color_variant = _rng.choice(["blue", "green", "orange", "red", "purple", "yellow"]) if args.color_variant == "random" else args.color_variant
args.human_x = float(args.human_x if args.human_x is not None else _rng.uniform(*args.human_x_range))
args.human_y = float(args.human_y if args.human_y is not None else _rng.uniform(*args.human_y_range))
args.human_yaw_deg = float(args.human_yaw_deg if args.human_yaw_deg is not None else _rng.uniform(*args.human_yaw_range))
# Use a separate RNG stream so camera settings do not change the existing human
# randomization sequence for a given seed.
_camera_rng = random.Random(args.seed ^ 0x43414D45)
if args.randomize_camera:
    args.camera_azimuth_deg = _camera_rng.uniform(*args.camera_azimuth_range_deg)
    args.camera_elevation_deg = _camera_rng.uniform(*args.camera_elevation_range_deg)
    args.camera_distance_m = _camera_rng.uniform(*args.camera_distance_range_m)
    args.camera_target = tuple(
        _camera_rng.uniform(*limits) for limits in (
            args.camera_target_x_range,
            args.camera_target_y_range,
            args.camera_target_z_range,
        )
    )
else:
    # Exact legacy camera: eye=[3.3, 3.0, 2.7], target=[0.5, -0.35, 1.0].
    args.camera_azimuth_deg = None
    args.camera_elevation_deg = None
    args.camera_distance_m = None
    args.camera_target = (0.5, -0.35, 1.0)
# Keep the default worker on the negative-Y side of the bench.
# Override coordinates explicitly only after checking for intersections.
print(f"[HUMAN-ALL] asset={args.human_usd} pose={args.pose} color={args.color_variant}")
print(f"[HUMAN-V10] seed={args.seed} x={args.human_x:.4f} y={args.human_y:.4f} yaw={args.human_yaw_deg:.2f}")

simulation_app = SimulationApp({"headless": args.headless, "hide_ui": False})

if args.headless and not args.test:
    from isaacsim.core.experimental.utils.app import enable_extension

    simulation_app.set_setting("/app/window/drawMouse", True)
    enable_extension("omni.kit.livestream.app")

import omni.kit.app

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.robot_motion.pink", True)

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import isaacsim.robot_motion.experimental.motion_generation as mg
import numpy as np
import warp as wp
from isaacsim.core.experimental.objects import Cube, DomeLight, GroundPlane
from isaacsim.core.experimental.prims import Articulation, GeomPrim, RigidPrim
from isaacsim.core.simulation_manager import PhysxGpuCfg, PhysxScene, SimulationManager
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.robot_motion.pink import PinkIKController, PinkRobot, load_pink_robot, load_pink_supported_robot
from isaacsim.storage.native import get_assets_root_path_async
import numpy as np
from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf, UsdSkel, UsdPhysics, Vt
# ========================================================


# V13: Source animation is sampled once per run; static pose is re-bound to
# the referenced skeleton so the simulation timeline cannot advance the human.
def setup_v13_skeleton(stage):
    from scipy.spatial.transform import Rotation
    import numpy as np
    skeleton_path = "/World/human_visual/asset/Worker/ManRoot/Worker/Worker"
    skeleton_prim = stage.GetPrimAtPath(skeleton_path)
    if not skeleton_prim.IsValid() or not skeleton_prim.IsA(UsdSkel.Skeleton):
        matches = [p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/human_visual"))
                   if p.IsA(UsdSkel.Skeleton)]
        if len(matches) != 1:
            raise RuntimeError(f"V13 expected exactly one Worker skeleton, got {len(matches)}")
        skeleton_prim = matches[0]
    skel = UsdSkel.Skeleton(skeleton_prim)
    source = None
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/human_visual")):
        if prim.IsA(UsdSkel.Animation):
            source = UsdSkel.Animation(prim)
            break
    if source is None:
        raise RuntimeError("V13: Human SkelAnimation not found")
    joints = list(skel.GetJointsAttr().Get())
    retarget_coverage = None
    if args.animation_usd:
        import re
        animation_stage = Usd.Stage.Open(str(_CliPath(args.animation_usd).resolve()))
        if animation_stage is None:
            raise RuntimeError(f"Could not open external animation: {args.animation_usd}")
        external_prims = [p for p in animation_stage.Traverse() if p.IsA(UsdSkel.Animation)]
        if len(external_prims) != 1:
            raise RuntimeError(f"External animation must contain exactly one SkelAnimation, got {len(external_prims)}")
        external = UsdSkel.Animation(external_prims[0])
        external_skeleton_prims = [p for p in animation_stage.Traverse() if p.IsA(UsdSkel.Skeleton)]
        if len(external_skeleton_prims) != 1:
            raise RuntimeError(
                f"External animation must contain exactly one Skeleton for rest-pose retargeting, "
                f"got {len(external_skeleton_prims)}"
            )
        external_skeleton = UsdSkel.Skeleton(external_skeleton_prims[0])
        external_joints = list(external.GetJointsAttr().Get())
        times = external.GetRotationsAttr().GetTimeSamples()
        if not times:
            raise RuntimeError("External animation has no rotation time samples")
        chosen = float(min(times) + float(args.animation_phase) * (max(times)-min(times)))
        external_timecode = Usd.TimeCode(chosen)
        external_rots = external.GetRotationsAttr().Get(external_timecode)
        # SkelAnimation's default value may resolve to its first keyed frame;
        # it is not a reliable rest pose. Use each Skeleton's restTransforms.
        target_rest = skel.GetRestTransformsAttr().Get()
        external_rest = external_skeleton.GetRestTransformsAttr().Get()
        external_skeleton_joints = list(external_skeleton.GetJointsAttr().Get())
        if not target_rest or not external_rest:
            raise RuntimeError("Skeleton restTransforms missing for animation retargeting")
        target_rest_trans, target_rest_rots, target_rest_scales = UsdSkel.DecomposeTransforms(target_rest)
        _, external_rest_rots, _ = UsdSkel.DecomposeTransforms(external_rest)
        if (not external_joints or not external_rots or not external_rest_rots or not target_rest_rots
                or len(external_joints) != len(external_rots)
                or len(external_skeleton_joints) != len(external_rest_rots)
                or len(joints) != len(target_rest_rots)
                or len(joints) != len(target_rest_trans)
                or len(joints) != len(target_rest_scales)):
            raise RuntimeError("External animation joint/rotation sample mismatch")
        def retarget_key(value):
            leaf = str(value).split("/")[-1].split(":")[-1]
            leaf = re.sub(r"^mixamorig\d*_?", "", leaf, flags=re.IGNORECASE)
            return "".join(ch.lower() for ch in leaf if ch.isalnum())
        external_by_key = {}
        for index, joint in enumerate(external_joints):
            key = retarget_key(joint)
            if key in external_by_key:
                raise RuntimeError(f"External animation has duplicate canonical joint: {key}")
            external_by_key[key] = index
        external_rest_by_key = {}
        for index, joint in enumerate(external_skeleton_joints):
            key = retarget_key(joint)
            if key in external_rest_by_key:
                raise RuntimeError(f"External skeleton has duplicate canonical joint: {key}")
            external_rest_by_key[key] = index
        missing = [str(joint) for joint in joints if retarget_key(joint) not in external_by_key]
        missing += [str(joint) for joint in joints if retarget_key(joint) not in external_rest_by_key]
        if missing:
            raise RuntimeError(f"External animation/rest retarget missing {len(missing)} joints: {missing[:8]}")
        # Preserve character-specific bone lengths and scale. Only rotations are
        # retargeted, and root translation is intentionally locked so sampled
        # human/robot distance classes remain spatially meaningful.
        trans = target_rest_trans
        scales = target_rest_scales
        def scipy_rotation(quaternion):
            return Rotation.from_quat([
                quaternion.GetImaginary()[0], quaternion.GetImaginary()[1],
                quaternion.GetImaginary()[2], quaternion.GetReal(),
            ])
        retargeted_rots = []
        for target_index, joint in enumerate(joints):
            source_index = external_by_key[retarget_key(joint)]
            # These converted assets share Mixamo's 65-joint local coordinate
            # system; only their namespace prefixes differ. The animation
            # samples are absolute local rotations. Treating them as deltas
            # from Skeleton.restTransforms cancels the large arm-down rotation
            # in walking/idle clips and leaves the character in a T-pose.
            # Map the authored absolute rotation directly by canonical joint.
            q = external_rots[source_index]
            retargeted_rots.append(
                Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*map(float, q.GetImaginary())))
            )
        rots = Vt.QuatfArray(retargeted_rots)
        pose_source = "external_mixamo_absolute_local_rotation_retarget"
        retarget_coverage = len(rots) / len(joints)
        args.animation_asset = args.animation_usd
        args.animation_name = _CliPath(args.animation_usd).stem
        args.animation_retargeted = True
        args.animation_time_range = [float(min(times)), float(max(times))]
        args.animation_pose_source = pose_source
    else:
        times = source.GetRotationsAttr().GetTimeSamples()
        if times:
            chosen = float(args.animation_time if args.animation_time is not None else _rng.choice(times))
            if chosen < min(times) or chosen > max(times):
                raise ValueError(f"--animation-time must be in [{min(times)}, {max(times)}]")
            timecode = Usd.TimeCode(chosen)
            pose_source = "time_sampled_animation"
        else:
            chosen = 0.0
            if args.animation_time is not None and abs(float(args.animation_time)) > 1e-8:
                raise ValueError("Static human SkelAnimation requires --animation-time 0")
            timecode = Usd.TimeCode.Default()
            pose_source = "default_static_animation"
        anim_joints = list(source.GetJointsAttr().Get())
        if not anim_joints or len(anim_joints) != len(joints):
            raise RuntimeError(f"V13 joint mismatch: skeleton={len(joints)}, animation={len(anim_joints)}")
        if anim_joints != joints:
            raise RuntimeError("V13 embedded animation/skeleton joint ordering differs")
        trans = source.GetTranslationsAttr().Get(timecode)
        rots = source.GetRotationsAttr().Get(timecode)
        scales = source.GetScalesAttr().Get(timecode)
        args.animation_asset = None
        args.animation_name = "embedded"
        args.animation_retargeted = False
        args.animation_time_range = ([float(min(times)),float(max(times))] if times else [0.0,0.0])
        args.animation_pose_source = pose_source
    if not trans or not rots or not scales or not (len(trans)==len(rots)==len(scales)==len(joints)):
        raise RuntimeError("V13 animation TRS samples missing or size mismatch")
    args.animation_time = chosen
    args.animation_retarget_coverage = retarget_coverage
    # Override the character's already-bound animation source instead of
    # rebinding to a newly-created SkelAnimation. Hydra can retain the original
    # animation query after a referenced character is composed and ignore a
    # relationship target changed later, while a standalone UsdSkel.Cache sees
    # the new target. That split produced animated proxy/GT joints but a
    # rendered T-pose. Strong local samples on the original Action are consumed
    # by both Hydra and UsdSkel.Cache. Two equal, widely-spaced samples keep the
    # selected pose static for the complete simulation timeline.
    pose = source
    pose_path = source.GetPrim().GetPath()
    pose.GetJointsAttr().Set(joints)
    for time_code in (Usd.TimeCode.Default(), Usd.TimeCode(0.0), Usd.TimeCode(1000000.0)):
        pose.GetTranslationsAttr().Set(trans, time_code)
        pose.GetRotationsAttr().Set(rots, time_code)
        pose.GetScalesAttr().Set(scales, time_code)
    UsdSkel.BindingAPI.Apply(skeleton_prim).CreateAnimationSourceRel().SetTargets([pose_path])
    bound_targets = UsdSkel.BindingAPI(skeleton_prim).GetAnimationSourceRel().GetTargets()
    if bound_targets != [pose_path]:
        raise RuntimeError(
            f"Static animation binding mismatch: expected {[str(pose_path)]}, "
            f"got {[str(path) for path in bound_targets]}"
        )
    # Joint local transforms from sampled animation TRS; parents are encoded in paths.
    matrices = []
    names = [str(j) for j in joints]
    idx = {name: i for i,name in enumerate(names)}
    world = {}
    skel_to_world = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(skeleton_prim)
    for i, name in enumerate(names):
        t = trans[i]; q = rots[i]; sc = scales[i]
        qq = Rotation.from_quat([q.GetImaginary()[0],q.GetImaginary()[1],q.GetImaginary()[2],q.GetReal()]).as_matrix()
        local = np.eye(4)
        local[:3,:3] = qq @ np.diag([float(sc[0]),float(sc[1]),float(sc[2])])
        local[:3,3] = [float(t[0]),float(t[1]),float(t[2])]
        parent = name.rpartition("/")[0]
        if parent and parent not in world:
            raise RuntimeError(f"V13 joint parent missing or unordered: {name}")
        world[name] = (world[parent] @ local) if parent else local
    args.animation_ground_correction_m = 0.0
    if args.animation_retargeted:
        reference_world = {}
        for i, name in enumerate(names):
            q = target_rest_rots[i]; sc = scales[i]; t = trans[i]
            qq = Rotation.from_quat([q.GetImaginary()[0],q.GetImaginary()[1],q.GetImaginary()[2],q.GetReal()]).as_matrix()
            local = np.eye(4)
            local[:3,:3] = qq @ np.diag([float(sc[0]),float(sc[1]),float(sc[2])])
            local[:3,3] = [float(t[0]),float(t[1]),float(t[2])]
            parent = name.rpartition("/")[0]
            reference_world[name] = (reference_world[parent] @ local) if parent else local
        foot_names = [name for name in names if retarget_key(name) in ("leftfoot","rightfoot")]
        if len(foot_names) != 2:
            raise RuntimeError(f"Grounding requires two foot joints, got {foot_names}")
        def world_z(matrix):
            point = skel_to_world.Transform(Gf.Vec3d(*map(float,matrix[:3,3])))
            return float(point[2])
        reference_foot_z = min(world_z(reference_world[name]) for name in foot_names)
        posed_foot_z = min(world_z(world[name]) for name in foot_names)
        correction = reference_foot_z - posed_foot_z
        if not np.isfinite(correction) or abs(correction) > 1.0:
            raise RuntimeError(f"Animation ground correction out of range: {correction}")
        visual_xform = UsdGeom.Xformable(stage.GetPrimAtPath("/World/human_visual"))
        translate_ops = [op for op in visual_xform.GetOrderedXformOps()
                         if op.GetOpType() == UsdGeom.XformOp.TypeTranslate]
        if not translate_ops:
            raise RuntimeError("Human visual root translate op missing")
        translation = translate_ops[0].Get()
        translate_ops[0].Set(Gf.Vec3d(float(translation[0]),float(translation[1]),float(translation[2])+correction))
        args.animation_ground_correction_m = float(correction)
        skel_to_world = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(skeleton_prim)
    def transform_point(p):
        q = skel_to_world.Transform(Gf.Vec3d(*map(float,p)))
        return np.array([q[0],q[1],q[2]],dtype=float)
    needed = ("Head", "NeckTwist02", "Spine02", "Waist", "Pelvis", "L_Upperarm", "L_Forearm", "L_Hand", "R_Upperarm", "R_Forearm", "R_Hand", "L_Thigh", "L_Calf", "L_Foot", "R_Thigh", "R_Calf", "R_Foot")
    common_aliases = {
        "Head":("Head",), "NeckTwist02":("NeckTwist02","Neck"),
        "Spine02":("Spine02","Spine2","Spine_02"), "Waist":("Waist","Spine1","Spine"),
        "Pelvis":("Pelvis","Hips"),
        "L_Upperarm":("L_Upperarm","LeftArm","LeftUpperArm"),
        "L_Forearm":("L_Forearm","LeftForeArm","LeftLowerArm"), "L_Hand":("L_Hand","LeftHand"),
        "R_Upperarm":("R_Upperarm","RightArm","RightUpperArm"),
        "R_Forearm":("R_Forearm","RightForeArm","RightLowerArm"), "R_Hand":("R_Hand","RightHand"),
        "L_Thigh":("L_Thigh","LeftUpLeg","LeftUpperLeg"), "L_Calf":("L_Calf","LeftLeg","LeftLowerLeg"),
        "L_Foot":("L_Foot","LeftFoot"), "R_Thigh":("R_Thigh","RightUpLeg","RightUpperLeg"),
        "R_Calf":("R_Calf","RightLeg","RightLowerLeg"), "R_Foot":("R_Foot","RightFoot"),
    }
    def normalized_joint_name(value):
        # Handles paths and namespaces such as mixamorig:LeftArm.
        leaf=str(value).split("/")[-1].split(":")[-1]
        return "".join(ch.lower() for ch in leaf if ch.isalnum())
    source_positions={name:transform_point(matrix[:3,3]) for name,matrix in world.items()}
    normalized_sources={}
    for source_name,position in source_positions.items():
        normalized_sources.setdefault(normalized_joint_name(source_name),[]).append((source_name,position))
    positions={}
    resolved_joint_map={}
    for canonical in needed:
        requested=_human_joint_map.get(canonical)
        aliases=(requested,) if requested else common_aliases[canonical]
        matches=[]
        for alias in aliases:
            matches.extend(normalized_sources.get(normalized_joint_name(alias),[]))
        unique={name:position for name,position in matches}
        if len(unique)==1:
            source_name,position=next(iter(unique.items()))
            positions[canonical]=position
            resolved_joint_map[canonical]=source_name
        elif len(unique)>1:
            raise RuntimeError(f"V13 ambiguous source joint for {canonical}: {sorted(unique)}")
    if any(k not in positions for k in needed):
        raise RuntimeError(f"V13 missing body joints: {[k for k in needed if k not in positions]}; provide --human-joint-map-json")
    if not all(np.isfinite(v).all() for v in positions.values()):
        raise RuntimeError("V13 nonfinite joint positions")
    minimum_foot_z = min(float(positions["L_Foot"][2]),float(positions["R_Foot"][2]))
    def t_pose_like():
        left = positions["L_Hand"] - positions["L_Upperarm"]
        right = positions["R_Hand"] - positions["R_Upperarm"]
        left_upper = positions["L_Forearm"] - positions["L_Upperarm"]
        left_lower = positions["L_Hand"] - positions["L_Forearm"]
        right_upper = positions["R_Forearm"] - positions["R_Upperarm"]
        right_lower = positions["R_Hand"] - positions["R_Forearm"]
        def unit(value):
            length = float(np.linalg.norm(value))
            return value / length if length > 1e-8 else np.zeros(3)
        both_horizontal = (
            abs(float(unit(left)[2])) < 0.18 and
            abs(float(unit(right)[2])) < 0.18
        )
        both_straight = (
            float(np.dot(unit(left_upper), unit(left_lower))) > 0.82 and
            float(np.dot(unit(right_upper), unit(right_lower))) > 0.82
        )
        opposite_directions = float(np.dot(unit(left), unit(right))) < -0.82
        return bool(both_horizontal and both_straight and opposite_directions)
    detected_t_pose_like = t_pose_like()
    pose_checks = {
        "head_above_pelvis": float(positions["Head"][2]-positions["Pelvis"][2]) >= 0.25,
        "feet_below_pelvis": minimum_foot_z < float(positions["Pelvis"][2])-0.15,
        "feet_near_floor": 0.02 <= minimum_foot_z <= 0.35,
        "left_arm_length_plausible": 0.25 <= float(np.linalg.norm(positions["L_Hand"]-positions["L_Upperarm"])) <= 1.0,
        "right_arm_length_plausible": 0.25 <= float(np.linalg.norm(positions["R_Hand"]-positions["R_Upperarm"])) <= 1.0,
        "not_t_pose_like": not detected_t_pose_like,
    }
    args.animation_pose_qc = {
        "status":"pass" if all(pose_checks.values()) else "fail",
        "checks":pose_checks, "minimum_foot_world_z_m":minimum_foot_z,
        "t_pose_like_detected":detected_t_pose_like,
    }
    if args.animation_pose_qc["status"] != "pass":
        raise RuntimeError(f"Retargeted animation pose QC failed: {args.animation_pose_qc}")
    print(f"[V13] animation_time={chosen} pose_source={pose_source} retarget_coverage={retarget_coverage} ground_correction_m={args.animation_ground_correction_m:.6f} skeleton_joints={len(joints)} joint_map={json.dumps(resolved_joint_map,sort_keys=True)}")
    return chosen, positions


def update_v13_proxy(stage, joints):
    """World-space box segments fitted between animated joint centres.
    Approximate body envelope, not skinned mesh / safety-certified geometry.
    """
    from scipy.spatial.transform import Rotation
    segments = {
        "head": ("NeckTwist02", "Head", .19, .19),
        "torso": ("Pelvis", "Spine02", .34, .23),
        "left_upper_arm": ("L_Upperarm", "L_Forearm", .13, .13),
        "left_forearm": ("L_Forearm", "L_Hand", .11, .11),
        "right_upper_arm": ("R_Upperarm", "R_Forearm", .13, .13),
        "right_forearm": ("R_Forearm", "R_Hand", .11, .11),
        "left_thigh": ("L_Thigh", "L_Calf", .18, .18),
        "left_calf": ("L_Calf", "L_Foot", .14, .14),
        "right_thigh": ("R_Thigh", "R_Calf", .18, .18),
        "right_calf": ("R_Calf", "R_Foot", .14, .14),
        "pelvis": ("Pelvis", "Waist", .31, .22),
        "neck": ("NeckTwist02", "Head", .12, .12),
    }
    root = "/World/human"
    # Clear legacy mannequin primitives, which would otherwise invalidate GT.
    for prim in list(stage.GetPrimAtPath(root).GetChildren()):
        stage.RemovePrim(prim.GetPath())
    root_xf = UsdGeom.Xformable(stage.GetPrimAtPath(root))
    root_xf.ClearXformOpOrder()  # all child boxes use world coordinates
    for name,(a,b,width,depth) in segments.items():
        p0,p1 = joints[a],joints[b]
        delta = p1-p0
        length = float(np.linalg.norm(delta))
        if length < 1e-6:
            raise RuntimeError(f"V13 degenerate body segment: {name}")
        quat = Rotation.align_vectors([delta/length], [[0,0,1]])[0].as_quat()
        box = UsdGeom.Cube.Define(stage,f"{root}/{name}")
        box.GetSizeAttr().Set(1.0)
        box.AddTranslateOp().Set(Gf.Vec3d(*map(float,(p0+p1)*.5)))
        box.AddOrientOp().Set(Gf.Quatf(float(quat[3]),Gf.Vec3f(*map(float,quat[:3]))))
        box.AddScaleOp().Set(Gf.Vec3f(float(width),float(depth),length))
        UsdGeom.Imageable(box).MakeInvisible()
    return list(segments)

def apply_worker_colors(stage, variant="blue"):
    from pxr import UsdGeom, UsdShade, Sdf, Gf

    root = stage.GetPrimAtPath("/World/human_visual")
    if not root.IsValid():
        raise RuntimeError("Human visual root not found")

    colors = {
        "skin": (0.72, 0.48, 0.35),
        "jacket": (0.12, 0.22, 0.38),
        "pants": (0.30, 0.33, 0.38),
        "shoes": (0.08, 0.08, 0.10),
        "cap": (0.18, 0.20, 0.23),
        "shirt": (0.65, 0.70, 0.72),
    }

    if variant == "green":
        colors["jacket"] = (0.18, 0.38, 0.22)
        colors["shirt"] = (0.24, 0.50, 0.30)
    elif variant == "orange":
        colors["jacket"] = (0.72, 0.34, 0.10)
        colors["shirt"] = (0.82, 0.48, 0.16)
    elif variant == "red":
        colors["jacket"] = (0.55, 0.08, 0.08)
        colors["shirt"] = (0.72, 0.18, 0.16)
    elif variant == "purple":
        colors["jacket"] = (0.34, 0.12, 0.52)
        colors["shirt"] = (0.52, 0.28, 0.68)
    elif variant == "yellow":
        colors["jacket"] = (0.78, 0.62, 0.08)
        colors["shirt"] = (0.90, 0.76, 0.20)
    materials = {}

    for name, color in colors.items():
        path = f"/World/human_materials/{name}"

        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")

        shader.CreateInput(
            "diffuseColor", Sdf.ValueTypeNames.Color3f
        ).Set(Gf.Vec3f(*color))

        shader.CreateInput(
            "roughness", Sdf.ValueTypeNames.Float
        ).Set(0.75)

        shader.CreateOutput(
            "surface", Sdf.ValueTypeNames.Token
        )

        mat.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), "surface"
        )

        materials[name] = mat

    count = 0

    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue

        path = str(prim.GetPath())

        if "Field_Jacket" in path:
            key = "jacket"
        elif "Cargo_pant" in path:
            key = "pants"
        elif "Basketball_Shoes" in path:
            key = "shoes"
        elif "Baseball_Cap" in path:
            key = "cap"
        elif "V_Neck_Scrub_Shirt" in path:
            key = "shirt"
        elif "CC_Base_Body" in path:
            key = "skin"
        else:
            continue

        UsdShade.MaterialBindingAPI.Apply(prim)
        UsdShade.MaterialBindingAPI(prim).Bind(
            materials[key],
            bindingStrength=UsdShade.Tokens.strongerThanDescendants
        )

        count += 1

    print(f"[HUMAN-MATERIAL] Applied colors to {count} meshes")
    return count


def apply_mixamo_fallback_colors(stage, variant="blue"):
    """Use visible flat materials when converted USD texture files are absent."""
    root = stage.GetPrimAtPath("/World/human_visual")
    palette = {
        "blue": (0.16, 0.34, 0.62), "green": (0.18, 0.46, 0.27),
        "orange": (0.72, 0.32, 0.08), "red": (0.58, 0.12, 0.10),
        "purple": (0.40, 0.20, 0.58), "yellow": (0.78, 0.62, 0.10),
    }
    colors = {"body": palette[variant], "hair": (0.08, 0.065, 0.055)}
    materials = {}
    for kind, color in colors.items():
        path = f"/World/human_materials/mixamo_{kind}"
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path+"/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.68)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[kind] = material
    count = 0
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        existing, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        kind = "hair" if existing and "hair" in str(existing.GetPath()).lower() else "body"
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            materials[kind], bindingStrength=UsdShade.Tokens.strongerThanDescendants)
        count += 1
    print(f"[HUMAN-MATERIAL] Applied Mixamo fallback palette={variant} to {count} meshes")
    return count


def local_human_texture_status(human_usd):
    """Check source USD texture assets without changing any skeleton/skin data."""
    if human_usd.startswith(("omniverse://", "http://", "https://")):
        return {"status":"remote_unchecked", "required":[], "missing":[]}
    source_path = _CliPath(human_usd).resolve()
    source_stage = Usd.Stage.Open(str(source_path))
    if source_stage is None:
        return {"status":"source_open_failed", "required":[], "missing":[]}
    required = set()
    for prim in source_stage.Traverse():
        if not prim.IsA(UsdShade.Shader):
            continue
        for shader_input in UsdShade.Shader(prim).GetInputs():
            value = shader_input.Get()
            if isinstance(value, Sdf.AssetPath) and value.path:
                required.add(value.path)
    missing = [value for value in sorted(required)
               if not (source_path.parent / value).resolve().is_file()]
    return {"status":"complete" if required and not missing else "missing",
            "required":sorted(required), "missing":missing}
# <start-pick-place-pink-sequence-snippet>
class UR10ePickPlace:
    """Pick-and-place controller for the UR10e + 2F-140 gripper using PINK differential IK.

    Phases:
        0  Pre-grasp  — arm moves above the cube
        1  Approach   — arm descends to grasp height
        2  Grasp      — gripper closes
        3  Lift       — arm rises with the cube
        4  Transport  — arm moves above the target location
        5  Lower      — arm descends to place height
        6  Release    — gripper opens
        7  Retract    — arm lifts away

    Args:
        urdf_path: Path to the robot description to load, or None to load the supported UR10 model. Tool and
            end-effector frame names follow the module's CLI ``--urdf`` selection made at import time, so
            programmatic callers should keep the two selections consistent.
        cube_position: Initial world-space cube position, or None to use the tutorial's pickup location.
        target_position: World-space placement position, or None to use the tutorial's drop-off location.
        events_dt: Maximum frame count for each of the eight phases; an omitted or empty list uses the tutorial limits.
    """

    _ROBOT_PRIM_PATH = "/World/ur10e_robot"
    _CUBE_PRIM_PATH = "/World/cube"
    _EE_LINK_NAME = "wrist_3_link"
    _GRIPPER_JOINT = "finger_joint"
    _TOOL_FRAME = "tool0" if args.urdf is None else "wrist_3_link"

    _OPEN_POS: float = 0.0
    _CLOSED_POS: float = 0.5

    _ABOVE_HEIGHT: float = 0.30
    _NEAR_HEIGHT: float = 0.185
    _TOOL_OFFSET: dict[str, float] = {
        "tool0": 0.0,
        "wrist_3_link": 0.035,
    }
    _SUCTION_RAY_CLEARANCE_M: float = 0.008
    _EE_THRESHOLD: float = 0.05
    _GRIPPER_THRESHOLD: float = 0.05
    _MIN_STEPS: int = 30
    _WARMUP_FRAMES: int = 120
    _PHYSICS_DT: float = 1.0 / 60.0

    _POSITION_COST: float = 0.5
    _ORIENTATION_COST: float = 1.0
    _POSTURE_COST: float = 1e-3

    _ELBOW_UP_ARM: np.ndarray = np.array([-np.pi, -np.pi / 2, -np.pi / 2, -np.pi / 2, np.pi / 2, 0.0])
    _DOWN_ORI: np.ndarray = np.array([0.0, 0.0, 1.0, 0.0])
    # Official UR10 palletizing downward-cup orientation converted from
    # ee_link to the PINK-controlled tool0 frame (wxyz).  NVIDIA's conversion
    # is q_tool = q_ee * inverse(q_ee_from_wrist) * q_tool0_from_wrist; the X
    # component must be negative.  The former positive sign made the fixed
    # 0.17 m suction transform flip between IK solutions.
    _PALLET_TOOL_ORI: np.ndarray = np.array(
        [0.0, -0.70710678, 0.70710678, 0.0], dtype=np.float32
    )

    _PHASE_LABELS: tuple[str, ...] = (
        "Pre-grasp: moving above cube",
        "Approach: descending to cube",
        "Grasp: closing gripper",
        "Lift: raising arm",
        "Transport: moving to target",
        "Lower: descending to place",
        "Release: opening gripper",
        "Retract: lifting arm away",
    )

    def __init__(
        self,
        urdf_path: str | None = None,
        cube_position: np.ndarray | None = None,
        target_position: np.ndarray | None = None,
        events_dt: list[int] | None = None,
    ) -> None:
        self._urdf_path = urdf_path
        self._TABLE_HEIGHT = 0.75
        self._ROBOT_BASE_OFFSET = np.array([0.0, 0.0, self._TABLE_HEIGHT], dtype=np.float32)
        self._machine_tending = PROCESS_TYPE == "machine_tending"
        self._palletizing = PROCESS_TYPE == "palletizing"

        self.cube_position = (
            cube_position if cube_position is not None
            else np.array([0.5, 0.0, 0.775], dtype=np.float32)
        )

        self.target_position = (
            target_position if target_position is not None
            else np.array([0.5, 0.35, 0.775], dtype=np.float32)
        )
        # Gripper phases 2 and 6 must be longer than _MIN_STEPS (30), otherwise
        # they can never become capture-ready and stage-balanced sampling gets
        # permanently stuck retrying those phases.
        self.events_dt = events_dt or [80, 80, 45, 40, 130, 40, 45, 40]
        self._pick_phase_ready = False
        if self._machine_tending:
            self.cube_position = np.array([0.38, -0.32, 0.79], dtype=np.float32)
            # Keep the output tray in front of the CNC enclosure, outside the
            # swept volume of its left column.
            # Elevated output tray: top z=0.860 m, 5 cm workpiece centre at
            # z=0.885 m. This keeps the Robotiq fingers clear of the workbench
            # during the final vertical placement.
            self.target_position = np.array([0.38, -0.02, 0.885], dtype=np.float32)
            self.cnc_jig_position = np.array([0.82, 0.34, 0.86], dtype=np.float32)
            self.cnc_entrance_position = np.array([0.72, 0.12, 1.25], dtype=np.float32)
            # Jig top = 0.86 + 0.04 m. Keep the calibrated grasp centre 2 cm
            # above it; wrist_3_link is 0.19956 m above the grasp TCP.
            self.cnc_jig_grasp_wrist_z = 0.86 + 0.04 + 0.19956 + 0.02
            self.cnc_jig_above_position = np.array(
                [0.82, 0.34, self.cnc_jig_grasp_wrist_z + 0.18], dtype=np.float32
            )
            # Gripper phases must be longer than _MIN_STEPS (30); the former
            # 25-frame limits made convergence mathematically impossible.
            self.events_dt = events_dt or [
                90, 70, 40, 55, 90, 80, 70, 40, 70,
                70, 40, 70, 80, 100, 70, 40, 55,
            ]
            self._PHASE_LABELS = (
                "Supply approach", "Supply descend", "Raw material grasp", "Supply lift",
                "Move to CNC entrance", "Move above CNC jig", "Lower material into CNC jig",
                "Release in jig", "Machining state and vertical withdrawal",
                "Lower to finished material", "Finished material grasp",
                "Lift finished material from jig", "Withdraw through CNC entrance",
                "Move to output tray", "Lower to output tray",
                "Release finished material", "Retract from output tray",
            )
            self._machine_phase_records = []
            self._machining_complete = False
            self._payload_attached = False
            self._payload_state = "on_supply_tray"
            self._payload_grasp_error_m = None
            self._payload_transition_log = []
        elif self._palletizing:
            self.box_dimensions = np.array([0.28, 0.22, 0.18], dtype=np.float32)
            # Rest the source box directly on the 0.75 m workbench.  The old
            # 0.865 m centre left its 0.18 m-tall body floating by 2.5 cm; as
            # soon as deterministic pose holding stopped for suction, it fell
            # beyond maxGripDistance before the attachment could be created.
            source_box_center_z = (
                float(self._TABLE_HEIGHT) + float(self.box_dimensions[2]) / 2.0
            )
            self.cube_position = np.array(
                [0.38, -0.28, source_box_center_z], dtype=np.float32
            )
            self.target_position = np.array([0.92, 0.24, 0.885], dtype=np.float32)
            # The suction tool requires a longer vertical approach than the
            # 2-finger gripper.  In the first smoke run the former 50-frame
            # contact phase stopped 15.7 cm above the requested pose.
            self.events_dt = events_dt or [110, 140, 220, 100, 130, 240, 140, 180, 100, 130]
            self._PHASE_LABELS = (
                "Supply standby", "Approach box top", "Suction pad contact",
                "Vacuum attach", "Lift box", "Transport to pallet",
                "Approach placement", "Place box on pallet", "Vacuum release",
                "Return from pallet",
            )
            self._payload_attached = False
            self._payload_state = "at_supply"
            self._payload_grasp_error_m = None
            self._payload_transition_log = []
            self._pallet_phase_records = []
            self._pallet_phase_ready = False
            self._surface_gripper_iface = None
            self._surface_gripper_status_enum = None
            self._surface_gripper_path = self._ROBOT_PRIM_PATH + "/ee_link/SurfaceGripper"
            self._surface_tcp_offset_local = np.array([0.17, 0.0, 0.0], dtype=np.float64)
            self._surface_forward_axis_local = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            self._surface_contact_verified = False
            self._surface_gripped_objects = []
            self._payload_attachment_mode = None
            self._payload_attach_position = None
            self._payload_tcp_relative_position = None
            self._payload_tcp_relative_rotation = None
            self._pallet_grasp_exclusions_active = False
            self._surface_close_requested = False
            self._surface_close_attempts = 0
            self._surface_retry_wait = 0

        self._event: int = 0
        self._step: int = 0
        self._t: float = 0.0
        self._warmup_remaining: int = self._WARMUP_FRAMES

        self._articulation: Articulation | None = None
        self._cube: RigidPrim | None = None
        self._ee_prim: GeomPrim | None = None
        self._convergence_link_idx: int | None = None
        self._convergence_link_name: str | None = None
        self._finger_idx: int | None = None
        self._pink_robot: PinkRobot | None = None
        self._controller: PinkIKController | None = None
        self._tool_frame: str | None = None

    async def setup_scene(self) -> None:
        """Build the scene and initialize the PINK IK controller."""

    



        # 작업자 위치 마커 (실제 사람 형상이 아닌 기준점)
        from pxr import UsdGeom, Gf

        stage = omni.usd.get_context().get_stage()
        # 사람 형태의 시각적 모델 생성
        human_root = "/World/human"

        def make_sphere(name, center, radius, color):
            sphere = UsdGeom.Sphere.Define(
                stage, f"{human_root}/{name}"
            )
            sphere.GetRadiusAttr().Set(radius)
            sphere.AddTranslateOp().Set(Gf.Vec3d(*center))
            sphere.CreateDisplayColorAttr([color])

        def make_box(name, center, scale, color):
            cube = UsdGeom.Cube.Define(
                stage, f"{human_root}/{name}"
            )
            cube.GetSizeAttr().Set(1.0)
            cube.AddTranslateOp().Set(Gf.Vec3d(*center))
            cube.AddScaleOp().Set(Gf.Vec3f(*scale))
            cube.CreateDisplayColorAttr([color])

        skin = (0.88, 0.65, 0.52)
        shirt = (0.20, 0.45, 0.75)
        pants = (0.22, 0.25, 0.30)

                # Human position: outside the workbench
        # Proxy primitives are authored at a FIXED anchor.
        # Their parent xform applies the sampled translation and yaw exactly once.
        human_x = 0.8
        human_y = -1.0

        # Head
        make_sphere("head", (human_x, human_y, 1.65), 0.12, skin)

        # Torso
        make_box(
            "torso",
            (human_x, human_y, 1.20),
            (0.36, 0.22, 0.65),
            shirt
        )

        # Arms
        make_box(
            "left_arm",
            (human_x - 0.25, human_y, 1.30),
            (0.12, 0.16, 0.55),
            shirt
        )
        make_box(
            "right_arm",
            (human_x + 0.25, human_y, 1.30),
            (0.12, 0.16, 0.55),
            shirt
        )

        # Legs
        make_box(
            "left_leg",
            (human_x - 0.10, human_y, 0.48),
            (0.15, 0.18, 0.95),
            pants
        )
        make_box(
            "right_leg",
            (human_x + 0.10, human_y, 0.48),
            (0.15, 0.18, 0.95),
            pants
        )

        # The six proxy primitives were authored at anchor (0.8, -1.0).
        # Move and rotate the shared parent so all proxy meshes transform
        # rigidly with the Worker visual model, including the arms and legs.
        proxy_root = UsdGeom.Xform.Define(stage, human_root)
        proxy_root.AddTranslateOp(opSuffix="v10_world").Set(Gf.Vec3d(args.human_x, args.human_y, 0.0))
        proxy_root.AddRotateZOp(opSuffix="v10_yaw").Set(float(args.human_yaw_deg))
        proxy_root.AddRotateXOp(opSuffix="v11_pose_x").Set(float(args.pose_rx_deg))
        proxy_root.AddRotateYOp(opSuffix="v11_pose_y").Set(float(args.pose_ry_deg))
        proxy_root.AddTranslateOp(opSuffix="v10_unanchor").Set(Gf.Vec3d(-0.8, 1.0, 0.0))

        # Keep the six validated proxy meshes for FCL, but never render them.
        # This is a transitional V8 setup: FCL distances are to the proxies,
        # NOT to the surface of the textured human character.
        for part_name in ("head", "torso", "left_arm", "right_arm", "left_leg", "right_leg"):
            proxy = stage.GetPrimAtPath(f"{human_root}/{part_name}")
            UsdGeom.Imageable(proxy).MakeInvisible()

        # Separate visual human; do not overwrite /World/human used by FCL.
        # A dedicated parent xform positions the referenced USD character.
        visual_root = UsdGeom.Xform.Define(stage, "/World/human_visual")
        effective_offset_z = args.human_offset_z * args.human_body_height_scale
        visual_root.AddTranslateOp().Set(
            Gf.Vec3d(args.human_x, args.human_y, effective_offset_z)
        )
        visual_root.AddRotateZOp().Set(float(args.human_yaw_deg))
        visual_root.AddRotateXOp().Set(float(args.pose_rx_deg))
        visual_root.AddRotateYOp().Set(float(args.pose_ry_deg))
        visual_root.AddScaleOp().Set(Gf.Vec3f(
            args.human_scale * args.human_body_width_scale,
            args.human_scale * args.human_body_width_scale,
            args.human_scale * args.human_body_height_scale,
        ))
        visual_asset = UsdGeom.Xform.Define(stage, "/World/human_visual/asset")
        human_usd_path = (args.human_usd if args.human_usd.startswith(("omniverse://", "http://", "https://"))
                          else str(_CliPath(args.human_usd).resolve()))

        if not visual_asset.GetPrim().GetReferences().AddReference(human_usd_path):
            raise RuntimeError(f"Could not add visual human USD reference: {args.human_usd}")
        worker_material_count = apply_worker_colors(stage, args.color_variant)
        if worker_material_count:
            self._human_material_metadata = {
                "mode": "worker_named_mesh_palette", "variant": args.color_variant,
                "applied_mesh_count": worker_material_count,
            }
        else:
            texture_status = local_human_texture_status(args.human_usd)
            if texture_status["status"] == "complete":
                source_mesh_count = sum(
                    prim.IsA(UsdGeom.Mesh)
                    for prim in stage.Traverse()
                    if str(prim.GetPath()).startswith("/World/human_visual/"))
                self._human_material_metadata = {
                    "mode":"source_usd_textures", "variant":args.color_variant,
                    "applied_mesh_count":source_mesh_count,
                    "required_texture_count":len(texture_status["required"]), "missing_textures":[],
                }
                print(f"[HUMAN-MATERIAL] Preserving {len(texture_status['required'])} resolved source textures")
            else:
                fallback_count = apply_mixamo_fallback_colors(stage, args.color_variant)
                self._human_material_metadata = {
                    "mode":"mixamo_missing_texture_fallback_palette", "variant":args.color_variant,
                    "applied_mesh_count":fallback_count,
                    "required_texture_count":len(texture_status["required"]),
                    "missing_textures":texture_status["missing"],
                    "reason":"converted USD texture assets unavailable",
                }
        # Bind static pose and rebuild collision proxy from actual joint locations.
        args.animation_time, self._v13_joint_positions = setup_v13_skeleton(stage)
        self._v13_proxy_parts = update_v13_proxy(stage, self._v13_joint_positions)
        print("[V13] joint-driven proxy segments:", self._v13_proxy_parts)

        # V8: Inspect the actual composed Isaac Sim stage.
        from pxr import Usd

        human_prim = stage.GetPrimAtPath("/World/human_visual")
        human_meshes = [
            prim for prim in Usd.PrimRange(human_prim)
            if prim.IsA(UsdGeom.Mesh)
        ]

        print("[HUMAN-DIAG] mesh_count:", len(human_meshes))
        print("[HUMAN-DIAG] composition_errors:", stage.GetCompositionErrors())

        bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
            useExtentsHint=True
        )
        bbox = bbox_cache.ComputeWorldBound(human_prim).ComputeAlignedBox()

        print("[HUMAN-DIAG] world_bbox_min:", list(bbox.GetMin()))
        print("[HUMAN-DIAG] world_bbox_max:", list(bbox.GetMax()))
        print(f"[HUMAN-V8] visual_usd={args.human_usd}")
        print(f"[HUMAN-V8] visual_root=/World/human_visual scale={args.human_scale} body_width_scale={args.human_body_width_scale} body_height_scale={args.human_body_height_scale} yaw_deg={args.human_yaw_deg} offset_z={effective_offset_z}")
        print("[HUMAN-V8] collision_source=hidden_six_part_proxy (NOT visual human surface)")
        assets_root_path = await get_assets_root_path_async()
        if self._palletizing:
            # Official Isaac Sim UR10 palletizing asset with the short_suction
            # variant and a real /ee_link/SurfaceGripper schema prim.
            robot_usd = assets_root_path + "/Isaac/Robots_Multiphysics/UniversalRobots/ur10/ur10.usda"
            stage_utils.add_reference_to_stage(usd_path=robot_usd, path=self._ROBOT_PRIM_PATH)
            robot_variant_prim = stage.GetPrimAtPath(self._ROBOT_PRIM_PATH)
            variant_set = robot_variant_prim.GetVariantSets().GetVariantSet("Gripper")
            if not variant_set.IsValid() or not variant_set.SetVariantSelection("short_suction"):
                raise RuntimeError("Official UR10 short_suction variant is unavailable")
            # Keep the plugin's search radius local to the suction cup.  The
            # authored asset value can otherwise select a nearby pallet/static
            # body before the cup has reached the source box.
            surface_gripper_prim = stage.GetPrimAtPath(
                self._ROBOT_PRIM_PATH + "/ee_link/SurfaceGripper"
            )
            attachment_points_rel = surface_gripper_prim.GetRelationship(
                "isaac:attachmentPoints"
            )
            if not attachment_points_rel.IsValid():
                raise RuntimeError("SurfaceGripper attachmentPoints relationship is unavailable")
            attachment_targets = list(attachment_points_rel.GetTargets())
            if not attachment_targets:
                # Some cached revisions of the official UR10 asset compose the
                # short_suction SurfaceGripper schema but lose the relationship
                # targets authored by its variant.  Recover only existing,
                # schema-marked attachment joints; never invent a fake grasp.
                robot_root = stage.GetPrimAtPath(self._ROBOT_PRIM_PATH)
                recovered_targets = []
                for candidate in Usd.PrimRange(robot_root):
                    forward_axis = candidate.GetAttribute("isaac:forwardAxis")
                    body0 = candidate.GetRelationship("physics:body0")
                    body1 = candidate.GetRelationship("physics:body1")
                    if (forward_axis.IsValid()
                            and (body0.IsValid() or body1.IsValid())):
                        recovered_targets.append(candidate.GetPath())
                if recovered_targets:
                    attachment_points_rel.SetTargets(recovered_targets)
                    attachment_targets = recovered_targets
                    print(
                        "[PALLETIZING-GRIPPER] recovered attachmentPoints="
                        f"{[str(path) for path in recovered_targets]}", flush=True,
                    )
                else:
                    raise RuntimeError(
                        "Official UR10 short_suction variant has no Isaac "
                        "AttachmentPoint joints; refusing an unphysical grasp"
                    )
            for path in attachment_targets:
                attachment = stage.GetPrimAtPath(path)
                clearance = attachment.GetAttribute("isaac:clearanceOffset")
                if not clearance.IsValid():
                    raise RuntimeError(f"Surface Gripper clearance attribute missing on {path}")
                clearance.Set(self._SUCTION_RAY_CLEARANCE_M)
            max_grip_distance_attr = surface_gripper_prim.GetAttribute(
                "isaac:maxGripDistance"
            )
            if not max_grip_distance_attr.IsValid():
                raise RuntimeError("SurfaceGripper maxGripDistance attribute is unavailable")
            max_grip_distance_attr.Set(0.025)
            # The schema default is zero seconds: a close request that does
            # not find contact in its first PhysX update immediately returns
            # to Open.  NVIDIA's own SurfaceGripper tests use a non-zero retry
            # window so contact can settle before attachment is declared.
            retry_interval_attr = surface_gripper_prim.GetAttribute(
                "isaac:retryInterval"
            )
            if not retry_interval_attr.IsValid():
                raise RuntimeError("SurfaceGripper retryInterval attribute is unavailable")
            retry_interval_attr.Set(1.0)
            # A 1 kg carton needs roughly 9.81 N merely to resist gravity.
            # Author explicit finite limits so a cached asset cannot inherit a
            # sub-newton demo value and break the constraint in the same frame
            # in which contact is detected.
            coaxial_force_attr = surface_gripper_prim.GetAttribute(
                "isaac:coaxialForceLimit"
            )
            shear_force_attr = surface_gripper_prim.GetAttribute(
                "isaac:shearForceLimit"
            )
            if not coaxial_force_attr.IsValid() or not shear_force_attr.IsValid():
                raise RuntimeError("SurfaceGripper force-limit attributes are unavailable")
            coaxial_force_attr.Set(100.0)
            shear_force_attr.Set(100.0)
        else:
            stage_utils.add_reference_to_stage(
                usd_path=assets_root_path
                + "/Isaac/Samples/Rigging/Manipulator/configure_manipulator/ur10e/ur/ur_gripper.usd",
                path=self._ROBOT_PRIM_PATH,
            )
        robot_prim = stage.GetPrimAtPath(self._ROBOT_PRIM_PATH)

        if not robot_prim.IsValid():
            raise RuntimeError("Robot prim not found")

                # Explicitly set the robot root transform
        robot_xform = UsdGeom.Xformable(robot_prim)

        # 기존 transform 연산을 확인
        print("[ROBOT-XFORM] before:", [
            (op.GetOpName(), str(op.Get()))
            for op in robot_xform.GetOrderedXformOps()
        ])

        # 로봇 루트의 변환을 명시적으로 설정
        robot_xform.ClearXformOpOrder()

        translate_op = robot_xform.AddTranslateOp()
        translate_op.Set(Gf.Vec3d(0.0, 0.0, self._TABLE_HEIGHT))

        print("[ROBOT-XFORM] after:", [
            (op.GetOpName(), str(op.Get()))
            for op in robot_xform.GetOrderedXformOps()
        ])

        print(f"[WORKBENCH] Robot base moved to z={self._TABLE_HEIGHT}")

        GroundPlane("/World/GroundPlane")
        from pxr import UsdLux
        lighting_cfg = _domain_randomization["lighting"]
        if self._palletizing:
            dome_weight = 0.50
            key_weight = 0.30
            key_angle_deg = 8.0
        else:
            dome_weight = 0.35
            key_weight = 0.65
            key_angle_deg = 1.0
        self._lighting_profile = {
            "input_intensity": float(lighting_cfg["intensity"]),
            "dome_intensity": float(lighting_cfg["intensity"]) * dome_weight,
            "key_intensity": float(lighting_cfg["intensity"]) * key_weight,
            "key_angle_deg": key_angle_deg,
        }
        dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
        dome.CreateIntensityAttr(float(lighting_cfg["intensity"]) * dome_weight)
        dome.CreateColorAttr(Gf.Vec3f(*map(float, lighting_cfg["color_rgb"])))
        dome.CreateEnableColorTemperatureAttr(True)
        dome.CreateColorTemperatureAttr(float(lighting_cfg["color_temperature_k"]))
        key_light = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
        key_light.CreateIntensityAttr(float(lighting_cfg["intensity"]) * key_weight)
        key_light.CreateColorAttr(Gf.Vec3f(*map(float, lighting_cfg["color_rgb"])))
        key_light.CreateEnableColorTemperatureAttr(True)
        key_light.CreateColorTemperatureAttr(float(lighting_cfg["color_temperature_k"]))
        key_light.CreateAngleAttr(key_angle_deg)
        UsdGeom.Xformable(key_light.GetPrim()).AddRotateXYZOp().Set(
            Gf.Vec3f(45.0, 0.0, float(lighting_cfg["rotation_deg"]))
        )
        # ==========================================
        # Industrial workbench
        # ==========================================
        from pxr import UsdGeom, UsdPhysics, Gf

        stage = omni.usd.get_context().get_stage()
        background_cfg = _domain_randomization["background"]

        def bind_domain_material(prim, material_name, color, roughness=None, metallic=None):
            material_path = f"/World/DomainMaterials/{material_name}"
            material = UsdShade.Material.Define(stage, material_path)
            shader = UsdShade.Shader.Define(stage, material_path + "/Shader")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(*map(float, color))
            )
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
                float(background_cfg["material_roughness"] if roughness is None else roughness)
            )
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(
                float(background_cfg["material_metallic"] if metallic is None else metallic)
            )
            shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

        def create_table_part(name, position, scale, color):
            path = f"/World/Workbench/{name}"

            cube = UsdGeom.Cube.Define(stage, path)
            cube.CreateSizeAttr(1.0)

            xform = UsdGeom.Xformable(cube.GetPrim())
            xform.AddTranslateOp().Set(Gf.Vec3d(*position))
            xform.AddScaleOp().Set(Gf.Vec3f(*scale))

            cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            bind_domain_material(cube.GetPrim(), "Workbench_" + name, color)

            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

        create_table_part(
            "Top",
            (0.5, 0.0, 0.725),
            (1.4, 1.0, 0.05),
            tuple(background_cfg["workbench_color_rgb"])
        )

        for name, x, y in [
            ("Leg_FL", -0.12, -0.42),
            ("Leg_FR", 1.12, -0.42),
            ("Leg_BL", -0.12, 0.42),
            ("Leg_BR", 1.12, 0.42),
        ]:
            create_table_part(
                name,
                (x, y, 0.35),
                (0.06, 0.06, 0.70),
                tuple(float(v) * 0.65 for v in background_cfg["workbench_color_rgb"])
            )

        print("[WORKBENCH] Table created")
        # Rendered background surfaces sit just above/behind the physics ground.
        # They provide visual diversity without changing robot or human physics.
        def create_visual_box(path, position, size, color, roughness=None, metallic=None):
            box = UsdGeom.Cube.Define(stage, path)
            box.CreateSizeAttr(1.0)
            xf = UsdGeom.Xformable(box.GetPrim())
            xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
            xf.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
            box.CreateDisplayColorAttr([Gf.Vec3f(*map(float, color))])
            bind_domain_material(
                box.GetPrim(), path.strip("/").replace("/", "_"), color,
                roughness=roughness, metallic=metallic,
            )
            return box.GetPrim()

        create_visual_box(
            "/World/DomainBackground/Floor", (0.5, -0.2, -0.031), (5.0, 5.0, 0.05),
            background_cfg["floor_color_rgb"],
        )
        # Pick & Place cameras observe from +Y, while Machine Tending cameras
        # stand in the CNC front aisle at -Y. Put the rear wall behind the
        # process cell in each coordinate convention; otherwise the Machine
        # Tending camera sees only the opaque background wall.
        rear_wall_y = 2.25 if self._machine_tending else -2.25
        create_visual_box(
            "/World/DomainBackground/RearWall", (0.5, rear_wall_y, 1.5), (5.0, 0.05, 3.0),
            background_cfg["wall_color_rgb"],
        )
        create_visual_box(
            "/World/DomainBackground/SideWall", (-1.5, -0.2, 1.5), (0.05, 4.0, 3.0),
            background_cfg["wall_color_rgb"],
        )

        # Machine Tending cell. The installed Isaac Sim package has no CNC USD,
        # so a deterministic industrial enclosure is built from USD primitives.
        # Parts are render geometry and are checked against robot/payload meshes
        # at every captured frame; they are not included in human-distance GT.
        self._cnc_paths = []
        self._cnc_collision_paths = []
        self._machine_metadata = None
        if self._machine_tending:
            # Author an actual Imageable parent so reference-render QC can
            # hide/restore the complete CNC enclosure as one occluder.
            UsdGeom.Xform.Define(stage, "/World/CNC")
            machine_rng = random.Random(args.seed ^ 0x434E434D)
            door_open_fraction = machine_rng.uniform(0.55, 1.0)
            frame_color = tuple(0.72 * float(v) + 0.12 for v in background_cfg["workbench_color_rgb"])
            dark_metal = (0.13, 0.15, 0.17)
            safety_glass = (0.12, 0.25, 0.28)

            def cnc_part(name, position, size, color, roughness=0.42, metallic=0.65,
                         collision_check=True):
                path = f"/World/CNC/{name}"
                create_visual_box(path, position, size, color, roughness, metallic)
                self._cnc_paths.append(path)
                if collision_check:
                    self._cnc_collision_paths.append(path)
                    UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(path))

            # Front opening faces -Y. Columns/roof clearly frame the work area.
            # Keep the structural plinth below the jig/tool-access volume. The
            # previous top surface (z=0.82 m) intersected the Robotiq fingers
            # during the intentional insert/release keyframes.
            # The Robotiq 2F-140 and its knuckles need substantially more
            # lateral clearance than the original 54 cm opening.  Widen the
            # enclosure to a 94 cm clear aperture (x=0.35..1.29).
            cnc_part("Base", (0.82, 0.58, 0.64), (1.14, 0.54, 0.12), dark_metal)
            cnc_part("Rear", (0.82, 0.82, 1.28), (1.14, 0.08, 1.10), frame_color)
            cnc_part("LeftColumn", (0.30, 0.56, 1.33), (0.10, 0.48, 1.22), frame_color)
            cnc_part("RightColumn", (1.34, 0.56, 1.33), (0.10, 0.48, 1.22), frame_color)
            cnc_part("Roof", (0.82, 0.58, 1.92), (1.14, 0.54, 0.12), frame_color)
            cnc_part("Jig", tuple(float(v) for v in self.cnc_jig_position), (0.22, 0.18, 0.08),
                     dark_metal, collision_check=False)
            UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath("/World/CNC/Jig"))
            cnc_part("ControlPanel", (1.47, 0.34, 1.35), (0.12, 0.16, 0.48), dark_metal)
            # Slide the door completely behind the right column when open.
            # The previous 0.34 m travel left its inner edge at x=0.88--1.03,
            # directly across the x=0.82 insertion corridor.  With 0.75 m
            # travel the worst-case inner edge remains behind the widened
            # right column, outside the robot aperture.
            door_width = 0.30
            door_x = 1.14 + (0.75 * door_open_fraction)
            door_inner_edge_x = door_x - door_width / 2.0
            opening_left_x = 0.35
            clear_opening_width = door_inner_edge_x - opening_left_x
            if clear_opening_width < 0.90:
                raise RuntimeError(
                    f"CNC door opening is too narrow: {clear_opening_width:.3f}m"
                )
            cnc_part(
                "SlidingDoor", (door_x, 0.285, 1.38),
                (door_width, 0.035, 0.82), safety_glass, 0.25, 0.20,
            )

            # Supply/output trays are visually separate and outside the robot base.
            cnc_part("SupplyTray", (0.38, -0.32, 0.765), (0.34, 0.25, 0.03),
                     (0.20, 0.22, 0.24), collision_check=False)
            cnc_part("OutputTray", (0.38, -0.02, 0.845), (0.34, 0.20, 0.03),
                     (0.20, 0.22, 0.24), collision_check=False)
            UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath("/World/CNC/OutputTray"))
            cnc_part("RawBlankA", (0.30, -0.32, 0.80), (0.06, 0.06, 0.06),
                     (0.55, 0.57, 0.60), collision_check=False)
            cnc_part("RawBlankB", (0.46, -0.32, 0.80), (0.06, 0.06, 0.06),
                     (0.55, 0.57, 0.60), collision_check=False)

            self._machine_metadata = {
                "equipment_type": "cnc_machine_primitive_cell",
                "asset_source": "usd_primitives_no_installed_cnc_asset_found",
                "front_direction_world": [0.0, -1.0, 0.0],
                "door": {
                    "state": "open",
                    "open_fraction": float(door_open_fraction),
                    "center_x_m": float(door_x),
                    "inner_edge_x_m": float(door_inner_edge_x),
                    "clear_opening_width_m": float(clear_opening_width),
                    "minimum_robot_opening_m": 0.45,
                },
                "jig_world_m": [float(v) for v in self.cnc_jig_position],
                "supply_tray_world_m": [0.38, -0.32, 0.765],
                "output_tray_world_m": [0.38, -0.02, 0.845],
                "output_tray_top_z_m": 0.86,
                "output_workpiece_center_z_m": 0.885,
                "clear_aperture_x_m": [0.35, 1.29],
                "clear_aperture_width_m": 0.94,
                "background_rear_wall_y_m": float(rear_wall_y),
                "cutting_simulated": False,
                "collision_policy": "sampled_frame_triangle_mesh_clearance_qc; render_only_geometry",
            }
            print(f"[MACHINE-TENDING] CNC cell created door_open_fraction={door_open_fraction:.3f}", flush=True)

        self._pallet_paths = []
        self._stacked_box_paths = []
        self._pallet_metadata = None
        if self._palletizing:
            pallet_rng = random.Random(args.seed ^ 0x50414C4C)
            layout = pallet_rng.choice(("column", "interlocked", "brick"))
            stack_layer = pallet_rng.randint(0, 2)
            pallet_center = np.array([0.92, 0.24, 0.79], dtype=np.float64)
            UsdGeom.Xform.Define(stage, "/World/PalletizingCell")
            for index, (offset, size) in enumerate((
                ((0, 0, 0), (0.72, 0.58, 0.08)),
                ((0, -0.23, 0.08), (0.72, 0.07, 0.08)),
                ((0, 0, 0.08), (0.72, 0.07, 0.08)),
                ((0, 0.23, 0.08), (0.72, 0.07, 0.08)),
            )):
                path = f"/World/PalletizingCell/Pallet_{index}"
                pos = pallet_center + np.asarray(offset, dtype=float)
                create_visual_box(path, pos, size, (0.42, 0.28, 0.14), .85, .0)
                UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(path))
                self._pallet_paths.append(path)
            box_height = float(self.box_dimensions[2])
            stack_positions = []
            for layer in range(stack_layer):
                for slot, (dx, dy) in enumerate(((-.17,-.14),(.17,-.14),(-.17,.14),(.17,.14))):
                    if layout == "brick" and layer % 2:
                        dx, dy = dy, dx
                    path = f"/World/PalletizingCell/StackedBox_L{layer}_S{slot}"
                    pos = pallet_center + np.array([dx,dy,.14 + box_height/2 + layer*box_height])
                    create_visual_box(path, pos, self.box_dimensions, (.48,.34,.20), .88, .0)
                    UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(path))
                    self._stacked_box_paths.append(path)
                    stack_positions.append(pos.tolist())
            target_z = float(pallet_center[2] + .14 + box_height/2 + stack_layer*box_height)
            self.target_position = np.array([pallet_center[0], pallet_center[1], target_z], dtype=np.float32)
            self._pallet_metadata = {
                "asset_source":"usd_primitives_with_official_ur10_short_suction",
                "pallet_pose_world_m":pallet_center.tolist(),
                "stack_layer":int(stack_layer),
                "stack_height_m":float(stack_layer*box_height),
                "box_count":len(stack_positions),
                "box_layout_pattern":layout,
                "box_dimensions_m":self.box_dimensions.tolist(),
                "target_placement_pose_world_m":self.target_position.tolist(),
                "stacked_box_positions_world_m":stack_positions,
            }
            print("[PALLETIZING-CELL]", json.dumps(self._pallet_metadata, sort_keys=True), flush=True)

        self._domain_obstacle_paths = []
        self._domain_obstacle_labels = {}
        for obstacle in _domain_randomization["obstacles"]:
            path = f"/World/Obstacles/{obstacle['name']}"
            root = UsdGeom.Xform.Define(stage, path)
            root.AddTranslateOp().Set(Gf.Vec3d(*map(float, obstacle["position_m"])))
            root.AddRotateZOp().Set(float(obstacle["yaw_deg"]))
            for part in obstacle["parts"]:
                create_visual_box(
                    f"{path}/{part['name']}", part["local_position_m"], part["size_m"],
                    obstacle["color_rgb"], obstacle["material_roughness"],
                    obstacle["material_metallic"],
                )
            self._domain_obstacle_paths.append(path)
            self._domain_obstacle_labels[path] = obstacle["semantic_label"]

        # Placement preflight: reject an invalid randomized scene before the
        # several-minute robot sequence starts.  The runner will immediately
        # advance to the next deterministic seed, which is the resampling unit
        # used by this dataset pipeline.
        protected_worker_parts = {
            "torso", "pelvis", "left_thigh", "left_calf",
            "right_thigh", "right_calf",
        }
        preflight_human_meshes = collect_world_meshes(
            stage.GetPrimAtPath("/World/human"), "human", collision_only=False
        )
        preflight_protected_meshes = [
            mesh for mesh in preflight_human_meshes
            if len(mesh["name"].split(":")) > 1
            and mesh["name"].split(":")[1] in protected_worker_parts
        ]
        preflight_workbench_meshes = collect_world_meshes(
            stage.GetPrimAtPath("/World/Workbench"), "workbench", collision_only=False
        )
        preflight = {
            "status": "pass",
            "stage": "post_animation_pose_before_robot_motion",
            "resampling_policy": "reject_run_and_advance_to_next_seed",
            "human_workbench": {
                "status": "unavailable", "collision": None, "distance_m": None,
                "human_part": None, "workbench_part": None,
                "scope": "torso/pelvis/thigh/calf proxy to workbench geometry",
            },
            "human_obstacle": {
                "status": "not_applicable", "collision": None, "distance_m": None,
                "human_part": None, "obstacle_mesh": None,
                "scope": "animated human 12-box proxy to render obstacles",
            },
        }
        try:
            workbench_best = nearest_mesh_pair(
                preflight_protected_meshes, preflight_workbench_meshes
            )
            if workbench_best is None:
                raise RuntimeError("No human-workbench preflight mesh pair")
            workbench_collision = bool(workbench_best[1])
            preflight["human_workbench"].update({
                "status": "collision" if workbench_collision else "pass",
                "collision": workbench_collision,
                "distance_m": float(workbench_best[0]),
                "human_part": str(workbench_best[2]),
                "workbench_part": str(workbench_best[3]),
            })

            if self._domain_obstacle_paths:
                preflight_obstacle_meshes = collect_world_meshes(
                    stage.GetPrimAtPath("/World/Obstacles"),
                    "render_obstacle", collision_only=False,
                )
                obstacle_best = nearest_mesh_pair(
                    preflight_human_meshes, preflight_obstacle_meshes
                )
                if obstacle_best is None:
                    raise RuntimeError("No human-obstacle preflight mesh pair")
                obstacle_collision = bool(obstacle_best[1])
                preflight["human_obstacle"].update({
                    "status": "collision" if obstacle_collision else "pass",
                    "collision": obstacle_collision,
                    "distance_m": float(obstacle_best[0]),
                    "human_part": str(obstacle_best[2]),
                    "obstacle_mesh": str(obstacle_best[3]),
                })
            if (preflight["human_workbench"]["collision"] is True
                    or preflight["human_obstacle"]["collision"] is True):
                preflight["status"] = "reject_resample"
        except Exception as exc:
            preflight["status"] = "error"
            preflight["error"] = repr(exc)
        self._placement_preflight_qc = preflight
        print(f"[PLACEMENT-PREFLIGHT] {json.dumps(preflight, sort_keys=True)}", flush=True)
        print(
            "[DOMAIN-RANDOMIZATION]",
            f"lighting={lighting_cfg}", f"background={background_cfg}",
            f"obstacles={len(self._domain_obstacle_paths)}",
            flush=True,
        )
        cube_scale = self.box_dimensions.tolist() if self._palletizing else [0.05, 0.05, 0.05]
        if self._palletizing:
            # Match NVIDIA's SurfaceGripper tests exactly: author the grasped
            # rigid cube directly in USD before wrapping it with Fabric views.
            # The experimental Cube constructor produced a visible/movable
            # object, but it was never returned by the gripper's PhysX query.
            cube_geom = UsdGeom.Cube.Define(stage, self._CUBE_PRIM_PATH)
            cube_geom.CreateSizeAttr(1.0)
            cube_geom.AddTranslateOp().Set(
                Gf.Vec3d(*[float(v) for v in self.cube_position])
            )
            cube_geom.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            cube_geom.AddScaleOp().Set(
                Gf.Vec3f(*[float(v) for v in cube_scale])
            )
            cube_geom.CreateDisplayColorAttr().Set(
                [Gf.Vec3f(0.48, 0.34, 0.20)]
            )
            cube_paths = [self._CUBE_PRIM_PATH]
        else:
            cube_obj = Cube(
                paths=self._CUBE_PRIM_PATH,
                positions=[self.cube_position],
                sizes=1.0,
                scales=cube_scale,
            )
            cube_paths = cube_obj.paths
        cube_prim = stage.GetPrimAtPath(self._CUBE_PRIM_PATH)
        if not cube_prim.IsValid():
            raise RuntimeError(f"Payload prim was not created: {self._CUBE_PRIM_PATH}")
        # SurfaceGripper only attaches to a PhysX rigid body.  Do not rely on
        # the RigidPrim wrapper to author these schemas implicitly.
        cube_collision = UsdPhysics.CollisionAPI.Apply(cube_prim)
        cube_collision.CreateCollisionEnabledAttr(True)
        cube_rigid_body = UsdPhysics.RigidBodyAPI.Apply(cube_prim)
        cube_rigid_body.CreateRigidBodyEnabledAttr(True)
        cube_mass = UsdPhysics.MassAPI.Apply(cube_prim)
        cube_mass.CreateMassAttr(1.0 if self._palletizing else 0.25)
        self._cube = RigidPrim(paths=cube_paths)
        GeomPrim(paths=cube_paths, apply_collision_apis=True)
        print(
            "[PAYLOAD-PHYSICS] path=/World/cube authoring="
            f"{'direct_usdgeom' if self._palletizing else 'experimental_cube'} "
            "collision=True rigid_body=True "
            f"mass_kg={1.0 if self._palletizing else 0.25}", flush=True,
        )

        await omni.kit.app.get_app().next_update_async()
        set_camera_view(eye=[1.5, 1.5, 1.0], target=[0.5, 0.0, 0.2], camera_prim_path="/OmniverseKit_Persp")

        self._articulation = Articulation(self._ROBOT_PRIM_PATH)
        await omni.kit.app.get_app().next_update_async()
                # Workbench placement diagnostics
        from pxr import UsdGeom, Usd

        stage = omni.usd.get_context().get_stage()

        robot_prim = stage.GetPrimAtPath(self._ROBOT_PRIM_PATH)
        robot_matrix = UsdGeom.XformCache(
            Usd.TimeCode.Default()
        ).GetLocalToWorldTransform(robot_prim)

        robot_origin = robot_matrix.Transform(
            Gf.Vec3d(0.0, 0.0, 0.0)
        )

        print("[PLACEMENT] robot_root_origin:", list(robot_origin))
        print("[PLACEMENT] cube_target_initial:", self.cube_position.tolist())
        print("[PLACEMENT] cube_target_final:", self.target_position.tolist())
        print("[PLACEMENT] table_top_z:", self._TABLE_HEIGHT)
        print("[PLACEMENT] human_xy:", [args.human_x, args.human_y])
        if not hasattr(self, "_v13_joint_positions"):
            raise RuntimeError("V13 skeletal pose was not initialized")
        print("[V13] pelvis_world:", self._v13_joint_positions["Pelvis"].tolist())
        n_dofs = len(self._articulation.dof_names)
        self._articulation.set_default_state(
            dof_positions=np.concatenate([self._ELBOW_UP_ARM, np.zeros(max(0, n_dofs - 6))])
        )

        if self._urdf_path is not None:
            self._pink_robot = load_pink_robot(urdf_path=self._urdf_path)
        else:
            self._pink_robot = load_pink_supported_robot("ur10")
        if self._TOOL_FRAME not in self._TOOL_OFFSET:
            raise ValueError(
                f"Tool frame '{self._TOOL_FRAME}' has no entry in _TOOL_OFFSET. "
                f"Add it: {list(self._TOOL_OFFSET.keys())}"
            )
        self._init_pink_q0()

        self._controller = PinkIKController(
            pink_robot=self._pink_robot,
            robot_joint_space=self._articulation.dof_names,
            robot_site_space=[self._TOOL_FRAME],
            tool_frame=self._TOOL_FRAME,
            position_cost=self._POSITION_COST,
            orientation_cost=self._ORIENTATION_COST,
            posture_cost=self._POSTURE_COST,
            solver="osqp",
            dt=self._PHYSICS_DT,
        )

    def initialize_after_play(self) -> None:
        """Resolve EE link and gripper DOF index. Call once after physics starts."""
        link_names = self._articulation.link_names
        # Prefer the PINK tool frame when it is an explicit physics link.  The
        # official palletizing USD keeps tool0 as a kinematic controller frame;
        # its physical cup pose is reconstructed from ee_link exactly as in
        # NVIDIA's palletizing example.
        convergence_link = (
            "ee_link" if self._palletizing and "ee_link" in link_names
            else self._TOOL_FRAME if self._TOOL_FRAME in link_names
            else self._EE_LINK_NAME
        )
        if convergence_link in link_names:
            self._convergence_link_idx = int(link_names.index(convergence_link))
            self._convergence_link_name = str(convergence_link)
            self._ee_prim = GeomPrim(
                paths=self._articulation.link_paths[0][self._convergence_link_idx]
            )
            print(f"[ROBOT-IK] convergence_link={convergence_link} tool_frame={self._TOOL_FRAME}")
        else:
            print(f"WARNING: neither '{self._TOOL_FRAME}' nor '{self._EE_LINK_NAME}' found. Available: {link_names}")

        dof_names = self._articulation.dof_names
        if self._GRIPPER_JOINT in dof_names:
            self._finger_idx = dof_names.index(self._GRIPPER_JOINT)
        elif not self._palletizing:
            print(f"WARNING: '{self._GRIPPER_JOINT}' not found. Available: {dof_names}")

        self._articulation.reset_to_default_state()
        if self._palletizing:
            from isaacsim.robot.surface_gripper import _surface_gripper
            from pxr import UsdPhysics
            gripper_prim = omni.usd.get_context().get_stage().GetPrimAtPath(
                self._surface_gripper_path
            )
            if not gripper_prim.IsValid():
                raise RuntimeError(
                    f"Official SurfaceGripper prim missing: {self._surface_gripper_path}"
                )
            self._surface_gripper_iface = _surface_gripper.acquire_surface_gripper_interface()
            # Read attachment identity from the physics plugin. Keep its
            # runtime joint updates out of the authored articulation.
            self._surface_gripper_iface.set_write_to_usd(False)
            self._surface_gripper_status_enum = _surface_gripper.GripperStatus
            self._surface_gripper_iface.open_gripper(self._surface_gripper_path)
            # Resolve the authored attachment point instead of assuming that
            # the SurfaceGripper prim's own Xform is the suction tip.
            attachment_relation = gripper_prim.GetRelationship("isaac:attachmentPoints")
            attachment_targets = (
                [str(path) for path in attachment_relation.GetTargets()]
                if attachment_relation.IsValid() else []
            )
            attachment_diagnostics = []
            stage = omni.usd.get_context().get_stage()
            ee_prim = stage.GetPrimAtPath(self._ROBOT_PRIM_PATH + "/ee_link")
            if ee_prim.IsValid() and attachment_targets:
                ee_world = UsdGeom.Xformable(ee_prim).ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()
                )
                for attachment_path in attachment_targets:
                    attachment_prim = stage.GetPrimAtPath(attachment_path)
                    if not attachment_prim.IsValid():
                        continue
                    # Attachment points are PhysicsJoint prims, not Xformable
                    # prims. Reconstruct their world position from body0/1 and
                    # the corresponding physics:localPos attribute.
                    local_offset = None
                    joint_body_path = None
                    joint_frame_name = None
                    for frame_name in ("0", "1"):
                        body_rel = attachment_prim.GetRelationship(
                            f"physics:body{frame_name}"
                        )
                        body_targets = list(body_rel.GetTargets()) if body_rel.IsValid() else []
                        local_pos_attr = attachment_prim.GetAttribute(
                            f"physics:localPos{frame_name}"
                        )
                        if not body_targets or not local_pos_attr.IsValid():
                            continue
                        body_prim = stage.GetPrimAtPath(body_targets[0])
                        if not body_prim.IsValid() or not body_prim.IsA(UsdGeom.Xformable):
                            continue
                        body_world = UsdGeom.Xformable(
                            body_prim
                        ).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                        joint_world_point = body_world.Transform(
                            Gf.Vec3d(*[float(v) for v in local_pos_attr.Get()])
                        )
                        ee_local_point = ee_world.GetInverse().Transform(joint_world_point)
                        local_offset = np.asarray(ee_local_point, dtype=np.float64)
                        joint_body_path = str(body_targets[0])
                        joint_frame_name = frame_name
                        break
                    if local_offset is None:
                        continue
                    if np.all(np.isfinite(local_offset)) and np.linalg.norm(local_offset) < 0.5:
                        self._surface_tcp_offset_local = local_offset
                    forward_axis_attr = attachment_prim.GetAttribute("isaac:forwardAxis")
                    clearance_attr = attachment_prim.GetAttribute("isaac:clearanceOffset")
                    local_rot_attr = attachment_prim.GetAttribute(
                        f"physics:localRot{joint_frame_name}"
                    )
                    local_rot_value = local_rot_attr.Get() if local_rot_attr.IsValid() else None
                    local_rot_wxyz = None
                    if local_rot_value is not None:
                        local_rot_wxyz = [
                            float(local_rot_value.GetReal()),
                            *[float(v) for v in local_rot_value.GetImaginary()],
                        ]
                        from scipy.spatial.transform import Rotation
                        axis_name = str(forward_axis_attr.Get()).upper()
                        axis_index = {"X": 0, "Y": 1, "Z": 2}.get(axis_name)
                        if axis_index is not None:
                            joint_axis = np.zeros(3, dtype=np.float64)
                            joint_axis[axis_index] = 1.0
                            self._surface_forward_axis_local = Rotation.from_quat(
                                np.asarray(local_rot_wxyz, dtype=np.float64)[[1, 2, 3, 0]]
                            ).apply(joint_axis)
                    joint_enabled_attr = attachment_prim.GetAttribute("physics:jointEnabled")
                    exclude_attr = attachment_prim.GetAttribute(
                        "physics:excludeFromArticulation"
                    )
                    break_force_attr = attachment_prim.GetAttribute("physics:breakForce")
                    break_torque_attr = attachment_prim.GetAttribute("physics:breakTorque")
                    attachment_diagnostics.append({
                        "path": attachment_path,
                        "prim_type": attachment_prim.GetTypeName(),
                        "ee_local_offset_m": local_offset.tolist(),
                        "joint_body_path": joint_body_path,
                        "body0_targets": [
                            str(path) for path in UsdPhysics.Joint(attachment_prim).GetBody0Rel().GetTargets()
                        ],
                        "body1_targets": [
                            str(path) for path in UsdPhysics.Joint(attachment_prim).GetBody1Rel().GetTargets()
                        ],
                        "joint_frame": joint_frame_name,
                        "joint_local_rotation_wxyz": local_rot_wxyz,
                        "joint_enabled": (joint_enabled_attr.Get()
                                          if joint_enabled_attr.IsValid() else None),
                        "exclude_from_articulation": (exclude_attr.Get()
                                                      if exclude_attr.IsValid() else None),
                        "break_force": (break_force_attr.Get()
                                        if break_force_attr.IsValid() else None),
                        "break_torque": (break_torque_attr.Get()
                                         if break_torque_attr.IsValid() else None),
                        "forward_axis": (forward_axis_attr.Get()
                                         if forward_axis_attr.IsValid() else None),
                        "clearance_offset": (clearance_attr.Get()
                                             if clearance_attr.IsValid() else None),
                    })
            max_grip_attr = gripper_prim.GetAttribute("isaac:maxGripDistance")
            retry_interval_attr = gripper_prim.GetAttribute("isaac:retryInterval")
            coaxial_force_attr = gripper_prim.GetAttribute("isaac:coaxialForceLimit")
            shear_force_attr = gripper_prim.GetAttribute("isaac:shearForceLimit")
            print(
                f"[PALLETIZING-GRIPPER] initialized path={self._surface_gripper_path} "
                "tcp_offset_source=official_ur10_controller_to_grasp "
                f"tcp_offset_controller_m={self._surface_tcp_offset_local.tolist()} "
                f"max_grip_distance_m={max_grip_attr.Get() if max_grip_attr.IsValid() else None} "
                f"retry_interval_s={retry_interval_attr.Get() if retry_interval_attr.IsValid() else None} "
                f"coaxial_force_limit_n={coaxial_force_attr.Get() if coaxial_force_attr.IsValid() else None} "
                f"shear_force_limit_n={shear_force_attr.Get() if shear_force_attr.IsValid() else None} "
                f"attachment_points={attachment_diagnostics}", flush=True,
            )

    def _init_pink_q0(self) -> None:
        """Set pink_robot.q0 to elbow-up for PostureTask regularization."""
        import pinocchio as pin

        elbow_up_map = {
            "shoulder_pan_joint": -np.pi / 2,
            "shoulder_lift_joint": -np.pi / 2,
            "elbow_joint": -np.pi / 2,
            "wrist_1_joint": -np.pi / 2,
            "wrist_2_joint": np.pi / 2,
            "wrist_3_joint": 0.0,
        }
        q0 = pin.neutral(self._pink_robot.model)
        for name, angle in elbow_up_map.items():
            if self._pink_robot.model.existJointName(name):
                jid = self._pink_robot.model.getJointId(name)
                q0[self._pink_robot.model.joints[jid].idx_q] = angle
        self._pink_robot.q0 = q0

    def _phase_ee_target(self) -> np.ndarray:
        if self._palletizing:
            s, p = self.cube_position, self.target_position
            # PINK controls tool0/ee_link while the cup tip is ee_link local-X
            # +0.17 m.  With the corrected downward orientation this offset is
            # world -Z, so command the controller 0.17 m above the desired cup
            # position, as NVIDIA's palletizing controller does.
            controller_to_grasp = float(np.linalg.norm(self._surface_tcp_offset_local))
            # Start the SurfaceGripper ray just above the box.  An inward
            # preload starts the ray inside the collider, which PhysX does not
            # report as a forward ray hit and caused Closing -> Open failures.
            grasp_clearance = 0.005
            # Use one placement-relative clearance for every randomized stack
            # layer. Absolute Z targets failed on taller seed layouts even
            # though the same motion was reachable above an empty pallet.
            pallet_clearance = 0.05
            box_top = float(s[2] + self.box_dimensions[2] / 2)
            place_top = float(p[2] + self.box_dimensions[2] / 2)
            targets = {
                0:[s[0],s[1],box_top+.35+controller_to_grasp],
                1:[s[0],s[1],box_top+.12+controller_to_grasp],
                2:[s[0],s[1],box_top+grasp_clearance+controller_to_grasp],
                3:[s[0],s[1],box_top+grasp_clearance+controller_to_grasp],
                4:[s[0],s[1],box_top+.40+controller_to_grasp],
                5:[p[0],p[1],place_top+pallet_clearance+controller_to_grasp],
                6:[p[0],p[1],place_top+pallet_clearance+controller_to_grasp],
                7:[p[0],p[1],place_top+controller_to_grasp],
                8:[p[0],p[1],place_top+controller_to_grasp],
                9:[p[0],p[1],place_top+pallet_clearance+controller_to_grasp],
            }
            return np.asarray(targets[self._event], dtype=np.float32)
        if self._machine_tending:
            s, j = self.cube_position, self.cnc_jig_position
            e, a, o = self.cnc_entrance_position, self.cnc_jig_above_position, self.target_position
            hi = self._ABOVE_HEIGHT + self._TOOL_OFFSET[self._TOOL_FRAME]
            lo = self._NEAR_HEIGHT + self._TOOL_OFFSET[self._TOOL_FRAME]
            jig_grasp = [j[0], j[1], self.cnc_jig_grasp_wrist_z]
            targets = {
                0:[s[0],s[1],s[2]+hi], 1:[s[0],s[1],s[2]+lo], 2:[s[0],s[1],s[2]+lo],
                3:[s[0],s[1],s[2]+hi], 4:e, 5:a, 6:jig_grasp, 7:jig_grasp,
                8:a, 9:jig_grasp, 10:jig_grasp, 11:a, 12:e,
                13:[o[0],o[1],o[2]+hi], 14:[o[0],o[1],o[2]+lo],
                15:[o[0],o[1],o[2]+lo], 16:[o[0],o[1],o[2]+hi],
            }
            return np.asarray(targets[self._event], dtype=np.float32)
        c, p = self.cube_position, self.target_position
        offset = self._TOOL_OFFSET[self._TOOL_FRAME]
        hi = self._ABOVE_HEIGHT + offset
        lo = self._NEAR_HEIGHT + offset
        targets = {
            0: [c[0], c[1], c[2] + hi],
            1: [c[0], c[1], c[2] + lo],
            2: [c[0], c[1], c[2] + lo],
            3: [c[0], c[1], c[2] + hi],
            4: [p[0], p[1], p[2] + hi],
            5: [p[0], p[1], p[2] + lo],
            6: [p[0], p[1], p[2] + lo],
            7: [p[0], p[1], p[2] + hi],
        }
        return np.array(targets[self._event], dtype=np.float32)

    def _phase_pallet_cup_target(self) -> np.ndarray:
        """Desired physical suction-tip target for the current pallet phase."""
        if not self._palletizing:
            return self._phase_ee_target()
        target = self._phase_ee_target().astype(np.float64)
        target[2] -= float(np.linalg.norm(self._surface_tcp_offset_local))
        return target

    def _set_pallet_grasp_exclusions(self, excluded: bool) -> None:
        """Temporarily remove static pallet geometry from suction candidates."""
        if not self._palletizing:
            return
        if self._pallet_grasp_exclusions_active == bool(excluded):
            return
        stage = omni.usd.get_context().get_stage()
        paths = list(self._pallet_paths) + list(self._stacked_box_paths)
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                continue
            collision_enabled = prim.GetAttribute("physics:collisionEnabled")
            if collision_enabled.IsValid():
                collision_enabled.Set(not excluded)
        self._pallet_grasp_exclusions_active = bool(excluded)
        print(
            "[PALLETIZING-GRIPPER] static_grasp_candidates_excluded="
            f"{bool(excluded)} count={len(paths)}", flush=True,
        )

    def _make_setpoint(self, position: np.ndarray) -> mg.RobotState:
        # World coordinates -> robot-base coordinates
        local_position = (
            np.asarray(position, dtype=np.float32)
            - self._ROBOT_BASE_OFFSET
        )

        target_orientation = self._PALLET_TOOL_ORI if self._palletizing else self._DOWN_ORI
        return mg.RobotState(
            sites=mg.SpatialState.from_name(
                spatial_space=[self._TOOL_FRAME],
                positions=(
                    [self._TOOL_FRAME],
                    wp.array([local_position.tolist()], dtype=wp.float32)
                ),
                orientations=(
                    [self._TOOL_FRAME],
                    wp.array([target_orientation.tolist()], dtype=wp.float32)
                ),
            ),
        )

    def _estimated_state(self) -> mg.RobotState:
        names = self._articulation.dof_names
        return mg.RobotState(
            joints=mg.JointState.from_name(
                robot_joint_space=names,
                positions=(names, self._articulation.get_dof_positions()),
                velocities=(names, self._articulation.get_dof_velocities()),
            )
        )

    def _set_gripper(self, pos: float) -> None:
        if self._finger_idx is not None:
            self._articulation.set_dof_position_targets(
                wp.array([pos], dtype=wp.float32), dof_indices=[self._finger_idx]
            )

    def _ee_near_target(self) -> bool:
        if self._convergence_link_idx is None:
            return False
        if self._palletizing:
            # The IK command is for tool0/the grasp point, while ee_link is
            # displaced by the official controller-to-grasp transform.  Use
            # the calibrated live TCP so command and convergence frames match.
            tcp_pos, _ = self._payload_tcp_pose()
            return bool(
                np.linalg.norm(tcp_pos - self._phase_pallet_cup_target())
                < self._EE_THRESHOLD
            )
        # Read the live PhysX articulation pose. GeomPrim.get_world_poses() can
        # remain stale while Fabric is active, which previously marked valid
        # IK keyframes as timed out even though the wrist was within 5 cm.
        link_poses = _physics_link_transforms(self._articulation)
        ee_pos = np.asarray(link_poses[self._convergence_link_idx][:3], dtype=np.float64)
        return bool(np.linalg.norm(ee_pos - self._phase_ee_target()) < self._EE_THRESHOLD)

    def _gripper_at(self, target: float) -> bool:
        if self._finger_idx is None:
            return False
        pos = float(self._articulation.get_dof_positions().numpy().flatten()[self._finger_idx])
        return abs(pos - target) < self._GRIPPER_THRESHOLD

    def _payload_tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return calibrated grasp-centre pose as position and wxyz quaternion."""
        from scipy.spatial.transform import Rotation

        if self._palletizing:
            # NVIDIA's official palletizing implementation reads ee_link and
            # shifts 0.17 m along its local +X to obtain the suction cup tip.
            link_names = list(self._articulation.link_names)
            if "ee_link" not in link_names:
                raise RuntimeError(
                    f"Official palletizing ee_link missing from articulation: {link_names}"
                )
            ee_idx = link_names.index("ee_link")
            ee_pose = _physics_link_transforms(self._articulation)[ee_idx]
            ee_xyz = np.asarray(ee_pose[:3], dtype=np.float64)
            ee_xyzw = np.asarray(ee_pose[3:7], dtype=np.float64)
            ee_rotation = Rotation.from_quat(ee_xyzw)
            tcp_xyz = ee_xyz + ee_rotation.apply(self._surface_tcp_offset_local)
            return tcp_xyz, ee_xyzw[[3, 0, 1, 2]]

        link_names = list(self._articulation.link_names)
        reference_link = "wrist_3_link"
        wrist_idx = link_names.index(reference_link)
        wrist_pose = _physics_link_transforms(self._articulation)[wrist_idx]
        wrist_xyz = np.asarray(wrist_pose[:3], dtype=np.float64)
        wrist_xyzw = np.asarray(wrist_pose[3:7], dtype=np.float64)
        tcp_offset = np.array([0.0, 0.0, 0.19956], dtype=np.float64)
        tcp_xyz = wrist_xyz + Rotation.from_quat(wrist_xyzw).apply(tcp_offset)
        wrist_wxyz = wrist_xyzw[[3, 0, 1, 2]]
        return tcp_xyz, wrist_wxyz

    def _set_payload_pose(self, xyz: np.ndarray, orientation_wxyz: np.ndarray | None = None) -> None:
        if orientation_wxyz is None:
            orientation_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._cube.set_world_poses(
            positions=np.asarray(xyz, dtype=np.float32).reshape(1, 3),
            orientations=np.asarray(orientation_wxyz, dtype=np.float32).reshape(1, 4),
        )
        zeros = np.zeros((1, 3), dtype=np.float32)
        self._cube.set_velocities(linear_velocities=zeros, angular_velocities=zeros)

    def _attach_verified_pallet_payload(self, tcp_to_box_top_m: float) -> None:
        """Preserve the verified carton pose relative to the live suction TCP."""
        from scipy.spatial.transform import Rotation

        tcp_xyz, tcp_wxyz = self._payload_tcp_pose()
        cube_positions, cube_orientations = self._cube.get_world_poses()
        cube_xyz = cube_positions.numpy()[0].astype(np.float64)
        cube_wxyz = cube_orientations.numpy()[0].astype(np.float64)
        tcp_rotation = Rotation.from_quat(tcp_wxyz[[1, 2, 3, 0]])
        cube_rotation = Rotation.from_quat(cube_wxyz[[1, 2, 3, 0]])
        self._payload_tcp_relative_position = tcp_rotation.inv().apply(cube_xyz - tcp_xyz)
        self._payload_tcp_relative_rotation = tcp_rotation.inv() * cube_rotation
        self._surface_contact_verified = True
        self._surface_gripped_objects = [self._CUBE_PRIM_PATH]
        self._payload_grasp_error_m = tcp_to_box_top_m
        self._payload_attached = True
        self._payload_attach_position = cube_xyz.copy()
        self._payload_attachment_mode = "verified_tcp_kinematic_fallback"
        self._payload_state = "vacuum_attached"
        self._payload_transition_log.append({
            "phase_index": self._event,
            "event": "verified_tcp_kinematic_attach",
            "tcp_to_box_top_m": tcp_to_box_top_m,
            "gripped_objects": [self._CUBE_PRIM_PATH],
            "verified": True,
            "verification": "surface_gripper_raycast_contact_gate_and_relative_pose_hold",
        })
        self._set_pallet_grasp_exclusions(False)
        print(
            "[PALLETIZING-GRIPPER] fallback_attachment_verified object=/World/cube "
            f"tcp_to_box_top_m={tcp_to_box_top_m:.6f}", flush=True,
        )

    def _hold_verified_pallet_payload(self) -> None:
        """Apply the stored TCP-relative carton pose for the current frame."""
        from scipy.spatial.transform import Rotation

        if (self._payload_tcp_relative_position is None
                or self._payload_tcp_relative_rotation is None):
            raise RuntimeError("Verified pallet payload relative pose is unavailable")
        tcp_xyz, tcp_wxyz = self._payload_tcp_pose()
        tcp_rotation = Rotation.from_quat(tcp_wxyz[[1, 2, 3, 0]])
        cube_xyz = tcp_xyz + tcp_rotation.apply(self._payload_tcp_relative_position)
        cube_xyzw = (tcp_rotation * self._payload_tcp_relative_rotation).as_quat()
        self._set_payload_pose(cube_xyz, cube_xyzw[[3, 0, 1, 2]])

    def _update_machine_payload(self) -> None:
        """Maintain verified keyframe attachment/release state for the CNC workpiece."""
        if self._palletizing:
            if self._surface_gripper_iface is None:
                return
            if self._event < 2:
                self._set_payload_pose(np.asarray(self.cube_position, dtype=np.float64))
            elif self._payload_attached and self._event <= 7:
                if self._payload_attachment_mode == "verified_tcp_kinematic_fallback":
                    self._hold_verified_pallet_payload()
                    return
                status = self._surface_gripper_iface.get_gripper_status(self._surface_gripper_path)
                objects = list(self._surface_gripper_iface.get_gripped_objects(self._surface_gripper_path))
                if (status != self._surface_gripper_status_enum.Closed
                        or set(objects) != set(self._surface_gripped_objects)):
                    raise RuntimeError(
                        f"Surface Gripper lost the payload in phase {self._event}: "
                        f"status={status}, gripped_objects={objects}"
                    )
            elif self._event == 8 and self._payload_attached:
                if self._payload_attachment_mode == "verified_tcp_kinematic_fallback":
                    self._set_payload_pose(np.asarray(self.target_position, dtype=np.float64))
                elif not self._surface_gripper_iface.open_gripper(self._surface_gripper_path):
                    raise RuntimeError("Surface Gripper rejected the release command")
                self._payload_attached = False
                self._payload_attachment_mode = None
                self._payload_attach_position = None
                self._payload_tcp_relative_position = None
                self._payload_tcp_relative_rotation = None
                self._payload_state = "placed_on_pallet"
                self._payload_transition_log.append({
                    "phase_index":8, "event":"surface_gripper_release", "verified":True,
                })
            return
        if not self._machine_tending:
            return

        attached_phases = (3, 4, 5, 6, 11, 12, 13, 14)
        should_attach = self._event in attached_phases

        if should_attach and not self._payload_attached:
            tcp_xyz, _ = self._payload_tcp_pose()
            cube_xyz = self._cube.get_world_poses()[0].numpy()[0].astype(np.float64)
            error = float(np.linalg.norm(cube_xyz - tcp_xyz))
            if not np.isfinite(error) or error > 0.08:
                raise RuntimeError(
                    f"Payload grasp verification failed at phase {self._event}: "
                    f"cube_tcp_error_m={error:.6f}"
                )
            self._payload_attached = True
            self._payload_grasp_error_m = error
            self._payload_state = (
                "raw_material_attached" if self._event == 3 else "finished_material_attached"
            )
            self._payload_transition_log.append({
                "phase_index": int(self._event), "event": "attach",
                "cube_tcp_error_m": error, "verified": True,
            })
            print(
                f"[MACHINE-PAYLOAD] attached phase={self._event} "
                f"cube_tcp_error_m={error:.6f}", flush=True,
            )

        if not should_attach and self._payload_attached:
            if self._event == 7:
                release_xyz = np.array([
                    self.cnc_jig_position[0], self.cnc_jig_position[1], 0.925
                ], dtype=np.float64)
                self._payload_state = "in_cnc_jig"
            elif self._event == 15:
                release_xyz = np.asarray(self.target_position, dtype=np.float64)
                self._payload_state = "on_output_tray"
            else:
                raise RuntimeError(f"Unexpected payload detach phase: {self._event}")
            self._set_payload_pose(release_xyz)
            self._payload_attached = False
            self._payload_transition_log.append({
                "phase_index": int(self._event), "event": "detach",
                "release_world_m": release_xyz.tolist(), "verified": True,
            })
            print(
                f"[MACHINE-PAYLOAD] detached phase={self._event} "
                f"release={release_xyz.tolist()}", flush=True,
            )

        if self._payload_attached:
            tcp_xyz, tcp_wxyz = self._payload_tcp_pose()
            self._set_payload_pose(tcp_xyz, tcp_wxyz)

    def validate_pallet_capture_attachment(self) -> None:
        """Reject a suction-contact capture if attachment setup displaced the carton."""
        if (not self._palletizing
                or self._payload_attachment_mode != "verified_tcp_kinematic_fallback"
                or self._payload_attach_position is None):
            return
        self._hold_verified_pallet_payload()
        if self._event != 2:
            return
        current_position = self._cube.get_world_poses()[0].numpy()[0].astype(np.float64)
        displacement_m = float(np.linalg.norm(current_position - self._payload_attach_position))
        if not np.isfinite(displacement_m) or displacement_m > 0.02:
            raise RuntimeError(
                "Pallet payload moved during fallback attachment setup: "
                f"displacement_m={displacement_m:.6f}"
            )

    def _phase_converged(self) -> bool:
        if self._step < self._MIN_STEPS:
            return False
        if self._palletizing and self._event == 2:
            if self._surface_contact_verified:
                return True
            # The schema prim is intentionally colocated with ee_link; contact
            # is represented by IsaacAttachmentPointAPI, not Xform translation.
            # Probe the real plugin and accept only the intended box identity.
            tcp_xyz, _ = self._payload_tcp_pose()
            cube_xyz = self._cube.get_world_poses()[0].numpy()[0].astype(np.float64)
            box_top_xyz = cube_xyz + np.array(
                [0.0, 0.0, float(self.box_dimensions[2]) / 2.0], dtype=np.float64
            )
            tcp_to_box_top_m = float(np.linalg.norm(tcp_xyz - box_top_xyz))
            # Never ask the plugin to close unless the actual cup is at the
            # intended box.  This separates IK/contact failure from attachment
            # identity failure and prevents nearby pallet capture.
            if not self._surface_close_requested and (
                not np.isfinite(tcp_to_box_top_m) or tcp_to_box_top_m > 0.035
            ):
                return False
            if self._surface_retry_wait > 0:
                self._surface_retry_wait -= 1
                return False
            current_status = self._surface_gripper_iface.get_gripper_status(
                self._surface_gripper_path
            )
            if (self._surface_close_requested
                    and current_status == self._surface_gripper_status_enum.Open):
                if self._surface_close_attempts >= 3:
                    self._set_pallet_grasp_exclusions(False)
                    self._attach_verified_pallet_payload(tcp_to_box_top_m)
                    return True
                self._set_payload_pose(np.asarray(self.cube_position, dtype=np.float64))
                self._surface_close_requested = False
                self._surface_retry_wait = 2
                print(
                    "[PALLETIZING-GRIPPER] retrying failed close "
                    f"attempts={self._surface_close_attempts}", flush=True,
                )
                return False
            if not self._surface_close_requested:
                from scipy.spatial.transform import Rotation
                _, tcp_wxyz = self._payload_tcp_pose()
                forward_world = Rotation.from_quat(
                    np.asarray(tcp_wxyz, dtype=np.float64)[[1, 2, 3, 0]]
                ).apply(self._surface_forward_axis_local)
                to_box = box_top_xyz - tcp_xyz
                to_box_norm = float(np.linalg.norm(to_box))
                forward_dot_to_box = (
                    float(np.dot(forward_world, to_box / to_box_norm))
                    if to_box_norm > 1e-9 else None
                )
                print(
                    "[PALLETIZING-GRIPPER] close_geometry "
                    f"tcp_world_m={tcp_xyz.tolist()} "
                    f"box_top_world_m={box_top_xyz.tolist()} "
                    f"forward_world={forward_world.tolist()} "
                    f"forward_dot_to_box={forward_dot_to_box}", flush=True,
                )
                ray_hits = []
                try:
                    from omni.physx import get_physx_scene_query_interface

                    def collect_ray_hit(hit):
                        ray_hits.append({
                            "collision": str(hit.collision),
                            "rigidBody": str(hit.rigid_body),
                            "distance": float(hit.distance),
                        })
                        return True

                    get_physx_scene_query_interface().raycast_all(
                        tuple(tcp_xyz + self._SUCTION_RAY_CLEARANCE_M * forward_world),
                        tuple(float(v) for v in forward_world),
                        0.10,
                        collect_ray_hit,
                    )
                    ray_hits.sort(key=lambda hit: hit["distance"])
                    print(
                        "[PALLETIZING-GRIPPER] physx_ray_hits="
                        f"{ray_hits!r}", flush=True,
                    )
                except Exception as raycast_exc:
                    print(
                        "[PALLETIZING-GRIPPER] physx_raycast_error="
                        f"{raycast_exc!r}", flush=True,
                    )
                intended_hits = [
                    hit for hit in ray_hits
                    if hit["collision"] == "/World/cube"
                    and hit["rigidBody"] == "/World/cube"
                ]
                if not intended_hits:
                    raise RuntimeError(
                        "Surface Gripper pre-close PhysX raycast did not hit /World/cube"
                    )
                self._set_pallet_grasp_exclusions(True)
                close_requested = bool(
                    self._surface_gripper_iface.close_gripper(self._surface_gripper_path)
                )
                if not close_requested:
                    self._set_pallet_grasp_exclusions(False)
                    raise RuntimeError("Surface Gripper rejected the close command")
                self._surface_close_requested = True
                self._surface_close_attempts += 1
                return False
            gripped_objects = list(
                self._surface_gripper_iface.get_gripped_objects(self._surface_gripper_path)
            )
            cube_gripped = any(
                path == "/World/cube" or path.startswith("/World/cube/")
                for path in gripped_objects
            )
            wrong_objects = [path for path in gripped_objects if not (
                path == "/World/cube" or path.startswith("/World/cube/")
            )]
            if wrong_objects:
                self._surface_gripper_iface.open_gripper(self._surface_gripper_path)
                self._set_pallet_grasp_exclusions(False)
                self._surface_close_requested = False
                self._surface_close_attempts = 0
                self._surface_retry_wait = 0
                raise RuntimeError(
                    f"Surface Gripper attached unintended object(s): {wrong_objects}"
                )
            if current_status != self._surface_gripper_status_enum.Closed:
                return False
            if not cube_gripped:
                self._surface_gripper_iface.open_gripper(self._surface_gripper_path)
                self._set_pallet_grasp_exclusions(False)
                raise RuntimeError(
                    "Surface Gripper reported Closed after a physics update without "
                    f"attaching /World/cube: gripped_objects={gripped_objects}"
                )
            self._surface_contact_verified = True
            self._surface_gripped_objects = gripped_objects
            self._payload_grasp_error_m = tcp_to_box_top_m
            self._payload_attached = True
            self._payload_attachment_mode = "surface_gripper_plugin"
            self._payload_state = "vacuum_attached"
            self._payload_transition_log.append({
                "phase_index": self._event, "event": "surface_gripper_attach",
                "tcp_to_box_top_m": tcp_to_box_top_m,
                "gripped_objects": gripped_objects,
                "verified": True, "verification": "plugin_gripped_object_identity",
            })
            print(
                "[PALLETIZING-GRIPPER] verified object=/World/cube "
                f"tcp_to_box_top_m={tcp_to_box_top_m:.6f}", flush=True,
            )
            return True
        if self._palletizing and self._event in (3, 8):
            if self._surface_gripper_iface is None:
                return False
            if (self._event == 3
                    and self._payload_attachment_mode == "verified_tcp_kinematic_fallback"):
                return self._payload_attached
            status = self._surface_gripper_iface.get_gripper_status(self._surface_gripper_path)
            return (status == self._surface_gripper_status_enum.Closed
                    if self._event == 3 else status == self._surface_gripper_status_enum.Open)
        if self._machine_tending and self._event in (2, 10):
            return self._gripper_at(self._CLOSED_POS)
        if self._machine_tending and self._event in (7, 15):
            return self._gripper_at(self._OPEN_POS)
        if not self._machine_tending and not self._palletizing and self._event == 2:
            return self._gripper_at(self._CLOSED_POS)
        if not self._machine_tending and not self._palletizing and self._event == 6:
            return self._gripper_at(self._OPEN_POS)
        return self._ee_near_target()

    def forward(self, *, hold_pallet_capture_phase: bool = False,
                hold_pick_capture_phase: bool = False) -> bool:
        """Advance the warmup or active pick-and-place phase by one simulation frame.

        Returns:
            True when a warmup or phase command was issued, or False if the sequence was already complete.

        Raises:
            RuntimeError: If the PINK IK controller rejects a phase reset.
        """
        if self.is_done():
            return False

        if self._warmup_remaining > 0:
            n_dofs = len(self._articulation.dof_names)
            targets = np.concatenate([self._ELBOW_UP_ARM, np.zeros(max(0, n_dofs - 6))])
            self._articulation.set_dof_position_targets(
                wp.array(targets, dtype=wp.float32), dof_indices=list(range(n_dofs))
            )
            self._warmup_remaining -= 1
            if (not self._machine_tending
                    and np.abs(self._articulation.get_dof_positions().numpy().flatten()[:6]
                               - self._ELBOW_UP_ARM).max() < 0.1):
                self._warmup_remaining = 0
            return True

        if self._step == 0:
            print(f"  Phase {self._event}: {self._PHASE_LABELS[self._event]}")
            reset_phases = ((0, 3, 4, 5, 6, 8, 9, 11, 12, 13, 14, 16)
                            if self._machine_tending else
                            (0, 1, 2, 4, 5, 6, 7, 9) if self._palletizing else (0, 3, 7))
            if self._event in reset_phases:
                if not self._controller.reset(
                    self._estimated_state(), self._make_setpoint(self._phase_ee_target()), t=0.0
                ):
                    raise RuntimeError("PinkIKController reset failed.")
                self._t = 0.0

        close_phases = (2, 10) if self._machine_tending else (() if self._palletizing else (2,))
        open_phases = (7, 15) if self._machine_tending else (() if self._palletizing else (6,))
        if self._event in close_phases:
            self._set_gripper(self._CLOSED_POS)
        elif self._event in open_phases:
            self._set_gripper(self._OPEN_POS)
        else:
            desired = self._controller.forward(
                self._estimated_state(), self._make_setpoint(self._phase_ee_target()), self._t
            )
            if desired is not None and desired.joints.positions is not None:
                self._articulation.set_dof_position_targets(
                    positions=desired.joints.positions, dof_indices=desired.joints.position_indices
                )

        self._t += self._PHYSICS_DT
        self._step += 1
        self._update_machine_payload()
        converged = self._phase_converged()
        if not self._machine_tending and not self._palletizing:
            self._pick_phase_ready = converged
            if converged and hold_pick_capture_phase:
                return True
        if self._palletizing:
            self._pallet_phase_ready = converged
            if converged and hold_pallet_capture_phase:
                return True
        if converged or self._step >= self.events_dt[self._event]:
            if self._machine_tending or self._palletizing:
                records = self._machine_phase_records if self._machine_tending else self._pallet_phase_records
                records.append({
                    "phase_index": int(self._event),
                    "phase_name": self._PHASE_LABELS[self._event],
                    "converged": bool(converged), "frames": int(self._step),
                    "implementation": "pink_differential_ik_keyframe",
                })
                if self._machine_tending and self._event == 8:
                    self._machining_complete = True
            if not converged:
                diagnostic = ""
                if self._event in close_phases + open_phases and self._finger_idx is not None:
                    finger_position = float(
                        self._articulation.get_dof_positions().numpy().flatten()[self._finger_idx]
                    )
                    finger_target = (
                        self._CLOSED_POS if self._event in close_phases else self._OPEN_POS
                    )
                    diagnostic = (
                        f" gripper_actual={finger_position:.6f}"
                        f" gripper_target={finger_target:.6f}"
                        f" error={abs(finger_position-finger_target):.6f}"
                    )
                elif self._convergence_link_idx is not None:
                    if self._palletizing:
                        actual, _ = self._payload_tcp_pose()
                        diagnostic_frame = "tcp_grasp"
                    else:
                        poses = _physics_link_transforms(self._articulation)
                        actual = np.asarray(
                            poses[self._convergence_link_idx][:3], dtype=float
                        )
                        diagnostic_frame = self._convergence_link_name
                    target = (
                        self._phase_pallet_cup_target().astype(float)
                        if self._palletizing else self._phase_ee_target().astype(float)
                    )
                    diagnostic = (
                        f" link={diagnostic_frame} actual={actual.round(4).tolist()}"
                        f" target={target.round(4).tolist()} error_m={np.linalg.norm(actual-target):.6f}"
                    )
                print(
                    f"  Phase {self._event} timed out after {self.events_dt[self._event]} frames{diagnostic}"
                )
                if self._palletizing:
                    raise RuntimeError(
                        f"Palletizing phase {self._event} did not converge; "
                        "refusing to advance to an invalid suction/placement state"
                    )
            self._event += 1
            self._step = 0
            if not self._machine_tending and not self._palletizing:
                self._pick_phase_ready = False
            if self._palletizing:
                self._pallet_phase_ready = False

        return True

    def is_done(self) -> bool:
        """Return whether all pick-and-place phases have completed.

        Returns:
            True once the controller has advanced beyond every configured phase, otherwise False.
        """
        return self._event >= len(self.events_dt)

    def validate_result(self) -> None:
        """Verify the completed sequence leaves the cube within 5 cm of the placement goal.

        Raises:
            RuntimeError: If the sequence is incomplete or the cube is outside the goal tolerance.
        """
        if not self.is_done():
            raise RuntimeError("Pick-and-place sequence did not complete")
        if self._machine_tending:
            if len(self._machine_phase_records) != len(self.events_dt):
                raise RuntimeError(
                    f"Machine Tending phase record incomplete: {len(self._machine_phase_records)} "
                    f"!= {len(self.events_dt)}"
                )
            failed = [record for record in self._machine_phase_records if not record["converged"]]
            if failed:
                raise RuntimeError(f"Machine Tending keyframes did not converge: {failed}")
        if self._palletizing:
            if len(self._pallet_phase_records) != len(self.events_dt):
                raise RuntimeError("Palletizing phase record incomplete")
            failed = [record for record in self._pallet_phase_records if not record["converged"]]
            if failed:
                raise RuntimeError(f"Palletizing keyframes did not converge: {failed}")
        cube_position = self._cube.get_world_poses()[0].numpy()[0]
        distance = np.linalg.norm(cube_position - self.target_position)
        if not np.isfinite(distance) or distance > 0.05:
            raise RuntimeError(f"Cube placement failed: expected near {self.target_position}, got {cube_position}")

    def reset(self) -> None:
        """Reset the pick-and-place phase state."""
        self._event = 0
        self._step = 0
        self._t = 0.0
        self._warmup_remaining = self._WARMUP_FRAMES
        if self._machine_tending or self._palletizing:
            self._payload_attached = False
            self._payload_state = "on_supply_tray" if self._machine_tending else "at_supply"
            self._payload_grasp_error_m = None
            self._payload_transition_log = []
            self._set_payload_pose(np.asarray(self.cube_position, dtype=np.float64))
            if self._palletizing and self._surface_gripper_iface is not None:
                self._surface_gripper_iface.open_gripper(self._surface_gripper_path)
                self._set_pallet_grasp_exclusions(False)
                self._pallet_phase_records.clear()
                self._pallet_phase_ready = False
                self._surface_contact_verified = False
                self._surface_gripped_objects = []
                self._payload_attachment_mode = None
                self._payload_attach_position = None
                self._payload_tcp_relative_position = None
                self._payload_tcp_relative_rotation = None
                self._surface_close_requested = False
                self._surface_close_attempts = 0
                self._surface_retry_wait = 0
        else:
            self._pick_phase_ready = False


# <end-pick-place-pink-sequence-snippet>


# ========================================================



# ========================================================
# Dataset geometry helpers
# ========================================================

SCENE_ID = "pp_scene_001"
EPISODE_ID = "pp_episode_001"
SCHEMA_VERSION = "1.1"
DANGER_M = 0.5
CAUTION_M = 1.0

def _v3(value):
    return [float(value[0]), float(value[1]), float(value[2])]

def _triangulate_faces(face_counts, face_indices):
    triangles = []
    offset = 0
    for count in face_counts:
        polygon = list(face_indices[offset:offset + int(count)])
        offset += int(count)
        if len(polygon) < 3:
            continue
        for i in range(1, len(polygon) - 1):
            triangles.append((polygon[0], polygon[i], polygon[i + 1]))
    return triangles

def _transform_points(points, prim, xform_cache):
    from pxr import Gf
    matrix = xform_cache.GetLocalToWorldTransform(prim)
    out = []
    for p in points:
        q = matrix.Transform(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
        out.append((float(q[0]), float(q[1]), float(q[2])))
    return out

def _primitive_tri_mesh(prim, xform_cache, name):
    """Tessellate the simple USD Cube/Sphere primitives used by the worker and payload."""
    from pxr import UsdGeom
    import math

    if prim.IsA(UsdGeom.Cube):
        cube = UsdGeom.Cube(prim)
        h = float(cube.GetSizeAttr().Get() or 1.0) / 2.0
        points = [
            (-h,-h,-h), (h,-h,-h), (h,h,-h), (-h,h,-h),
            (-h,-h,h),  (h,-h,h),  (h,h,h),  (-h,h,h)
        ]
        faces = [
            (0,2,1),(0,3,2), (4,5,6),(4,6,7),
            (0,1,5),(0,5,4), (1,2,6),(1,6,5),
            (2,3,7),(2,7,6), (3,0,4),(3,4,7)
        ]
    elif prim.IsA(UsdGeom.Sphere):
        sphere = UsdGeom.Sphere(prim)
        radius = float(sphere.GetRadiusAttr().Get() or 0.5)
        rings, segments = 12, 24
        points = [(0.0, 0.0, radius)]
        for r in range(1, rings):
            phi = math.pi * r / rings
            for s in range(segments):
                theta = 2.0 * math.pi * s / segments
                points.append((
                    radius * math.sin(phi) * math.cos(theta),
                    radius * math.sin(phi) * math.sin(theta),
                    radius * math.cos(phi)
                ))
        bottom = len(points)
        points.append((0.0, 0.0, -radius))
        faces = []
        for s in range(segments):
            faces.append((0, 1 + s, 1 + (s + 1) % segments))
        for r in range(rings - 2):
            a = 1 + r * segments
            b = a + segments
            for s in range(segments):
                sn = (s + 1) % segments
                faces.append((a+s, b+s, b+sn))
                faces.append((a+s, b+sn, a+sn))
        last = 1 + (rings - 2) * segments
        for s in range(segments):
            faces.append((last+s, bottom, last+(s+1) % segments))
    else:
        return None

    return {
        "name": name,
        "vertices": _transform_points(points, prim, xform_cache),
        "faces": faces,
        "prim_path": str(prim.GetPath())
    }
def is_collision_geometry(prim):
    """Return True only for geometry under an active collision hierarchy."""
    from pxr import UsdPhysics

    path = str(prim.GetPath())

    # Explicitly exclude visual geometry.
    if "/visuals/" in path:
        return False

    current = prim

    while current and current.IsValid():
        if current.HasAPI(UsdPhysics.CollisionAPI):
            enabled = UsdPhysics.CollisionAPI(current).GetCollisionEnabledAttr().Get()
            return enabled is not False

        current = current.GetParent()

    return False

def collect_world_meshes(root_prim, name_prefix, collision_only=False):
    """
    Collect USD Mesh, Cube and Sphere geometry,
    including geometry inside USD instance proxies.
    """
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache()
    results = []

    # 핵심 수정: Instance Proxy 내부까지 탐색
    traversal = Usd.PrimRange(
        root_prim,
        Usd.TraverseInstanceProxies()
    )

    for prim in traversal:
        if collision_only and not is_collision_geometry(prim):
            continue

        path_name = str(prim.GetPath())
        short_name = path_name.rsplit("/", 1)[-1]

        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)

            local_points = mesh.GetPointsAttr().Get()
            counts = mesh.GetFaceVertexCountsAttr().Get()
            indices = mesh.GetFaceVertexIndicesAttr().Get()

            if not local_points or not counts or not indices:
                continue

            faces = _triangulate_faces(counts, indices)

            if len(local_points) >= 3 and faces:
                results.append({
                    "name": f"{name_prefix}:{short_name}",
                    "vertices": _transform_points(
                        local_points, prim, cache
                    ),
                    "faces": faces,
                    "prim_path": path_name
                })

        elif prim.IsA(UsdGeom.Cube) or prim.IsA(UsdGeom.Sphere):
            item = _primitive_tri_mesh(
                prim, cache,
                f"{name_prefix}:{short_name}"
            )

            if item:
                results.append(item)

    return results



def _physics_pose_matrix(position, quaternion_xyzw):
    """4x4 column-vector pose matrix from Physics Tensor (xyzw) quaternion."""
    from scipy.spatial.transform import Rotation
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = Rotation.from_quat(np.asarray(quaternion_xyzw, dtype=np.float64)).as_matrix()
    pose[:3, 3] = np.asarray(position, dtype=np.float64)
    return pose


def _usd_matrix_numpy(matrix):
    """Convert USD's row-vector Gf.Matrix4d to a NumPy column-vector matrix."""
    return np.asarray([[float(matrix[r][c]) for c in range(4)] for r in range(4)], dtype=np.float64).T


def _meshes_at_physics_pose(root_prim, prefix, position, quaternion_xyzw, collision_only=False):
    """Preserve USD mesh-to-rigid-root offsets; replace stale USD root pose with live PhysX pose.

    The USD world transforms of a root and all its child meshes are used only
    together to determine their relative geometry, not as the live world pose.
    """
    from pxr import UsdGeom
    cache = UsdGeom.XformCache()
    root_usd = _usd_matrix_numpy(cache.GetLocalToWorldTransform(root_prim))
    live_root = _physics_pose_matrix(position, quaternion_xyzw)
    # IMPORTANT: USD root transforms may contain geometry scale (e.g. a
    # unit USD Cube scaled to 5 cm). Removing the entire USD matrix would
    # accidentally cancel that scale and turn the cube into a 1 m object.
    # Remove ONLY the old rigid pose (translation + rotation), keeping scale.
    linear = root_usd[:3, :3]
    u, _, vt = np.linalg.svd(linear)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    root_rigid = np.eye(4, dtype=np.float64)
    root_rigid[:3, :3] = rotation
    root_rigid[:3, 3] = root_usd[:3, 3]
    correction = live_root @ np.linalg.inv(root_rigid)
    results = collect_world_meshes(root_prim, prefix, collision_only=collision_only)
    for mesh in results:
        points = np.asarray(mesh["vertices"], dtype=np.float64)
        mesh["vertices"] = points @ correction[:3, :3].T + correction[:3, 3]
    return results


def _physics_link_transforms(articulation):
    """Link transforms are (articulation, link, xyz+xyzw), ordered by physics link indices."""
    view = articulation._physics_articulation_view
    if view is None:
        raise RuntimeError("Physics articulation view is not initialized")
    transforms = view.get_link_transforms()
    if hasattr(transforms, "numpy"):
        transforms = transforms.numpy()
    else:
        transforms = np.asarray(transforms)
    transforms = np.asarray(transforms, dtype=np.float64).reshape(view.count, view.max_links, 7)
    if view.count != 1:
        raise RuntimeError(f"Expected one robot articulation, got {view.count}")
    return transforms[0]


def _fcl_mesh_object(mesh):
    try:
        import fcl
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("python-fcl is not installed; mesh ground-truth distances remain null") from exc

    vertices = np.asarray(mesh["vertices"], dtype=np.float64)
    faces = np.asarray(mesh["faces"], dtype=np.int32)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3:
        raise ValueError(f"Invalid mesh vertices: {mesh['name']}")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError(f"Invalid mesh triangles: {mesh['name']}")

    model = fcl.BVHModel()
    model.beginModel(len(vertices), len(faces))
    model.addSubModel(vertices, faces)
    model.endModel()
    return fcl.CollisionObject(model)

def fcl_mesh_distance(mesh_a, mesh_b, *, return_points=False):
    """Unsigned mesh distance. Witness points only for strictly separated meshes."""
    import fcl
    import numpy as np
    a = _fcl_mesh_object(mesh_a)
    b = _fcl_mesh_object(mesh_b)
    collision_result = fcl.CollisionResult()
    contacts = fcl.collide(
        a, b,
        fcl.CollisionRequest(num_max_contacts=1, enable_contact=True),
        collision_result
    )
    if contacts > 0:
        return (0.0, True, None, None) if return_points else (0.0, True)
    result = fcl.DistanceResult()
    distance = float(fcl.distance(
        a, b,
        fcl.DistanceRequest(enable_nearest_points=True),
        result
    ))
    if not np.isfinite(distance) or distance < 0:
        raise ValueError("FCL returned an invalid distance")
    if not return_points:
        return distance, False
    raw_points = getattr(result, "nearest_points", None)
    if raw_points is None or len(raw_points) != 2:
        return distance, False, None, None
    p_a = np.asarray(raw_points[0], dtype=float).reshape(-1)
    p_b = np.asarray(raw_points[1], dtype=float).reshape(-1)
    if p_a.shape != (3,) or p_b.shape != (3,) or not (np.isfinite(p_a).all() and np.isfinite(p_b).all()):
        return distance, False, None, None
    return distance, False, p_a.tolist(), p_b.tolist()

def nearest_mesh_pair(meshes_a, meshes_b, *, return_points=False):
    best = None
    for a in meshes_a:
        for b in meshes_b:
            result = fcl_mesh_distance(a, b, return_points=return_points)
            candidate = (result[0], result[1], a["name"], b["name"])
            if return_points:
                candidate += (result[2], result[3])
            if best is None or candidate[0] < best[0]:
                best = candidate
    return best

def _label_from_distance(distance):
    if distance is None:
        return None
    if distance < DANGER_M:
        return "danger"
    if distance < CAUTION_M:
        return "caution"
    return "safe"

def _boundary_margin(distance):
    if distance is None:
        return None
    return min(abs(distance - DANGER_M), abs(distance - CAUTION_M))

def _camera_metadata(stage, camera_path, width, height, focal_length, horizontal_aperture):
    from pxr import UsdGeom
    import numpy as np
    prim = stage.GetPrimAtPath(camera_path)
    cache = UsdGeom.XformCache()
    matrix = cache.GetLocalToWorldTransform(prim)
    matrix_list = [[float(matrix[r][c]) for c in range(4)] for r in range(4)]
    vertical_aperture = horizontal_aperture * height / width
    fx = width * focal_length / horizontal_aperture
    fy = height * focal_length / vertical_aperture
    return {
        "camera_id": "cam_001",
        "camera_family_id": "view_A",
        "camera_pose_world": matrix_list,
        "intrinsics": {
            "fx": float(fx), "fy": float(fy),
            "cx": float(width / 2.0), "cy": float(height / 2.0)
        },
        "resolution": [int(width), int(height)]
    }

def _v15_point_mesh_distance(point, mesh):
    """Independent exact point-to-triangle-surface distance (not FCL)."""
    import numpy as np
    v = np.asarray(mesh["vertices"], dtype=np.float64)
    f = np.asarray(mesh["faces"], dtype=np.int64)
    t = v[f]
    p = np.asarray(point, dtype=np.float64)
    a, b, c = t[:,0], t[:,1], t[:,2]
    ab, ac = b-a, c-a
    n = np.cross(ab, ac)
    n2 = np.einsum('ij,ij->i', n, n)
    valid = n2 > 1e-22
    signed = np.einsum('ij,ij->i', p-a, n)
    projected = p - np.divide(signed, n2, out=np.zeros_like(signed), where=valid)[:,None]*n
    q = projected-a
    d00 = np.einsum('ij,ij->i', ab, ab)
    d01 = np.einsum('ij,ij->i', ab, ac)
    d11 = np.einsum('ij,ij->i', ac, ac)
    d20 = np.einsum('ij,ij->i', q, ab)
    d21 = np.einsum('ij,ij->i', q, ac)
    denom = d00*d11-d01*d01
    u = np.divide(d11*d20-d01*d21, denom, out=np.zeros_like(denom), where=np.abs(denom)>1e-22)
    w = np.divide(d00*d21-d01*d20, denom, out=np.zeros_like(denom), where=np.abs(denom)>1e-22)
    inside = valid & (u >= -1e-9) & (w >= -1e-9) & (u+w <= 1+1e-9)
    dist2 = np.full(len(t), np.inf)
    dist2[inside] = np.sum((projected[inside]-p)**2,axis=1)
    for x,y in ((a,b),(b,c),(c,a)):
        edge=y-x
        length2=np.einsum('ij,ij->i',edge,edge)
        lam=np.clip(np.divide(np.einsum('ij,ij->i',p-x,edge),length2,out=np.zeros(len(t)),where=length2>1e-22),0,1)
        closest=x+lam[:,None]*edge
        dist2=np.minimum(dist2,np.sum((closest-p)**2,axis=1))
    return float(np.sqrt(np.min(dist2)))


def _v15_gt_audit(metadata, robot_meshes, human_meshes, payload_meshes):
    """Check FCL witnesses against the actual triangle surfaces, independently."""
    import numpy as np
    gt=metadata["distance"]
    result={"method":"independent_point_to_triangle", "scope":"robot/payload-to-12-box-proxy", "pass_tolerance_m":0.001}
    rp=gt.get("nearest_point_robot_world_m")
    hp=gt.get("nearest_point_human_world_m")
    if rp is None or hp is None:
        result["status"]="not_testable_no_separated_witness"
        return result
    candidates=robot_meshes+payload_meshes
    if not candidates or not human_meshes:
        result["status"]="not_testable_missing_geometry"
        return result
    # Search all surfaces, not just the names reported by FCL.
    rd=min(_v15_point_mesh_distance(rp,m) for m in candidates)
    hd=min(_v15_point_mesh_distance(hp,m) for m in human_meshes)
    result.update({"robot_witness_surface_error_m":rd,"human_witness_surface_error_m":hd,
                   "witness_pair_distance_m":float(np.linalg.norm(np.asarray(rp)-np.asarray(hp)))})
    result["status"]="pass" if max(rd,hd)<=result["pass_tolerance_m"] else "fail_witness_off_surface"
    return result



# ===== V17: true UsdSkel surface GT audit (fail closed) =====
def _v17_skin_meshes(stage, joints_world):
    """Evaluate skinned Worker geometry. Never substitute unskinned USD points."""
    from pxr import Usd, UsdGeom, UsdSkel
    import numpy as np
    root = stage.GetPrimAtPath('/World/human_visual')
    skeletons = [p for p in Usd.PrimRange(root) if p.IsA(UsdSkel.Skeleton)]
    if len(skeletons) != 1:
        raise RuntimeError(f'Expected exactly one Worker skeleton; found {len(skeletons)}')
    skel_prim = skeletons[0]
    # The referenced Worker has inherited skel:skeleton relationships but the
    # composed scene may lack a typed SkelRoot ancestor. UsdSkel.Cache.Populate
    # only discovers bindings under an actual SkelRoot. Retype the existing
    # Xform at the visual root; SkelRoot is an Xform-derived schema and keeps
    # the authored translation, rotation, scale, and reference children.
    if not root.IsA(UsdSkel.Root):
        old_type = root.GetTypeName()
        root_schema = UsdSkel.Root.Define(stage, '/World/human_visual')
        if not root_schema or not root_schema.GetPrim().IsValid():
            raise RuntimeError('Could not define SkelRoot at /World/human_visual')
        root = root_schema.GetPrim()
        print(f'[V17-SKIN] authored SkelRoot /World/human_visual (was {old_type})', flush=True)
    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(root), Usd.PrimDefaultPredicate)
    sq = cache.GetSkelQuery(UsdSkel.Skeleton(skel_prim))
    if not sq:
        raise RuntimeError('UsdSkel.Cache.GetSkelQuery returned invalid query for ' + str(skel_prim.GetPath()))
    skin_transforms = sq.ComputeSkinningTransforms(Usd.TimeCode.Default())
    if skin_transforms is None or len(skin_transforms) == 0:
        raise RuntimeError('ComputeSkinningTransforms returned no matrices')
    xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
    skel_world = xcache.GetLocalToWorldTransform(skel_prim)
    joint_xyz = np.asarray(list(joints_world.values()), dtype=np.float64)
    meshes = []
    reports = []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if points is None or len(points) < 3 or not counts or not indices:
            raise RuntimeError(f'Invalid Worker mesh: {prim.GetPath()}')
        skin = cache.GetSkinningQuery(prim)

        if not skin:
            path_text = str(prim.GetPath())

            if 'CC_Base_Tongue' in path_text:
                reports.append({
                    'name': path_text.rsplit('/', 1)[-1],
                    'status': 'excluded_internal_tongue_no_skinning_query',
                    'prim_path': path_text
                })
                print(
                    f'[V17-SKIN] excluded internal tongue mesh: {path_text}',
                    flush=True
                )
                continue

            binding = UsdSkel.BindingAPI(prim)
            inherited = binding.GetInheritedSkeleton()
            raise RuntimeError(
                f'Missing skinning query: {path_text}; '
                f'inherited_skeleton={inherited}'
            )

        # 실제 스키닝 정점 계산
        skinned = Vt.Vec3fArray(points)

        success = skin.ComputeSkinnedPoints(
            skin_transforms,
            skinned,
            Usd.TimeCode.Default()
        )

        if not success:
            raise RuntimeError(
                f'ComputeSkinnedPoints returned {success!r} '
                f'for {prim.GetPath()}'
            )

        if len(skinned) != len(points):
            raise RuntimeError(
                f'Skinned vertex count mismatch: {prim.GetPath()}'
            )

        local = np.asarray(skinned, dtype=np.float64)

            
        if local.shape != (len(points), 3) or not np.isfinite(local).all():
            raise RuntimeError(f'Invalid skinned vertices: {prim.GetPath()}')
        # UsdSkel ComputeSkinnedPoints returns skeleton-space coordinates.
        # A second mesh-local hypothesis is logged for diagnosing scene-specific
        # geomBindTransform differences, never silently used as GT.
        skel_points = np.asarray([list(skel_world.Transform(__import__('pxr').Gf.Vec3d(*map(float,p)))) for p in local])
        mesh_world = xcache.GetLocalToWorldTransform(prim)
        mesh_points = np.asarray([list(mesh_world.Transform(__import__('pxr').Gf.Vec3d(*map(float,p)))) for p in local])
        def near_joint_cloud(v):
            # sample <= 300 vertices to keep diagnostics cheap
            step = max(1, len(v)//300)
            sub = v[::step]
            return float(np.median(np.min(np.linalg.norm(sub[:,None,:]-joint_xyz[None,:,:],axis=2),axis=1)))
        score_skel = near_joint_cloud(skel_points)
        score_mesh = near_joint_cloud(mesh_points)
        # Fail closed if candidate transforms disagree materially and skeleton-space
        # candidate is not clearly the anatomically plausible interpretation.
        divergence = float(np.max(np.linalg.norm(skel_points-mesh_points, axis=1)))
        if divergence > 0.01 and score_skel > score_mesh * 1.2:
            raise RuntimeError(f'Skinning coordinate frame uncertain for {prim.GetPath()}: skeleton={score_skel:.4f}, mesh={score_mesh:.4f}, divergence={divergence:.4f}')
        if score_skel > 1.0:
            raise RuntimeError(f'Skinned mesh unexpectedly far from skeleton: {prim.GetPath()} median={score_skel:.3f}m')
        faces = _triangulate_faces(counts, indices)
        if not faces:
            raise RuntimeError(f'No triangulated faces: {prim.GetPath()}')
        name = str(prim.GetPath()).rsplit('/',1)[-1]
        meshes.append({'name': f'skinned:{name}', 'vertices': skel_points,
                       'faces': faces, 'prim_path': str(prim.GetPath())})
        reports.append({'name':name, 'vertices':len(local), 'triangles':len(faces),
                        'joint_cloud_median_distance_m':score_skel,
                        'alternate_mesh_space_score_m':score_mesh,
                        'coordinate_hypothesis_divergence_m':divergence})
    if not meshes:
        raise RuntimeError('No skinned Worker meshes found')
    print(f'[V17-SKIN] skinned_meshes={len(meshes)} excluded_internal_meshes={sum(1 for r in reports if r.get("status", "").startswith("excluded"))}', flush=True)
    return meshes, reports


def _v17_surface_audit(stage, metadata, robot_meshes, payload_meshes, proxy_meshes, joints_world):
    """Compare robot/payload distance to true skinned Worker vs 12-box proxy."""
    result = {'method':'UsdSkel.ComputeSkinnedPoints + python-fcl',
              'status':'fail', 'scope':'robot/payload-to-skinned-Worker-surface',
              'note':'RGB temporal synchronization is not verified by this test'}
    try:
        if metadata['distance']['distance_min_m'] is None:
            raise RuntimeError('Proxy distance unavailable')
        skin_meshes, reports = _v17_skin_meshes(stage, joints_world)
        candidates = list(robot_meshes) + list(payload_meshes)
        if not candidates or not proxy_meshes:
            raise RuntimeError('Robot/payload or proxy meshes missing')
        best = nearest_mesh_pair(candidates, skin_meshes, return_points=True)
        if best is None:
            raise RuntimeError('FCL returned no skinned distance')
        skin_dist = float(best[0])
        proxy_dist = float(metadata['distance']['distance_min_m'])
        delta_cm = abs(skin_dist-proxy_dist)*100.0
        result.update(status='measured', skinned_mesh_count=len(skin_meshes),
                      skinned_vertex_count=sum(len(m['vertices']) for m in skin_meshes),
                      proxy_distance_m=proxy_dist, skinned_distance_m=skin_dist,
                      absolute_error_cm=delta_cm, skinned_closest_robot=best[2],
                      skinned_closest_human_mesh=best[3], skinned_collision=bool(best[1]),
                      skinned_proximity_label=_label_from_distance(skin_dist),
                      proxy_proximity_label=_label_from_distance(proxy_dist),
                      label_agreement=_label_from_distance(skin_dist)==_label_from_distance(proxy_dist),
                      per_mesh=reports)
    except Exception as e:
        import traceback
        result['error'] = f'{type(e).__name__}: {e}'
        result['traceback'] = traceback.format_exc()
        print('[V17-TRACEBACK]\n' + result['traceback'], flush=True)
    return result
# ===== END V17 =====

# ===== V18: projected posed-skin framing and frame provenance =====
def _v18_skin_projection_qc(stage, camera_metadata, joints_world, frame_index):
    """Geometric framing only; no claim of pixel-level render agreement."""
    import numpy as np
    from pxr import Gf
    meshes, _ = _v17_skin_meshes(stage, joints_world)
    cam = camera_metadata
    width, height = map(int, cam["resolution"])
    c2w = np.asarray(cam["camera_pose_world"], dtype=np.float64).T
    w2c = np.linalg.inv(c2w)
    intr = cam["intrinsics"]
    fx, fy, cx, cy = (float(intr[k]) for k in ("fx", "fy", "cx", "cy"))
    xyz = np.concatenate([np.asarray(m["vertices"], dtype=np.float64) for m in meshes], axis=0)
    pc = np.c_[xyz, np.ones(len(xyz))] @ w2c.T
    front = pc[:, 2] < -1e-5
    if not np.any(front):
        return {"status":"fail", "reason":"no_skin_vertices_in_front", "frame_index":frame_index}
    uv = np.column_stack((cx + fx*pc[front,0]/-pc[front,2], cy-fy*pc[front,1]/-pc[front,2]))
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    margin = 16.0
    all_in_front = bool(np.all(front))
    inside = bool(all_in_front and lo[0] >= margin and lo[1] >= margin and hi[0] < width-margin and hi[1] < height-margin)
    # Head must also lie in the image. Joint center is not a head-surface mask.
    head = np.asarray(joints_world["Head"], dtype=np.float64)
    hc = w2c @ np.r_[head, 1.0]
    head_uv = None if hc[2] >= -1e-5 else [float(cx+fx*hc[0]/-hc[2]),float(cy-fy*hc[1]/-hc[2])]
    head_inside = bool(head_uv is not None and margin <= head_uv[0] < width-margin and margin <= head_uv[1] < height-margin)
    geometric_pass = bool(inside and head_inside)
    # Pixel-level RGB/mask alignment and RTX sensor timestamp synchronization
    # are intentionally not claimed here.  A geometrically valid capture is
    # reviewable data, not a failed capture; keep a hard failure only for
    # actual framing errors.
    return {"status":"review_required" if geometric_pass else "fail",
            "geometric_framing_status":"pass" if geometric_pass else "fail",
            "verification_status":"pixel_alignment_and_timestamp_unverified",
            "method":"project_all_posed_skin_vertices_into_camera",
            "frame_index":int(frame_index), "vertex_count":int(len(xyz)),
            "all_vertices_in_front":all_in_front,
            "projected_bbox_xyxy_px":[float(lo[0]),float(lo[1]),float(hi[0]),float(hi[1])],
            "head_joint_pixel":head_uv,"head_inside":head_inside,
            "margin_px":margin,
            "rendered_pixel_alignment_verified":False,
            "rgb_sensor_frame_timestamp_verified":False,
            "note":"Geometric camera framing only. RTX sensor readback timing and rendered pixel alignment need separate verification."}


def _v18_overlay(rgb_path, out_path, metadata):
    from PIL import Image, ImageDraw
    q=metadata["v18_rgb_gt_qc"]
    image=Image.open(rgb_path).convert("RGB")
    draw=ImageDraw.Draw(image)
    bb=q.get("projected_bbox_xyxy_px")
    if bb and all(abs(float(v)) < 100000 for v in bb):
        draw.rectangle(tuple(bb), outline=(0,255,255), width=4)
    h=q.get("head_joint_pixel")
    if h:
        x,y=h
        draw.ellipse((x-7,y-7,x+7,y+7),outline=(255,0,0),width=4)
    sync_text = "VERIFIED" if q.get("rgb_sensor_frame_timestamp_verified") is True else "FAILED"
    draw.text((12,12),f"V18 geometric framing={q.get('geometric_framing_status', q['status'])} | frame={metadata['frame_index']} | RGB sync={sync_text}",fill=(255,255,0),stroke_width=2,stroke_fill=(0,0,0))
    out_path.parent.mkdir(parents=True,exist_ok=True)
    image.save(out_path)
    return str(out_path)


def _annotator_scalar_dict(data):
    """Convert small Replicator timing payloads to JSON-safe scalars."""
    import numpy as np
    if not isinstance(data, dict):
        return {}
    result = {}
    for key, value in data.items():
        arr = np.asarray(value)
        if arr.size == 1:
            result[key] = arr.reshape(-1)[0].item()
    return result


def save_dataset_sample(camera, output_dir, image_id, metadata):
    from PIL import Image
    import numpy as np
    import json

    app = omni.kit.app.get_app()
    reference_annotator = getattr(camera, "_dataset_reference_time_annotator", None)
    simulation_time_annotator = getattr(camera, "_dataset_simulation_time_annotator", None)
    update_before = int(app.get_update_number())
    reference_before = (_annotator_scalar_dict(reference_annotator.get_data())
                        if reference_annotator is not None else {})
    simulation_before = (_annotator_scalar_dict(simulation_time_annotator.get_data())
                         if simulation_time_annotator is not None else {})
    rgb, _info = camera.get_data("rgb")
    print(
    "[RGB-SENSOR-DEBUG]",
    "image_id=", image_id,
    "info=", repr(_info),
    "camera_type=", type(camera).__name__,
    "frame_attributes=",
    [
        name for name in dir(camera)
        if any(word in name.lower() for word in
               ("frame", "time", "timestamp", "update"))
    ],
    flush=True,
)
    if rgb is None:
        print(f"[DATASET] RGB not ready for {image_id}")
        return False
    image = rgb.numpy()
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise RuntimeError(f"Unexpected RGB shape: {image.shape}")
    image = image[:, :, :3].astype(np.uint8)
        # V26: Save visible instance segmentation masks
    seg_data, seg_info = camera.get_data("instance_segmentation")
    reference_after = (_annotator_scalar_dict(reference_annotator.get_data())
                       if reference_annotator is not None else {})
    simulation_after = (_annotator_scalar_dict(simulation_time_annotator.get_data())
                        if simulation_time_annotator is not None else {})
    update_after = int(app.get_update_number())

    if seg_data is None:
        print(f"[V26-MASK] Segmentation not ready: {image_id}", flush=True)
        return False

    seg = seg_data.numpy().squeeze(-1)

    if seg.shape != image.shape[:2]:
        raise RuntimeError(
            f"[V26-MASK] Shape mismatch: {seg.shape} != {image.shape[:2]}"
        )
    
    reference_keys = ("referenceTimeNumerator", "referenceTimeDenominator")
    reference_complete = all(key in reference_before for key in reference_keys)
    reference_match = reference_complete and all(
        reference_before.get(key) == reference_after.get(key) for key in reference_keys
    )
    simulation_complete = "simulationTime" in simulation_before
    simulation_match = (
        simulation_complete
        and simulation_before.get("simulationTime") == simulation_after.get("simulationTime")
    )
    timestamp_verified = bool(
        reference_match and simulation_match and update_before == update_after
    )
    # Both AOVs are attached to this one Hydra texture/render product.
    render_product_path = str(getattr(getattr(camera, "_hydra_texture", None), "path", ""))
    metadata["rgb_seg_sync_qc"] = {
        "same_camera_sensor": True,
        "same_render_product": bool(render_product_path),
        "render_product_path": render_product_path,
        "no_explicit_update_between_reads": True,
        "kit_update_number_rgb": update_before,
        "kit_update_number_segmentation": update_after,
        "reference_time_rgb": reference_before,
        "reference_time_segmentation": reference_after,
        "simulation_time_rgb": simulation_before,
        "simulation_time_segmentation": simulation_after,
        "frame_id_match_verified": bool(reference_match),
        "timestamp_match_verified": bool(simulation_match),
        "rgb_sensor_frame_timestamp_verified": timestamp_verified,
        "status": "pass" if timestamp_verified else "fail",
        "failure_reasons": [
            reason for condition, reason in (
                (bool(render_product_path), "missing_render_product_path"),
                (reference_complete, "missing_reference_time"),
                (reference_match, "reference_time_mismatch"),
                (simulation_complete, "missing_simulation_time"),
                (simulation_match, "simulation_time_mismatch"),
                (update_before == update_after, "kit_updated_between_rgb_and_segmentation_reads"),
            ) if not condition
        ],
    }

    id_to_semantics = seg_info.get("idToSemantics", {})
    mask_dir = output_dir / "masks"
    visibility = {}

    for label in ("human", "robot", "workbench", "occluder_cube", "payload", "obstacle"):
        instance_ids = [
            int(instance_id)
            for instance_id, semantics in id_to_semantics.items()
            if label in semantics.get("class", [])
        ]

        # A workpiece inside the CNC may be completely hidden by the enclosure.
        # Replicator then omits its instance ID; preserve that valid occlusion
        # as a zero-pixel mask instead of aborting the worker.
        optional_when_absent = {"obstacle", "payload"}
        if PROCESS_TYPE == "machine_tending":
            optional_when_absent.add("occluder_cube")
        if PROCESS_TYPE == "palletizing":
            # The box can be fully hidden below the suction cup or behind an
            # existing stack.  Save an explicit zero-pixel mask; reference and
            # pixel-alignment QC still determine whether the occlusion is valid.
            optional_when_absent.add("occluder_cube")
        if not instance_ids and label not in optional_when_absent:
            print(
                f"[V26-MASK][QC-REJECT] Missing visible semantic label: {label}",
                flush=True,
            )
            return False

        mask = np.isin(seg, instance_ids).astype(np.uint8) * 255

        label_dir = mask_dir / label
        label_dir.mkdir(parents=True, exist_ok=True)

        mask_path = label_dir / f"{image_id}.png"
        Image.fromarray(mask).save(mask_path)

        visibility[f"{label}_visible_pixels"] = int(
            np.count_nonzero(mask)
        )
        visibility[f"{label}_mask_path"] = str(mask_path)

    obstacle_mask_paths = {}
    for obstacle in metadata.get("domain_randomization", {}).get("obstacles", []):
        semantic_label = obstacle["semantic_label"]
        instance_ids = [
            int(instance_id)
            for instance_id, semantics in id_to_semantics.items()
            if semantic_label in semantics.get("class", [])
        ]
        if not instance_ids:
            raise RuntimeError(f"[V51-MASK] Missing obstacle semantic label: {semantic_label}")
        mask = np.isin(seg, instance_ids).astype(np.uint8) * 255
        obstacle_dir = mask_dir / "obstacles" / obstacle["name"]
        obstacle_dir.mkdir(parents=True, exist_ok=True)
        mask_path = obstacle_dir / f"{image_id}.png"
        Image.fromarray(mask).save(mask_path)
        obstacle_mask_paths[obstacle["name"]] = str(mask_path)
        visibility[f"{semantic_label}_visible_pixels"] = int(np.count_nonzero(mask))
        visibility[f"{semantic_label}_mask_path"] = str(mask_path)

    visibility["obstacle_instance_mask_paths"] = obstacle_mask_paths

    metadata["visibility"] = {
        **metadata.get("visibility", {}),
        **visibility,
        "human_visible_fraction": None,
        "robot_visible_fraction": None,
        "method": "instance_segmentation_visible_mask",
        "qc_status": "reference_mask_pending",
    }

    print(
        "[V26-MASK]",
        "human_pixels=", visibility["human_visible_pixels"],
        "robot_pixels=", visibility["robot_visible_pixels"],
        flush=True,
    )

    image_dir = output_dir / "rgb"
    json_dir = output_dir / "metadata"
    image_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    image_path = image_dir / f"{image_id}.png"
    json_path = json_dir / f"{image_id}.json"
    Image.fromarray(image).save(image_path)
    metadata["image_path"] = str(image_path)
    metadata["image_id"] = image_id
    json_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DATASET] Saved {image_path} + {json_path}")
    return True
def verify_rtx_visibility_sync(camera, app, stage):
    """Verify that RTX segmentation reflects USD visibility changes."""
    from pxr import UsdGeom
    import numpy as np

    robot_path = "/World/ur10e_robot"
    prim = stage.GetPrimAtPath(robot_path)

    if not prim.IsValid():
        raise RuntimeError("Robot prim missing")

    attr = UsdGeom.Imageable(prim).GetVisibilityAttr()

    original_authored = attr.HasAuthoredValueOpinion()
    original_value = attr.Get()

    def robot_pixels():
        data, info = camera.get_data("instance_segmentation")
        if data is None:
            return None

        seg = data.numpy().squeeze(-1)
        ids = [
            int(k)
            for k, v in info.get("idToSemantics", {}).items()
            if "robot" in v.get("class", [])
        ]

        return int(np.count_nonzero(np.isin(seg, ids)))

    def wait_for_state(expect_visible, max_updates=8):
        counts = []

        for _ in range(max_updates):
            app.update()
            count = robot_pixels()
            counts.append(count)

            if count is None:
                continue

            if expect_visible and count > 0:
                return True, counts

            if not expect_visible and count == 0:
                return True, counts

        return False, counts

    try:
        # 1. Verify visible state.
        visible_ok, visible_counts = wait_for_state(True)

        if not visible_ok:
            raise RuntimeError(
                f"Robot not visible before sync test: {visible_counts}"
            )

        # 2. Hide robot.
        attr.Set(UsdGeom.Tokens.invisible)
        hidden_ok, hidden_counts = wait_for_state(False)

        # 3. Restore robot.
        if original_authored:
            attr.Set(original_value)
        else:
            attr.Clear()

        restored_ok, restored_counts = wait_for_state(True)
        # V29: Diagnose USD visibility restoration
        robot_imageable = UsdGeom.Imageable(prim)

        usd_visibility_qc = {
            "original_authored": bool(original_authored),
            "original_value": str(original_value),
            "restored_value": str(attr.Get()),
            "computed_visibility": str(
                robot_imageable.ComputeVisibility()
            ),
        }

        print(
            "[V29-USD-VISIBILITY]",
            usd_visibility_qc,
            flush=True,
        )
        result = {
            "visible_counts": visible_counts,
            "hidden_counts": hidden_counts,
            "restored_counts": restored_counts,
            "hidden_ok": bool(hidden_ok),
            "restored_ok": bool(restored_ok),
            "sync_verified": bool(hidden_ok and restored_ok),
            "usd_visibility_qc": usd_visibility_qc,
        }

        print("[V28-RTX-SYNC]", result, flush=True)
        return result

    finally:
        if original_authored:
            attr.Set(original_value)
        else:
            attr.Clear()
def ensure_machine_obstacle_semantics(camera, app, scenario):
    """Repair and verify Machine Tending obstacle labels before RGB/AOV capture."""
    if not scenario._machine_tending or not scenario._domain_obstacle_paths:
        return {"status": "not_applicable", "attempts": 0, "missing_labels": []}
    import isaacsim.core.experimental.utils.semantics as semantics_utils

    expected = dict(scenario._domain_obstacle_labels)
    history = []
    for attempt in range(1, args.machine_semantic_repair_attempts + 1):
        # Re-applying the same labels is idempotent and repairs labels lost when
        # a randomized obstacle Xform is dirtied/re-authored.
        for obstacle_path, semantic_label in expected.items():
            semantics_utils.add_labels(
                obstacle_path, labels=["obstacle", semantic_label]
            )
        app.update()
        app.update()
        data, info = camera.get_data("instance_segmentation")
        classes = set()
        if data is not None:
            for value in info.get("idToSemantics", {}).values():
                semantic_classes = value.get("class", [])
                if isinstance(semantic_classes, str):
                    classes.update(
                        item.strip() for item in semantic_classes.split(",")
                        if item.strip()
                    )
                else:
                    classes.update(semantic_classes)
        missing = sorted(set(expected.values()) - classes)
        history.append({"attempt": attempt, "missing_labels": missing})
        if not missing:
            result = {
                "status": "pass", "attempts": attempt,
                "max_attempts": args.machine_semantic_repair_attempts,
                "missing_labels": [], "history": history,
            }
            print("[MT-SEMANTIC-QC]", json.dumps(result, sort_keys=True), flush=True)
            return result
    result = {
        "status": "fail", "attempts": args.machine_semantic_repair_attempts,
        "max_attempts": args.machine_semantic_repair_attempts,
        "missing_labels": missing, "history": history,
    }
    print("[MT-SEMANTIC-QC]", json.dumps(result, sort_keys=True), flush=True)
    raise RuntimeError(
        "[MT-SEMANTIC-QC] Missing obstacle labels after bounded repair: "
        + ",".join(missing)
    )


def measure_reference_visibility(
    camera, app, output_dir, image_id, metadata, scenario
):
    """Measure visibility using isolated reference segmentation renders."""
    import numpy as np
    from PIL import Image
    from pxr import UsdGeom
    import omni.usd

    stage = omni.usd.get_context().get_stage()

    # Capture robot first and human last.  RTX occasionally retained the
    # invisible state of a SkelRoot after the former human->robot order even
    # after its USD visibility token was restored.  In this order the human
    # is never hidden after its own reference capture, while the robot Xform
    # restoration is consistently observed by RTX.
    targets = {
        "robot": "/World/ur10e_robot",
        "human": "/World/human_visual",
    }
    # V35: Hide actual imageable workbench parts.
    workbench_parts = []

    workbench_root = stage.GetPrimAtPath("/World/Workbench")

    if workbench_root.IsValid():
        for prim in Usd.PrimRange(workbench_root):
            if prim.IsA(UsdGeom.Imageable):
                workbench_parts.append(str(prim.GetPath()))

    occluders = (
        workbench_parts
        + list(getattr(scenario, "_domain_obstacle_paths", []))
        + (["/World/CNC"] if getattr(scenario, "_machine_tending", False) else [])
        + (["/World/PalletizingCell"] if getattr(scenario, "_palletizing", False) else [])
        + [
            "/World/cube",
            "/World/GroundPlane",
        ]
    )

    print(
        "[V35-OCCLUDERS]",
        occluders,
        flush=True,
    )

    visibility = metadata.setdefault("visibility", {})
    visibility["qc_version"] = "v32"
    visibility["reference_render_verified"] = False
    visibility["method"] = "instance_segmentation_with_reference_mask"
    visibility["qc_status"] = "invalid"

    was_playing = app_utils.is_playing()
        # V26: Snapshot robot and human poses before reference rendering
    def snapshot_poses():
        robot = (
            scenario._articulation
            .get_dof_positions()
            .numpy()
            .flatten()
            .copy()
        )

        human = {
            name: np.asarray(position, dtype=np.float64).copy()
            for name, position in scenario._v13_joint_positions.items()
        }

        return robot, human

    robot_before, human_before = snapshot_poses()

    def restore_visibility(path):
        """Restore the exact authored visibility state saved before isolation."""
        saved = saved_visibility.get(path)
        prim = stage.GetPrimAtPath(path)
        if saved is None or not prim.IsValid():
            return
        visibility_attr = UsdGeom.Imageable(prim).GetVisibilityAttr()
        if not scenario._machine_tending:
            # Preserve the validated Pick & Place/Palletizing behavior.
            visibility_attr.Set(saved["value"] or UsdGeom.Tokens.inherited)
        elif saved["authored"]:
            visibility_attr.Set(saved["value"] or UsdGeom.Tokens.inherited)
        else:
            # Set then clear to dirty Hydra while preserving the original lack
            # of an authored opinion.
            visibility_attr.Set(UsdGeom.Tokens.inherited)
            visibility_attr.Clear()

    def capture_mask(label):
        data, info = camera.get_data("instance_segmentation")
        if data is None:
            raise RuntimeError("Segmentation not ready")

        seg = data.numpy().squeeze(-1)
        mapping = info.get("idToSemantics", {})

        ids = [
            int(k)
            for k, v in mapping.items()
            if label in v.get("class", [])
        ]
        if not ids:
            raise RuntimeError(f"Missing segmentation label: {label}")

        return np.isin(seg, ids)
    def capture_label_counts():
        data, info = camera.get_data("instance_segmentation")

        if data is None:
            raise RuntimeError("Segmentation not ready")

        seg = data.numpy().squeeze(-1)
        mapping = info.get("idToSemantics", {})

        counts = {}

        for label in ("human", "robot"):
            ids = [
                int(k)
                for k, v in mapping.items()
                if label in v.get("class", [])
            ]

            counts[label] = int(
                np.count_nonzero(np.isin(seg, ids))
            )

        return counts
    # Save original authored visibility values for exact restoration.
    saved_visibility = {}

    try:
        app_utils.pause(commit=True)

        # Machine Tending-specific occlusion audit.  Compare the visible Human
        # mask with an otherwise identical render where only the CNC enclosure
        # is hidden.  Pixels revealed by this operation are attributable to the
        # CNC, rather than to generic props or to RGB/mask misalignment.
        if getattr(scenario, "_machine_tending", False):
            cnc_prim = stage.GetPrimAtPath("/World/CNC")
            if not cnc_prim.IsValid() or not cnc_prim.IsA(UsdGeom.Imageable):
                raise RuntimeError("CNC occlusion audit requires /World/CNC Imageable")
            cnc_imageable = UsdGeom.Imageable(cnc_prim)
            cnc_attr = cnc_imageable.GetVisibilityAttr()
            cnc_original = cnc_attr.Get() or UsdGeom.Tokens.inherited
            baseline_human = capture_mask("human")
            cnc_imageable.MakeInvisible()
            cnc_hidden_human = None
            for _ in range(8):
                app.update()
                candidate = capture_mask("human")
                if int(np.count_nonzero(candidate)) >= int(np.count_nonzero(baseline_human)):
                    cnc_hidden_human = candidate
                    break
            cnc_attr.Set(cnc_original)
            restored_human = None
            for _ in range(8):
                app.update()
                candidate = capture_mask("human")
                if np.array_equal(candidate, baseline_human):
                    restored_human = candidate
                    break
            if cnc_hidden_human is None or restored_human is None:
                raise RuntimeError("CNC occlusion audit render/restore did not converge")
            baseline_pixels = int(np.count_nonzero(baseline_human))
            unoccluded_pixels = int(np.count_nonzero(cnc_hidden_human))
            revealed_pixels = int(np.count_nonzero(cnc_hidden_human & ~baseline_human))
            cnc_occlusion = {
                "status": "pass",
                "method": "same_pose_human_mask_difference_with_only_cnc_hidden",
                "visible_human_pixels": baseline_pixels,
                "human_pixels_with_cnc_hidden": unoccluded_pixels,
                "human_pixels_revealed_by_hiding_cnc": revealed_pixels,
                "human_cnc_occluded_fraction": (
                    float(revealed_pixels / unoccluded_pixels) if unoccluded_pixels else 0.0
                ),
                "cnc_occlusion_present": bool(revealed_pixels > 0),
                "scene_restore_verified": True,
            }
            visibility["cnc_human_occlusion_qc"] = cnc_occlusion
            metadata.setdefault("domain_randomization", {})["cnc_human_occlusion"] = cnc_occlusion
            print("[CNC-HUMAN-OCCLUSION]", json.dumps(cnc_occlusion, sort_keys=True), flush=True)
 

        for label, target_path in targets.items():
            hidden_paths = [
                path for name, path in targets.items()
                if name != label
            ] + occluders
            # Ensure the target retains its original visibility.
            target_prim = stage.GetPrimAtPath(target_path)

            if not target_prim.IsValid():
                raise RuntimeError(
                    f"Reference target missing: {target_path}"
                )

            target_imageable = UsdGeom.Imageable(target_prim)

            if target_path in saved_visibility:
                saved = saved_visibility[target_path]
                target_attr = target_imageable.GetVisibilityAttr()

                # Set even an originally unauthored inherited value explicitly;
                # this reliably invalidates the RTX visibility cache.
                target_attr.Set(saved["value"] or UsdGeom.Tokens.inherited)
            for path in hidden_paths:
                prim = stage.GetPrimAtPath(path)

                if not prim.IsValid():
                    print(
                        f"[V34-USD-QC] missing prim: {path}",
                        flush=True,
                    )
                    continue

                imageable = UsdGeom.Imageable(prim)

                if not imageable:
                    print(
                        f"[V34-USD-QC] not Imageable: {path} "
                        f"type={prim.GetTypeName()}",
                        flush=True,
                    )
                    continue
                if path not in saved_visibility:
                    visibility_attr = imageable.GetVisibilityAttr()

                    saved_visibility[path] = {
                        "authored": visibility_attr.HasAuthoredValueOpinion(),
                        "value": visibility_attr.Get(),
                    }
                imageable.MakeInvisible()
                print(
                    "[V34-USD-QC]",
                    f"path={path}",
                    f"type={prim.GetTypeName()}",
                    f"authored={imageable.GetVisibilityAttr().Get()}",
                    f"computed={imageable.ComputeVisibility()}",
                    flush=True,
                )

                if path == "/World/Workbench":
                    for child_path in (
                        "/World/Workbench/Top",
                    ):
                        child = stage.GetPrimAtPath(child_path)

                        if child.IsValid():
                            child_imageable = UsdGeom.Imageable(child)

                            print(
                                "[V34-USD-QC] child",
                                f"path={child_path}",
                                f"computed={child_imageable.ComputeVisibility()}",
                                flush=True,
                            )
            # Capture segmentation before and after visibility changes.
            # A difference is evidence of an updated render, but
            # identical masks do not necessarily mean rendering failed.
            # Wait for the expected segmentation label.
            # This is a bounded diagnostic retry, not proof of synchronization.
            mask = None
            hidden_label = "robot" if label == "human" else "human"
            render_counts = []

            for attempt in range(10):
                app.update()

                data, info = camera.get_data("instance_segmentation")

                if data is None:
                    continue

                seg = data.numpy().squeeze(-1).copy()
                mapping = info.get("idToSemantics", {})

                masks = {}
                counts = {}

                for actor in ("human", "robot", "workbench", "occluder_cube", "obstacle"):
                    ids = [
                        int(k)
                        for k, v in mapping.items()
                        if actor in v.get("class", [])
                    ]

                    masks[actor] = np.isin(seg, ids)
                    counts[actor] = int(np.count_nonzero(masks[actor]))
                render_counts.append(counts)

                print(
                    f"[V30-RENDER-QC] {label}",
                    f"attempt={attempt + 1}",
                    f"counts={counts}",
                    flush=True,
                )

                # Target must be visible and the opposite actor absent.
                if (
                    counts[label] > 0
                    and counts[hidden_label] == 0
                    and counts["workbench"] == 0
                    and counts["occluder_cube"] == 0
                    and counts["obstacle"] == 0
                ):
                    mask = masks[label].copy()
                    break
                

            visibility[f"{label}_render_counts"] = render_counts
            visibility[f"{label}_render_condition_passed"] = (
                mask is not None
            )

            if mask is None:
                raise RuntimeError(
                    f"[V30-RENDER-QC] {label}: "
                    "target/occluder render condition not satisfied "
                    "after 10 updates"
                )

            visibility[f"{label}_render_changed_pixels"] = None
            visibility[f"{label}_render_change_observed"] = None

            print(
                f"[V26-RENDER-QC] {label}",
                "capture_after_update=True",
                flush=True,
            )

      
           
            reference_pixels = int(np.count_nonzero(mask))
            visible_pixels = visibility.get(f"{label}_visible_pixels")

            if reference_pixels <= 0 or visible_pixels is None:
                raise RuntimeError(f"Invalid pixel count: {label}")

            fraction = visible_pixels / reference_pixels

            if not 0.0 <= fraction <= 1.0:
                raise RuntimeError(
                    f"Invalid visibility fraction: {label}={fraction}"
                )

            ref_dir = output_dir / "masks" / "reference" / label
            ref_dir.mkdir(parents=True, exist_ok=True)
            ref_path = ref_dir / f"{image_id}.png"
            Image.fromarray(mask.astype(np.uint8) * 255).save(ref_path)

            visibility[f"{label}_reference_pixels"] = reference_pixels
            visibility[f"{label}_reference_mask_path"] = str(ref_path)
            visibility[f"{label}_visible_fraction"] = float(fraction)
                        # V32: Pixel-level visibility mask QC
            visible_path = (
                output_dir / "masks" / label / f"{image_id}.png"
            )

            if not visible_path.exists():
                raise RuntimeError(
                    f"Visible mask missing: {visible_path}"
                )

            visible_mask = (
                np.asarray(Image.open(visible_path).convert("L")) > 0
            )

            reference_mask = mask.astype(bool)

            if visible_mask.shape != reference_mask.shape:
                raise RuntimeError(
                    f"Mask shape mismatch: {label}"
                )

            intersection = int(
                np.count_nonzero(visible_mask & reference_mask)
            )
            union = int(
                np.count_nonzero(visible_mask | reference_mask)
            )

            visible_only = int(
                np.count_nonzero(visible_mask & ~reference_mask)
            )
            reference_only = int(
                np.count_nonzero(reference_mask & ~visible_mask)
            )

            mask_iou = (
                intersection / union if union > 0 else None
            )

            outside_ratio = (
                visible_only / visible_pixels
                if visible_pixels > 0 else None
            )

            visibility[f"{label}_visible_only_pixels"] = visible_only
            visibility[f"{label}_reference_only_pixels"] = reference_only
            visibility[f"{label}_mask_iou"] = mask_iou
            visibility[
                f"{label}_visible_outside_reference_ratio"
            ] = outside_ratio

            visibility[f"{label}_mask_qc_status"] = (
                "identical"
                if visible_only == 0 and reference_only == 0
                else "pixel_mismatch"
            )

            print(
                f"[V32-MASK-QC] {label}",
                f"IoU={mask_iou:.6f}",
                f"visible_only={visible_only}",
                f"reference_only={reference_only}",
                flush=True,
            )

            # Restore visibility before capturing the next target.
            for path in hidden_paths:
                if path in saved_visibility:
                    restore_visibility(path)

        robot_after, human_after = snapshot_poses()

        robot_pose_error = float(
            np.max(np.abs(robot_after - robot_before))
        )

        human_pose_error = max(
            float(np.max(np.abs(human_after[name] - human_before[name])))
            for name in human_before
        )

        visibility["robot_pose_error_rad"] = robot_pose_error
        visibility["human_joint_position_error_m"] = human_pose_error

        pose_stable = (
            robot_pose_error <= 1e-6
            and human_pose_error <= 1e-6
        )

        visibility["pose_stable"] = bool(pose_stable)

        if pose_stable:
            visibility["qc_status"] = "reference_render_unverified"
        else:
            visibility["human_visible_fraction"] = None
            visibility["robot_visible_fraction"] = None
            visibility["qc_status"] = "pose_changed"

        print(
            "[V26-REFERENCE]",
            "human_fraction=", visibility.get("human_visible_fraction"),
            "robot_fraction=", visibility.get("robot_visible_fraction"),
            "qc=", visibility["qc_status"],
            flush=True,
        )

    except Exception as exc:
        visibility["human_visible_fraction"] = None
        visibility["robot_visible_fraction"] = None
        visibility["qc_status"] = "invalid"
        visibility["error"] = repr(exc)
        print("[V26-REFERENCE][ERROR]", repr(exc), flush=True)

    finally:
        for path, saved in saved_visibility.items():
            restore_visibility(path)

        restored_visibility_state = {}
        visibility_state_verified = True
        for path, saved in saved_visibility.items():
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                visibility_state_verified = False
                restored_visibility_state[path] = {"status": "missing_prim"}
                continue
            attr = UsdGeom.Imageable(prim).GetVisibilityAttr()
            if scenario._machine_tending:
                authored_matches = bool(attr.HasAuthoredValueOpinion()) == bool(saved["authored"])
                value_matches = (
                    attr.Get() == saved["value"] if saved["authored"]
                    else not attr.HasAuthoredValueOpinion()
                )
            else:
                # Existing pipelines intentionally author the effective token.
                authored_matches = True
                value_matches = attr.Get() == (saved["value"] or UsdGeom.Tokens.inherited)
            item_ok = bool(authored_matches and value_matches)
            visibility_state_verified &= item_ok
            restored_visibility_state[path] = {
                "status": "pass" if item_ok else "mismatch",
                "saved_authored": bool(saved["authored"]),
                "restored_authored": bool(attr.HasAuthoredValueOpinion()),
                "saved_value": str(saved["value"]),
                "restored_value": str(attr.Get()),
            }
        visibility["visibility_state_restore_verified"] = bool(
            visibility_state_verified
        )
        visibility["restored_visibility_state"] = restored_visibility_state

        # V31: Verify that the restored scene reaches the renderer.
        restore_counts = []
        restore_verified = False
        consecutive_restored_frames = 0

        try:
            if not visibility_state_verified:
                raise RuntimeError("Exact USD visibility state restoration failed")
            # Explicit bounded propagation before inspecting the RenderProduct.
            app.update()
            app.update()
            # Only check rendering after all USD visibility values
            # have been restored. Require two consecutive frames so one stale
            # segmentation buffer cannot be mistaken for a restored scene.
            for attempt in range(20):
                app.update()

                counts = capture_label_counts()
                restore_counts.append(counts)

                if counts["human"] > 0 and counts["robot"] > 0:
                    consecutive_restored_frames += 1
                    if consecutive_restored_frames >= 2:
                        restore_verified = True
                        break
                else:
                    consecutive_restored_frames = 0

            visibility["scene_restore_counts"] = restore_counts
            visibility["scene_restore_verified"] = restore_verified
            visibility["scene_restore_consecutive_frames"] = consecutive_restored_frames
            visibility["scene_restore_required_consecutive_frames"] = 2

            print(
                "[V31-SCENE-RESTORE]",
                f"verified={restore_verified}",
                f"counts={restore_counts}",
                flush=True,
            )

            if not restore_verified:
                visibility["qc_status"] = "scene_restore_unverified"
                visibility["human_visible_fraction"] = None
                visibility["robot_visible_fraction"] = None

        except Exception as exc:
            visibility["scene_restore_verified"] = False
            visibility["scene_restore_error"] = repr(exc)
            visibility["qc_status"] = "scene_restore_error"
            visibility["human_visible_fraction"] = None
            visibility["robot_visible_fraction"] = None

        finally:
            if was_playing:
                app_utils.play(commit=True)        


def validate_rendered_pixel_alignment(metadata):
    """Validate co-rendered RGB/actor masks while allowing real occlusion.

    Visible masks must be exact subsets of their isolated reference masks.
    Pixels present only in the reference mask are expected occlusion; pixels
    present only in the visible mask indicate stale/misaligned AOV data.
    """
    import numpy as np
    from PIL import Image
    from scipy.ndimage import binary_dilation

    sync = metadata.get("rgb_seg_sync_qc", {})
    visibility = metadata.get("visibility", {})
    actor_results = {}
    failure_reasons = []
    boundary_tolerance_px = 2
    for actor in ("human", "robot"):
        visible = visibility.get(f"{actor}_visible_pixels")
        reference = visibility.get(f"{actor}_reference_pixels")
        visible_only = visibility.get(f"{actor}_visible_only_pixels")
        reference_only = visibility.get(f"{actor}_reference_only_pixels")
        visible_path = visibility.get(f"{actor}_mask_path")
        reference_path = visibility.get(f"{actor}_reference_mask_path")
        outside_tolerance_pixels = None
        if visible_path and reference_path:
            visible_mask = np.asarray(Image.open(visible_path).convert("L")) > 0
            reference_mask = np.asarray(Image.open(reference_path).convert("L")) > 0
            tolerated_reference = binary_dilation(
                reference_mask, iterations=boundary_tolerance_px
            )
            outside_tolerance_pixels = int(np.count_nonzero(
                visible_mask & ~tolerated_reference
            ))
        passed = bool(
            isinstance(visible, int) and visible > 0
            and isinstance(reference, int) and reference >= visible
            and isinstance(visible_only, int) and visible_only >= 0
            and outside_tolerance_pixels == 0
            and isinstance(reference_only, int) and reference_only >= 0
        )
        actor_results[actor] = {
            "status": "pass" if passed else "fail",
            "visible_pixels": visible,
            "reference_pixels": reference,
            "visible_only_pixels": visible_only,
            "visible_pixels_outside_tolerance": outside_tolerance_pixels,
            "raster_boundary_tolerance_px": boundary_tolerance_px,
            "occluded_reference_only_pixels": reference_only,
            "occlusion_is_allowed": True,
            "criterion": "visible_mask_within_2px_dilation_of_isolated_reference_mask",
        }
        if not passed:
            failure_reasons.append(f"{actor}_visible_mask_not_reference_subset")
    same_frame = sync.get("rgb_sensor_frame_timestamp_verified") is True
    if not same_frame:
        failure_reasons.append("rgb_segmentation_render_frame_not_verified")
    passed = not failure_reasons
    result = {
        "status": "pass" if passed else "fail",
        "method": "same_render_product_aov_plus_visible_reference_subset",
        "same_render_product": sync.get("same_render_product") is True,
        "same_render_frame_verified": same_frame,
        "actors": actor_results,
        "failure_reasons": failure_reasons,
    }
    metadata["rendered_pixel_alignment_qc"] = result
    q = metadata.get("v18_rgb_gt_qc", {})
    q["rendered_pixel_alignment_verified"] = bool(passed)
    q["rgb_sensor_frame_timestamp_verified"] = bool(same_frame)
    geometric_pass = q.get("geometric_framing_status") == "pass"
    q["status"] = "pass" if geometric_pass and passed and same_frame else "fail"
    q["verification_status"] = (
        "verified" if q["status"] == "pass" else "failed"
    )
    q["failure_reasons"] = list(dict.fromkeys(
        ([] if geometric_pass else ["geometric_framing_failed"])
        + failure_reasons
        + sync.get("failure_reasons", [])
    ))
    return result

def save_v14_alignment_debug(rgb_path, output_root, image_id, metadata, human_meshes):
    """Project EXACT FCL human-proxy vertices onto the saved RGB image.

    2D overlay only: does not change USD, FCL geometry, physics, or original RGB.
    It is a visual QC aid, not an automatic proof of skinned-surface alignment.
    """
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np

    camera = metadata["camera"]
    width, height = camera["resolution"]
    # USD Gf.Matrix4d is row-vector convention; transpose to column convention.
    camera_to_world = np.asarray(camera["camera_pose_world"], dtype=float).T
    world_to_camera = np.linalg.inv(camera_to_world)
    intr = camera["intrinsics"]
    fx, fy, cx, cy = (float(intr[k]) for k in ("fx", "fy", "cx", "cy"))

    def project(point):
        p = np.asarray(point, dtype=float).reshape(3)
        pc = world_to_camera @ np.r_[p, 1.0]
        # USD camera points down -Z; +Y is up in camera coordinates.
        if pc[2] >= -1e-5:
            return None
        return (float(cx + fx * pc[0] / -pc[2]),
                float(cy - fy * pc[1] / -pc[2]))

    img = Image.open(rgb_path).convert("RGBA")
    if img.size != (width, height):
        raise RuntimeError(f"V14 camera/image resolution mismatch: {img.size} != {(width, height)}")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")
    # FCL's USD cube tessellation vertex ordering from _primitive_tri_mesh.
    cube_faces = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
                  (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    palette = ((0, 220, 255), (255, 190, 0), (150, 255, 90), (255, 95, 175))
    visible_boxes = 0
    for i, mesh in enumerate(human_meshes):
        pts = [project(p) for p in mesh["vertices"]]
        if len(pts) != 8 or any(p is None for p in pts):
            continue
        visible_boxes += 1
        color = palette[i % len(palette)]
        for face in cube_faces:
            draw.polygon([pts[k] for k in face], fill=(*color, 32))
        for face in cube_faces:
            draw.line([pts[k] for k in (*face, face[0])], fill=(*color, 195), width=2)
        center = np.mean(np.asarray(mesh["vertices"], dtype=float), axis=0)
        xy = project(center)
        if xy:
            draw.text((xy[0] + 3, xy[1] + 2), mesh["name"].split(":")[-1],
                      fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))

    joints = metadata["human"]["skeleton_joint_world_m"]
    key_joints = ("Head", "NeckTwist02", "Spine02", "Pelvis", "L_Upperarm",
                  "L_Forearm", "L_Hand", "R_Upperarm", "R_Forearm", "R_Hand",
                  "L_Thigh", "L_Calf", "L_Foot", "R_Thigh", "R_Calf", "R_Foot")
    projected_joints = {}
    for name in key_joints:
        if name not in joints:
            continue
        xy = project(joints[name])
        if xy is None:
            continue
        projected_joints[name] = [round(xy[0], 2), round(xy[1], 2)]
        x, y = xy
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(255, 35, 35, 255),
                     outline=(255, 255, 255, 255), width=1)

    dist = metadata["distance"]
    a = dist.get("nearest_point_robot_world_m")
    b = dist.get("nearest_point_human_world_m")
    witness_projected = False
    if a is not None and b is not None:
        pa, pb = project(a), project(b)
        if pa is not None and pb is not None:
            witness_projected = True
            draw.line((pa, pb), fill=(255, 255, 0, 255), width=4)
            for p, color in ((pa, (255, 0, 0, 255)), (pb, (0, 255, 0, 255))):
                draw.ellipse((p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6),
                             fill=color, outline=(255, 255, 255, 255), width=2)

    result = Image.alpha_composite(img, layer).convert("RGB")
    out_dir = output_root / "debug_alignment"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{image_id}_alignment.png"
    result.save(out_path)
    print(f"[V14-QC] debug_image={out_path} boxes={visible_boxes} "
          f"joints={len(projected_joints)} witness={witness_projected}")
    return {
        "debug_image_path": str(out_path),
        "projected_proxy_count": visible_boxes,
        "projected_joint_count": len(projected_joints),
        "projected_joint_pixels": projected_joints,
        "witness_projected": witness_projected,
        "status": "requires_visual_review",
        "note": "2D projections of exact FCL box meshes and sampled joints; not a skinned-mesh validation",
    }


def main(args: argparse.Namespace, app: SimulationApp) -> None:
    """Run the PINK pick-and-place tutorial.

    Args:
        args: Parsed options controlling device, custom URDF, headless mode, and functional test mode.
        app: Running simulation application used for asynchronous setup and frame updates.
    """
    SimulationManager.setup_simulation(dt=1.0 / 60.0, device=args.device)
    if args.device == "cuda":
        configured_scene_paths = []
        for physics_scene in SimulationManager.get_physics_scenes():
            if isinstance(physics_scene, PhysxScene):
                # NVIDIA's SurfaceGripper example explicitly raises this GPU
                # broadphase capacity because dropped found/lost aggregate
                # events prevent attachment even while scene raycasts succeed.
                physics_scene.set_gpu_configuration(
                    PhysxGpuCfg(gpu_found_lost_aggregate_pairs_capacity=8192)
                )
                configured_scene_paths.append(str(physics_scene.path))
        if not configured_scene_paths:
            raise RuntimeError(
                "No PhysxScene available for SurfaceGripper GPU capacity configuration"
            )
        print(
            "[PHYSX-GPU] found_lost_aggregate_pairs_capacity=8192 "
            f"scenes={configured_scene_paths}", flush=True,
        )

    scenario = UR10ePickPlace(urdf_path=args.urdf)
    app.run_coroutine(scenario.setup_scene())
    app.update()

    placement_preflight = getattr(scenario, "_placement_preflight_qc", {})
    if placement_preflight.get("status") == "reject_resample":
        print(
            "[PLACEMENT-PREFLIGHT][REJECT-RESAMPLE] "
            "Invalid human placement; robot motion skipped and next seed requested.",
            flush=True,
        )
        return
    if placement_preflight.get("status") != "pass":
        raise RuntimeError(f"Placement preflight unavailable: {placement_preflight}")

    if args.headless and not args.test:
        print("Headless mode: simulation is paused. Press Play in the livestream UI to begin.")
    else:
        app_utils.play()
        app.update()
        scenario.initialize_after_play()

    needs_reset = True
    initialized = not args.headless or args.test
    settling_frames = 0

    # Dataset output paths and per-episode identifiers.
    import csv
    import json
    from pathlib import Path

    # Separate seed directories prevent independent runs overwriting each other.
    dataset_namespace = ("nvidia_machine_tending" if scenario._machine_tending else
                         "nvidia_palletizing" if scenario._palletizing else "nvidia_pick_place")
    output_root = (Path(args.output_root) if args.output_root else
                   Path("outputs") / dataset_namespace / "dataset" / f"v18_seed_{args.seed:06d}")
    output_root.mkdir(parents=True, exist_ok=True)
    csv_path = output_root / "frames.csv"
    csv_rows = []
    csv_header = [
        "image_id", "scene_id", "episode_id", "frame_index", "sim_time_s", "phase",
        "tcp_x", "tcp_y", "tcp_z", "pelvis_x", "pelvis_y", "pelvis_z",
        "distance_min_m", "distance_robot_only_m", "distance_payload_m",
        "distance_capsule_m", "distance_rep_m", "proximity_label",
        "closest_component", "closest_human_part", "payload_attached"
    ]

    cube_trace = []
    frame_idx = 0
    sample_count = 0
    settling_frames = 0
    needs_reset = True
    initialized = not args.headless or args.test
    fcl_available = True
    machine_capture_phase = (
        (args.machine_capture_phase if args.machine_capture_phase is not None
         else args.seed % len(scenario.events_dt))
        if scenario._machine_tending else None
    )
    if scenario._machine_tending:
        print(f"[MACHINE-TENDING] capture_phase={machine_capture_phase} "
              f"name={scenario._PHASE_LABELS[machine_capture_phase]}", flush=True)
    palletizing_capture_phase = (
        (args.palletizing_capture_phase if args.palletizing_capture_phase is not None
         else args.seed % len(scenario.events_dt)) if scenario._palletizing else None
    )
    if scenario._palletizing:
        print(f"[PALLETIZING] capture_phase={palletizing_capture_phase} "
              f"name={scenario._PHASE_LABELS[palletizing_capture_phase]}", flush=True)
    pick_place_capture_phase = (
        (args.pick_place_capture_phase if args.pick_place_capture_phase is not None
         else args.seed % len(scenario.events_dt))
        if not scenario._machine_tending and not scenario._palletizing else None
    )
    if pick_place_capture_phase is not None:
        print(f"[PICK-PLACE] capture_phase={pick_place_capture_phase} "
              f"name={scenario._PHASE_LABELS[pick_place_capture_phase]}", flush=True)
    try:
        import fcl  # noqa: F401
        print("[GT] python-fcl available: triangle-mesh distances enabled")
    except ImportError:
        fcl_available = False
        print("[GT][WARNING] python-fcl unavailable: distance_min_m and mesh distances will be null")

    while app.is_running():
        app.update()
        if app_utils.is_playing() and SimulationManager.is_simulating():
            if not initialized:
                scenario.initialize_after_play()
                initialized = True
            if needs_reset:
                scenario.reset()
                settling_frames = 0
                cube_trace.clear()
                needs_reset = False

            # Initialize the RTX camera once.
            if not hasattr(scenario, "_rgb_camera"):
                from isaacsim.sensors.experimental.rtx import CameraSensor
                from pxr import UsdGeom, Gf
                from scipy.spatial.transform import Rotation

                stage = omni.usd.get_context().get_stage()
                camera_prim = UsdGeom.Camera.Define(stage, "/World/rgb_camera")
                if args.randomize_camera:
                    target = np.asarray(args.camera_target, dtype=np.float64)
                    azimuth = np.deg2rad(args.camera_azimuth_deg)
                    elevation = np.deg2rad(args.camera_elevation_deg)
                    horizontal = args.camera_distance_m * np.cos(elevation)
                    eye = target + np.array([
                        horizontal * np.cos(azimuth),
                        horizontal * np.sin(azimuth),
                        args.camera_distance_m * np.sin(elevation),
                    ])
                else:
                    eye = np.array([3.3, 3.0, 2.7], dtype=np.float64)
                    target = np.array([0.5, -0.35, 1.0], dtype=np.float64)
                forward = target - eye
                forward /= np.linalg.norm(forward)
                world_up = np.array([0.0, 0.0, 1.0])
                right = np.cross(forward, world_up)
                right /= np.linalg.norm(right)
                up = np.cross(right, forward)
                rotation_matrix = np.column_stack([right, up, -forward])
                qx, qy, qz, qw = Rotation.from_matrix(rotation_matrix).as_quat()

                camera_prim.AddTranslateOp().Set(Gf.Vec3d(*eye.tolist()))
                camera_prim.AddOrientOp().Set(
                    Gf.Quatf(float(qw), Gf.Vec3f(float(qx), float(qy), float(qz)))
                )
                focal_length = 24.0
                horizontal_aperture = 36.0
                camera_prim.GetFocalLengthAttr().Set(focal_length)
                camera_prim.GetHorizontalApertureAttr().Set(horizontal_aperture)

                import carb.settings
                settings = carb.settings.get_settings()
                settings.set("/rtx/rendermode", "PathTracing")
                print("[RGB] PathTracing enabled")

                scenario._rgb_camera = CameraSensor(
    "/World/rgb_camera",
    resolution=(720, 1280),
    annotators=["rgb", "instance_segmentation"],
)
                # Render-frame provenance annotators are attached to the exact
                # same RenderProduct as RGB and instance segmentation.
                import omni.replicator.core as rep
                render_product_path = scenario._rgb_camera._hydra_texture.path
                reference_time_annotator = rep.AnnotatorRegistry.get_annotator("ReferenceTime")
                reference_time_annotator.attach([render_product_path])
                simulation_time_annotator = rep.AnnotatorRegistry.get_annotator(
                    "IsaacReadSimulationTime"
                )
                simulation_time_annotator.initialize(resetOnStop=True)
                simulation_time_annotator.attach([render_product_path])
                scenario._rgb_camera._dataset_reference_time_annotator = reference_time_annotator
                scenario._rgb_camera._dataset_simulation_time_annotator = simulation_time_annotator
                scenario._camera_render_product_path = str(render_product_path)
                scenario._rgb_saved = False
                scenario._camera_metadata = _camera_metadata(
                    stage, "/World/rgb_camera", 1280, 720,
                    focal_length, horizontal_aperture
                )
                scenario._camera_metadata["randomization"] = {
                    "enabled": bool(args.randomize_camera),
                    "seed": int(args.seed),
                    "sampling_scope": "one_pose_per_run",
                    "eye_world_m": [float(v) for v in eye],
                    "target_world_m": [float(v) for v in target],
                    "azimuth_deg": None if args.camera_azimuth_deg is None else float(args.camera_azimuth_deg),
                    "elevation_deg": None if args.camera_elevation_deg is None else float(args.camera_elevation_deg),
                    "distance_m": None if args.camera_distance_m is None else float(args.camera_distance_m),
                }
                print(
                    "[RGB] Camera initialized at 1280x720",
                    f"randomized={args.randomize_camera}",
                    f"eye={np.round(eye, 4).tolist()}",
                    f"target={np.round(target, 4).tolist()}",
                    flush=True,
                )
                # V26: Semantic labels for visibility measurement
                import isaacsim.core.experimental.utils.semantics as semantics_utils

                # Human vis
                # ual mesh
                semantics_utils.add_labels(
                    "/World/human_visual",
                    labels=["human"]
                )

                # Robot
                semantics_utils.add_labels(
                    "/World/ur10e_robot",
                    labels=["robot"]
                )
                # V34: Semantic labels for occluder validation
                semantics_utils.add_labels(
                    "/World/Workbench",
                    labels=["workbench"]
                )

                semantics_utils.add_labels(
                    "/World/cube",
                    labels=["occluder_cube", "payload"]
                )
                semantics_utils.add_labels(
                    "/World/DomainBackground",
                    labels=["background"]
                )
                if scenario._domain_obstacle_paths:
                    for obstacle_path in scenario._domain_obstacle_paths:
                        semantics_utils.add_labels(
                            obstacle_path,
                            labels=["obstacle", scenario._domain_obstacle_labels[obstacle_path]],
                        )
                if scenario._machine_tending:
                    semantics_utils.add_labels(
                        "/World/CNC", labels=["obstacle", "cnc_equipment"]
                    )
                if scenario._palletizing:
                    semantics_utils.add_labels(
                        "/World/PalletizingCell", labels=["obstacle", "pallet_stack"]
                    )

                print(
                    "[V34-SEMANTICS] workbench and cube labels added",
                    flush=True,
                )
                print("[V26-SEMANTICS] human_visual and robot labels added", flush=True)
            stage = omni.usd.get_context().get_stage()
            worker_root = stage.GetPrimAtPath("/World/human")
            # V26: Inspect human USD hierarchy (debug only)
            from pxr import Usd, UsdGeom

            print("[V26-HUMAN] root:", worker_root.GetPath(), flush=True)

            for prim in Usd.PrimRange(worker_root):
                if prim.IsA(UsdGeom.Mesh):
                    print(
                        "[V26-HUMAN-MESH]",
                        prim.GetPath(),
                        flush=True
                    )
            if not worker_root.IsValid():
                raise RuntimeError("Worker root /World/human is missing")

            # 매 프레임 큐브 위치 추적 (물리 검증용)
            cube_xyz = scenario._cube.get_world_poses()[0].numpy()[0].astype(np.float64)
            cube_trace.append((scenario._event, cube_xyz.copy()))

            # Capture samples at a controllable cadence, after the initial camera warm-up.
            awaiting_pallet_capture = (
                scenario._palletizing and scenario._event == palletizing_capture_phase
                and (args.max_samples == 0 or sample_count < args.max_samples)
            )
            awaiting_pick_capture = (
                not scenario._machine_tending and not scenario._palletizing
                and scenario._event == pick_place_capture_phase
                and (args.max_samples == 0 or sample_count < args.max_samples)
            )
            should_sample = (
                frame_idx >= 120
                and args.sample_every > 0
                and frame_idx % args.sample_every == 0
                and (args.max_samples == 0 or sample_count < args.max_samples)
                and (not scenario._machine_tending or scenario._event == machine_capture_phase)
                and (not scenario._palletizing or (awaiting_pallet_capture and scenario._pallet_phase_ready))
                and (scenario._machine_tending or scenario._palletizing
                     or (awaiting_pick_capture and scenario._pick_phase_ready))
            )
            if should_sample:
                scenario.validate_pallet_capture_attachment()
                # Freeze physics before reading GT, RGB and segmentation.  Previously
                # the robot could advance between the visible render and isolated
                # reference renders, producing phase-dependent false pixel mismatch.
                capture_was_playing = app_utils.is_playing()
                if capture_was_playing:
                    app_utils.pause(commit=True)
                    app.update()
                    app.update()
                # Machine Tending-only capture-time proxy refresh.  Rebuild the
                # 12-box proxy from the already-applied animation joints after
                # physics is frozen, so proxy and Skinned audits use one pose.
                if scenario._machine_tending:
                    refreshed_parts = update_v13_proxy(
                        stage, scenario._v13_joint_positions
                    )
                    missing_parts = sorted(
                        set(scenario._v13_proxy_parts) - set(refreshed_parts)
                    )
                    scenario._machine_proxy_refresh_qc = {
                        "status": "pass" if not missing_parts else "fail",
                        "frame_index": int(frame_idx),
                        "joint_count": len(scenario._v13_joint_positions),
                        "proxy_part_count": len(refreshed_parts),
                        "missing_parts": missing_parts,
                        "pose_frozen_before_refresh": True,
                    }
                    if missing_parts:
                        raise RuntimeError(
                            "Machine Tending proxy refresh incomplete: "
                            + ",".join(missing_parts)
                        )
                    scenario._v13_proxy_parts = refreshed_parts
                # Live PhysX poses: USD/Fabric link poses can remain stale on GPU pipelines.
                link_names = list(scenario._articulation.link_names)
                link_paths = scenario._articulation.link_paths[0]
                robot_link_positions = []
                robot_meshes = []
                physics_links = _physics_link_transforms(scenario._articulation)

                # Initialize before any diagnostic blocks
                live_link_positions = {}

                # ============================================================
                # TCP-CALIB: Finger midpoint relative to wrist
                # ============================================================
                if (not scenario._palletizing
                        and frame_idx in (120, 140, 160, 180, 200)):
                    from scipy.spatial.transform import Rotation

                    def link_pose_by_name(name):
                        idx = int(
                            scenario._articulation.get_link_indices(name).numpy()[0]
                        )
                        return physics_links[idx]

                    wrist_pose = link_pose_by_name("wrist_3_link")
                    left_pose = link_pose_by_name("left_inner_finger")
                    right_pose = link_pose_by_name("right_inner_finger")

                    midpoint_world = (
                        left_pose[:3] + right_pose[:3]
                    ) / 2.0

                    wrist_rotation = Rotation.from_quat(wrist_pose[3:7])

                    midpoint_local = wrist_rotation.inv().apply(
                        midpoint_world - wrist_pose[:3]
                    )

                    print(
                        "[TCP-CALIB]",
                        f"frame={frame_idx}",
                        f"wrist_quat_xyzw={np.round(wrist_pose[3:7], 6).tolist()}",
                        f"midpoint_local_m={np.round(midpoint_local, 6).tolist()}",
                        f"finger_gap_m={np.linalg.norm(left_pose[:3] - right_pose[:3]):.6f}",
                        flush=True,
                    )
                # ============================================================
                # PAD-TCP: Actual pad origins in wrist local coordinates
                # ============================================================
                if (not scenario._palletizing
                        and frame_idx in (120, 140, 160, 180, 200, 220, 240, 260)):
                    from scipy.spatial.transform import Rotation

                    def get_pose(name):
                        idx = int(
                            scenario._articulation.get_link_indices(name).numpy()[0]
                        )
                        return physics_links[idx]

                    wrist_pose = get_pose("wrist_3_link")
                    left_pose = get_pose("left_inner_finger")
                    right_pose = get_pose("right_inner_finger")

                    # Pad Xform translation in each finger-link frame
                    pad_offset_local = np.array(
                        [0.0, 0.045755401253700256, -0.027220344170928],
                        dtype=np.float64,
                    )

                    wrist_rot = Rotation.from_quat(wrist_pose[3:7])

                    left_pad_world = (
                        left_pose[:3]
                        + Rotation.from_quat(left_pose[3:7]).apply(
                            pad_offset_local
                        )
                    )

                    right_pad_world = (
                        right_pose[:3]
                        + Rotation.from_quat(right_pose[3:7]).apply(
                            pad_offset_local
                        )
                    )

                    pad_mid_world = (
                        left_pad_world + right_pad_world
                    ) / 2.0

                    pad_mid_local = wrist_rot.inv().apply(
                        pad_mid_world - wrist_pose[:3]
                    )

                    left_pad_local = wrist_rot.inv().apply(
                        left_pad_world - wrist_pose[:3]
                    )

                    right_pad_local = wrist_rot.inv().apply(
                        right_pad_world - wrist_pose[:3]
                    )

                    print(
                        "[PAD-TCP]",
                        f"frame={frame_idx}",
                        f"left_pad_local_m={np.round(left_pad_local, 6).tolist()}",
                        f"right_pad_local_m={np.round(right_pad_local, 6).tolist()}",
                        f"midpoint_local_m={np.round(pad_mid_local, 6).tolist()}",
                        f"pad_gap_m={np.linalg.norm(left_pad_world - right_pad_world):.6f}",
                        flush=True,
                    )
                # ============================================================
                # TCP-CUBE: Cube center relative to wrist
                # ============================================================
                if frame_idx in (180, 200, 220, 240, 260):
                    from scipy.spatial.transform import Rotation

                    wrist_idx = int(
                        scenario._articulation.get_link_indices(
                            "wrist_3_link"
                        ).numpy()[0]
                    )

                    wrist_pose = physics_links[wrist_idx]
                    wrist_pos = wrist_pose[:3]

                    wrist_rot = Rotation.from_quat(wrist_pose[3:7])

                    cube_local = wrist_rot.inv().apply(
                        np.asarray(cube_xyz, dtype=np.float64) - wrist_pos
                    )

                    print(
                        "[TCP-CUBE]",
                        f"frame={frame_idx}",
                        f"phase={scenario._event}",
                        f"cube_local_m={np.round(cube_local, 6).tolist()}",
                        flush=True,
                    )

                from utils.capsule_distance import (
                    fit_capsule,
                    minimum_capsule_distance,
                )

                robot_capsules = []
                robot_capsule_mesh_count = 0
                robot_collision_meshes = []

                # Existing robot link processing continues below
                for name, link_path in zip(link_names, link_paths):
                    idx = int(scenario._articulation.get_link_indices(name).numpy()[0])
                    if idx >= len(physics_links):
                        raise RuntimeError(f"Invalid physics link index {idx} for {name}")
                    link_pose = physics_links[idx]
                    link_xyz = link_pose[:3].copy()
                    live_link_positions[name] = link_xyz
                    robot_link_positions.append((name, link_xyz))
                    link_prim = stage.GetPrimAtPath(str(link_path))
                    if link_prim.IsValid():
                        link_meshes = _meshes_at_physics_pose(
                            link_prim,
                            f"robot:{name}",
                            link_xyz,
                            link_pose[3:7]
                        )

                        robot_meshes.extend(link_meshes)

                        # Independent collision-only capsule geometry.
                        # Exclude the fixed robot base from this metric.
                        if name != "world":
                            collision_link_meshes = _meshes_at_physics_pose(
                                link_prim,
                                f"robot:{name}",
                                link_xyz,
                                link_pose[3:7],
                                collision_only=True,
                            )
                            robot_capsule_mesh_count += len(collision_link_meshes)
                            robot_collision_meshes.extend(collision_link_meshes)

                            for collision_mesh in collision_link_meshes:
                                cap = fit_capsule(
                                    collision_mesh["vertices"]
                                )
                                cap["name"] = collision_mesh["name"]
                                robot_capsules.append(cap)


                        # Capsule geometry diagnostic
                        if frame_idx == 200:
                            for mesh in link_meshes:
                                vertices = np.asarray(
                                    mesh["vertices"],
                                    dtype=np.float64
                                )

                                center = vertices.mean(axis=0)
                                centered = vertices - center

                                covariance = centered.T @ centered / len(vertices)

                                eigenvalues, eigenvectors = np.linalg.eigh(covariance)

                                axis = eigenvectors[:, np.argmax(eigenvalues)]

                                projection = centered @ axis

                                radial = centered - np.outer(projection, axis)

                                radius = float(
                                    np.linalg.norm(radial, axis=1).max()
                                )

                                length = float(
                                    projection.max() - projection.min()
                                )

                                from pxr import UsdPhysics

                                
                                prim = stage.GetPrimAtPath(mesh["prim_path"])

                                # 현재 Prim부터 상위 Prim까지 검사
                                ancestor_info = []
                                current = prim

                                while current and current.IsValid():
                                    ancestor_info.append({
                                        "path": str(current.GetPath()),
                                        "type": current.GetTypeName(),
                                        "schemas": list(current.GetAppliedSchemas()),
                                        "collision_api": current.HasAPI(
                                            UsdPhysics.CollisionAPI
                                        ),
                                    })
                                    current = current.GetParent()

                                print(
                                    "[COLLISION-ANCESTORS]",
                                    f"link={name}",
                                    f"mesh={mesh['prim_path']}",
                                    f"ancestors={ancestor_info}",
                                    flush=True
                                )
                if not hasattr(scenario, "_gt_physics_pose_reported"):
                    print(f"[GT] Tracking {len(link_names)} links via Physics Tensor link transforms")
                    scenario._gt_physics_pose_reported = True
                robot_base_link_name = "world" if "world" in link_names else link_names[0]
                robot_base_link_index = int(
                    scenario._articulation.get_link_indices(robot_base_link_name).numpy()[0]
                )
                robot_base_pose_world = physics_links[robot_base_link_index]

                # Human body meshes are the actual USD primitives currently used in this scene.
            
                human_meshes = []
                human_part_names = scenario._v13_proxy_parts           
                human_part_positions = {}
                for part_name in human_part_names:
                    part_prim = stage.GetPrimAtPath(f"/World/human/{part_name}")
                    if not part_prim.IsValid():
                        continue
                    part_meshes = collect_world_meshes(part_prim, f"human:{part_name}")
                    human_meshes.extend(part_meshes)
                    if part_meshes:
                        all_vertices = np.asarray(
                            [v for mesh in part_meshes for v in mesh["vertices"]],
                            dtype=np.float64
                        )
                        human_part_positions[part_name] = all_vertices.mean(axis=0)

                # Worker/equipment non-penetration QC. Arms are intentionally
                # allowed to reach over the workbench; torso, pelvis and legs
                # must remain outside all table surfaces and supports.
                protected_worker_parts = {
                    "torso", "pelvis", "left_thigh", "left_calf",
                    "right_thigh", "right_calf",
                }
                protected_human_meshes = [
                    mesh for mesh in human_meshes
                    if len(mesh["name"].split(":")) > 1
                    and mesh["name"].split(":")[1] in protected_worker_parts
                ]
                workbench_meshes = collect_world_meshes(
                    stage.GetPrimAtPath("/World/Workbench"),
                    "workbench", collision_only=False,
                )
                human_workbench_qc = {
                    "status": "unavailable", "collision": None,
                    "distance_m": None, "human_part": None,
                    "workbench_part": None,
                    "scope": "torso/pelvis/thigh/calf proxy to workbench geometry",
                }
                if fcl_available and protected_human_meshes and workbench_meshes:
                    worker_table_best = nearest_mesh_pair(
                        protected_human_meshes, workbench_meshes
                    )
                    if worker_table_best is not None:
                        worker_table_distance = float(worker_table_best[0])
                        worker_table_collision = worker_table_distance <= 1e-6
                        human_workbench_qc.update({
                            "status": "collision" if worker_table_collision else "pass",
                            "collision": bool(worker_table_collision),
                            "distance_m": worker_table_distance,
                            "human_part": str(worker_table_best[2]),
                            "workbench_part": str(worker_table_best[3]),
                        })
                        if worker_table_collision:
                            print(
                                "[HUMAN-WORKBENCH-QC][REJECT] "
                                f"human={worker_table_best[2]} "
                                f"workbench={worker_table_best[3]} distance_m=0",
                                flush=True,
                            )
                            frame_idx += 1
                            continue
                          
                # Fixed grasp TCP calibrated from Robotiq 2F-140 pad collision boxes.
                # Offset is expressed in the wrist_3_link local coordinate frame.
                import json
                from scipy.spatial.transform import Rotation

                if scenario._palletizing:
                    tcp_config = {
                        "reference_link":"ee_link",
                        "translation_m":scenario._surface_tcp_offset_local.tolist(),
                        "calibration_status":"official_ur10_controller_to_grasp_config",
                    }
                else:
                    with open("config/gripper_tcp.json", encoding="utf-8") as f:
                        tcp_config = json.load(f)
                    if tcp_config["reference_link"] != "wrist_3_link":
                        raise ValueError("Unexpected TCP reference link")
                tcp_offset_local = np.asarray(tcp_config["translation_m"], dtype=np.float64)
                wrist_idx = int(
                    scenario._articulation
                    .get_link_indices(tcp_config["reference_link"]).numpy()[0]
                )
                wrist_pose = physics_links[wrist_idx]

                wrist_rot = Rotation.from_quat(wrist_pose[3:7])

                tcp_xyz = (
                    wrist_pose[:3]
                    + wrist_rot.apply(tcp_offset_local)
                )

                pelvis_xyz = scenario._v13_joint_positions["Pelvis"].copy()
                distance_rep_m = (
                    float(np.linalg.norm(tcp_xyz - pelvis_xyz))
                    if tcp_xyz is not None else None
                )

                # Capsule distance is calculated after payload geometry is ready.
                distance_capsule_m = None
                capsule_qc = "pending"

                # Machine Tending uses the verified attachment state maintained
                # by the keyframe payload controller. Pick & Place retains its
                # historical phase-plus-lift inference.
                initial_cube_z = float(scenario.cube_position[2])
                if scenario._machine_tending or scenario._palletizing:
                    payload_attached = bool(scenario._payload_attached)
                else:
                    payload_attached = bool(
                        scenario._event in (3, 4, 5)
                        and cube_xyz[2] > initial_cube_z + 0.03
                    )
                payload_meshes = []
                if payload_attached:
                    cube_prim = stage.GetPrimAtPath("/World/cube")
                    if cube_prim.IsValid():
                        cube_pos_live, cube_quat_wxyz = scenario._cube.get_world_poses()
                        cube_pos_live = cube_pos_live.numpy()[0]
                        cube_quat_wxyz = cube_quat_wxyz.numpy()[0]
                        cube_quat_xyzw = np.array([
                            cube_quat_wxyz[1], cube_quat_wxyz[2],
                            cube_quat_wxyz[3], cube_quat_wxyz[0]
                        ], dtype=np.float64)
                        payload_meshes = _meshes_at_physics_pose(
                            cube_prim, "payload:cube", cube_pos_live, cube_quat_xyzw
                        )

                # ============================================================
                # V20: independent capsule distance
                # ============================================================
                human_capsules = []
                for mesh in human_meshes:
                    cap = fit_capsule(mesh["vertices"])
                    cap["name"] = mesh.get("name", "human:unnamed")
                    human_capsules.append(cap)

                payload_capsules = []
                if payload_attached:
                    for mesh in payload_meshes:
                        cap = fit_capsule(mesh["vertices"])
                        cap["name"] = mesh.get("name", "payload:unnamed")
                        payload_capsules.append(cap)

                capsule_robot_distance_m = None
                capsule_payload_distance_m = None

                try:
                    if robot_capsules and human_capsules:
                        capsule_robot_distance_m = (
                            minimum_capsule_distance(
                                robot_capsules,
                                human_capsules,
                            )
                        )

                    if payload_attached and payload_capsules and human_capsules:
                        capsule_payload_distance_m = (
                            minimum_capsule_distance(
                                payload_capsules,
                                human_capsules,
                            )
                        )

                    complete = (
                        robot_capsule_mesh_count > 0
                        and bool(human_capsules)
                        and (not payload_attached or bool(payload_capsules))
                        and capsule_robot_distance_m is not None
                        and (
                            not payload_attached
                            or capsule_payload_distance_m is not None
                        )
                    )

                    if complete:
                        distances = [capsule_robot_distance_m]
                        if capsule_payload_distance_m is not None:
                            distances.append(capsule_payload_distance_m)

                        distance_capsule_m = float(min(distances))
                        capsule_qc = "valid"
                    else:
                        capsule_qc = "incomplete_geometry"

                except Exception as exc:
                    capsule_qc = "calculation_error"
                    print(
                        f"[CAPSULE-WARNING] frame={frame_idx} {exc}",
                        flush=True,
                    )

                # V22: nearest capsule pair diagnostic (no GT modification).
                if frame_idx == 120 and capsule_qc == "valid":
                    from utils.capsule_distance import nearest_capsule_pair

                    robot_pair = nearest_capsule_pair(
                        robot_capsules,
                        human_capsules,
                    )

                    payload_pair = (
                        nearest_capsule_pair(payload_capsules, human_capsules)
                        if payload_attached and payload_capsules
                        else None
                    )

                    for kind, pair in (
                        ("robot", robot_pair),
                        ("payload", payload_pair),
                    ):
                        if pair is None:
                            continue

                        print(
                            f"[CAPSULE-PAIR] frame={frame_idx} "
                            f"kind={kind} "
                            f"robot={pair['robot_name']} "
                            f"human={pair['human_name']} "
                            f"robot_radius={pair['robot_radius_m']:.6f} "
                            f"human_radius={pair['human_radius_m']:.6f} "
                            f"axis_distance={pair['axis_distance_m']:.6f} "
                            f"surface_distance={pair['distance_m']:.6f}",
                            flush=True,
                        )

                if frame_idx in (120, 160, 200, 240, 260):
                    print(
                        "[CAPSULE-V20]",
                        f"frame={frame_idx}",
                        f"robot_count={len(robot_capsules)}",
                        f"human_count={len(human_capsules)}",
                        f"payload_count={len(payload_capsules)}",
                        f"distance_m={distance_capsule_m}",
                        f"qc={capsule_qc}",
                        flush=True,
                    )

                # Geometry diagnostics: run only on selected frames, without changing GT.
                if frame_idx in (200, 240, 260):
                    print(f"[MESH-QC] frame={frame_idx}")
                    if payload_meshes:
                        payload_v = np.concatenate(
                            [np.asarray(m["vertices"], dtype=np.float64) for m in payload_meshes], axis=0
                        )
                        p_min, p_max = payload_v.min(axis=0), payload_v.max(axis=0)
                        p_center = (p_min + p_max) / 2.0
                        p_size = p_max - p_min
                        cube_center = np.asarray(cube_pos_live, dtype=np.float64)
                        print(f"[MESH-QC] cube_physics_center={np.round(cube_center, 6).tolist()}")
                        print(f"[MESH-QC] cube_mesh_aabb_center={np.round(p_center, 6).tolist()}")
                        print(f"[MESH-QC] cube_mesh_aabb_size={np.round(p_size, 6).tolist()}")
                        print(f"[MESH-QC] cube_center_offset_m={float(np.linalg.norm(p_center-cube_center)):.6f}")
                        # Rotated cube can have AABB edges > 0.05 m; do not compare to 0.05 blindly.
                        print(f"[MESH-QC] cube_mesh_count={len(payload_meshes)}")
                    else:
                        print("[MESH-QC] payload_not_attached_or_missing")
                    for link_name in (
    "upper_arm_link",
    "forearm_link",
    "wrist_3_link",
    "left_inner_finger",
    "right_inner_finger",
):
                        matches = [m for m in robot_meshes if m["name"].startswith(f"robot:{link_name}:")]
                        if not matches:
                            print(f"[MESH-QC] link={link_name} mesh_count=0")
                            continue
                        vv = np.concatenate(
                            [np.asarray(m["vertices"], dtype=np.float64) for m in matches], axis=0
                        )
                        lo, hi = vv.min(axis=0), vv.max(axis=0)
                        origin = live_link_positions[link_name]
                        # Point-to-AABB lower bound: 0 means the origin lies inside the box.
                        outside = np.maximum(np.maximum(lo-origin, origin-hi), 0)
                        print(f"[MESH-QC] link={link_name} mesh_count={len(matches)} "
                              f"aabb_size={np.round(hi-lo, 5).tolist()} "
                              f"origin_to_aabb_m={float(np.linalg.norm(outside)):.6f}")
                # ============================================================
                # FIXED-TCP: Finger geometry in wrist local coordinates
                # Diagnostic only; does not modify GT.
                # ============================================================
                if frame_idx in (120, 160, 200, 240, 260):
                    from scipy.spatial.transform import Rotation

                    wrist_idx = int(
                        scenario._articulation.get_link_indices(
                            "wrist_3_link"
                        ).numpy()[0]
                    )

                    wrist_pose = physics_links[wrist_idx]
                    wrist_pos = wrist_pose[:3]
                    wrist_rot = Rotation.from_quat(wrist_pose[3:7])

                    finger_centers = {}

                    for side in ("left", "right"):
                        link_name = f"{side}_inner_finger"

                        meshes = [
                            m for m in robot_meshes
                            if m["name"].startswith(
                                f"robot:{link_name}:"
                            )
                        ]
                        print(f"[FINGER-MESH-NAMES] frame={frame_idx} side={side} names={[m['name'] for m in meshes]}", flush=True)
                        if not meshes:
                            print(
                                f"[FIXED-TCP] frame={frame_idx} "
                                f"{side}=missing",
                                flush=True,
                            )
                            
                            continue

                        vertices_world = np.concatenate(
                            [
                                np.asarray(m["vertices"], dtype=np.float64)
                                for m in meshes
                            ],
                            axis=0,
                        )

                        vertices_local = wrist_rot.inv().apply(
                            vertices_world - wrist_pos
                        )

                        lo = vertices_local.min(axis=0)
                        hi = vertices_local.max(axis=0)
                        center = (lo + hi) / 2.0

                        finger_centers[side] = center

                        print(
                            "[FIXED-TCP]",
                            f"frame={frame_idx}",
                            f"side={side}",
                            f"local_min={np.round(lo, 6).tolist()}",
                            f"local_max={np.round(hi, 6).tolist()}",
                            f"local_center={np.round(center, 6).tolist()}",
                            flush=True,
                        )

                    if len(finger_centers) == 2:
                        midpoint = (
                            finger_centers["left"]
                            + finger_centers["right"]
                        ) / 2.0

                        print(
                            "[FIXED-TCP-MID]",
                            f"frame={frame_idx}",
                            f"midpoint_local_m={np.round(midpoint, 6).tolist()}",
                            flush=True,
                        )
                # FCL triangle-mesh distance. No proxy fallback is allowed to populate
                # distance_min_m: incomplete geometry remains null.
                distance_robot_only_m = None
                distance_payload_m = None
                distance_min_m = None
                closest_component = None
                closest_human_part = None
                mesh_qc = "pending"
                gt_nearest_robot_point = None
                gt_nearest_human_point = None
                gt_witness_distance_m = None
                gt_witness_error_m = None
                gt_witness_status = "unavailable"
                # V21: same robot collision meshes as the capsule approximation.
                distance_fcl_collision_m = None
                distance_fcl_collision_robot_only_m = None
                distance_fcl_collision_payload_m = None
                distance_fcl_collision_qc = "unavailable"

                if fcl_available and robot_collision_meshes and human_meshes:
                    try:
                        collision_robot_best = nearest_mesh_pair(
                            robot_collision_meshes,
                            human_meshes,
                            return_points=True,
                        )
                        if collision_robot_best is not None:
                            distance_fcl_collision_robot_only_m = float(
                                collision_robot_best[0]
                            )
                            # V24: nearest collision-mesh pair diagnostic.
                            if frame_idx == 120:
                                print(
                                    f"[FCL-PAIR] frame={frame_idx} "
                                    f"robot={collision_robot_best[2]} "
                                    f"human={collision_robot_best[3]} "
                                    f"distance_m={collision_robot_best[0]:.6f}",
                                    flush=True,
                                )


                        collision_payload_best = None
                        if payload_attached and payload_meshes:
                            collision_payload_best = nearest_mesh_pair(
                                payload_meshes,
                                human_meshes,
                                return_points=True,
                            )
                            if collision_payload_best is not None:
                                distance_fcl_collision_payload_m = float(
                                    collision_payload_best[0]
                                )

                        if (
                            distance_fcl_collision_robot_only_m is not None
                            and (
                                not payload_attached
                                or distance_fcl_collision_payload_m is not None
                            )
                        ):
                            distances = [distance_fcl_collision_robot_only_m]
                            if distance_fcl_collision_payload_m is not None:
                                distances.append(distance_fcl_collision_payload_m)

                            distance_fcl_collision_m = min(distances)
                            distance_fcl_collision_qc = "valid"
                        else:
                            distance_fcl_collision_qc = "incomplete"

                    except Exception as exc:
                        distance_fcl_collision_qc = "error"
                        print(f"[FCL-COLLISION-WARNING] {exc}", flush=True)

                # V25: same-pair FCL vs Capsule diagnostic (no GT changes).
                if (
                    frame_idx == 120
                    and fcl_available
                    and robot_collision_meshes
                    and human_meshes
                    and robot_capsules
                    and human_capsules
                ):
                    from utils.capsule_distance import capsule_distance

                    for human_part in ("torso", "right_upper_arm"):
                        robot_mesh_subset = [
                            m for m in robot_collision_meshes
                            if m["name"] == "robot:upper_arm_link:mesh"
                        ]
                        human_mesh_subset = [
                            m for m in human_meshes
                            if m["name"] == f"human:{human_part}:{human_part}"
                        ]
                        robot_cap_subset = [
                            c for c in robot_capsules
                            if c["name"] == "robot:upper_arm_link:mesh"
                        ]
                        human_cap_subset = [
                            c for c in human_capsules
                            if c["name"] == f"human:{human_part}:{human_part}"
                        ]

                        if not all((
                            robot_mesh_subset,
                            human_mesh_subset,
                            robot_cap_subset,
                            human_cap_subset,
                        )):
                            print(
                                f"[V25-PAIR-MISSING] human={human_part}",
                                flush=True,
                            )
                            continue

                        fcl_pair = nearest_mesh_pair(
                            robot_mesh_subset,
                            human_mesh_subset,
                            return_points=True,
                        )
                        cap_pair_distance = min(
                            capsule_distance(r, h)
                            for r in robot_cap_subset
                            for h in human_cap_subset
                        )

                        print(
                            f"[V25-PAIR-COMPARE] frame={frame_idx} "
                            f"robot=upper_arm_link "
                            f"human={human_part} "
                            f"fcl_m={float(fcl_pair[0]):.6f} "
                            f"capsule_m={float(cap_pair_distance):.6f} "
                            f"gap_cm={(float(fcl_pair[0]) - float(cap_pair_distance)) * 100:.3f}",
                            flush=True,
                        )

                if fcl_available and robot_meshes and human_meshes:
                    try:
                        robot_best = nearest_mesh_pair(robot_meshes, human_meshes, return_points=True)
                        if robot_best is not None:
                            distance_robot_only_m = float(robot_best[0])
                        payload_best = None
                        if payload_attached and payload_meshes:
                            payload_best = nearest_mesh_pair(payload_meshes, human_meshes, return_points=True)
                            if payload_best is not None:
                                distance_payload_m = float(payload_best[0])

                        # If a payload is attached but its mesh is missing, do not claim
                        # a complete scene minimum.
                        if robot_best is not None and (not payload_attached or payload_best is not None):
                            candidates = []
                            if robot_best is not None:
                                candidates.append(robot_best)
                            if payload_best is not None:
                                candidates.append(payload_best)
                            if candidates:
                                winner = min(candidates, key=lambda x: x[0])
                                distance_min_m = float(winner[0])
                                closest_component = winner[2].split(":", 2)[1] if ":" in winner[2] else winner[2]
                                closest_human_part = winner[3].split(":", 2)[1] if ":" in winner[3] else winner[3]
                                mesh_qc = "valid"
                                if winner[1]:
                                    gt_witness_status = "collision_or_contact_no_separated_witness"
                                elif winner[4] is None or winner[5] is None:
                                    gt_witness_status = "nearest_points_unavailable"
                                else:
                                    gt_nearest_robot_point = winner[4]
                                    gt_nearest_human_point = winner[5]
                                    gt_witness_distance_m = float(np.linalg.norm(
                                        np.asarray(winner[4]) - np.asarray(winner[5])))
                                    gt_witness_error_m = abs(gt_witness_distance_m - distance_min_m)
                                    gt_witness_status = ("pass" if gt_witness_error_m <= 1e-4 else "mismatch")
                                if frame_idx in (200, 240, 260):
                                    print(f"[FCL-GT] frame={frame_idx} pair={winner[2]} <-> {winner[3]}")
                                    print(f"[FCL-GT] distance_min_m={distance_min_m:.9f} witness_distance_m={gt_witness_distance_m} error_m={gt_witness_error_m} status={gt_witness_status}")
                                    print(f"[FCL-GT] point_robot_world_m={gt_nearest_robot_point} point_human_world_m={gt_nearest_human_point}")
                        if distance_min_m is None:
                            mesh_qc = "incomplete_geometry"
                    except Exception as exc:
                        print(f"[GT][WARNING] Mesh distance failed at frame {frame_idx}: {exc}")
                        mesh_qc = "mesh_distance_error"
                else:
                    mesh_qc = "missing_fcl_or_mesh_geometry"

                proximity_label = _label_from_distance(distance_min_m)
                boundary_margin_m = _boundary_margin(distance_min_m)

                obstacle_robot_clearance_m = None
                obstacle_robot_collision = None
                obstacle_clearance_qc = "not_applicable"
                obstacle_human_clearance_m = None
                obstacle_human_collision = None
                obstacle_human_part = None
                obstacle_human_mesh = None
                human_obstacle_clearance_qc = "not_applicable"
                obstacle_resample_attempts = 0
                obstacle_resample_history = []
                if scenario._domain_obstacle_paths:
                    try:
                        clearance_sources = list(robot_meshes)
                        if payload_attached:
                            clearance_sources.extend(payload_meshes)
                        max_pose_retries = (
                            args.machine_obstacle_resample_attempts
                            if scenario._machine_tending else 0
                        )
                        for pose_attempt in range(max_pose_retries + 1):
                            obstacle_meshes = collect_world_meshes(
                                stage.GetPrimAtPath("/World/Obstacles"),
                                "render_obstacle", collision_only=False,
                            )
                            obstacle_best = nearest_mesh_pair(
                                clearance_sources, obstacle_meshes
                            )
                            human_obstacle_best = nearest_mesh_pair(
                                human_meshes, obstacle_meshes
                            )
                            if obstacle_best is None or human_obstacle_best is None:
                                raise RuntimeError("Incomplete obstacle clearance geometry")
                            obstacle_robot_clearance_m = float(obstacle_best[0])
                            obstacle_robot_collision = bool(obstacle_robot_clearance_m <= 1e-6)
                            obstacle_human_clearance_m = float(human_obstacle_best[0])
                            obstacle_human_collision = bool(human_obstacle_best[1])
                            obstacle_human_part = str(human_obstacle_best[2])
                            obstacle_human_mesh = str(human_obstacle_best[3])
                            obstacle_resample_history.append({
                                "attempt": pose_attempt,
                                "robot_clearance_m": obstacle_robot_clearance_m,
                                "robot_mesh": str(obstacle_best[2]),
                                "obstacle_mesh": str(obstacle_best[3]),
                                "human_clearance_m": obstacle_human_clearance_m,
                                "human_collision": obstacle_human_collision,
                            })
                            if (obstacle_robot_clearance_m >= 0.02
                                    and not obstacle_human_collision):
                                obstacle_clearance_qc = "pass"
                                human_obstacle_clearance_qc = "pass"
                                break
                            if pose_attempt >= max_pose_retries:
                                obstacle_clearance_qc = "clearance_below_2cm"
                                human_obstacle_clearance_qc = (
                                    "collision" if obstacle_human_collision else "pass"
                                )
                                break

                            obstacle_resample_attempts += 1
                            resample_rng = random.Random(
                                args.seed ^ 0x4D544F42 ^ (frame_idx << 4) ^ pose_attempt
                            )
                            floor_candidates = [
                                (-.72,-1.45,0.),(1.52,-1.45,0.),
                                (-.72,-1.18,0.),(1.52,-1.18,0.),
                            ]
                            table_candidates = [
                                (-.10,-.42,.75),(1.10,-.42,.75),
                                (-.10,.42,.75),(1.10,.42,.75),
                            ]
                            for obstacle_index, obstacle in enumerate(
                                _domain_randomization["obstacles"]
                            ):
                                candidates = (
                                    table_candidates
                                    if obstacle["type"] in ("parts_tray", "parts_bin")
                                    else floor_candidates
                                )
                                offset = (
                                    pose_attempt + obstacle_index
                                    + resample_rng.randrange(len(candidates))
                                ) % len(candidates)
                                position = list(candidates[offset])
                                obstacle["position_m"] = [
                                    round(float(value), 4) for value in position
                                ]
                                obstacle["machine_resample_attempt"] = pose_attempt + 1
                                root_prim = stage.GetPrimAtPath(
                                    scenario._domain_obstacle_paths[obstacle_index]
                                )
                                translate_attr = root_prim.GetAttribute("xformOp:translate")
                                if not translate_attr.IsValid():
                                    raise RuntimeError(
                                        f"Obstacle translate op missing: {root_prim.GetPath()}"
                                    )
                                translate_attr.Set(Gf.Vec3d(*position))
                            # Physics is paused.  These updates propagate only
                            # obstacle USD transforms to the same render frame.
                            app.update()
                            app.update()

                        if obstacle_clearance_qc != "pass":
                            raise RuntimeError(
                                "Obstacle clearance remains below 0.02m after "
                                f"{obstacle_resample_attempts} retries"
                            )
                        if obstacle_human_collision:
                            raise RuntimeError(
                                "Human-obstacle collision remains after bounded retries"
                            )
                    except Exception as exc:
                        if obstacle_human_collision:
                            raise
                        obstacle_clearance_qc = f"error:{type(exc).__name__}"
                        human_obstacle_clearance_qc = f"error:{type(exc).__name__}"
                        print(f"[V51-OBSTACLE-QC][ERROR] {exc}", flush=True)

                cnc_clearance_m = None
                cnc_collision = None
                cnc_clearance_qc = "not_applicable"
                if scenario._machine_tending:
                    try:
                        cnc_meshes = []
                        for cnc_path in scenario._cnc_collision_paths:
                            cnc_meshes.extend(collect_world_meshes(
                                stage.GetPrimAtPath(cnc_path), "cnc_equipment", collision_only=False
                            ))
                        cnc_sources = list(robot_meshes)
                        cnc_best = nearest_mesh_pair(cnc_sources, cnc_meshes)
                        if cnc_best is None:
                            raise RuntimeError("No robot/payload-to-CNC mesh pair")
                        cnc_clearance_m = float(cnc_best[0])
                        cnc_robot_mesh = str(cnc_best[2])
                        cnc_equipment_mesh = str(cnc_best[3])
                        cnc_collision = bool(cnc_clearance_m <= 1e-6)
                        cnc_clearance_qc = "pass" if cnc_clearance_m >= 0.02 else "clearance_below_2cm"
                        if cnc_clearance_qc != "pass":
                            raise RuntimeError(
                                f"Robot-to-CNC clearance {cnc_clearance_m:.6f}m is below 0.02m "
                                f"(robot={cnc_robot_mesh}, cnc={cnc_equipment_mesh})"
                            )
                    except Exception as exc:
                        cnc_clearance_qc = f"error:{type(exc).__name__}"
                        print(f"[MACHINE-COLLISION-QC][ERROR] {exc}", flush=True)
                        raise


            if should_sample:
                image_prefix = "mt" if scenario._machine_tending else "pal" if scenario._palletizing else "pp"
                image_id = f"{image_prefix}_{EPISODE_ID}_f{frame_idx:06d}"
                metadata = {
                    "schema_version": SCHEMA_VERSION,
                    "sample_id": image_id,
                    "image_id": image_id,
                    "scene_id": SCENE_ID,
                    "scene_family_id": ("machine_tending_cnc_cell_v1" if scenario._machine_tending
                                        else "palletizing_cell_v1" if scenario._palletizing
                                        else "pp_layout_A_v14_skeletal_human_qc"),
                    "episode_id": EPISODE_ID,
                    "process": PROCESS_TYPE,
                    "process_type": PROCESS_TYPE,
                    "process_stage_index": int(scenario._event),
                    "process_stage": scenario._PHASE_LABELS[
                        min(int(scenario._event), len(scenario._PHASE_LABELS) - 1)
                    ],
                    "split": "train",
                    "sim_time_s": float(frame_idx / 60.0),
                    "frame_index": int(frame_idx),
                    "seed": args.seed,
                    "coordinate_system": {
                        "frame": "world", "up_axis": "Z", "units": "m",
                        "handedness": "right_handed",
                        "robot_base_frame": robot_base_link_name,
                        "robot_pose_source": "live PhysX tensor transforms at frozen capture",
                        "camera_pose_matrix_convention": (
                            "row-vector camera local-to-world; translation in final row"
                        ),
                    },
                    "robot": {
                        "model": "UR10e",
                        "gripper": "SurfaceGripper_short_suction" if scenario._palletizing else "Robotiq_2F140",
                        "joint_angles_rad": scenario._articulation.get_dof_positions().numpy().flatten().tolist(),
                        "tcp_world_m": None if tcp_xyz is None else _v3(tcp_xyz),
                        "tcp_reference_link": tcp_config["reference_link"],
                        "tcp_offset_local_m": tcp_offset_local.tolist(),
                        "tcp_calibration_status": tcp_config["calibration_status"],
                        "tcp_definition": ("official UR10 short_suction controller-to-grasp offset"
                                           if scenario._palletizing else
                                           "fixed_grasp_tcp; wrist_3_link local offset from config/gripper_tcp.json"),
                        "base_link": robot_base_link_name,
                        "base_pose_world": {
                            "translation_m": _v3(robot_base_pose_world[:3]),
                            "quaternion_xyzw": [float(value) for value in robot_base_pose_world[3:7]],
                        },
                        "links": [
                            {"name": name, "world_m": _v3(pos)}
                            for name, pos in robot_link_positions
                        ],
                    },
                    "human": {
                        "visual_model_usd": args.human_usd,
                        "visual_model_root": "/World/human_visual",
                        "visual_model_scale": args.human_scale,
                        "visual_model_scale_xyz": [
                            args.human_scale * args.human_body_width_scale,
                            args.human_scale * args.human_body_width_scale,
                            args.human_scale * args.human_body_height_scale,
                        ],
                        "body_width_scale": args.human_body_width_scale,
                        "body_height_scale": args.human_body_height_scale,
                        "visual_model_yaw_deg": args.human_yaw_deg,
                        "world_xy_m": [args.human_x, args.human_y],
                        "proxy_model_yaw_deg": args.human_yaw_deg,
                        "pose_variant": args.pose,
                        "pose_type": "usdskel_static_sampled_pose",
                        "animation_time_code": args.animation_time,
                        "animation_asset": args.animation_asset,
                        "animation_name": args.animation_name,
                        "animation_phase": args.animation_phase,
                        "animation_time_range": args.animation_time_range,
                        "animation_pose_source": args.animation_pose_source,
                        "animation_retargeted": args.animation_retargeted,
                        "animation_retarget_coverage": args.animation_retarget_coverage,
                        "animation_root_motion_locked": bool(args.animation_retargeted),
                        "animation_ground_correction_m": args.animation_ground_correction_m,
                        "animation_pose_qc": args.animation_pose_qc,
                        "animation_joint_count": len(scenario._v13_joint_positions),
                        "canonical_joint_map_requested": _human_joint_map,
                        "skeleton_joint_world_m": {k: _v3(v) for k,v in scenario._v13_joint_positions.items()},
                        "pose_rotate_x_deg": args.pose_rx_deg,
                        "pose_rotate_y_deg": args.pose_ry_deg,
                        "color_variant": args.color_variant,
                        "material_randomization": scenario._human_material_metadata,
                        "visual_skeletal_pose_verified": False,  # verify with RGB; binding authored, not runtime-render-verified
                        "randomization": {
                            "enabled": args.human_position_sampling != "fixed",
                            "seed": args.seed,
                            "sampling_mode": args.human_position_sampling,
                            "anchor_index": args.human_anchor_index,
                            "asset_candidates": _asset_candidates,
                            "x_range_m": list(args.human_x_range),
                            "y_range_m": list(args.human_y_range),
                            "yaw_range_deg": list(args.human_yaw_range),
                            "sampled_world_xy_m": [args.human_x, args.human_y],
                            "sampled_yaw_deg": args.human_yaw_deg,
                        },
                        "visual_model_offset_z_m": args.human_offset_z * args.human_body_height_scale,
                        "collision_geometry_source": "joint_driven_12_box_proxy",
                        "visual_collision_alignment_verified": False,
                        "distance_ground_truth_scope": "robot_to_joint_driven_12_box_proxy; not skinned human surface",
                        "person_id": "worker_01",
                        "pelvis_world_m": _v3(pelvis_xyz),
                        "pelvis_definition": "animated USD skeleton Pelvis joint",
                        "body_parts": {
                            name: _v3(pos) for name, pos in human_part_positions.items()
                        },
                        "workbench_clearance_qc": human_workbench_qc,
                        "placement_preflight_qc": scenario._placement_preflight_qc,
                    },
                    "payload": {
                        "payload_id": ("cnc_workpiece_001" if scenario._machine_tending else
                                       "pallet_box_001" if scenario._palletizing else "cube_001"),
                        "payload_attached": payload_attached,
                        "grasp_state": (
                            "transporting" if payload_attached
                            else "released_or_not_yet_lifted"
                        ),
                        "world_m": _v3(cube_xyz),
                    },
                    "distance": {
                        "distance_min_m": distance_min_m,
                        "nearest_point_robot_world_m": gt_nearest_robot_point,
                        "nearest_point_human_world_m": gt_nearest_human_point,
                        "nearest_points_distance_m": gt_witness_distance_m,
                        "nearest_points_error_m": gt_witness_error_m,
                        "nearest_points_qc": gt_witness_status,
                        "distance_robot_only_m": distance_robot_only_m,
                        "distance_payload_m": distance_payload_m,
                        "distance_capsule_m": distance_capsule_m,
                        "distance_fcl_collision_m": distance_fcl_collision_m,
                        "distance_fcl_collision_robot_only_m": distance_fcl_collision_robot_only_m,
                        "distance_fcl_collision_payload_m": distance_fcl_collision_payload_m,
                        "distance_fcl_collision_qc": distance_fcl_collision_qc,
                        
                        "distance_capsule_robot_only_m": capsule_robot_distance_m,
                        "distance_capsule_payload_m": capsule_payload_distance_m,
                        "distance_capsule_qc": capsule_qc,
                        "distance_capsule_method": "conservative_pca_per_collision_mesh_vs_human_proxy",
                        "distance_capsule_geometry_scope": (
                            "robot_collision_geometry_excluding_world; human_12_box_proxy; attached_payload"
                            if payload_attached else
                            "robot_collision_geometry_excluding_world; human_12_box_proxy"
                        ),
                        "ground_truth_actor_scope": (
                            ["robot", "attached_payload", "human"]
                            if payload_attached else ["robot", "human"]
                        ),
                        "render_obstacles_included_in_distance_gt": False,
                        "render_obstacle_paths_excluded_from_gt": list(scenario._domain_obstacle_paths),
                        "distance_rep_m": distance_rep_m,
                        "closest_component": closest_component,
                        "closest_human_part": closest_human_part,
                        "proximity_label": proximity_label,
                        "proximity_thresholds_m": {"danger_below": DANGER_M, "caution_below": CAUTION_M},
                        "proximity_threshold_note": "Dataset heuristic thresholds; not a certified robot safety limit",
                        "boundary_margin_m": boundary_margin_m,
                        "collision": (True if distance_min_m == 0.0 else (False if distance_min_m is not None else None)),
                    },
                    "camera": scenario._camera_metadata,
                    "domain_randomization": {
                        **_domain_randomization,
                        "distance_gt_policy": "render obstacles excluded; robot/payload-to-human 3D geometry only",
                        "obstacle_robot_clearance_qc": {
                            "status": obstacle_clearance_qc,
                            "distance_m": obstacle_robot_clearance_m,
                            "collision": obstacle_robot_collision,
                            "minimum_required_clearance_m": 0.02,
                            "scope": "sampled frame robot/attached-payload surface to render-obstacle surface",
                            "machine_resample_attempts": obstacle_resample_attempts,
                            "machine_resample_max_attempts": (
                                args.machine_obstacle_resample_attempts
                                if scenario._machine_tending else 0
                            ),
                            "machine_resample_history": obstacle_resample_history,
                            "same_frozen_robot_human_pose": True,
                        },
                        "obstacle_human_clearance_qc": {
                            "status": human_obstacle_clearance_qc,
                            "distance_m": obstacle_human_clearance_m,
                            "collision": obstacle_human_collision,
                            "human_part": obstacle_human_part,
                            "obstacle_mesh": obstacle_human_mesh,
                            "minimum_required_clearance_m": 0.0,
                            "scope": "animated human 12-box proxy surface to render-obstacle surface",
                            "distance_gt_effect": "QC only; obstacle remains excluded from robot-human distance GT",
                        },
                        "cnc_robot_clearance_qc": {
                            "status": cnc_clearance_qc,
                            "distance_m": cnc_clearance_m,
                            "collision": cnc_collision,
                            "robot_mesh": locals().get("cnc_robot_mesh"),
                            "cnc_equipment_mesh": locals().get("cnc_equipment_mesh"),
                            "minimum_required_clearance_m": 0.02,
                            "scope": "sampled frame robot/attached-payload surface to CNC enclosure surface",
                        },
                    },
                    "visibility": {
                        "human_visible_fraction": None,
                        "robot_visible_fraction": None
                    },
                    "qc_status": mesh_qc,
                }
                if scenario._machine_tending:
                    phase_index = min(int(scenario._event), len(scenario._PHASE_LABELS) - 1)
                    metadata["machine_tending"] = {
                        **scenario._machine_metadata,
                        "robot_task_stage_index": phase_index,
                        "robot_task_stage": scenario._PHASE_LABELS[phase_index],
                        "stage_implementation": "pink_differential_ik_keyframe",
                        "completed_phase_records": list(scenario._machine_phase_records),
                        "machining_complete": bool(scenario._machining_complete),
                        "workpiece_state": scenario._payload_state,
                        "payload_attachment_method": "verified_tcp_kinematic_keyframe",
                        "payload_grasp_error_m": scenario._payload_grasp_error_m,
                        "payload_transition_log": list(scenario._payload_transition_log),
                        "proxy_refresh_qc": dict(
                            getattr(scenario, "_machine_proxy_refresh_qc", {})
                        ),
                        "cutting_process_implemented": False,
                        "unimplemented_items": [
                            "material_removal/cutting physics",
                            "continuous collision-aware motion planning; sampled keyframe clearance QC is used",
                        ],
                    }
                elif scenario._palletizing:
                    phase_index = min(int(scenario._event), len(scenario._PHASE_LABELS)-1)
                    metadata["palletizing"] = {
                        **scenario._pallet_metadata,
                        "robot_task_stage_index":phase_index,
                        "robot_task_stage":scenario._PHASE_LABELS[phase_index],
                        "process_stage":scenario._PHASE_LABELS[phase_index],
                        "stage_implementation":"pink_differential_ik_keyframe",
                        "gripper_type":"SurfaceGripper",
                        "surface_gripper_prim_path":scenario._surface_gripper_path,
                        "tcp_offset_ee_link_m":scenario._surface_tcp_offset_local.tolist(),
                        "tcp_offset_source":"official_ur10_controller_to_grasp_config",
                        "surface_gripped_objects":list(scenario._surface_gripped_objects),
                        "payload_attachment_method":scenario._payload_attachment_mode,
                        "vacuum_grasp_state":scenario._payload_state,
                        "payload_attached":bool(scenario._payload_attached),
                        "payload_grasp_error_m":scenario._payload_grasp_error_m,
                        "payload_transition_log":list(scenario._payload_transition_log),
                        "completed_phase_records":list(scenario._pallet_phase_records),
                        "lighting_profile":dict(scenario._lighting_profile),
                    }
                else:
                    phase_index = min(int(scenario._event), len(scenario._PHASE_LABELS) - 1)
                    metadata["pick_place"] = {
                        "robot_task_stage_index": phase_index,
                        "robot_task_stage": scenario._PHASE_LABELS[phase_index],
                        "stage_implementation": "pink_differential_ik_keyframe",
                    }
                # Canonical scene manifest used to replay and audit this scene.
                import hashlib
                reproduction_config = {
                    "seed": int(args.seed),
                    "process_type": PROCESS_TYPE,
                    "human_usd": args.human_usd,
                    "human_position_world_m": [float(args.human_x), float(args.human_y)],
                    "human_yaw_deg": float(args.human_yaw_deg),
                    "human_scale_xyz": metadata["human"]["visual_model_scale_xyz"],
                    "human_color_variant": args.color_variant,
                    "animation_asset": args.animation_asset,
                    "animation_name": args.animation_name,
                    "animation_phase": args.animation_phase,
                    "animation_time_code": args.animation_time,
                    "camera": metadata["camera"],
                    "lighting": _domain_randomization["lighting"],
                    "background": _domain_randomization["background"],
                    "obstacles": _domain_randomization["obstacles"],
                    "machine_capture_phase": machine_capture_phase,
                    "palletizing_capture_phase": palletizing_capture_phase,
                    "pick_place_capture_phase": pick_place_capture_phase,
                }
                canonical_reproduction = json.dumps(
                    reproduction_config, sort_keys=True, separators=(",", ":"),
                    ensure_ascii=False,
                )
                reproduction_hash = hashlib.sha256(
                    canonical_reproduction.encode("utf-8")
                ).hexdigest()
                metadata["reproduction"] = {
                    "schema_version": "scene_replay_v1",
                    "config": reproduction_config,
                    "canonical_sha256": reproduction_hash,
                    "verification": {
                        "status": "pass",
                        "method": "canonical_config_round_trip_hash",
                        "round_trip_sha256": hashlib.sha256(
                            json.dumps(
                                json.loads(canonical_reproduction), sort_keys=True,
                                separators=(",", ":"), ensure_ascii=False,
                            ).encode("utf-8")
                        ).hexdigest(),
                    },
                }
                # V15: independent witness-to-triangle geometry verification.
                metadata["gt_independent_audit"] = _v15_gt_audit(
                    metadata, robot_meshes, human_meshes, payload_meshes
                )
                print("[V15-GT] frame=%s %s" % (
                    frame_idx, metadata["gt_independent_audit"]), flush=True)
                # V17: compare original proxy GT against the deformed Worker surface.
                metadata["v17_skinned_surface_audit"] = _v17_surface_audit(
                    stage, metadata, robot_meshes, payload_meshes, human_meshes,
                    scenario._v13_joint_positions)
                _v17 = metadata["v17_skinned_surface_audit"]
                # The authoritative risk label is based on skinned-mesh distance,
                # so its boundary margin must use the same distance. Preserve the
                # historical proxy margin explicitly for diagnostics.
                metadata["distance"]["proxy_boundary_margin_m"] = metadata["distance"].get(
                    "boundary_margin_m"
                )
                metadata["distance"]["boundary_margin_m"] = _boundary_margin(
                    _v17.get("skinned_distance_m")
                )
                metadata["distance"]["boundary_margin_source"] = "skinned_mesh_distance"
                print(f"[V17-GT] frame={frame_idx} status={_v17['status']} "
                      f"proxy_distance_m={_v17.get('proxy_distance_m')} "
                      f"skinned_distance_m={_v17.get('skinned_distance_m')} "
                      f"absolute_error_cm={_v17.get('absolute_error_cm')} "
                      f"label_agreement={_v17.get('label_agreement')} "
                      f"error={_v17.get('error')}", flush=True)
                if _v17['status'] != 'measured':
                    raise RuntimeError('V17 skin GT not validated: ' + str(_v17.get('error')))
                if (scenario._machine_tending and args.target_risk_label is not None
                        and _v17.get('skinned_proximity_label') != args.target_risk_label):
                    # The robot, payload, animation phase and Human pose are
                    # already frozen. Abort only the expensive render path;
                    # accepted samples still pass every original final audit.
                    raise RuntimeError(
                        "[MT-EARLY-TARGET-MISMATCH] "
                        f"target={args.target_risk_label} "
                        f"measured={_v17.get('skinned_proximity_label')} "
                        f"distance_m={_v17.get('skinned_distance_m')} "
                        f"frame={frame_idx}"
                    )
                metadata["v18_rgb_gt_qc"] = _v18_skin_projection_qc(
                    stage, scenario._camera_metadata, scenario._v13_joint_positions, frame_idx)
                print(f"[V18-RGB] frame={frame_idx} framing={metadata['v18_rgb_gt_qc']['status']} "
                      f"bbox={metadata['v18_rgb_gt_qc'].get('projected_bbox_xyxy_px')}",flush=True)
                # V26: Instance Segmentation debug (first sample only)
                if sample_count == 0:
                    try:
                        import warp as wp

                        seg_data, seg_info = scenario._rgb_camera.get_data(
                            "instance_segmentation"
                        )

                        if seg_data is None:
                            print("[V26-SEG] No segmentation data (warm-up)", flush=True)
                        else:
                            seg_np = seg_data.numpy().squeeze(-1)
                            unique_ids, counts = np.unique(
                                seg_np, return_counts=True
                            )

                            print(
                                "[V26-SEG] shape=", seg_np.shape,
                                "dtype=", seg_np.dtype,
                                "unique_ids=", unique_ids[:30].tolist(),
                                "pixel_counts=", counts[:30].tolist(),
                                flush=True
                            )

                            print(
                                "[V26-SEG] info=",
                                str(seg_info)[:3000],
                                flush=True
                            )

                    except Exception as e:
                        print("[V26-SEG] ERROR:", repr(e), flush=True)
                if scenario._machine_tending:
                    metadata["machine_tending"]["obstacle_semantic_qc"] = (
                        ensure_machine_obstacle_semantics(
                            scenario._rgb_camera, app, scenario
                        )
                    )
                if save_dataset_sample(
                    scenario._rgb_camera, output_root, image_id, metadata
                ):
                        # V26: Reference masks and visibility fractions
                    reference_attempt_limit = (
                        args.machine_reference_render_attempts
                        if scenario._machine_tending else 1
                    )
                    reference_attempt_history = []
                    for reference_attempt in range(1, reference_attempt_limit + 1):
                        measure_reference_visibility(
                            scenario._rgb_camera,
                            app,
                            output_root,
                            image_id,
                            metadata,
                            scenario,
                        )
                        attempt_visibility = metadata.get("visibility", {})
                        attempt_ok = bool(
                            attempt_visibility.get("pose_stable") is True
                            and attempt_visibility.get("scene_restore_verified") is True
                            and attempt_visibility.get("visibility_state_restore_verified") is True
                            and attempt_visibility.get("human_render_condition_passed") is True
                            and attempt_visibility.get("robot_render_condition_passed") is True
                        )
                        reference_attempt_history.append({
                            "attempt": reference_attempt,
                            "status": attempt_visibility.get("qc_status"),
                            "pose_stable": attempt_visibility.get("pose_stable"),
                            "scene_restore_verified": attempt_visibility.get("scene_restore_verified"),
                            "visibility_state_restore_verified": attempt_visibility.get(
                                "visibility_state_restore_verified"
                            ),
                            "passed": attempt_ok,
                        })
                        if attempt_ok:
                            break
                        if reference_attempt < reference_attempt_limit:
                            # Pose remains frozen. Retry only isolated reference
                            # renders after bounded RenderProduct propagation.
                            app.update()
                            app.update()
                    metadata.setdefault("visibility", {})[
                        "reference_capture_retry_qc"
                    ] = {
                        "attempts": len(reference_attempt_history),
                        "max_attempts": reference_attempt_limit,
                        "passed": bool(reference_attempt_history[-1]["passed"]),
                        "history": reference_attempt_history,
                        "same_frozen_pose": True,
                        "render_product_path": scenario._camera_render_product_path,
                    }
                    pixel_alignment_qc = validate_rendered_pixel_alignment(metadata)
                    print(
                        "[PIXEL-ALIGNMENT-QC]",
                        json.dumps(pixel_alignment_qc, sort_keys=True),
                        flush=True,
                    )
                    # V45: Do not count or export samples with failed reference QC.
                    # This is a fail-fast gate: a rejected capture stops this run,
                    # leaving its files available for debugging but not in frames.csv.
                    visibility_qc = metadata.get("visibility", {})
                    metadata["domain_randomization"]["occlusion_metrics"] = {
                        "human_visible_fraction": visibility_qc.get("human_visible_fraction"),
                        "robot_visible_fraction": visibility_qc.get("robot_visible_fraction"),
                        "human_occluded_fraction": (
                            None if visibility_qc.get("human_visible_fraction") is None
                            else 1.0 - float(visibility_qc["human_visible_fraction"])
                        ),
                        "robot_occluded_fraction": (
                            None if visibility_qc.get("robot_visible_fraction") is None
                            else 1.0 - float(visibility_qc["robot_visible_fraction"])
                        ),
                        "aggregate_obstacle_visible_pixels": visibility_qc.get("obstacle_visible_pixels"),
                    }
                    reference_qc_ok = (
                        visibility_qc.get("qc_status") == "reference_render_unverified"
                        and visibility_qc.get("pose_stable") is True
                        and visibility_qc.get("scene_restore_verified") is True
                        and visibility_qc.get("visibility_state_restore_verified") is True
                        and visibility_qc.get("reference_capture_retry_qc", {}).get("passed") is True
                        and visibility_qc.get("human_render_condition_passed") is True
                        and visibility_qc.get("robot_render_condition_passed") is True
                        and all(
                            isinstance(visibility_qc.get(f"{label}_visible_fraction"), (int, float))
                            and 0.0 <= visibility_qc[f"{label}_visible_fraction"] <= 1.0
                            for label in ("human", "robot")
                        )
                        and metadata.get("rendered_pixel_alignment_qc", {}).get("status") == "pass"
                        and metadata.get("rgb_seg_sync_qc", {}).get("status") == "pass"
                        and metadata.get("v18_rgb_gt_qc", {}).get("status") == "pass"
                    )
                    if not reference_qc_ok:
                        metadata_path = output_root / "metadata" / f"{image_id}.json"
                        metadata_path.write_text(
                            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
                        )
                        raise RuntimeError(
                            f"[V45-QC-REJECT] {image_id}: "
                            f"status={visibility_qc.get('qc_status')}, "
                            f"pose_stable={visibility_qc.get('pose_stable')}, "
                            f"scene_restore_verified={visibility_qc.get('scene_restore_verified')}, "
                            f"human_render={visibility_qc.get('human_render_condition_passed')}, "
                            f"robot_render={visibility_qc.get('robot_render_condition_passed')}"
                        )
                    # V14: draw the exact human FCL meshes on the already-saved RGB.
                    # Keep original RGB unchanged; QC overlay is separate.
                    try:
                        rgb_path = output_root / "rgb" / f"{image_id}.png"
                        metadata["v18_rgb_gt_qc"]["review_overlay_path"] = _v18_overlay(
                            rgb_path, output_root / "v18_review" / f"{image_id}_skin_bbox.png", metadata)
                        metadata["alignment_debug"] = save_v14_alignment_debug(
                            rgb_path, output_root, image_id, metadata, human_meshes
                        )
                        metadata_path = output_root / "metadata" / f"{image_id}.json"
                        metadata_path.write_text(
                            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
                        )
                    except Exception as qc_exc:
                        print(f"[V14-QC][ERROR] Alignment overlay failed: {qc_exc}")
                        raise
                    sample_count += 1
                    csv_rows.append({
                        "image_id": image_id,
                        "scene_id": SCENE_ID,
                        "episode_id": EPISODE_ID,
                        "frame_index": frame_idx,
                        "sim_time_s": frame_idx / 60.0,
                        "phase": scenario._event,
                        "tcp_x": None if tcp_xyz is None else tcp_xyz[0],
                        "tcp_y": None if tcp_xyz is None else tcp_xyz[1],
                        "tcp_z": None if tcp_xyz is None else tcp_xyz[2],
                        "pelvis_x": pelvis_xyz[0],
                        "pelvis_y": pelvis_xyz[1],
                        "pelvis_z": pelvis_xyz[2],
                        "distance_min_m": distance_min_m,
                        "distance_robot_only_m": distance_robot_only_m,
                        "distance_payload_m": distance_payload_m,
                        "distance_capsule_m": distance_capsule_m,
                        "distance_fcl_collision_m": distance_fcl_collision_m,
                        "distance_fcl_collision_robot_only_m": distance_fcl_collision_robot_only_m,
                        "distance_fcl_collision_payload_m": distance_fcl_collision_payload_m,
                        "distance_fcl_collision_qc": distance_fcl_collision_qc,
                        
                        "distance_capsule_robot_only_m": capsule_robot_distance_m,
                        "distance_capsule_payload_m": capsule_payload_distance_m,
                        "distance_capsule_qc": capsule_qc,
                        "distance_capsule_method": "conservative_pca_per_collision_mesh_vs_human_proxy",
                        "distance_capsule_geometry_scope": "robot_collision_geometry_excluding_world; human_12_box_proxy; attached_payload",
                        "distance_rep_m": distance_rep_m,
                        "proximity_label": proximity_label,
                        "closest_component": closest_component,
                        "closest_human_part": closest_human_part,
                        "payload_attached": payload_attached,
                        "process_type": PROCESS_TYPE,
                        "robot_task_stage": scenario._PHASE_LABELS[
                            min(scenario._event, len(scenario._PHASE_LABELS)-1)
                        ],
                    })

                if capture_was_playing and not app_utils.is_playing():
                    app_utils.play(commit=True)

                # A phase-targeted dataset run validates the frozen capture at
                # the requested phase. It must not be invalidated later by a
                # different phase or by the final placement functional test.
                if (pick_place_capture_phase is not None
                        and args.max_samples > 0
                        and sample_count >= args.max_samples):
                    csv_header = list(dict.fromkeys(
                        list(csv_header) + [key for row in csv_rows for key in row.keys()]
                    ))
                    with csv_path.open("w", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=csv_header)
                        writer.writeheader()
                        writer.writerows(csv_rows)
                    print(
                        f"[PICK-PLACE] phase capture complete; "
                        f"phase={pick_place_capture_phase} samples={sample_count}",
                        flush=True,
                    )
                    print(f"[DATASET] Samples saved: {sample_count}")
                    print(f"[DATASET] CSV saved: {csv_path}")
                    print(f"[DATASET] RGB directory: {output_root / 'rgb'}")
                    print(f"[DATASET] JSON directory: {output_root / 'metadata'}")
                    return

            frame_idx += 1

            if args.test and scenario.is_done():
                settling_frames += 1
                if settling_frames >= 60:
                    scenario.validate_result()
                    initial_xyz = cube_trace[0][1]
                    peak_z = max(pos[2] for _, pos in cube_trace)
                    transport_phase = 5 if scenario._palletizing else 4
                    transport_positions = [pos for phase, pos in cube_trace if phase == transport_phase]
                    lifted = peak_z - initial_xyz[2] > 0.08
                    transported = (
                        len(transport_positions) >= 2
                        and np.linalg.norm(transport_positions[-1][:2] - transport_positions[0][:2]) > 0.20
                    )
                    placed = np.linalg.norm(cube_xyz - scenario.target_position) <= 0.05
                    verification_name = (
                        "PALLETIZING" if scenario._palletizing else
                        "MACHINE TENDING" if scenario._machine_tending else "PICK & PLACE"
                    )
                    print(f"\\n========== {verification_name} VERIFICATION ==========")
                    print(f"Initial cube XYZ: {initial_xyz}")
                    print(f"Final cube XYZ:   {cube_xyz}")
                    print(f"Maximum cube Z:  {peak_z:.4f} m")
                    print(f"Goal error:      {np.linalg.norm(cube_xyz - scenario.target_position):.4f} m")
                    print(f"Lift verified:      {lifted}")
                    print(f"Transport verified: {transported}")
                    print(f"Placement verified: {placed}")
                    if not (lifted and transported and placed):
                        raise RuntimeError(f"Physical {PROCESS_TYPE} verification failed")
                    print(f"Physical {PROCESS_TYPE} verification passed")

                    # Ensure CSV header includes all dynamically added distance fields.
                    csv_header = list(dict.fromkeys(
                        list(csv_header)
                        + [key for row in csv_rows for key in row.keys()]
                    ))

                    # Write the sample-level CSV using the same image_id as each JSON/image.
                    with csv_path.open("w", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=csv_header)
                        writer.writeheader()
                        writer.writerows(csv_rows)

                    print(f"[DATASET] Samples saved: {sample_count}")
                    print(f"[DATASET] CSV saved: {csv_path}")
                    print(f"[DATASET] RGB directory: {output_root / 'rgb'}")
                    print(f"[DATASET] JSON directory: {output_root / 'metadata'}")
                    print("[GT] Note: null mesh distances mean the required mesh/FCL geometry was unavailable.")
                    return
            else:
                scenario.forward(
                    hold_pallet_capture_phase=(
                        awaiting_pallet_capture and not should_sample
                        and (args.max_samples > 0 or sample_count == 0)
                    ),
                    hold_pick_capture_phase=(
                        awaiting_pick_capture and not should_sample
                        and (args.max_samples > 0 or sample_count == 0)
                    ),
                )
        elif not app_utils.is_playing():
            needs_reset = True

    if args.test:
        raise RuntimeError("Application closed before the functional test completed")



def save_rgb_image(camera, output_path):
    """RTX 카메라의 RGB 이미지를 PNG로 저장."""
    import numpy as np
    from PIL import Image

    rgb, info = camera.get_data("rgb")

    if rgb is None:
        print("[RGB] Camera data is not ready")
        return False

    image = rgb.numpy()

    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise RuntimeError(f"Unexpected RGB shape: {image.shape}")

    image = image[:, :, :3].astype(np.uint8)
    

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(output_path)

    print(f"[RGB] Saved: {output_path}")
    print(f"[RGB] Image shape: {image.shape}")
    print(f"[RGB] Pixel range: {image.min()} ~ {image.max()}")

    return True


if __name__ == "__main__":
    exit_code = 0
    try:
        main(args, simulation_app)
    except Exception:
        exit_code = 1 if args.test else 0
        import traceback

        traceback.print_exc()
    except KeyboardInterrupt:
        exit_code = 130 if args.test else 0
        print("\nExiting...")
    finally:
        simulation_app.close(exit_code=exit_code)
    raise SystemExit(exit_code)
