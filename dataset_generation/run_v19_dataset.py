#!/usr/bin/env python3
"""V19 pilot dataset builder using the validated V18 Isaac Sim worker.
Run from sim_dev. Each worker process generates a fixed human pose and multiple
simulation frames; scene variation occurs across runs. No unverified sync claims.
"""
import argparse
import csv
import hashlib
import json
import math
import numpy as np
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from data_tools.machine_tending_v4 import (
    SUPPLEMENT_POSITION_SAMPLER_VERSION, allocate_cell_quotas, candidate_score,
    empirical_offset_m, forced_region_exclusions, load_cell_quota_manifest,
    machine_position_candidates, position_macro_region, select_cell,
    select_supplement_model, supplement_position_candidates,
)

P = argparse.ArgumentParser(description=__doc__)
P.add_argument('--human-usd', required=True)
P.add_argument('--human-usds', nargs='*', default=None, help='Optional compatible skinned human USD assets; one is selected per run')
P.add_argument('--human-model-config', default=None,
               help='JSON manifest of enabled human USD models with per-model scale, offset, and joint_map')
P.add_argument('--animation-dir', default='assets/animations/mixamo',
               help='Auto-discover Mixamo .usd/.usda/.usdc animations in this directory')
P.add_argument('--disable-external-animations', action='store_true')
P.add_argument('--worker', default='tests/nvidia_examples/tutorial_18_pick_place_integrated_qc.py')
P.add_argument('--source-root', default='outputs/nvidia_pick_place/dataset',
               help='Per-seed raw worker output root')
P.add_argument('--expected-process', choices=('pick_place','machine_tending','palletizing'), default='pick_place')
P.add_argument('--python', default='.venv-isaacsim/bin/python')
P.add_argument('--target-images', type=int, default=150)
P.add_argument('--images-per-run', type=int, default=5)
P.add_argument('--sample-every', type=int, default=20)
P.add_argument('--max-runs', type=int, default=60)
P.add_argument('--seed-start', type=int, default=1900)
P.add_argument('--output', default='outputs/nvidia_pick_place/v19_dataset')
P.add_argument('--human-scale', type=float, default=.01)
P.add_argument('--human-offset-z', type=float, default=.124)
P.add_argument('--human-position-mode', choices=('stratified','uniform'), default='stratified')
P.add_argument('--human-x-range', type=float, nargs=2, default=(-0.45,1.55), metavar=('MIN','MAX'))
P.add_argument('--human-y-range', type=float, nargs=2, default=(-1.40,-0.18), metavar=('MIN','MAX'))
P.add_argument('--human-yaw-range-deg', type=float, nargs=2, default=(0.0,360.0), metavar=('MIN','MAX'))
P.add_argument('--human-position-jitter-m', type=float, default=.035)
P.add_argument('--risk-sampling-mode', choices=('balanced','coverage'), default='balanced',
               help='balanced selects a target risk first and only accepts its measured Skinned label')
P.add_argument('--risk-target-ratios', type=float, nargs=3, default=(1.0,1.0,1.0),
               metavar=('DANGER','CAUTION','SAFE'))
P.add_argument('--human-animation-time-range', type=float, nargs=2, default=(0.0,581.0), metavar=('MIN','MAX'))
P.add_argument('--animation-phase-range', type=float, nargs=2, default=(0.08,0.92), metavar=('MIN','MAX'),
               help='Avoid unstable first/last frames when sampling external animations')
P.add_argument('--human-body-width-scale-range', type=float, nargs=2, default=(0.97,1.03), metavar=('MIN','MAX'))
P.add_argument('--human-body-height-scale-range', type=float, nargs=2, default=(0.97,1.03), metavar=('MIN','MAX'))
P.add_argument('--human-color-variants', nargs='+', choices=('blue','green','orange','red','purple','yellow'), default=('blue','green','orange','red','purple','yellow'))
P.add_argument('--max-error-cm', type=float, default=5.0)
P.add_argument('--min-per-label', type=int, default=2)
P.add_argument('--gpu-poll-sec', type=float, default=3.0)
P.add_argument('--timeout-sec', type=int, default=900)
P.add_argument('--dry-run', action='store_true')
P.add_argument('--fixed-camera', action='store_true', help='Use the legacy fixed RGB camera instead of seed-based randomization')
P.add_argument('--camera-azimuth-range-deg', type=float, nargs=2, default=(38.0,62.0), metavar=('MIN','MAX'))
P.add_argument('--camera-elevation-range-deg', type=float, nargs=2, default=(17.0,27.0), metavar=('MIN','MAX'))
P.add_argument('--camera-distance-range-m', type=float, nargs=2, default=(4.2,5.0), metavar=('MIN','MAX'))
P.add_argument('--camera-target-x-range', type=float, nargs=2, default=(0.40,0.60), metavar=('MIN','MAX'))
P.add_argument('--camera-target-y-range', type=float, nargs=2, default=(-0.45,-0.25), metavar=('MIN','MAX'))
P.add_argument('--camera-target-z-range', type=float, nargs=2, default=(0.95,1.10), metavar=('MIN','MAX'))
P.add_argument('--fixed-domain', action='store_true', help='Disable lighting, background, and obstacle randomization')
P.add_argument('--light-intensity-range', type=float, nargs=2, default=(500.0,1600.0), metavar=('MIN','MAX'))
P.add_argument('--light-temperature-range-k', type=float, nargs=2, default=(3500.0,7500.0), metavar=('MIN','MAX'))
P.add_argument('--light-rotation-range-deg', type=float, nargs=2, default=(0.0,360.0), metavar=('MIN','MAX'))
P.add_argument('--obstacle-count-range', type=int, nargs=2, default=(1,3), metavar=('MIN','MAX'))
P.add_argument('--obstacle-x-range', type=float, nargs=2, default=(-0.75,1.55), metavar=('MIN','MAX'))
P.add_argument('--obstacle-y-range', type=float, nargs=2, default=(-1.70,0.45), metavar=('MIN','MAX'))
P.add_argument('--obstacle-height-range-m', type=float, nargs=2, default=(0.4,1.4), metavar=('MIN','MAX'))
P.add_argument('--machine-obstacle-resample-attempts', type=int, default=4,
               help='Machine Tending only: bounded in-worker obstacle pose retries')
P.add_argument('--machine-reference-render-attempts', type=int, default=3,
               help='Machine Tending only: bounded isolated-reference capture retries')
P.add_argument('--machine-semantic-repair-attempts', type=int, default=2,
               help='Machine Tending only: bounded obstacle semantic-label repair retries')
P.add_argument('--machine-human-position-resample-attempts', type=int, default=6,
               help='Machine Tending only: bounded stage/risk-aware anchor candidates')
P.add_argument('--machine-camera-resample-attempts', type=int, default=6,
               help='Machine Tending only: bounded analytic camera-framing candidates')
P.add_argument('--machine-cell-failure-streak-limit', type=int, default=4,
               help='Machine Tending only: cool a cross-cell after this many consecutive failures')
P.add_argument('--machine-cell-cooldown-runs', type=int, default=12,
               help='Machine Tending only: other selections before retrying a cooled cell')
P.add_argument('--machine-cell-quota-manifest', default=None,
               help='Machine Tending only: explicit Stage x risk quotas for an isolated supplement run')
P.add_argument('--machine-supplement-region-failure-limit', type=int, default=4,
               help='Supplement only: failures before forcing a different position macro-region')
P.add_argument('--machine-supplement-model-failure-limit', type=int, default=3,
               help='Supplement only: per-cell failures before rotating the Human model')
args = P.parse_args()
if min(args.target_images, args.images_per_run, args.sample_every, args.max_runs, args.timeout_sec) < 1:
    P.error('target-images, images-per-run, sample-every, max-runs, timeout-sec must be positive')
if args.min_per_label < 0 or args.max_error_cm < 0 or args.gpu_poll_sec <= 0 or args.human_position_jitter_m < 0:
    P.error('Invalid QC or GPU polling arguments')
if min(args.machine_obstacle_resample_attempts,
       args.machine_reference_render_attempts,
       args.machine_semantic_repair_attempts,
       args.machine_human_position_resample_attempts,
       args.machine_camera_resample_attempts,
       args.machine_cell_failure_streak_limit,
       args.machine_cell_cooldown_runs,
       args.machine_supplement_region_failure_limit,
       args.machine_supplement_model_failure_limit) < 1:
    P.error('Machine Tending retry/resample limits must be >= 1')
if any(value < 0 for value in args.risk_target_ratios) or sum(args.risk_target_ratios) <= 0:
    P.error('risk-target-ratios must be nonnegative and contain at least one positive value')
human_ranges=(args.human_x_range,args.human_y_range,args.human_yaw_range_deg,
              args.human_animation_time_range,args.human_body_width_scale_range,
              args.human_body_height_scale_range,args.animation_phase_range)
if any(low>high for low,high in human_ranges) or min(args.human_body_width_scale_range+args.human_body_height_scale_range)<=0:
    P.error('Invalid human randomization range')
if args.animation_phase_range[0]<0 or args.animation_phase_range[1]>1:
    P.error('animation-phase-range must stay within [0,1]')
camera_ranges=(args.camera_azimuth_range_deg,args.camera_elevation_range_deg,
               args.camera_distance_range_m,args.camera_target_x_range,
               args.camera_target_y_range,args.camera_target_z_range)
if any(low>high for low,high in camera_ranges) or args.camera_distance_range_m[0]<=0:
    P.error('Invalid camera randomization range')
domain_ranges=(args.light_intensity_range,args.light_temperature_range_k,
               args.light_rotation_range_deg,args.obstacle_x_range,
               args.obstacle_y_range,args.obstacle_height_range_m)
if (any(low>high for low,high in domain_ranges)
    or args.light_intensity_range[0]<=0 or args.light_temperature_range_k[0]<=0
    or args.obstacle_height_range_m[0]<=0
    or args.obstacle_count_range[0]<0 or args.obstacle_count_range[0]>args.obstacle_count_range[1]):
    P.error('Invalid lighting/background/obstacle randomization range')
worker = Path(args.worker)
if not worker.is_file(): P.error(f'Worker missing: {worker}')
if not args.dry_run and not Path(args.python).is_file(): P.error(f'Python missing: {args.python}')
human_models=[]
if args.human_model_config:
    model_config_path=Path(args.human_model_config)
    if not model_config_path.is_file():
        P.error(f'Human model config missing: {model_config_path}')
    model_config=json.loads(model_config_path.read_text(encoding='utf-8'))
    if not isinstance(model_config,dict) or not isinstance(model_config.get('models'),list):
        P.error('human-model-config must contain a models list')
    for model in model_config['models']:
        if not isinstance(model,dict) or not model.get('enabled',True):
            continue
        required=('id','usd','scale','offset_z','joint_map')
        if any(key not in model for key in required) or not isinstance(model['joint_map'],dict):
            P.error(f'Invalid enabled human model entry; required keys: {required}')
        if float(model['scale'])<=0 or not isinstance(model['id'],str) or not isinstance(model['usd'],str):
            P.error(f'Invalid human model values: {model}')
        human_models.append(model)
    if not human_models:
        P.error('human-model-config has no enabled models')
else:
    human_models=[{'id':Path(asset).stem,'usd':asset,'scale':args.human_scale,
                   'offset_z':args.human_offset_z,'joint_map':{},
                   'animation_time_range':list(args.human_animation_time_range)}
                  for asset in (args.human_usds or [args.human_usd])]
human_asset_candidates=[model['usd'] for model in human_models]
for human_asset in human_asset_candidates:
    if not human_asset.startswith(('omniverse://', 'http://', 'https://')) and not Path(human_asset).is_file():
        P.error(f'Human USD missing: {human_asset}')
animation_candidates=[]
if not args.disable_external_animations:
    animation_root=Path(args.animation_dir)
    if animation_root.is_dir():
        animation_candidates=sorted({str(path) for pattern in ('*.usd','*.usda','*.usdc')
                                     for path in animation_root.rglob(pattern)})
root = Path(args.output)
for d in ('images','metadata','overlays','logs','raw_runs','masks'):
    (root/d).mkdir(parents=True, exist_ok=True)
worker_source_root=Path(args.source_root)
if args.expected_process=='machine_tending':
    worker_source_root.mkdir(parents=True,exist_ok=True)
rows=[]
runs=[]
start_all=time.monotonic()
positions=[(.85,-1.35),(.85,-1.20),(.85,-1.05),(.85,-.90),(.85,-.75),(.85,-.60),(.85,-.45),(.85,-.30),
           (.50,-1.25),(.50,-.95),(.50,-.70),(.50,-.45),(.20,-1.10),(.20,-.80),(.20,-.50),
           (1.05,-1.20),(1.05,-.90),(1.05,-.65),(1.05,-.40),(.70,-.20)]
risk_labels=('danger','caution','safe')
machine_stage_labels=(
    "Supply approach", "Supply descend", "Raw material grasp", "Supply lift",
    "Move to CNC entrance", "Move above CNC jig", "Lower material into CNC jig",
    "Release in jig", "Machining state and vertical withdrawal",
    "Lower to finished material", "Finished material grasp",
    "Lift finished material from jig", "Withdraw through CNC entrance",
    "Move to output tray", "Lower to output tray", "Release finished material",
    "Retract from output tray",
)
palletizing_stage_labels=(
    "Supply standby", "Approach box top", "Suction pad contact", "Vacuum attach",
    "Lift box", "Transport to pallet", "Approach placement", "Place box on pallet",
    "Vacuum release", "Return from pallet",
)
pick_place_stage_labels=(
    "Pre-grasp: moving above cube", "Approach: descending to cube",
    "Grasp: closing gripper", "Lift: raising arm",
    "Transport: moving to target", "Lower: descending to place",
    "Release: opening gripper", "Retract: lifting arm away",
)
mixamo_joint_suffixes={
    'Head':'Head','NeckTwist02':'Neck','Spine02':'Spine2','Waist':'Spine','Pelvis':'Hips',
    'L_Upperarm':'LeftArm','L_Forearm':'LeftForeArm','L_Hand':'LeftHand',
    'R_Upperarm':'RightArm','R_Forearm':'RightForeArm','R_Hand':'RightHand',
    'L_Thigh':'LeftUpLeg','L_Calf':'LeftLeg','L_Foot':'LeftFoot',
    'R_Thigh':'RightUpLeg','R_Calf':'RightLeg','R_Foot':'RightFoot',
}
# Empirical anchors from the validated v46 set. The measured Skinned distance,
# not the anchor, remains authoritative; boundary-crossing samples are rejected.
risk_positions={
    # Pelvis remains outside the workbench footprint x=-.20..1.20,
    # y=-.50..0.50. Danger includes left/right aisle access.
    'danger':[(-.40,-.20),(-.40,.15),(1.40,-.20),(1.40,.15),
              (.50,-.65),(.85,-.65),(1.05,-.65)],
    'caution':[(.50,-.80),(.85,-.80),(1.05,-.80),
               (.50,-.95),(.85,-.95),(1.05,-.95)],
    'safe':[(.50,-1.20),(.85,-1.20),(1.05,-1.20),
            (.50,-1.35),(.85,-1.35),(1.05,-1.35)],
}
if args.expected_process == 'machine_tending':
    # CNC worker aisle anchors. The workbench occupies y=-0.50..0.50 m;
    # pelvis anchors remain at or in front of y=-0.65 m. The authoritative
    # Skinned distance still determines acceptance and target-label mismatch.
    positions=[
        (.50,-.65),(.85,-.65),(1.05,-.65),
        (.50,-.80),(.85,-.80),(1.05,-.80),
        (.50,-.95),(.85,-.95),(1.05,-.95),
        (.50,-1.15),(.85,-1.15),(1.05,-1.15),
        (.50,-1.30),(.85,-1.30),(1.05,-1.30),
        (-.55,.30),(1.75,.30),(-.55,.75),(1.75,.75),
    ]
    risk_positions={
        # Keep the pelvis farther than the exact table boundary.  Animated
        # thighs can extend 10--20 cm beyond the pelvis in reaching poses.
        'danger':[(.50,-.70),(.85,-.70),(1.05,-.70)],
        'caution':[(.50,-.85),(.85,-.85),(1.05,-.85),
                   (.50,-.95),(.85,-.95),(1.05,-.95),
                   (-.55,.30),(1.75,.30)],
        'safe':[(.50,-1.15),(.85,-1.15),(1.05,-1.15),
                (.50,-1.30),(.85,-1.30),(1.05,-1.30),
                (-.55,.75),(1.75,.75)],
    }
elif args.expected_process == 'palletizing':
    # Keep animated legs outside the workbench footprint during suction-cell
    # smoke generation. Side/rear anchors remain for pallet-stack occlusion.
    positions=[
        (.50,-.70),(.85,-.70),(1.10,-.70),
        (.50,-.90),(.85,-.90),(1.10,-.90),
        (.50,-1.20),(.85,-1.20),(1.10,-1.20),
        (-.55,.30),(1.75,.30),(-.55,.75),(1.75,.75),
    ]
    risk_positions={
        'danger':[(.50,-.70),(.85,-.70),(1.10,-.70)],
        'caution':[(.50,-.88),(.85,-.88),(1.10,-.88),(-.55,.30),(1.75,.30)],
        'safe':[(.50,-1.18),(.85,-1.18),(1.10,-1.18),(-.55,.75),(1.75,.75)],
    }

# Machine Tending-only camera preflight. Candidate position ranking lives in
# data_tools.machine_tending_v4 so it can be CPU-unit-tested without Isaac Sim.
def _machine_camera_candidate(rng, human_xy):
    """Sample a camera and require analytic Human/robot envelope framing."""
    azimuth=rng.uniform(*args.camera_azimuth_range_deg)
    elevation=rng.uniform(*args.camera_elevation_range_deg)
    distance=rng.uniform(*args.camera_distance_range_m)
    hx,hy=human_xy
    # Keep the original seeded diversity, but center the view on the combined
    # Human/robot envelope. This is necessary for the farther v4 Safe aisle and
    # does not relax the projection or final 16 px framing QC.
    legacy_target=np.array([
        rng.uniform(*args.camera_target_x_range),
        rng.uniform(*args.camera_target_y_range),
        rng.uniform(*args.camera_target_z_range),
    ],dtype=float)
    target=np.array([
        (hx+.55)/2.0+rng.uniform(-.08,.08),
        (hy+.15)/2.0+rng.uniform(-.08,.08),
        legacy_target[2],
    ],dtype=float)
    azimuth_rad=math.radians(azimuth); elevation_rad=math.radians(elevation)
    horizontal=distance*math.cos(elevation_rad)
    eye=target+np.array([
        horizontal*math.cos(azimuth_rad),
        horizontal*math.sin(azimuth_rad),
        distance*math.sin(elevation_rad),
    ])
    forward=target-eye; forward/=np.linalg.norm(forward)
    right=np.cross(forward,np.array([0.,0.,1.])); right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    # Conservative Human height/width points plus the complete robot/CNC work
    # envelope.  The worker's exact 16 px skin projection QC is still required.
    points=[
        (hx-.38,hy-.28,0.),(hx+.38,hy+.28,0.),
        (hx-.38,hy-.28,2.15),(hx+.38,hy+.28,2.15),
        (-.45,-.55,.60),(1.55,.85,.60),(-.45,-.55,2.10),(1.55,.85,2.10),
    ]
    fx=1280.0*24.0/36.0; fy=fx; cx=640.0; cy=360.0
    margin=24.0
    for point in points:
        delta=np.asarray(point,dtype=float)-eye
        depth=float(np.dot(delta,forward))
        if depth<=.05:
            return None
        u=cx+fx*float(np.dot(delta,right))/depth
        v=cy-fy*float(np.dot(delta,up))/depth
        if not (margin<=u<1280.0-margin and margin<=v<720.0-margin):
            return None
    return {
        'azimuth_deg':azimuth,'elevation_deg':elevation,'distance_m':distance,
        'target':target.tolist(),'preflight_status':'pass',
    }

def allocate_risk_quotas(total, ratios):
    normalized=[value/sum(ratios)*total for value in ratios]
    quotas=[int(math.floor(value)) for value in normalized]
    for index in sorted(range(3), key=lambda j:(normalized[j]-quotas[j],-j), reverse=True)[:total-sum(quotas)]:
        quotas[index]+=1
    return dict(zip(risk_labels,quotas))

risk_quotas=allocate_risk_quotas(args.target_images,args.risk_target_ratios)
if args.machine_cell_quota_manifest and args.expected_process!='machine_tending':
    P.error('--machine-cell-quota-manifest is Machine Tending only')
explicit_machine_quotas=(
    load_cell_quota_manifest(args.machine_cell_quota_manifest)
    if args.machine_cell_quota_manifest else None
)
if explicit_machine_quotas and args.target_images!=sum(explicit_machine_quotas.values()):
    P.error('--target-images must equal the sum of machine manifest quotas')
machine_cell_quotas=(
    explicit_machine_quotas or allocate_cell_quotas(args.target_images,args.seed_start)
    if args.expected_process=='machine_tending' and args.risk_sampling_mode=='balanced'
    else None
)
machine_supplement_mode=explicit_machine_quotas is not None
background_palettes=[
    {'name':'cool_gray','floor':[0.16,0.18,0.21],'wall':[0.34,0.38,0.44],'workbench':[0.32,0.36,0.42]},
    {'name':'warm_concrete','floor':[0.27,0.24,0.20],'wall':[0.52,0.47,0.40],'workbench':[0.38,0.33,0.28]},
    {'name':'blue_industrial','floor':[0.10,0.16,0.20],'wall':[0.24,0.34,0.42],'workbench':[0.18,0.28,0.36]},
    {'name':'light_factory','floor':[0.35,0.36,0.34],'wall':[0.68,0.69,0.65],'workbench':[0.42,0.44,0.43]},
]
industrial_materials=[
    {'name':'galvanized_gray','color':[0.42,0.45,0.47],'roughness':0.42,'metallic':0.62},
    {'name':'matte_black','color':[0.08,0.09,0.10],'roughness':0.72,'metallic':0.12},
    {'name':'dark_steel','color':[0.20,0.23,0.25],'roughness':0.36,'metallic':0.78},
    {'name':'polymer_gray','color':[0.30,0.32,0.34],'roughness':0.82,'metallic':0.02},
    {'name':'cardboard','color':[0.43,0.34,0.24],'roughness':0.92,'metallic':0.0},
]

def build_industrial_obstacle(rng, index, kind, position, yaw_deg, placement_zone, height_range):
    material=rng.choice(industrial_materials)
    parts=[]
    def sample_height(default_low, default_high):
        low=max(default_low,height_range[0]); high=min(default_high,height_range[1])
        return rng.uniform(low,high) if low<=high else rng.uniform(default_low,default_high)
    if kind=='parts_tray':
        width=rng.uniform(.28,.44); depth=rng.uniform(.18,.30); wall=.025; height=rng.uniform(.045,.075)
        parts=[
            {'name':'Base','local_position_m':[0,0,.0125],'size_m':[width,depth,.025]},
            {'name':'RimFront','local_position_m':[0,-depth/2+wall/2,height/2],'size_m':[width,wall,height]},
            {'name':'RimBack','local_position_m':[0,depth/2-wall/2,height/2],'size_m':[width,wall,height]},
            {'name':'RimLeft','local_position_m':[-width/2+wall/2,0,height/2],'size_m':[wall,depth,height]},
            {'name':'RimRight','local_position_m':[width/2-wall/2,0,height/2],'size_m':[wall,depth,height]},
        ]
    elif kind=='parts_bin':
        width=rng.uniform(.24,.38); depth=rng.uniform(.20,.32); height=rng.uniform(.10,.18); wall=.025
        parts=[
            {'name':'Bottom','local_position_m':[0,0,.0125],'size_m':[width,depth,.025]},
            {'name':'Back','local_position_m':[0,depth/2-wall/2,height/2],'size_m':[width,wall,height]},
            {'name':'Left','local_position_m':[-width/2+wall/2,0,height/2],'size_m':[wall,depth,height]},
            {'name':'Right','local_position_m':[width/2-wall/2,0,height/2],'size_m':[wall,depth,height]},
            {'name':'FrontLip','local_position_m':[0,-depth/2+wall/2,height*.25],'size_m':[width,wall,height*.5]},
        ]
    elif kind=='material_box':
        width=rng.uniform(.38,.62); depth=rng.uniform(.32,.52); height=sample_height(.38,.72)
        parts=[
            {'name':'Body','local_position_m':[0,0,height/2],'size_m':[width,depth,height]},
            {'name':'Lid','local_position_m':[0,0,height+.015],'size_m':[width*1.03,depth*1.03,.03]},
        ]
    elif kind=='equipment_frame':
        span=rng.uniform(.60,.95); depth=rng.uniform(.25,.45); height=sample_height(1.10,1.75); post=.07
        parts=[
            {'name':'LeftPost','local_position_m':[-span/2,0,height/2],'size_m':[post,depth,height]},
            {'name':'RightPost','local_position_m':[span/2,0,height/2],'size_m':[post,depth,height]},
            {'name':'TopBeam','local_position_m':[0,0,height-post/2],'size_m':[span+post,depth,post]},
            {'name':'LowerBeam','local_position_m':[0,0,.25],'size_m':[span+post,post,post]},
        ]
    else:
        raise ValueError(f'Unknown industrial obstacle type: {kind}')
    return {
        'name':f'{kind}_{index:02d}','type':kind,
        'semantic_label':f'obstacle_{index:02d}_{kind}',
        'placement_zone':placement_zone,
        'position_m':[round(float(v),4) for v in position],
        'yaw_deg':round(float(yaw_deg),3),
        'parts':[{**part,
                  'local_position_m':[round(float(v),4) for v in part['local_position_m']],
                  'size_m':[round(float(v),4) for v in part['size_m']]}
                 for part in parts],
        'material_name':material['name'],'color_rgb':material['color'],
        'material_roughness':material['roughness'],'material_metallic':material['metallic'],
        'physics_collision':False,'included_in_distance_gt':False,
        'robot_motion_interference_policy':'render-only; restricted placement zone; sampled-frame 3D clearance QC',
    }
def gpu_used_mib():
    try:
        p=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],
                         capture_output=True,text=True,timeout=5)
        if p.returncode==0:
            return max(float(v.strip()) for v in p.stdout.splitlines() if v.strip())
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return None

def save_reports():
    fields=sorted({k for row in rows for k in row})
    with (root/'dataset.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        if fields: w.writeheader(); w.writerows(rows)
    counts=Counter(r['skin_label'] for r in rows)
    target_attempts=Counter(r.get('target_risk_label') for r in runs)
    target_accepts=Counter(r['target_risk_label'] for r in rows)
    target_mismatches=Counter(r.get('target_risk_label') for r in runs
                              if r.get('target_label_mismatch'))
    def grouped_run_stats(field, transform=lambda value:value):
        result={}
        for run in runs:
            name=transform(run.get(field))
            item=result.setdefault(name,{'attempted_runs':0,'accepted_images':0,'rejected_images':0,'worker_failures':0})
            item['attempted_runs']+=1
            item['accepted_images']+=run.get('accepted',0)
            item['rejected_images']+=run.get('rejected',0)
            item['worker_failures']+=int(run.get('status')=='worker_failed')
        return result
    errors=[r['error_cm'] for r in rows]
    elapsed=time.monotonic()-start_all
    accepted_cells=Counter(
        (int(r['robot_task_stage_index']),r['skin_label']) for r in rows
        if r.get('robot_task_stage_index') is not None
        and r.get('skin_label') in risk_labels
    )
    cell_attempts=Counter(
        (r.get('target_process_stage_index'),r.get('target_risk_label')) for r in runs
        if r.get('target_process_stage_index') is not None
        and r.get('target_risk_label') in risk_labels
    )
    cell_quotas_met=(machine_cell_quotas is not None and all(
        accepted_cells[cell]>=quota for cell,quota in machine_cell_quotas.items()
    ))
    quotas_met=(
        cell_quotas_met if machine_cell_quotas is not None
        else all(counts[label]>=risk_quotas[label] for label in risk_labels)
        if args.risk_sampling_mode=='balanced'
        else all(counts[label]>=args.min_per_label for label in risk_labels)
    )
    review_required_count=sum(
        row.get('qc_review_status')=='review_required' for row in rows
    )
    target_complete=len(rows)>=args.target_images and quotas_met
    report_status=(
        'COMPLETE_PILOT_REVIEW_REQUIRED'
        if target_complete and review_required_count
        else 'COMPLETE_PILOT'
        if target_complete
        else 'INCOMPLETE_REVIEW_REQUIRED'
    )
    report={
        'status':report_status,
        'requested_images':args.target_images,'accepted_images':len(rows),'attempted_runs':len(runs),
        'review_required_images':review_required_count,
        'label_counts':dict(counts),'min_per_label':args.min_per_label,
        'risk_class_balancing':{
            'mode':args.risk_sampling_mode,
            'label_order':list(risk_labels),
            'target_ratios':dict(zip(risk_labels,args.risk_target_ratios)),
            'target_quotas':risk_quotas,
            'target_attempted_runs':dict(target_attempts),
            'accepted_by_target':dict(target_accepts),
            'target_label_mismatch_runs':dict(target_mismatches),
            'actual_quotas_met':quotas_met,
            'authoritative_label':'Skinned Mesh minimum distance: danger <0.5m; caution [0.5,1.0)m; safe >=1.0m',
        },
        'stage_risk_cross_sampling':({
            'enabled':True,
            'cell_count':51,
            'quota_by_cell':{
                f'stage_{stage:02d}:{risk}':quota
                for (stage,risk),quota in machine_cell_quotas.items()
            },
            'attempts_by_cell':{
                f'stage_{stage:02d}:{risk}':cell_attempts[(stage,risk)]
                for stage,risk in machine_cell_quotas
            },
            'accepted_by_cell':{
                f'stage_{stage:02d}:{risk}':accepted_cells[(stage,risk)]
                for stage,risk in machine_cell_quotas
            },
            'all_quotas_met':cell_quotas_met,
            'failure_streak_limit':args.machine_cell_failure_streak_limit,
            'cooldown_runs':args.machine_cell_cooldown_runs,
            'permanent_exclusion':False,
        } if machine_cell_quotas is not None else {'enabled':False}),
        'distance_error_cm':{'mean':sum(errors)/len(errors) if errors else None,'max':max(errors) if errors else None,'threshold':args.max_error_cm},
        'elapsed_seconds':round(elapsed,2),'accepted_images_per_minute':round(len(rows)*60/elapsed,3) if elapsed else None,
        'gpu_peak_used_mib':max((r['gpu_peak_used_mib'] for r in runs if r.get('gpu_peak_used_mib') is not None),default=None),
        'run_status_counts':dict(Counter(r['status'] for r in runs)),
        'qc_failure_reason_counts':dict(Counter(
            reason for run in runs for reason in run.get('qc_failure_reasons',[])
        )),
        'checks':{'rgb_exists_and_dimensions':True,'v18_projection_framing':True,
                  'distance_error_and_proxy_label':True,
                  'rgb_pixel_alignment_verified':bool(rows) and all(
                      r.get('rendered_pixel_alignment_verified') is True for r in rows),
                  'rgb_sensor_timestamp_sync_verified':bool(rows) and all(
                      r.get('rgb_sensor_frame_timestamp_verified') is True for r in rows),
                  'scene_usd_exported':False},
        'scene_split':{
            'policy':'scene_family_grouped_sha256_8_1_1',
            'ratios':{'train':8,'val':1,'test':1},
            'family_definition':(
                'process+layout+robot_stage+human_model+animation; '
                'seed/camera/lighting/positions excluded'
            ),
            'sample_counts':dict(Counter(r.get('split') for r in rows)),
            'family_counts':dict(Counter(
                r.get('split') for r in {
                    item.get('scene_family_id'):item for item in rows
                }.values()
            )),
            'cross_split_family_overlap':False,
        },
        'process_stage_coverage':{
            'observed_counts':dict(Counter(
                str(r.get('robot_task_stage_index')) for r in rows
            )),
            'configured_stage_count':(
                8 if args.expected_process=='pick_place' else
                17 if args.expected_process=='machine_tending' else 10
            ),
        },
        'camera_randomization':{'enabled':not args.fixed_camera,
                                'azimuth_range_deg':list(args.camera_azimuth_range_deg),
                                'elevation_range_deg':list(args.camera_elevation_range_deg),
                                'distance_range_m':list(args.camera_distance_range_m),
                                'target_x_range':list(args.camera_target_x_range),
                                'target_y_range':list(args.camera_target_y_range),
                                'target_z_range':list(args.camera_target_z_range),
                                'sampling_scope':'one_pose_per_run'},
        'human_position_randomization':{
            'enabled':True,'mode':args.human_position_mode,
            'x_range_m':list(args.human_x_range),'y_range_m':list(args.human_y_range),
            'yaw_range_deg':list(args.human_yaw_range_deg),
            'position_jitter_m':args.human_position_jitter_m,
            'sampling_scope':'one_pose_per_run',
            'observed_unique_xy':len({(r['human_x'],r['human_y']) for r in rows}),
            'observed_unique_yaw':len({r['human_yaw_deg'] for r in rows}),
            'observed_skinned_distance_m':{
                'min':min((r['skinned_distance_m'] for r in rows),default=None),
                'max':max((r['skinned_distance_m'] for r in rows),default=None),
            },
        },
        'human_pose_appearance_randomization':{
            'enabled':True,
            'animation_time_range':list(args.human_animation_time_range),
            'body_width_scale_range':list(args.human_body_width_scale_range),
            'body_height_scale_range':list(args.human_body_height_scale_range),
            'color_variants':list(args.human_color_variants),
            'asset_candidates':human_asset_candidates,
            'model_config':args.human_model_config,
            'configured_models':[{'id':model['id'],'usd':model['usd'],'scale':model['scale'],
                                  'offset_z':model['offset_z']} for model in human_models],
            'observed_unique_animation_times':len({r['animation_time'] for r in rows}),
            'observed_unique_body_scales':len({(r['body_width_scale'],r['body_height_scale']) for r in rows}),
            'observed_color_counts':dict(Counter(r['color'] for r in rows)),
            'observed_asset_counts':dict(Counter(r['human_asset'] for r in rows)),
            'observed_model_counts':dict(Counter(r['human_model_id'] for r in rows)),
            'external_animation_candidates':animation_candidates,
            'observed_animation_asset_counts':dict(Counter(r.get('animation_asset','embedded') for r in rows)),
            'observed_animation_pose_counts':dict(Counter(r.get('animation_name','embedded') for r in rows)),
            'model_run_qc':grouped_run_stats('human_model_id'),
            'animation_run_qc':grouped_run_stats(
                'animation_asset', lambda value:Path(value).stem if value else 'embedded'),
        },
        'environment_randomization':{
            'enabled':not args.fixed_domain,
            'light_intensity_range':list(args.light_intensity_range),
            'light_temperature_range_k':list(args.light_temperature_range_k),
            'light_rotation_range_deg':list(args.light_rotation_range_deg),
            'background_palettes':[p['name'] for p in background_palettes],
            'obstacle_count_range':list(args.obstacle_count_range),
            'obstacles_are_render_only':True,
            'obstacles_included_in_distance_gt':False,
            'observed_background_counts':dict(Counter(r['background_palette'] for r in rows)),
            'observed_unique_background_materials':len({(r['background_roughness'],r['background_metallic']) for r in rows}),
            'observed_obstacle_counts':dict(Counter(str(r['obstacle_count']) for r in rows)),
            'observed_obstacle_type_counts':dict(Counter(
                obstacle_type for r in rows for obstacle_type in r['obstacle_types'].split('|')
                if obstacle_type
            )),
            'minimum_robot_obstacle_clearance_m':min(
                (r['robot_obstacle_clearance_m'] for r in rows
                 if r['robot_obstacle_clearance_m'] is not None), default=None
            ),
            'minimum_human_obstacle_clearance_m':min(
                (r['human_obstacle_clearance_m'] for r in rows
                 if r.get('human_obstacle_clearance_m') is not None), default=None
            ),
            'human_obstacle_collision_count':sum(
                bool(r.get('human_obstacle_collision')) for r in rows
            ),
            'observed_unique_lighting':len({(r['light_intensity'],r['light_temperature_k'],r['light_rotation_deg']) for r in rows}),
        },
        'machine_tending':({
            'implemented':True,
            'target_large_scale_images':7000,
            'large_scale_generation_executed':False,
            'motion_implementation':'17-stage PINK differential-IK keyframes with vertical CNC jig approach',
            'cutting_simulated':False,
            'observed_task_stage_counts':dict(Counter(r.get('robot_task_stage') for r in rows)),
            'configured_task_stages':list(machine_stage_labels),
            'missing_task_stages':[
                label for label in machine_stage_labels
                if not any(r.get('robot_task_stage')==label for r in rows)
            ],
            'stage_coverage_complete':all(
                any(r.get('robot_task_stage_index')==index for r in rows)
                for index in range(17)
            ),
            'target_stage_attempt_counts':dict(Counter(
                str(r.get('target_process_stage_index')) for r in runs
                if r.get('target_process_stage_index') is not None
            )),
            'human_cnc_occlusion':{
                'verified_samples':sum(
                    r.get('cnc_human_occluded_fraction') is not None for r in rows
                ),
                'samples_with_cnc_occlusion':sum(
                    r.get('cnc_human_occlusion_present') is True for r in rows
                ),
                'maximum_fraction':max(
                    (r.get('cnc_human_occluded_fraction') for r in rows
                     if r.get('cnc_human_occluded_fraction') is not None),
                    default=None,
                ),
                'method':'same-pose Human mask difference with only CNC hidden',
            },
            'minimum_cnc_clearance_m':min(
                (r['cnc_robot_clearance_m'] for r in rows
                 if r.get('cnc_robot_clearance_m') is not None), default=None),
            'cnc_collision_count':sum(bool(r.get('cnc_robot_collision')) for r in rows),
            'efficiency_controls':{
                'human_position_resample_attempts':args.machine_human_position_resample_attempts,
                'camera_resample_attempts':args.machine_camera_resample_attempts,
                'cell_failure_streak_limit':args.machine_cell_failure_streak_limit,
                'cell_cooldown_runs':args.machine_cell_cooldown_runs,
                'obstacle_resample_attempts':args.machine_obstacle_resample_attempts,
                'reference_render_attempts':args.machine_reference_render_attempts,
                'semantic_repair_attempts':args.machine_semantic_repair_attempts,
                'supplement_mode':machine_supplement_mode,
                'cell_quota_manifest':(
                    str(Path(args.machine_cell_quota_manifest).resolve())
                    if machine_supplement_mode else None),
                'position_sampler_version':(
                    SUPPLEMENT_POSITION_SAMPLER_VERSION
                    if machine_supplement_mode else None),
                'qc_thresholds_unchanged':True,
            },
        } if args.expected_process=='machine_tending' else {'implemented':False}),
        'process_type':args.expected_process,
        'source_root':args.source_root,
        'notes':['Each run uses one human position/yaw/animation and one camera pose; multiple frames per run are correlated.',
                 'RGB and segmentation must share an actual RenderProduct ReferenceTime and simulationTime.',
                 'Visible Human/Robot masks must be subsets of isolated reference masks; reference-only pixels are valid occlusion.',
                 'Risk labels are dataset heuristics, not certified robot safety thresholds.',
                 'Scene reproduction is verified as a canonical configuration round trip; no .usd scene export.',
                 'GPU used memory is a device-level nvidia-smi measurement, not per-process allocation.'],
        'runs':runs}
    (root/'generation_stats.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    return report

for i in range(args.max_runs):
    current_counts=Counter(r['skin_label'] for r in rows)
    current_cell_counts=Counter(
        (int(r['robot_task_stage_index']),r['skin_label']) for r in rows
        if r.get('robot_task_stage_index') is not None
    )
    balanced_complete=(
        all(current_cell_counts[cell]>=quota
            for cell,quota in machine_cell_quotas.items())
        if machine_cell_quotas is not None
        else all(current_counts[label]>=risk_quotas[label] for label in risk_labels)
    )
    coverage_complete=all(current_counts[label]>=args.min_per_label for label in risk_labels)
    if len(rows)>=args.target_images and (balanced_complete if args.risk_sampling_mode=='balanced' else coverage_complete):
        break
    seed=args.seed_start+i
    rng=random.Random(seed)
    target_process_stage_index=None
    target_risk_label=None
    cell_selection_qc=None
    if machine_cell_quotas is not None:
        selected_cell,cell_selection_qc=select_cell(
            machine_cell_quotas,runs,rows,seed,
            args.machine_cell_failure_streak_limit,
            args.machine_cell_cooldown_runs,
        )
        if selected_cell is None:
            break
        target_process_stage_index,target_risk_label=selected_cell
    elif args.expected_process in ('pick_place','machine_tending','palletizing'):
        stage_count=(17 if args.expected_process=='machine_tending' else
                     10 if args.expected_process=='palletizing' else 8)
        accepted_stage_counts=Counter(
            r.get('robot_task_stage_index') for r in rows
            if isinstance(r.get('robot_task_stage_index'),int)
        )
        attempted_stage_counts=Counter(
            r.get('target_process_stage_index') for r in runs
            if isinstance(r.get('target_process_stage_index'),int)
        )
        minimum_accepted=min(accepted_stage_counts[index] for index in range(stage_count))
        stage_candidates=[index for index in range(stage_count)
                          if accepted_stage_counts[index]==minimum_accepted]
        minimum_attempted=min(attempted_stage_counts[index] for index in stage_candidates)
        stage_candidates=[index for index in stage_candidates
                          if attempted_stage_counts[index]==minimum_attempted]
        rng.shuffle(stage_candidates)
        target_process_stage_index=stage_candidates[0]
    # Stratified mode preserves coverage of validated near/far locations. Uniform
    # mode is available for larger runs once its QC pass rate is characterized.
    if target_risk_label is not None:
        position_source=(
            (supplement_position_candidates(target_process_stage_index,target_risk_label)
             if machine_supplement_mode else
             machine_position_candidates(target_process_stage_index,target_risk_label))
            if args.expected_process=='machine_tending'
            else risk_positions[target_risk_label]
        )
    elif args.risk_sampling_mode=='balanced':
        remaining={label:max(0,risk_quotas[label]-current_counts[label]) for label in risk_labels}
        # Largest proportional deficit first. Stable seeded tie-breaking avoids
        # always starting a pilot with the same class.
        candidates=[label for label in risk_labels if remaining[label]>0]
        tie_order=list(candidates); rng.shuffle(tie_order)
        target_risk_label=max(tie_order,key=lambda label:remaining[label]/max(1,risk_quotas[label]))
        position_source=risk_positions[target_risk_label]
    else:
        position_source=positions
    # Select the exact Human model/animation before position ranking so the
    # conservative reach margin reflects the pose family used by this run.
    appearance_rng=random.Random(seed ^ 0x41505052)
    if machine_supplement_mode:
        selected_human_model=select_supplement_model(
            human_models,runs,(target_process_stage_index,target_risk_label),seed,
            args.machine_supplement_model_failure_limit,
        )
    else:
        accepted_model_counts=Counter(r.get('human_model_id') for r in rows)
        attempted_model_counts=Counter(r.get('human_model_id') for r in runs)
        minimum_model_accepted=min(accepted_model_counts[model['id']] for model in human_models)
        model_candidates=[model for model in human_models
                          if accepted_model_counts[model['id']]==minimum_model_accepted]
        minimum_model_attempted=min(attempted_model_counts[model['id']] for model in model_candidates)
        model_candidates=[model for model in model_candidates
                          if attempted_model_counts[model['id']]==minimum_model_attempted]
        selected_human_model=appearance_rng.choice(model_candidates)
    selected_joint_map=dict(selected_human_model['joint_map'])
    if selected_human_model.get('joint_prefix'):
        selected_joint_map={canonical:selected_human_model['joint_prefix']+suffix
                            for canonical,suffix in mixamo_joint_suffixes.items()} | selected_joint_map
    animation_rng=random.Random(seed ^ 0x414E494D)
    animation_pool=animation_candidates
    if target_risk_label=='danger':
        reaching_names={'arm_stretching','button_pushing','pick_fruit','snatch'}
        reaching=[path for path in animation_candidates if Path(path).stem in reaching_names]
        if reaching:
            animation_pool=reaching
    selected_animation=(animation_rng.choice(animation_pool)
                        if animation_pool and selected_human_model.get('joint_prefix') else None)
    animation_phase=(round(animation_rng.uniform(*args.animation_phase_range),8)
                     if selected_animation else None)
    model_animation_range=selected_human_model.get('animation_time_range',args.human_animation_time_range)
    if len(model_animation_range)!=2 or model_animation_range[0]>model_animation_range[1]:
        P.error(f'Invalid animation_time_range for model {selected_human_model["id"]}')
    anim=(None if selected_animation else round(appearance_rng.uniform(*model_animation_range),4))
    body_width_scale=round(appearance_rng.uniform(*args.human_body_width_scale_range),6)
    body_height_scale=round(appearance_rng.uniform(*args.human_body_height_scale_range),6)
    color=appearance_rng.choice(args.human_color_variants)
    selected_macro_region=None
    def valid_worker_aisle(p):
        px,py=p
        return py<=-.65 or px<=-.35 or px>=1.35

    eligible_positions=[p for p in position_source
                        if args.human_x_range[0]<=p[0]<=args.human_x_range[1]
                        and args.human_y_range[0]<=p[1]<=args.human_y_range[1]
                        and valid_worker_aisle(p)]
    if args.human_position_mode=='stratified':
        if not eligible_positions:
            P.error('No stratified human anchors fall inside the requested ranges')
        if args.expected_process=='machine_tending':
            human_candidates=[]
            excluded_regions=(forced_region_exclusions(
                runs,(target_process_stage_index,target_risk_label),
                args.machine_supplement_region_failure_limit,
            ) if machine_supplement_mode else set())
            candidate_order=list(range(len(eligible_positions)))
            rng.shuffle(candidate_order)
            candidate_order=candidate_order[:min(
                len(candidate_order),args.machine_human_position_resample_attempts
            )]
            for candidate_attempt,candidate_index in enumerate(candidate_order):
                cbx,cby=eligible_positions[candidate_index]
                if position_macro_region((cbx,cby)) in excluded_regions:
                    continue
                cx=round(min(max(cbx+rng.uniform(-args.human_position_jitter_m,args.human_position_jitter_m),args.human_x_range[0]),args.human_x_range[1]),4)
                cy=round(min(max(cby+rng.uniform(-args.human_position_jitter_m,args.human_position_jitter_m),args.human_y_range[0]),args.human_y_range[1]),4)
                if valid_worker_aisle((cx,cy)):
                    # The persisted key and feedback lookup both use the same
                    # post-jitter position.
                    macro_region=position_macro_region((cx,cy))
                    prior_anchor_attempts=sum(
                        run.get('target_process_stage_index')==target_process_stage_index
                        and run.get('target_risk_label')==target_risk_label
                        and isinstance(run.get('x'),(int,float))
                        and isinstance(run.get('y'),(int,float))
                        and math.hypot(run['x']-cbx,run['y']-cby)<=.12
                        for run in runs
                    )
                    placement_collision_attempts=sum(
                        run.get('target_process_stage_index')==target_process_stage_index
                        and run.get('target_risk_label')==target_risk_label
                        and run.get('position_macro_region')==macro_region
                        and run.get('placement_preflight_rejected') is True
                        for run in runs
                    )
                    human_candidates.append((
                        candidate_score(
                            (cx,cy),target_process_stage_index,target_risk_label,
                            animation_asset=selected_animation,
                            body_width_scale=body_width_scale,
                            prior_attempts=prior_anchor_attempts,
                            empirical_offset=(empirical_offset_m(
                                runs,target_process_stage_index,target_risk_label,
                                (cx,cy),selected_animation,body_width_scale,
                            ) if machine_supplement_mode else 0.0),
                            placement_collision_attempts=(
                                placement_collision_attempts
                                if machine_supplement_mode and target_process_stage_index==3
                                else 0),
                        ),candidate_index,cx,cy,prior_anchor_attempts,macro_region,
                    ))
            # Never dead-end when a manifest has only one viable region.
            if not human_candidates and excluded_regions:
                excluded_regions=set()
                candidate_order=list(range(min(
                    len(eligible_positions),args.machine_human_position_resample_attempts
                )))
                for candidate_index in candidate_order:
                    cbx,cby=eligible_positions[candidate_index]
                    cx,cy=cbx,cby
                    macro_region=position_macro_region((cx,cy))
                    human_candidates.append((candidate_score(
                        (cx,cy),target_process_stage_index,target_risk_label,
                        selected_animation,body_width_scale,0,
                        empirical_offset_m(runs,target_process_stage_index,
                                           target_risk_label,(cx,cy))),
                        candidate_index,cx,cy,0,macro_region))
            if not human_candidates:
                P.error('Machine Tending bounded Human anchor resampling found no valid aisle position')
            _,anchor_index,x,y,selected_anchor_prior_attempts,selected_macro_region=min(
                human_candidates,key=lambda item:(item[0],item[4],item[1])
            )
            bx,by=eligible_positions[anchor_index]
        else:
            anchor_index=i%len(eligible_positions)
            bx,by=eligible_positions[anchor_index]
            x=round(min(max(bx+rng.uniform(-args.human_position_jitter_m,args.human_position_jitter_m),args.human_x_range[0]),args.human_x_range[1]),4)
            y=round(min(max(by+rng.uniform(-args.human_position_jitter_m,args.human_position_jitter_m),args.human_y_range[0]),args.human_y_range[1]),4)
        if not valid_worker_aisle((x,y)):
            if by<=-.65:
                y=-.65
            elif bx<=-.35:
                x=-.35
            else:
                x=1.35
        sampling_mode=('runner_target_risk_'+target_risk_label
                       if target_risk_label else 'runner_stratified')
    else:
        anchor_index=None
        selected_macro_region=None
        for _ in range(100):
            x=round(rng.uniform(*args.human_x_range),4)
            y=round(rng.uniform(*args.human_y_range),4)
            if valid_worker_aisle((x,y)):
                break
        else:
            P.error('Could not sample a worker position outside the workbench footprint')
        sampling_mode='runner_uniform'
    if y<=-.65:
        # Front-aisle placements use front/back-facing bands so animated legs
        # do not sweep through the workbench.
        yaw_bands=[]
        for center in (0.0,180.0,360.0):
            low=max(args.human_yaw_range_deg[0],center-25.0)
            high=min(args.human_yaw_range_deg[1],center+25.0)
            if low<=high:
                yaw_bands.append((low,high))
        if not yaw_bands:
            P.error('Human yaw range does not overlap front/back safe bands')
        yaw_band=rng.choice(yaw_bands)
        yaw=round(rng.uniform(*yaw_band),4)
    else:
        # Side-aisle/CNC-behind placements use side-facing bands, keeping the
        # body depth outside the equipment while preserving natural approach.
        yaw_bands=[]
        for center in (90.0,270.0):
            low=max(args.human_yaw_range_deg[0],center-25.0)
            high=min(args.human_yaw_range_deg[1],center+25.0)
            if low<=high:
                yaw_bands.append((low,high))
        if not yaw_bands:
            P.error('Human yaw range does not overlap side-aisle safe bands')
        yaw=round(rng.uniform(*rng.choice(yaw_bands)),4)
    domain_rng=random.Random(seed ^ 0x444F4D41)
    if args.fixed_domain:
        domain_randomization={
            'enabled':False,
            'lighting':{'intensity':1000.0,'color_temperature_k':6500.0,'rotation_deg':0.0,'color_rgb':[1.0,1.0,1.0]},
            'background':{'palette':'legacy','floor_color_rgb':[0.18,0.18,0.18],
                          'wall_color_rgb':[0.35,0.38,0.42],'workbench_color_rgb':[0.35,0.38,0.42],
                          'material_roughness':0.7,'material_metallic':0.05},
            'obstacles':[],
        }
    else:
        palette=domain_rng.choice(background_palettes)
        obstacle_count=domain_rng.randint(*args.obstacle_count_range)
        obstacles=[]
        for obstacle_index in range(obstacle_count):
            role=obstacle_index%3
            if role==0:
                # A floor material box is offset from the worker, but remains on
                # the camera-facing side to create plausible partial occlusion.
                kind='material_box'; placement_zone='worker_aisle_occluder'
                # Choose the side with more room so range clamping cannot move
                # the box back into the worker envelope.
                if args.expected_process=='machine_tending':
                    # Keep tall floor props outside the complete 17-stage
                    # supply->CNC->output swept workspace.  The worker still
                    # performs exact current-stage triangle-mesh clearance and
                    # can boundedly resample this pose if required.
                    px=domain_rng.choice((max(args.obstacle_x_range[0],-.72),
                                          min(args.obstacle_x_range[1],1.52)))
                    py=domain_rng.uniform(max(args.obstacle_y_range[0],-1.48),-1.18)
                    placement_zone='machine_peripheral_floor'
                else:
                    left_room=x-args.obstacle_x_range[0]
                    right_room=args.obstacle_x_range[1]-x
                    side=-1 if left_room>right_room else 1
                    px=min(max(x+side*domain_rng.uniform(.60,.82),args.obstacle_x_range[0]),args.obstacle_x_range[1])
                    py=min(max(y+domain_rng.uniform(.50,.70),args.obstacle_y_range[0]),-.65)
                position=[px,py,0.0]; obstacle_yaw=domain_rng.uniform(-12,12)
            elif role==1:
                # Low tabletop props stay in a far corner, outside the cube's
                # pick/drop corridor around x=.5, y=0..35.
                kind=domain_rng.choice(('parts_tray','parts_bin'))
                placement_zone='tabletop_safe_corner'
                safe_corner_x=(domain_rng.uniform(.96,1.08) if x<.65
                               else domain_rng.uniform(-.10,.02))
                position=[safe_corner_x,domain_rng.choice((-.38,.42)),.75]
                obstacle_yaw=domain_rng.uniform(-18,18)
            else:
                # A peripheral equipment frame can cross the sight line while
                # its posts remain outside the workbench footprint.
                kind='equipment_frame'; placement_zone='peripheral_equipment'
                px=domain_rng.choice((args.obstacle_x_range[0],args.obstacle_x_range[1]))
                position=[px,domain_rng.uniform(-1.15,.15),0.0]
                obstacle_yaw=domain_rng.uniform(-8,8)
            obstacles.append(build_industrial_obstacle(
                domain_rng, obstacle_index, kind, position, obstacle_yaw, placement_zone,
                args.obstacle_height_range_m,
            ))
        domain_randomization={
            'enabled':True,
            'lighting':{
                'intensity':round(domain_rng.uniform(*args.light_intensity_range),3),
                'color_temperature_k':round(domain_rng.uniform(*args.light_temperature_range_k),3),
                'rotation_deg':round(domain_rng.uniform(*args.light_rotation_range_deg),3),
                'color_rgb':[round(domain_rng.uniform(0.88,1.0),4) for _ in range(3)],
            },
            'background':{
                'palette':palette['name'],
                'floor_color_rgb':palette['floor'],
                'wall_color_rgb':palette['wall'],
                'workbench_color_rgb':palette['workbench'],
                'material_roughness':round(domain_rng.uniform(0.35,0.90),4),
                'material_metallic':round(domain_rng.uniform(0.0,0.25),4),
            },
            'obstacles':obstacles,
        }
    selected_camera=None
    if args.expected_process=='machine_tending' and not args.fixed_camera:
        camera_rng=random.Random(seed ^ 0x43414D45)
        for camera_attempt in range(args.machine_camera_resample_attempts):
            selected_camera=_machine_camera_candidate(camera_rng,(x,y))
            if selected_camera is not None:
                selected_camera['attempt']=camera_attempt+1
                selected_camera['max_attempts']=args.machine_camera_resample_attempts
                break
        if selected_camera is None:
            # Fail closed before starting Isaac Sim.  The next seed provides a
            # new Human/camera combination without relaxing the 16 px worker QC.
            print(f'[MT-CAMERA-PREFLIGHT][REJECT] seed={seed} attempts={args.machine_camera_resample_attempts}',flush=True)
            runs.append({
                'seed':seed,'x':x,'y':y,'yaw_deg':yaw,
                'target_process_stage_index':target_process_stage_index,
                'target_risk_label':target_risk_label,'accepted':0,'rejected':0,
                'cell_selection_qc':cell_selection_qc,
                'exit_code':None,'timed_out':False,'elapsed_seconds':0.0,
                'gpu_peak_used_mib':None,'log':None,
                'qc_failure_reasons':['machine_camera_preflight_failed'],
                'status':'placement_rejected_resampled',
            })
            save_reports()
            continue
    cmd=[args.python,str(worker),'--human-usd',selected_human_model['usd'],
         '--human-scale',str(selected_human_model['scale']),'--human-offset-z',str(selected_human_model['offset_z']),
         '--human-joint-map-json',json.dumps(selected_joint_map,separators=(',',':')),
         '--human-body-width-scale',str(body_width_scale),
         '--human-body-height-scale',str(body_height_scale),
         '--human-x',str(x),'--human-y',str(y),'--human-yaw-deg',str(yaw),
         '--human-x-range',*map(str,args.human_x_range),
         '--human-y-range',*map(str,args.human_y_range),
         '--human-yaw-range',*map(str,args.human_yaw_range_deg),
         '--human-position-sampling',sampling_mode,
         '--color-variant',color,'--seed',str(seed),
         '--domain-randomization-json',json.dumps(domain_randomization,separators=(',',':')),
         '--headless','--test','--device','cuda','--sample-every',str(args.sample_every),
         '--max-samples',str(args.images_per_run),
         '--machine-obstacle-resample-attempts',str(args.machine_obstacle_resample_attempts),
         '--machine-reference-render-attempts',str(args.machine_reference_render_attempts),
         '--machine-semantic-repair-attempts',str(args.machine_semantic_repair_attempts)]
    if args.expected_process=='machine_tending':
        cmd.extend(['--output-root',str(
            worker_source_root/f'v18_seed_{seed:06d}'
        )])
    if selected_animation:
        cmd.extend(['--animation-usd',selected_animation,'--animation-phase',str(animation_phase)])
    else:
        cmd.extend(['--animation-time',str(anim)])
    if anchor_index is not None:
        cmd.extend(['--human-anchor-index',str(anchor_index)])
    if target_process_stage_index is not None:
        capture_phase_flag={
            'pick_place':'--pick-place-capture-phase',
            'machine_tending':'--machine-capture-phase',
            'palletizing':'--palletizing-capture-phase',
        }[args.expected_process]
        cmd.extend([capture_phase_flag,str(target_process_stage_index)])
    if args.expected_process=='machine_tending' and target_risk_label is not None:
        cmd.extend(['--target-risk-label',target_risk_label])
    if not args.fixed_camera:
        camera_azimuth_range=(
            (selected_camera['azimuth_deg'],selected_camera['azimuth_deg'])
            if selected_camera else args.camera_azimuth_range_deg
        )
        camera_elevation_range=(
            (selected_camera['elevation_deg'],selected_camera['elevation_deg'])
            if selected_camera else args.camera_elevation_range_deg
        )
        camera_distance_range=(
            (selected_camera['distance_m'],selected_camera['distance_m'])
            if selected_camera else args.camera_distance_range_m
        )
        camera_target_x_range=(
            (selected_camera['target'][0],selected_camera['target'][0])
            if selected_camera else args.camera_target_x_range
        )
        camera_target_y_range=(
            (selected_camera['target'][1],selected_camera['target'][1])
            if selected_camera else args.camera_target_y_range
        )
        camera_target_z_range=(
            (selected_camera['target'][2],selected_camera['target'][2])
            if selected_camera else args.camera_target_z_range
        )
        cmd.extend([
            '--randomize-camera',
            '--camera-azimuth-range-deg',*map(str,camera_azimuth_range),
            '--camera-elevation-range-deg',*map(str,camera_elevation_range),
            '--camera-distance-range-m',*map(str,camera_distance_range),
            '--camera-target-x-range',*map(str,camera_target_x_range),
            '--camera-target-y-range',*map(str,camera_target_y_range),
            '--camera-target-z-range',*map(str,camera_target_z_range),
        ])
    print(f'[V19-RUN] {i+1}/{args.max_runs} seed={seed} target={target_risk_label or "any"} target_stage={target_process_stage_index if target_process_stage_index is not None else "any"} human_model={selected_human_model["id"]} animation={Path(selected_animation).stem if selected_animation else "embedded"} phase={animation_phase} x={x} y={y} yaw={yaw} anim_time={anim} body=({body_width_scale},{body_height_scale}) color={color} background={domain_randomization["background"]["palette"]} obstacles={len(domain_randomization["obstacles"])} saved={len(rows)}',flush=True)
    if args.dry_run:
        print(' '.join(cmd),flush=True)
        runs.append({
            'seed':seed,'target_process_stage_index':target_process_stage_index,
            'target_risk_label':target_risk_label,'accepted':0,'rejected':0,
            'status':'dry_run','qc_failure_reasons':[],
            'x':x,'y':y,'cell_selection_qc':cell_selection_qc,
            'human_model_id':selected_human_model['id'],
            'animation_asset':selected_animation,
            'body_width_scale':body_width_scale,
            'position_macro_region':selected_macro_region,
            'position_sampler_version':(
                SUPPLEMENT_POSITION_SAMPLER_VERSION if machine_supplement_mode else None),
        })
        continue
    log=root/'logs'/f'seed_{seed:06d}.log'
    t0=time.monotonic(); worker_started_wall=time.time(); peak=None; rc=None; timed_out=False
    with log.open('w',encoding='utf-8') as f:
        worker_env=os.environ.copy()
        project_python_path=str(Path.cwd().resolve())
        if worker_env.get('PYTHONPATH'):
            project_python_path+=os.pathsep+worker_env['PYTHONPATH']
        worker_env['PYTHONPATH']=project_python_path
        proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=worker_env)
        while proc.poll() is None:
            sample=gpu_used_mib()
            if sample is not None: peak=max(peak or 0,sample)
            if time.monotonic()-t0>args.timeout_sec:
                proc.kill(); timed_out=True; break
            time.sleep(args.gpu_poll_sec)
        rc=proc.wait()
    run={'seed':seed,'x':x,'y':y,'yaw_deg':yaw,'animation_time':anim,
         'animation_asset':selected_animation,'animation_phase':animation_phase,'color':color,
         'human_model_id':selected_human_model['id'],
         'target_process_stage_index':target_process_stage_index,
         'target_risk_label':target_risk_label,'target_label_mismatch':False,
         'cell_selection_qc':cell_selection_qc,
         'body_width_scale':body_width_scale,'body_height_scale':body_height_scale,
         'domain_randomization':domain_randomization,
         'human_position_sampling':sampling_mode,'human_anchor_index':anchor_index,
         'position_macro_region':selected_macro_region,
         'position_sampler_version':(
             SUPPLEMENT_POSITION_SAMPLER_VERSION if machine_supplement_mode else None),
         'exit_code':rc,'timed_out':timed_out,'elapsed_seconds':round(time.monotonic()-t0,2),
         'gpu_peak_used_mib':peak,'log':str(log),'accepted':0,'rejected':0,
         'camera_randomization':None,
         'machine_efficiency_controls':({
             'human_position_resample_attempts':args.machine_human_position_resample_attempts,
             'position_candidates_evaluated':len(human_candidates),
             'selected_anchor_prior_attempts':selected_anchor_prior_attempts,
             'camera_resample_attempts':args.machine_camera_resample_attempts,
             'selected_camera_preflight':selected_camera,
             'obstacle_resample_attempts':args.machine_obstacle_resample_attempts,
             'reference_render_attempts':args.machine_reference_render_attempts,
             'semantic_repair_attempts':args.machine_semantic_repair_attempts,
             'early_skinned_target_gate':True,
             'same_process_human_root_resampling':False,
         } if args.expected_process=='machine_tending' else None)}
    try:
        log_text=log.read_text(encoding='utf-8', errors='replace')
        gt_matches=re.findall(
            r'^\[V17-GT\].*?proxy_distance_m=([0-9.eE+-]+).*?'
            r'skinned_distance_m=([0-9.eE+-]+).*?absolute_error_cm=([0-9.eE+-]+)',
            log_text,re.MULTILINE,
        )
        if gt_matches:
            proxy_value,skin_value,error_value=gt_matches[-1]
            run['observed_proxy_distance_m']=float(proxy_value)
            run['observed_skinned_distance_m']=float(skin_value)
            run['observed_proxy_skinned_error_cm']=float(error_value)
        run['placement_preflight_rejected'] = (
            '[PLACEMENT-PREFLIGHT][REJECT-RESAMPLE]' in log_text
        )
        if '[MT-EARLY-TARGET-MISMATCH]' in log_text:
            run['target_label_mismatch']=True
            run['rejected']=1
            run.setdefault('qc_failure_reasons',[]).append(
                'target_risk_label_mismatch_early_skinned_audit'
            )
        preflight_matches=re.findall(r'^\[PLACEMENT-PREFLIGHT\] (\{.*\})$',log_text,re.MULTILINE)
        if preflight_matches:
            preflight_record=json.loads(preflight_matches[-1])
            for actor_pair in ('human_workbench','human_obstacle','human_cnc'):
                check=preflight_record.get(actor_pair,{})
                if check.get('collision') is True:
                    run.setdefault('qc_failure_reasons',[]).append(actor_pair+'_collision')
    except (OSError,ValueError,TypeError):
        run['placement_preflight_rejected'] = False
    src=Path(args.source_root)/f'v18_seed_{seed:06d}'
    diagnostic_metadata_files=[
        p for p in sorted((src/'metadata').glob('*.json'))
        if p.stat().st_mtime >= worker_started_wall-1.0
    ]
    if rc==0 and not diagnostic_metadata_files:
        emitted_paths=re.findall(
            r'^\[DATASET\] (?:RGB|JSON) directory: (.+)$',log_text,re.MULTILINE
        )
        wrong_paths=[path for path in emitted_paths
                     if not str(Path(path)).startswith(str(src))]
        if wrong_paths:
            run['status']='worker_output_path_mismatch'
            run.setdefault('qc_failure_reasons',[]).append(
                'worker_output_path_mismatch'
            )
            run['expected_worker_output_path']=str(src)
            run['observed_worker_output_paths']=wrong_paths
        elif emitted_paths:
            run['status']='worker_output_missing_at_expected_path'
            run.setdefault('qc_failure_reasons',[]).append(
                'worker_output_missing_at_expected_path'
            )
            run['expected_worker_output_path']=str(src)
    run.setdefault('qc_failure_reasons',[])
    for diagnostic_path in diagnostic_metadata_files:
        try:
            diagnostic=json.loads(diagnostic_path.read_text(encoding='utf-8'))
            run['qc_failure_reasons'].extend(
                diagnostic.get('v18_rgb_gt_qc',{}).get('failure_reasons',[])
            )
            if diagnostic.get('visibility',{}).get('qc_status') not in (
                None,'reference_render_unverified'
            ):
                run['qc_failure_reasons'].append(
                    'visibility_'+str(diagnostic['visibility']['qc_status'])
                )
        except (OSError,ValueError,TypeError):
            run['qc_failure_reasons'].append('diagnostic_metadata_unreadable')
    run['qc_failure_reasons']=list(dict.fromkeys(run['qc_failure_reasons']))
    metadata_files=(diagnostic_metadata_files if rc==0 else [])
    for meta in metadata_files:
        if meta.stat().st_mtime < worker_started_wall-1.0:
            print(f'[V19-REJECT] seed={seed} stale_metadata={meta}',flush=True)
            run['rejected']+=1
            continue
        name=None; dst_meta=None; dst_rgb=None; dst_overlay=None; dst_masks={}; created_files=[]
        try:
            d=json.loads(meta.read_text(encoding='utf-8'))
            if d.get('process_type', d.get('process')) != args.expected_process:
                raise ValueError(
                    f"Unexpected process type: {d.get('process_type', d.get('process'))} "
                    f"!= {args.expected_process}"
                )
            human=d.get('human',{})
            human_randomization=human.get('randomization',{})
            sampled_xy=human_randomization.get('sampled_world_xy_m')
            sampled_yaw=human_randomization.get('sampled_yaw_deg')
            selected_human_asset=human.get('visual_model_usd')
            material_randomization=human.get('material_randomization',{})
            workbench_clearance=human.get('workbench_clearance_qc',{})
            placement_preflight=human.get('placement_preflight_qc',{})
            appearance_qc=(
                selected_human_asset in human_asset_candidates
                and human.get('color_variant')==color
                and ((selected_animation is not None
                      and human.get('animation_asset')==selected_animation
                      and human.get('animation_retargeted') is True
                      and math.isclose(float(human.get('animation_phase')),animation_phase,abs_tol=1e-8))
                     or (selected_animation is None
                         and math.isclose(float(human.get('animation_time_code')),anim,abs_tol=1e-8)))
                and math.isclose(float(human.get('body_width_scale')),body_width_scale,abs_tol=1e-8)
                and math.isclose(float(human.get('body_height_scale')),body_height_scale,abs_tol=1e-8)
                and selected_human_asset==selected_human_model['usd']
                and isinstance(human.get('visual_model_scale_xyz'),list)
                and len(human['visual_model_scale_xyz'])==3
                and all(math.isfinite(float(value)) for value in human['visual_model_scale_xyz'])
                and material_randomization.get('applied_mesh_count',0)>0
                and material_randomization.get('variant')==color
                and human.get('animation_pose_qc',{}).get('status')=='pass'
                and math.isfinite(float(human.get('animation_ground_correction_m',0.0)))
            )
            human_qc=(
                human_randomization.get('enabled') is True
                and human_randomization.get('sampling_mode')==sampling_mode
                and human_randomization.get('anchor_index')==anchor_index
                and isinstance(sampled_xy,list) and len(sampled_xy)==2
                and all(math.isfinite(float(value)) for value in sampled_xy)
                and sampled_yaw is not None and math.isfinite(float(sampled_yaw))
                and math.isclose(float(sampled_xy[0]),x,abs_tol=1e-8)
                and math.isclose(float(sampled_xy[1]),y,abs_tol=1e-8)
                and math.isclose(float(sampled_yaw),yaw,abs_tol=1e-8)
                and human.get('world_xy_m')==sampled_xy
                and math.isclose(float(human.get('visual_model_yaw_deg')),yaw,abs_tol=1e-8)
                and valid_worker_aisle((float(sampled_xy[0]),float(sampled_xy[1])))
                and workbench_clearance.get('status')=='pass'
                and workbench_clearance.get('collision') is False
                and float(workbench_clearance.get('distance_m'))>1e-6
                and placement_preflight.get('status')=='pass'
                and placement_preflight.get('stage')=='post_animation_pose_before_robot_motion'
                and placement_preflight.get('human_workbench',{}).get('status')=='pass'
                and placement_preflight.get('human_workbench',{}).get('collision') is False
                and (
                    (not domain_randomization['obstacles']
                     and placement_preflight.get('human_obstacle',{}).get('status')=='not_applicable')
                    or (bool(domain_randomization['obstacles'])
                        and placement_preflight.get('human_obstacle',{}).get('status')=='pass'
                        and placement_preflight.get('human_obstacle',{}).get('collision') is False)
                )
            )
            camera_randomization=d.get('camera',{}).get('randomization',{})
            camera_vectors=(camera_randomization.get('eye_world_m'),
                            camera_randomization.get('target_world_m'))
            camera_values=(camera_randomization.get('azimuth_deg'),
                           camera_randomization.get('elevation_deg'),
                           camera_randomization.get('distance_m'))
            camera_qc=(
                camera_randomization.get('enabled') is (not args.fixed_camera)
                and camera_randomization.get('sampling_scope')=='one_pose_per_run'
                and all(isinstance(v,list) and len(v)==3
                        and all(math.isfinite(float(x)) for x in v)
                        for v in camera_vectors)
                and (args.fixed_camera or all(
                    value is not None and math.isfinite(float(value))
                    for value in camera_values
                ))
            )
            a=d.get('v17_skinned_surface_audit',{})
            q=d.get('v18_rgb_gt_qc',{})
            distance_metadata=d.get('distance',{})
            independent_gt_audit=d.get('gt_independent_audit',{})
            payload_metadata=d.get('payload',{})
            domain_metadata=d.get('domain_randomization',{})
            obstacle_clearance=domain_metadata.get('obstacle_robot_clearance_qc',{})
            human_obstacle_clearance=domain_metadata.get('obstacle_human_clearance_qc',{})
            effective_obstacles=domain_metadata.get('obstacles',[])
            def obstacle_identity(items):
                return [
                    {key:value for key,value in item.items()
                     if key not in ('position_m','machine_resample_attempt')}
                    for item in items
                ]
            obstacle_config_qc=(
                effective_obstacles==domain_randomization['obstacles']
                or (
                    args.expected_process=='machine_tending'
                    and obstacle_identity(effective_obstacles)
                        ==obstacle_identity(domain_randomization['obstacles'])
                    and all(
                        isinstance(item.get('position_m'),list)
                        and len(item['position_m'])==3
                        and all(math.isfinite(float(value)) for value in item['position_m'])
                        for item in effective_obstacles
                    )
                )
            )
            expected_obstacle_paths=[f"/World/Obstacles/{item['name']}"
                                     for item in effective_obstacles]
            obstacles_present=bool(expected_obstacle_paths)
            domain_qc=(
                domain_metadata.get('enabled') is (not args.fixed_domain)
                and domain_metadata.get('lighting')==domain_randomization['lighting']
                and domain_metadata.get('background')==domain_randomization['background']
                and obstacle_config_qc
                and all(item.get('physics_collision') is False
                        and item.get('included_in_distance_gt') is False
                        for item in effective_obstacles)
                and distance_metadata.get('render_obstacles_included_in_distance_gt') is False
                and distance_metadata.get('render_obstacle_paths_excluded_from_gt')==expected_obstacle_paths
                and distance_metadata.get('ground_truth_actor_scope')==(
                    ['robot','attached_payload','human']
                    if d.get('payload',{}).get('payload_attached') is True
                    else ['robot','human']
                )
                and (
                    ((args.fixed_domain or not obstacles_present)
                     and obstacle_clearance.get('status')=='not_applicable'
                     and human_obstacle_clearance.get('status')=='not_applicable')
                    or (not args.fixed_domain and obstacles_present
                        and obstacle_clearance.get('status')=='pass'
                        and obstacle_clearance.get('collision') is False
                        and float(obstacle_clearance.get('distance_m'))>=0.02
                        and human_obstacle_clearance.get('status')=='pass'
                        and human_obstacle_clearance.get('collision') is False
                        and float(human_obstacle_clearance.get('distance_m'))>1e-6)
                )
            )
            machine_metadata=d.get('machine_tending',{})
            pick_place_metadata=d.get('pick_place',{})
            palletizing_metadata=d.get('palletizing',{})
            reproduction=d.get('reproduction',{})
            reproduction_verification=reproduction.get('verification',{})
            reproduction_qc=(
                reproduction.get('schema_version')=='scene_replay_v1'
                and isinstance(reproduction.get('config'),dict)
                and reproduction.get('config',{}).get('seed')==seed
                and reproduction.get('config',{}).get('process_type')==args.expected_process
                and reproduction_verification.get('status')=='pass'
                and reproduction.get('canonical_sha256')==reproduction_verification.get('round_trip_sha256')
                and reproduction.get('config',{}).get('human_usd')==selected_human_asset
                and reproduction.get('config',{}).get('human_position_world_m')==[x,y]
                and math.isclose(float(reproduction.get('config',{}).get('human_yaw_deg')),yaw,abs_tol=1e-8)
                and reproduction.get('config',{}).get('animation_asset')==human.get('animation_asset')
                and reproduction.get('config',{}).get('animation_phase')==human.get('animation_phase')
                and reproduction.get('config',{}).get('camera')==d.get('camera')
                and reproduction.get('config',{}).get('lighting')==domain_randomization['lighting']
                and reproduction.get('config',{}).get('background')==domain_randomization['background']
                and reproduction.get('config',{}).get('obstacles')==effective_obstacles
            )
            cnc_clearance=domain_metadata.get('cnc_robot_clearance_qc',{})
            process_qc=(
                (args.expected_process=='pick_place'
                 and d.get('process_type')=='pick_place'
                 and isinstance(d.get('process_stage'),str)
                 and d.get('process_stage') not in ('','unknown')
                 and pick_place_metadata.get('robot_task_stage')==d.get('process_stage')
                 and pick_place_metadata.get('robot_task_stage_index')==target_process_stage_index)
                or (
                    d.get('process_type')=='machine_tending'
                    and machine_metadata.get('equipment_type')=='cnc_machine_primitive_cell'
                    and machine_metadata.get('stage_implementation')=='pink_differential_ik_keyframe'
                    and machine_metadata.get('cutting_process_implemented') is False
                    and cnc_clearance.get('status')=='pass'
                    and cnc_clearance.get('collision') is False
                    and float(cnc_clearance.get('distance_m'))>=0.02
                    and machine_metadata.get('robot_task_stage_index')==target_process_stage_index
                    and machine_metadata.get('proxy_refresh_qc',{}).get('status')=='pass'
                    and machine_metadata.get('obstacle_semantic_qc',{}).get('status') in ('pass','not_applicable')
                )
                or (
                    d.get('process_type')=='palletizing'
                    and palletizing_metadata.get('gripper_type')=='SurfaceGripper'
                    and palletizing_metadata.get('stage_implementation')=='pink_differential_ik_keyframe'
                    and palletizing_metadata.get('robot_task_stage_index')==target_process_stage_index
                    and palletizing_metadata.get('tcp_offset_source')=='official_ur10_controller_to_grasp_config'
                    and isinstance(palletizing_metadata.get('tcp_offset_ee_link_m'),list)
                    and len(palletizing_metadata.get('tcp_offset_ee_link_m'))==3
                )
            )
            err=float(a['absolute_error_cm'])
            skin=float(a['skinned_distance_m'])
            label=a.get('skinned_proximity_label')
            expected='danger' if skin<.5 else 'caution' if skin<1 else 'safe'
            skinned_boundary_margin=(
                .5-skin if skin<.5 else min(skin-.5,1.0-skin) if skin<1.0 else skin-1.0
            )
            proxy_boundary_margin=distance_metadata.get('proxy_boundary_margin_m')
            if proxy_boundary_margin is None:
                proxy_boundary_margin=distance_metadata.get('boundary_margin_m')
            robot_distance=distance_metadata.get('distance_robot_only_m')
            payload_distance=distance_metadata.get('distance_payload_m')
            proxy_distance=distance_metadata.get('distance_min_m')
            payload_attached=payload_metadata.get('payload_attached') is True
            expected_proxy_distance=(
                min(float(robot_distance),float(payload_distance))
                if payload_attached and robot_distance is not None and payload_distance is not None
                else float(robot_distance)
                if not payload_attached and robot_distance is not None and payload_distance is None
                else None
            )
            gt_integrity_qc=(
                independent_gt_audit.get('status')=='pass'
                and a.get('skinned_collision') is False
                and distance_metadata.get('collision') is False
                and expected_proxy_distance is not None
                and proxy_distance is not None
                and math.isclose(float(proxy_distance),expected_proxy_distance,abs_tol=1e-9)
            )
            rgb=src/'rgb'/(meta.stem+'.png')
            if not rgb.is_file():
                candidate=Path(d.get('image_path',''))
                if candidate.is_file(): rgb=candidate
            from PIL import Image
            with Image.open(rgb) as im:
                rgb_ok=im.size==tuple(d['camera']['resolution'])
            geometric_qc_pass=(
                q.get('geometric_framing_status')=='pass'
                or q.get('status')=='pass'  # Backward compatibility with older raw runs.
            )
            valid=(a.get('status')=='measured' and math.isfinite(err) and math.isfinite(skin)
                   and err<=args.max_error_cm and label==expected
                   and bool(a.get('label_agreement')) and geometric_qc_pass
                   and q.get('status')=='pass'
                   and q.get('rendered_pixel_alignment_verified') is True
                   and q.get('rgb_sensor_frame_timestamp_verified') is True
                   and d.get('rendered_pixel_alignment_qc',{}).get('status')=='pass'
                   and d.get('rgb_seg_sync_qc',{}).get('status')=='pass' and rgb_ok
                   and camera_qc and human_qc and appearance_qc and domain_qc
                   and process_qc and reproduction_qc
                   and q.get('frame_index')==d.get('frame_index')
                   and abs(float(d['sim_time_s'])-float(d['frame_index'])/60)<1e-8
                   and gt_integrity_qc)
            if not valid:
                run['rejected']+=1
                if err>args.max_error_cm:
                    run['qc_failure_reasons'].append('proxy_skinned_error_over_5cm')
                if d.get('rendered_pixel_alignment_qc',{}).get('status')!='pass':
                    run['qc_failure_reasons'].append('rendered_pixel_alignment_failed')
                if d.get('rgb_seg_sync_qc',{}).get('status')!='pass':
                    run['qc_failure_reasons'].append('rgb_sensor_sync_failed')
                if not process_qc:
                    run['qc_failure_reasons'].append('process_stage_or_equipment_qc_failed')
                if not human_qc:
                    run['qc_failure_reasons'].append('human_placement_qc_failed')
                if not domain_qc:
                    run['qc_failure_reasons'].append('domain_collision_qc_failed')
                if not gt_integrity_qc:
                    run['qc_failure_reasons'].append('distance_gt_integrity_failed')
                print(f'[V19-REJECT] seed={seed} frame={d.get("frame_index")} qc_failed',flush=True)
                continue
            if target_risk_label is not None and label!=target_risk_label:
                run['target_label_mismatch']=True
                run['rejected']+=1
                run['qc_failure_reasons'].append('target_risk_label_mismatch')
                print(f'[V19-REJECT] seed={seed} frame={d.get("frame_index")} target={target_risk_label} measured={label} distance={skin:.4f}m',flush=True)
                continue
            if target_risk_label is not None:
                if machine_cell_quotas is not None:
                    cell=(target_process_stage_index,target_risk_label)
                    accepted_in_cell=sum(
                        r.get('robot_task_stage_index')==target_process_stage_index
                        and r.get('skin_label')==target_risk_label for r in rows
                    )
                    if accepted_in_cell>=machine_cell_quotas[cell]:
                        break
                elif Counter(r['skin_label'] for r in rows)[target_risk_label]>=risk_quotas[target_risk_label]:
                    break
            # V46: Require all visible/reference masks and valid visibility QC.
            visibility=d.get('visibility',{})
            required_masks={
                'human':src/'masks'/'human'/(meta.stem+'.png'),
                'robot':src/'masks'/'robot'/(meta.stem+'.png'),
                'workbench':src/'masks'/'workbench'/(meta.stem+'.png'),
                'occluder_cube':src/'masks'/'occluder_cube'/(meta.stem+'.png'),
                'obstacle':src/'masks'/'obstacle'/(meta.stem+'.png'),
                'reference/human':src/'masks'/'reference'/'human'/(meta.stem+'.png'),
                'reference/robot':src/'masks'/'reference'/'robot'/(meta.stem+'.png'),
            }
            if args.expected_process=='machine_tending':
                required_masks['payload']=src/'masks'/'occluder_cube'/(meta.stem+'.png')
            for obstacle in domain_randomization['obstacles']:
                required_masks[f"obstacles/{obstacle['name']}"]=(
                    src/'masks'/'obstacles'/obstacle['name']/(meta.stem+'.png')
                )
            mask_arrays={}
            for kind,mask_path in required_masks.items():
                if not mask_path.is_file():
                    raise ValueError(f'Missing required mask: {mask_path}')
                with Image.open(mask_path) as mask_image:
                    if mask_image.size!=tuple(d['camera']['resolution']):
                        raise ValueError(f'Mask dimensions mismatch: {mask_path}')
                    arr=np.asarray(mask_image.convert('L'))
                    if not np.isin(arr,[0,255]).all():
                        raise ValueError(f'Nonbinary mask: {mask_path}')
                    mask_arrays[kind]=arr>0
            if (visibility.get('pose_stable') is not True
                or visibility.get('scene_restore_verified') is not True
                or visibility.get('visibility_state_restore_verified') is not True
                or visibility.get('reference_capture_retry_qc',{}).get('passed') is not True
                or visibility.get('human_render_condition_passed') is not True
                or visibility.get('robot_render_condition_passed') is not True
                or visibility.get('qc_status')!='reference_render_unverified'):
                raise ValueError(f'Visibility QC not acceptable: {visibility.get("qc_status")}')
            for actor in ('human','robot'):
                visible_count=int(mask_arrays[actor].sum())
                reference_count=int(mask_arrays['reference/'+actor].sum())
                if reference_count==0 or visible_count>reference_count:
                    raise ValueError(f'Invalid mask counts for {actor}')
                measured=visible_count/reference_count
                reported=visibility.get(actor+'_visible_fraction')
                if reported is None or not math.isfinite(float(reported)) or abs(float(reported)-measured)>1e-8:
                    raise ValueError(f'Visibility fraction mismatch for {actor}')
            if len(rows)>=args.target_images:
                break
            name=f'v19_s{seed:06d}_f{int(d["frame_index"]):06d}'
            # The worker writes run-local identifiers (for example
            # pp_pp_episode_001_f000120).  They are not globally unique because
            # every seed is generated in an isolated worker process.  Promote
            # the runner's seed-qualified identifier to the canonical top-level
            # ID while retaining the worker values for traceability.
            source_sample_id=d.get('sample_id')
            source_image_id=d.get('image_id')
            source_scene_id=d.get('scene_id')
            source_episode_id=d.get('episode_id')
            # Scene: one fully instantiated simulation configuration/run.
            # Episode: the temporal trajectory within that scene/run.
            # Scene family: structural factors that can create near-duplicate
            # views. Camera, lighting, positions, and seed are intentionally
            # excluded so variants of the same structure cannot cross splits.
            stage_index=int(d.get('process_stage_index'))
            animation_family=human.get('animation_name') or 'embedded'
            family_key='|'.join((
                args.expected_process, 'layout_a_v1', f'stage_{stage_index:02d}',
                selected_human_model['id'], animation_family,
            ))
            family_digest=hashlib.sha256(family_key.encode('utf-8')).hexdigest()[:12]
            scene_family_id=f'{args.expected_process}_family_{family_digest}'
            split_bucket=int(hashlib.sha256(scene_family_id.encode('utf-8')).hexdigest(),16)%10
            split='val' if split_bucket==8 else 'test' if split_bucket==9 else 'train'
            scene_id=f'{args.expected_process}_s{seed:06d}_p{stage_index:02d}'
            episode_id=f'{args.expected_process}_s{seed:06d}_episode_001'
            dst_rgb=root/'images'/(name+'.png')
            dst_meta=root/'metadata'/(name+'.json')
            if dst_meta.exists() or dst_rgb.exists():
                run['rejected']+=1
                print(f'[V19-REJECT] duplicate {name}',flush=True)
                continue
            # Copy masks before committing metadata/CSV; preserve the source hierarchy.
            dst_masks={}
            for kind,source_mask in required_masks.items():
                target_mask=root/'masks'/kind/(name+'.png')
                target_mask.parent.mkdir(parents=True,exist_ok=True)
                if target_mask.exists():
                    raise ValueError(f'Duplicate mask target: {target_mask}')
                dst_masks[kind]=target_mask
            for kind,source_mask in required_masks.items():
                shutil.copy2(source_mask,dst_masks[kind])
                created_files.append(dst_masks[kind])
            shutil.copy2(rgb,dst_rgb)
            created_files.append(dst_rgb)
            for actor in ('human','robot','workbench','occluder_cube','obstacle'):
                visibility[actor+'_mask_path']=str(dst_masks[actor])
            if args.expected_process=='machine_tending':
                visibility['payload_mask_path']=str(dst_masks['payload'])
            for actor in ('human','robot'):
                visibility[actor+'_reference_mask_path']=str(dst_masks['reference/'+actor])
            visibility['obstacle_instance_mask_paths']={
                obstacle['name']:str(dst_masks[f"obstacles/{obstacle['name']}"])
                for obstacle in domain_randomization['obstacles']
            }
            for obstacle in domain_metadata.get('obstacles',[]):
                obstacle['mask_path']=visibility['obstacle_instance_mask_paths'][obstacle['name']]
            overlay=Path(q.get('review_overlay_path') or '')
            dst_overlay=None
            if overlay.is_file():
                dst_overlay=root/'overlays'/(name+'.png')
                shutil.copy2(overlay,dst_overlay)
                created_files.append(dst_overlay)
            d['v19_dataset']={'sample_id':name,'source_seed':seed,'human_yaw_deg_requested':yaw,
                              'source_sample_id':source_sample_id,
                              'source_image_id':source_image_id,
                              'source_scene_id':source_scene_id,
                              'source_episode_id':source_episode_id,
                              'scene_definition':'one fully instantiated seed/configuration run',
                              'episode_definition':'one temporal robot trajectory within a scene',
                              'scene_family_definition':(
                                  'process+layout+robot_stage+human_model+animation; '
                                  'seed/camera/lighting/positions excluded'
                              ),
                              'scene_family_key':family_key,
                              'scene_family_id':scene_family_id,
                              'split':split,
                              'human_model_id':selected_human_model['id'],
                              'target_risk_label':target_risk_label,
                              'human_position_sampling':sampling_mode,
                              'human_anchor_index':anchor_index,
                              'position_macro_region':selected_macro_region,
                              'position_sampler_version':(
                                  SUPPLEMENT_POSITION_SAMPLER_VERSION
                                  if machine_supplement_mode else None),
                              'machine_cell_quota_manifest':(
                                  str(Path(args.machine_cell_quota_manifest).resolve())
                                  if machine_supplement_mode else None),
                              'human_animation_time_requested':anim,
                              'human_animation_asset_requested':selected_animation,
                              'human_animation_phase_requested':animation_phase,
                              'human_body_width_scale_requested':body_width_scale,
                              'human_body_height_scale_requested':body_height_scale,
                              'source_metadata':str(meta),'rgb_path':str(dst_rgb),
                              'overlay_path':str(dst_overlay) if dst_overlay else None,
                              'mask_paths':{kind:str(path) for kind,path in dst_masks.items()},
                              'qc_status':'PASS',
                              'geometric_qc_passed':bool(geometric_qc_pass),
                              'rendered_pixel_alignment_verified':q.get('rendered_pixel_alignment_verified'),
                              'rgb_sensor_frame_timestamp_verified':q.get('rgb_sensor_frame_timestamp_verified')}
            d['v19_dataset']['training_eligible']=True
            d['v19_dataset']['skinned_boundary_margin_m']=skinned_boundary_margin
            d['v19_dataset']['proxy_boundary_margin_m']=proxy_boundary_margin
            d['sample_id']=name
            d['image_id']=name
            d['scene_id']=scene_id
            d['scene_family_id']=scene_family_id
            d['episode_id']=episode_id
            d['split']=split
            d['image_path']=str(dst_rgb)
            dst_meta.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf-8')
            run['camera_randomization']=camera_randomization
            run['human_asset']=selected_human_asset
            rows.append({'sample_id':name,'seed':seed,'frame_index':d['frame_index'],
                         'scene_id':scene_id,'scene_family_id':scene_family_id,
                         'episode_id':episode_id,'split':split,
                         'target_risk_label':target_risk_label,
                         'sim_time_s':d['sim_time_s'],'human_x':x,'human_y':y,'human_yaw_deg':yaw,
                         'animation_time':human.get('animation_time_code'),
                         'animation_asset':human.get('animation_asset') or 'embedded',
                         'animation_name':human.get('animation_name') or 'embedded',
                         'animation_phase':human.get('animation_phase'),
                         'animation_retargeted':human.get('animation_retargeted'),
                         'animation_ground_correction_m':human.get('animation_ground_correction_m'),
                         'human_material_mode':material_randomization.get('mode'),
                         'color':color,'human_asset':selected_human_asset,
                         'human_model_id':selected_human_model['id'],
                         'body_width_scale':body_width_scale,'body_height_scale':body_height_scale,
                         'light_intensity':domain_randomization['lighting']['intensity'],
                         'light_temperature_k':domain_randomization['lighting']['color_temperature_k'],
                         'light_rotation_deg':domain_randomization['lighting']['rotation_deg'],
                         'background_palette':domain_randomization['background']['palette'],
                         'background_roughness':domain_randomization['background']['material_roughness'],
                         'background_metallic':domain_randomization['background']['material_metallic'],
                         'obstacle_count':len(domain_randomization['obstacles']),
                         'obstacle_types':'|'.join(item['type'] for item in domain_randomization['obstacles']),
                         'obstacles_included_in_distance_gt':False,
                         'robot_obstacle_clearance_m':obstacle_clearance.get('distance_m'),
                         'robot_obstacle_collision':obstacle_clearance.get('collision'),
                         'human_obstacle_clearance_m':human_obstacle_clearance.get('distance_m'),
                         'human_obstacle_collision':human_obstacle_clearance.get('collision'),
                         'human_obstacle_part':human_obstacle_clearance.get('human_part'),
                         'human_obstacle_mesh':human_obstacle_clearance.get('obstacle_mesh'),
                         'placement_preflight_status':placement_preflight.get('status'),
                         'process_type':args.expected_process,
                         'robot_task_stage':(
                             machine_metadata.get('robot_task_stage')
                             if args.expected_process=='machine_tending'
                             else palletizing_metadata.get('robot_task_stage')
                             if args.expected_process=='palletizing'
                             else pick_place_metadata.get('robot_task_stage')
                         ),
                         'robot_task_stage_index':(
                             machine_metadata.get('robot_task_stage_index')
                             if args.expected_process=='machine_tending'
                             else palletizing_metadata.get('robot_task_stage_index')
                             if args.expected_process=='palletizing'
                             else pick_place_metadata.get('robot_task_stage_index')
                         ),
                         'cnc_human_occluded_fraction':visibility.get(
                             'cnc_human_occlusion_qc',{}
                         ).get('human_cnc_occluded_fraction'),
                         'cnc_human_occlusion_present':visibility.get(
                             'cnc_human_occlusion_qc',{}
                         ).get('cnc_occlusion_present'),
                         'cnc_door_state':machine_metadata.get('door',{}).get('state'),
                         'cnc_door_open_fraction':machine_metadata.get('door',{}).get('open_fraction'),
                         'cnc_robot_clearance_m':cnc_clearance.get('distance_m'),
                         'cnc_robot_collision':cnc_clearance.get('collision'),
                         'human_visible_fraction':visibility.get('human_visible_fraction'),
                         'robot_visible_fraction':visibility.get('robot_visible_fraction'),
                         'human_occluded_fraction':1.0-float(visibility['human_visible_fraction']),
                         'robot_occluded_fraction':1.0-float(visibility['robot_visible_fraction']),
                         'qc_review_status':q.get('status'),
                         'geometric_framing_status':q.get('geometric_framing_status','pass'),
                         'rendered_pixel_alignment_verified':q.get('rendered_pixel_alignment_verified'),
                         'rgb_sensor_frame_timestamp_verified':q.get('rgb_sensor_frame_timestamp_verified'),
                         'skin_label':label,
                         'skinned_distance_m':skin,'proxy_distance_m':a.get('proxy_distance_m'),
                         'boundary_margin_m':skinned_boundary_margin,
                         'proxy_boundary_margin_m':proxy_boundary_margin,
                         'boundary_margin_source':'skinned_mesh_distance',
                         'training_eligible':True,
                         'error_cm':err,'image_path':str(dst_rgb),'metadata_path':str(dst_meta),
                         'overlay_path':str(dst_overlay) if dst_overlay else '',
                         'camera_randomized':camera_randomization.get('enabled'),
                         'camera_eye_x':(camera_randomization.get('eye_world_m') or [None]*3)[0],
                         'camera_eye_y':(camera_randomization.get('eye_world_m') or [None]*3)[1],
                         'camera_eye_z':(camera_randomization.get('eye_world_m') or [None]*3)[2],
                         'camera_target_x':(camera_randomization.get('target_world_m') or [None]*3)[0],
                         'camera_target_y':(camera_randomization.get('target_world_m') or [None]*3)[1],
                         'camera_target_z':(camera_randomization.get('target_world_m') or [None]*3)[2],
                         'camera_azimuth_deg':camera_randomization.get('azimuth_deg'),
                         'camera_elevation_deg':camera_randomization.get('elevation_deg'),
                         'camera_distance_m':camera_randomization.get('distance_m'),
                         **{('mask_'+kind.replace('/','_')+'_path'):str(path) for kind,path in dst_masks.items()}})
            run['accepted']+=1
        except Exception as exc:
            # Remove partial files of the current candidate, never an accepted sample.
            if name is not None and dst_meta is not None and not dst_meta.is_file():
                for partial in created_files:
                    if partial.is_file():
                        partial.unlink()
            run['rejected']+=1
            print(f'[V19-REJECT] seed={seed} file={meta.name} error={type(exc).__name__}: {exc}',flush=True)
    run['status']=(
        'timeout' if timed_out
        else 'worker_output_path_mismatch' if run.get('status')=='worker_output_path_mismatch'
        else 'worker_output_missing_at_expected_path' if run.get('status')=='worker_output_missing_at_expected_path'
        else 'early_target_mismatch' if run.get('target_label_mismatch') and rc!=0
        else 'worker_failed' if rc!=0
        else 'ok' if run['accepted']
        else 'placement_rejected_resampled' if run.get('placement_preflight_rejected')
        else 'no_accepted_samples'
    )
    runs.append(run)
    report=save_reports()
    print(f'[V19-RESULT] seed={seed} accepted={run["accepted"]} rejected={run["rejected"]} total={len(rows)} status={run["status"]}',flush=True)

if args.dry_run:
    save_reports()
    sys.exit(0)
report=save_reports()
print('[V19-SUMMARY]',json.dumps({k:report[k] for k in ('status','requested_images','accepted_images','label_counts','distance_error_cm','elapsed_seconds','accepted_images_per_minute','gpu_peak_used_mib')},ensure_ascii=False),flush=True)
print('[V19-FILES]',root/'dataset.csv',root/'generation_stats.json',flush=True)
sys.exit(0 if report['status'] in ('COMPLETE_PILOT','COMPLETE_PILOT_REVIEW_REQUIRED') else 2)
