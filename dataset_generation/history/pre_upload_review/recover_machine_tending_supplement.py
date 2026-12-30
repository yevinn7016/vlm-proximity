#!/usr/bin/env python3
"""Recover QC-passing Machine Tending samples missed by a runner path error."""
from __future__ import annotations

import argparse, csv, hashlib, json, math, shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from machine_tending_v4 import load_cell_quota_manifest


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def obstacle_identity(items):
    return [{k:v for k,v in item.items() if k not in ('position_m','machine_resample_attempt')}
            for item in items]


def validate(meta, src, run, max_error_cm=5.0):
    reasons=[]
    try: d=json.loads(meta.read_text())
    except Exception as exc: return None,[f'metadata_unreadable:{type(exc).__name__}']
    stage=run['target_process_stage_index']; target=run['target_risk_label']
    human=d.get('human',{}); hr=human.get('randomization',{})
    q=d.get('v18_rgb_gt_qc',{}); a=d.get('v17_skinned_surface_audit',{})
    distance=d.get('distance',{}); domain=d.get('domain_randomization',{})
    payload=d.get('payload',{}); machine=d.get('machine_tending',{})
    visibility=d.get('visibility',{}); reproduction=d.get('reproduction',{})
    preflight=human.get('placement_preflight_qc',{})
    x,y=run['x'],run['y']; yaw=run['yaw_deg']
    skin=a.get('skinned_distance_m'); proxy=a.get('proxy_distance_m'); err=a.get('absolute_error_cm')
    if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (skin,proxy,err)):
        reasons.append('distance_not_finite')
    else:
        expected='danger' if skin<.5 else 'caution' if skin<1 else 'safe'
        proxy_label='danger' if proxy<.5 else 'caution' if proxy<1 else 'safe'
        if expected!=target: reasons.append('target_risk_label_mismatch')
        if proxy_label!=target or not a.get('label_agreement'): reasons.append('proxy_skinned_label_mismatch')
        if err>max_error_cm: reasons.append('proxy_skinned_error_over_5cm')
    if d.get('process_type')!='machine_tending': reasons.append('wrong_process')
    if machine.get('robot_task_stage_index')!=stage or d.get('process_stage_index')!=stage:
        reasons.append('wrong_stage')
    sampled=hr.get('sampled_world_xy_m')
    if not (hr.get('enabled') is True and hr.get('sampling_mode')==run.get('human_position_sampling')
            and hr.get('anchor_index')==run.get('human_anchor_index')
            and sampled==[x,y] and human.get('world_xy_m')==sampled
            and math.isclose(float(hr.get('sampled_yaw_deg')),yaw,abs_tol=1e-8)
            and human.get('workbench_clearance_qc',{}).get('status')=='pass'
            and human.get('workbench_clearance_qc',{}).get('collision') is False
            and preflight.get('status')=='pass'
            and preflight.get('human_workbench',{}).get('collision') is False):
        reasons.append('human_placement_qc_failed')
    requested_animation=run.get('animation_asset')
    animation_ok=((requested_animation is not None
                   and human.get('animation_asset')==requested_animation
                   and human.get('animation_retargeted') is True
                   and math.isclose(float(human.get('animation_phase')),
                                    float(run.get('animation_phase')),abs_tol=1e-8))
                  or (requested_animation is None
                      and math.isclose(float(human.get('animation_time_code')),
                                       float(run.get('animation_time')),abs_tol=1e-8)))
    if not (human.get('color_variant')==run.get('color') and animation_ok
            and math.isclose(float(human.get('body_width_scale')),float(run['body_width_scale']),abs_tol=1e-8)
            and math.isclose(float(human.get('body_height_scale')),float(run['body_height_scale']),abs_tol=1e-8)
            and human.get('animation_pose_qc',{}).get('status')=='pass'
            and human.get('material_randomization',{}).get('applied_mesh_count',0)>0):
        reasons.append('human_appearance_qc_failed')
    camera=d.get('camera',{}).get('randomization',{})
    if not (camera.get('enabled') is True and camera.get('sampling_scope')=='one_pose_per_run'
            and all(isinstance(camera.get(k),list) and len(camera[k])==3
                    for k in ('eye_world_m','target_world_m'))):
        reasons.append('camera_qc_failed')
    obstacles=domain.get('obstacles',[]); requested=run.get('domain_randomization',{})
    expected_paths=[f"/World/Obstacles/{o['name']}" for o in obstacles]
    obstacle_qc=(obstacles==requested.get('obstacles',[]) or
                 obstacle_identity(obstacles)==obstacle_identity(requested.get('obstacles',[])))
    robot_obs=domain.get('obstacle_robot_clearance_qc',{})
    human_obs=domain.get('obstacle_human_clearance_qc',{})
    collision_ok=((not obstacles and robot_obs.get('status')=='not_applicable'
                   and human_obs.get('status')=='not_applicable') or
                  (bool(obstacles) and robot_obs.get('status')=='pass'
                   and robot_obs.get('collision') is False and float(robot_obs.get('distance_m'))>=.02
                   and human_obs.get('status')=='pass' and human_obs.get('collision') is False
                   and float(human_obs.get('distance_m'))>1e-6))
    actor_scope=['robot','attached_payload','human'] if payload.get('payload_attached') is True else ['robot','human']
    if not (domain.get('lighting')==requested.get('lighting')
            and domain.get('background')==requested.get('background') and obstacle_qc and collision_ok
            and distance.get('render_obstacles_included_in_distance_gt') is False
            and distance.get('render_obstacle_paths_excluded_from_gt')==expected_paths
            and distance.get('ground_truth_actor_scope')==actor_scope):
        reasons.append('domain_collision_or_payload_scope_qc_failed')
    cnc=domain.get('cnc_robot_clearance_qc',{})
    if not (machine.get('equipment_type')=='cnc_machine_primitive_cell'
            and machine.get('stage_implementation')=='pink_differential_ik_keyframe'
            and cnc.get('status')=='pass' and cnc.get('collision') is False
            and float(cnc.get('distance_m'))>=.02
            and machine.get('proxy_refresh_qc',{}).get('status')=='pass'
            and machine.get('obstacle_semantic_qc',{}).get('status') in ('pass','not_applicable')):
        reasons.append('machine_process_qc_failed')
    repv=reproduction.get('verification',{}); repc=reproduction.get('config',{})
    if not (reproduction.get('schema_version')=='scene_replay_v1'
            and repc.get('seed')==run['seed'] and repc.get('process_type')=='machine_tending'
            and repv.get('status')=='pass'
            and reproduction.get('canonical_sha256')==repv.get('round_trip_sha256')
            and repc.get('human_position_world_m')==[x,y]
            and math.isclose(float(repc.get('human_yaw_deg')),yaw,abs_tol=1e-8)):
        reasons.append('reproduction_qc_failed')
    robot_d=distance.get('distance_robot_only_m'); payload_d=distance.get('distance_payload_m')
    expected_proxy=(min(float(robot_d),float(payload_d)) if payload.get('payload_attached') is True
                    and robot_d is not None and payload_d is not None else
                    float(robot_d) if payload.get('payload_attached') is not True
                    and robot_d is not None and payload_d is None else None)
    if not (d.get('gt_independent_audit',{}).get('status')=='pass'
            and a.get('status')=='measured' and a.get('skinned_collision') is False
            and distance.get('collision') is False and expected_proxy is not None
            and math.isclose(float(distance.get('distance_min_m')),expected_proxy,abs_tol=1e-9)):
        reasons.append('distance_gt_integrity_failed')
    if not (q.get('status')=='pass' and q.get('rendered_pixel_alignment_verified') is True
            and q.get('rgb_sensor_frame_timestamp_verified') is True
            and d.get('rendered_pixel_alignment_qc',{}).get('status')=='pass'
            and d.get('rgb_seg_sync_qc',{}).get('status')=='pass'
            and q.get('frame_index')==d.get('frame_index')
            and abs(float(d['sim_time_s'])-float(d['frame_index'])/60)<1e-8):
        reasons.append('rgb_seg_gt_alignment_qc_failed')
    if not (visibility.get('pose_stable') is True
            and visibility.get('scene_restore_verified') is True
            and visibility.get('visibility_state_restore_verified') is True
            and visibility.get('reference_capture_retry_qc',{}).get('passed') is True
            and visibility.get('human_render_condition_passed') is True
            and visibility.get('robot_render_condition_passed') is True
            and visibility.get('qc_status')=='reference_render_unverified'):
        reasons.append('reference_visibility_qc_failed')
    rgb=src/'rgb'/(meta.stem+'.png')
    required={'human':src/'masks/human'/(meta.stem+'.png'),
              'robot':src/'masks/robot'/(meta.stem+'.png'),
              'workbench':src/'masks/workbench'/(meta.stem+'.png'),
              'occluder_cube':src/'masks/occluder_cube'/(meta.stem+'.png'),
              'obstacle':src/'masks/obstacle'/(meta.stem+'.png'),
              'payload':src/'masks/occluder_cube'/(meta.stem+'.png'),
              'reference/human':src/'masks/reference/human'/(meta.stem+'.png'),
              'reference/robot':src/'masks/reference/robot'/(meta.stem+'.png')}
    for obstacle in obstacles:
        required[f"obstacles/{obstacle['name']}"]=src/'masks/obstacles'/obstacle['name']/(meta.stem+'.png')
    resolution=tuple(d.get('camera',{}).get('resolution',[]))
    arrays={}
    for key,path in {'rgb':rgb,**required}.items():
        if not path.is_file(): reasons.append(f'missing_file:{key}'); continue
        try:
            with Image.open(path) as im:
                if im.size!=resolution: reasons.append(f'dimension_mismatch:{key}')
                if key!='rgb':
                    arr=np.asarray(im.convert('L'))
                    if not np.isin(arr,[0,255]).all(): reasons.append(f'nonbinary_mask:{key}')
                    arrays[key]=arr>0
        except Exception: reasons.append(f'unreadable_file:{key}')
    for actor in ('human','robot'):
        if actor in arrays and f'reference/{actor}' in arrays:
            visible=int(arrays[actor].sum()); reference=int(arrays[f'reference/{actor}'].sum())
            if reference==0 or visible>reference: reasons.append(f'invalid_mask_counts:{actor}')
            reported=visibility.get(actor+'_visible_fraction')
            if reference and (reported is None or abs(float(reported)-visible/reference)>1e-8):
                reasons.append(f'visibility_fraction_mismatch:{actor}')
    return {'metadata':d,'rgb':rgb,'masks':required,'cell':(stage,target)},list(dict.fromkeys(reasons))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-stats',required=True); p.add_argument('--raw-root',required=True)
    p.add_argument('--output',required=True); p.add_argument('--quota-manifest',required=True)
    p.add_argument('--remaining-manifest',required=True)
    args=p.parse_args(); raw=Path(args.raw_root); out=Path(args.output)
    stats=json.loads(Path(args.run_stats).read_text()); quotas=load_cell_quota_manifest(args.quota_manifest)
    completed=[r for r in stats['runs'] if r.get('exit_code')==0]
    candidates=[]; rejected=[]
    for run in sorted(completed,key=lambda r:r['seed']):
        src=raw/f"v18_seed_{run['seed']:06d}"
        for meta in sorted((src/'metadata').glob('*.json')):
            item,reasons=validate(meta,src,run)
            (candidates if not reasons else rejected).append((run,item,reasons,meta))
    selected=[]; counts=Counter()
    for run,item,reasons,meta in candidates:
        if counts[item['cell']]<quotas.get(item['cell'],0):
            selected.append((run,item,meta)); counts[item['cell']]+=1
    for d in ('images','metadata','overlays','masks'): (out/d).mkdir(parents=True,exist_ok=True)
    rows=[]; file_hashes={}
    for run,item,meta in selected:
        d=item['metadata']; seed=run['seed']; frame=int(d['frame_index'])
        name=f'v19_s{seed:06d}_f{frame:06d}'; stage=item['cell'][0]
        dst_rgb=out/'images'/f'{name}.png'; shutil.copy2(item['rgb'],dst_rgb)
        mask_paths={}
        for kind,src_mask in item['masks'].items():
            dst=out/'masks'/kind/f'{name}.png'; dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src_mask,dst); mask_paths[kind]=str(dst); file_hashes[str(dst)]=sha256(dst)
        family_key='|'.join(('machine_tending','layout_a_v1',f'stage_{stage:02d}',
                             run['human_model_id'],d.get('human',{}).get('animation_name') or 'embedded'))
        family='machine_tending_family_'+hashlib.sha256(family_key.encode()).hexdigest()[:12]
        scene=f'machine_tending_s{seed:06d}_p{stage:02d}'; episode=f'machine_tending_s{seed:06d}_episode_001'
        split_bucket=int(hashlib.sha256(family.encode()).hexdigest(),16)%10
        split='val' if split_bucket==8 else 'test' if split_bucket==9 else 'train'
        d['v19_dataset']={'sample_id':name,'source_seed':seed,'source_metadata':str(meta),
            'recovery_method':'full_runner_equivalent_qc_seed_ascending_v1','qc_status':'PASS',
            'training_eligible':True,'target_risk_label':'caution',
            'position_macro_region':run.get('position_macro_region'),
            'position_sampler_version':run.get('position_sampler_version'),'mask_paths':mask_paths,
            'rgb_path':str(dst_rgb),'scene_family_key':family_key,'scene_family_id':family,'split':split}
        d.update(sample_id=name,image_id=name,scene_id=scene,scene_family_id=family,
                 episode_id=episode,split=split,image_path=str(dst_rgb))
        visibility=d['visibility']
        for actor in ('human','robot','workbench','occluder_cube','obstacle'):
            visibility[actor+'_mask_path']=mask_paths[actor]
        visibility['payload_mask_path']=mask_paths['payload']
        visibility['human_reference_mask_path']=mask_paths['reference/human']
        visibility['robot_reference_mask_path']=mask_paths['reference/robot']
        dst_meta=out/'metadata'/f'{name}.json'; dst_meta.write_text(json.dumps(d,indent=2,ensure_ascii=False))
        file_hashes[str(dst_rgb)]=sha256(dst_rgb); file_hashes[str(dst_meta)]=sha256(dst_meta)
        a=d['v17_skinned_surface_audit']
        rows.append({'sample_id':name,'seed':seed,'frame_index':frame,'scene_id':scene,
                     'scene_family_id':family,'episode_id':episode,'split':split,
                     'target_risk_label':'caution','skin_label':a['skinned_proximity_label'],
                     'skinned_distance_m':a['skinned_distance_m'],'proxy_distance_m':a['proxy_distance_m'],
                     'error_cm':a['absolute_error_cm'],'process_type':'machine_tending',
                     'robot_task_stage_index':stage,'human_model_id':run['human_model_id'],
                     'human_x':run['x'],'human_y':run['y'],'image_path':str(dst_rgb),
                     'metadata_path':str(dst_meta)})
    fields=sorted({k for row in rows for k in row})
    with (out/'dataset.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    remaining={cell:max(0,q-counts[cell]) for cell,q in quotas.items()}
    rem_doc={'version':'machine_tending_v4_supplement_remaining_v1',
             'selection_policy':'seed ascending after full Runner-equivalent QC',
             'cells':[{'stage':s,'risk':r,'quota':q} for (s,r),q in remaining.items() if q]}
    Path(args.remaining_manifest).write_text(json.dumps(rem_doc,indent=2))
    report={'total_recorded_completed_attempts':len(stats.get('runs',[])),
            'worker_exit_zero_runs_examined':len(completed),'candidate_count':len(candidates),
            'rejected_candidate_count':len(rejected),'quota':{f'{s}:{r}':q for (s,r),q in quotas.items()},
            'candidate_by_cell':dict(Counter(f'{x[1]["cell"][0]}:{x[1]["cell"][1]}' for x in candidates)),
            'recovered_by_cell':{f'{s}:{r}':counts[(s,r)] for s,r in quotas},
            'remaining_by_cell':{f'{s}:{r}':q for (s,r),q in remaining.items()},
            'selected':[{'sample_id':row['sample_id'],'seed':row['seed'],'stage':row['robot_task_stage_index']} for row in rows],
            'selection_policy':'seed ascending after full Runner-equivalent QC; quota capped',
            'file_sha256':file_hashes,
            'rejections':[{'seed':run['seed'],'metadata':str(meta),'reasons':reasons}
                          for run,item,reasons,meta in rejected]}
    (out/'recovery_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps({k:report[k] for k in ('total_recorded_completed_attempts','worker_exit_zero_runs_examined','candidate_count','recovered_by_cell','remaining_by_cell')},indent=2))


if __name__=='__main__': main()
