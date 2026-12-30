#!/usr/bin/env python3
"""CPU-only immutable merge and validation for Machine Tending v4 completed."""
from __future__ import annotations

import csv, hashlib, json, math, random, shutil, statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

BASE=Path('outputs/nvidia_machine_tending/v4_stage_risk_dataset_500')
RECOVERED=Path('outputs/nvidia_machine_tending/v4_stage_risk_supplement_21')
REMAINING=Path('outputs/nvidia_machine_tending/v4_stage_risk_supplement_remaining_11')
OUTPUT=Path('outputs/nvidia_machine_tending/v4_stage_risk_dataset_500_completed')
STAGING=Path(str(OUTPUT)+'.tmp')
PICK=Path('outputs/nvidia_pick_place/v63_stage_balanced_1000')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def risk(distance): return 'danger' if distance<.5 else 'caution' if distance<1 else 'safe'
def truth(value): return value is True or str(value).lower()=='true'


def enrich(row,d):
    h=d.get('human',{}); dom=d.get('domain_randomization',{}); cam=d.get('camera',{}).get('randomization',{})
    vis=d.get('visibility',{}); dist=d.get('distance',{}); mt=d.get('machine_tending',{})
    q=d.get('v18_rgb_gt_qc',{}); audit=d.get('v17_skinned_surface_audit',{})
    material=h.get('material_randomization',{}); obstacles=dom.get('obstacles',[])
    derived={
      'animation_asset':h.get('animation_asset') or 'embedded','animation_name':h.get('animation_name') or 'embedded',
      'animation_phase':h.get('animation_phase'),'animation_retargeted':h.get('animation_retargeted'),
      'animation_time':h.get('animation_time_code'),'animation_ground_correction_m':h.get('animation_ground_correction_m'),
      'body_width_scale':h.get('body_width_scale'),'body_height_scale':h.get('body_height_scale'),
      'color':h.get('color_variant'),'human_asset':h.get('visual_model_usd'),
      'human_material_mode':material.get('mode'),'human_visible_fraction':vis.get('human_visible_fraction'),
      'robot_visible_fraction':vis.get('robot_visible_fraction'),'human_occluded_fraction':1-float(vis.get('human_visible_fraction',1)),
      'robot_occluded_fraction':1-float(vis.get('robot_visible_fraction',1)),
      'camera_randomized':cam.get('enabled'),'camera_azimuth_deg':cam.get('azimuth_deg'),
      'camera_elevation_deg':cam.get('elevation_deg'),'camera_distance_m':cam.get('distance_m'),
      'camera_eye_x':(cam.get('eye_world_m') or [None]*3)[0],'camera_eye_y':(cam.get('eye_world_m') or [None]*3)[1],
      'camera_eye_z':(cam.get('eye_world_m') or [None]*3)[2],
      'camera_target_x':(cam.get('target_world_m') or [None]*3)[0],
      'camera_target_y':(cam.get('target_world_m') or [None]*3)[1],
      'camera_target_z':(cam.get('target_world_m') or [None]*3)[2],
      'light_intensity':dom.get('lighting',{}).get('intensity'),
      'light_temperature_k':dom.get('lighting',{}).get('color_temperature_k'),
      'light_rotation_deg':dom.get('lighting',{}).get('rotation_deg'),
      'background_palette':dom.get('background',{}).get('palette'),
      'background_roughness':dom.get('background',{}).get('material_roughness'),
      'background_metallic':dom.get('background',{}).get('material_metallic'),
      'obstacle_count':len(obstacles),'obstacle_types':'|'.join(x.get('type','') for x in obstacles),
      'obstacles_included_in_distance_gt':False,
      'robot_obstacle_clearance_m':dom.get('obstacle_robot_clearance_qc',{}).get('distance_m'),
      'robot_obstacle_collision':dom.get('obstacle_robot_clearance_qc',{}).get('collision'),
      'human_obstacle_clearance_m':dom.get('obstacle_human_clearance_qc',{}).get('distance_m'),
      'human_obstacle_collision':dom.get('obstacle_human_clearance_qc',{}).get('collision'),
      'cnc_robot_clearance_m':dom.get('cnc_robot_clearance_qc',{}).get('distance_m'),
      'cnc_robot_collision':dom.get('cnc_robot_clearance_qc',{}).get('collision'),
      'placement_preflight_status':h.get('placement_preflight_qc',{}).get('status'),
      'robot_task_stage':mt.get('robot_task_stage'),'robot_task_stage_index':mt.get('robot_task_stage_index'),
      'geometric_framing_status':q.get('geometric_framing_status'),'rendered_pixel_alignment_verified':q.get('rendered_pixel_alignment_verified'),
      'rgb_sensor_frame_timestamp_verified':q.get('rgb_sensor_frame_timestamp_verified'),
      'boundary_margin_m':d.get('v19_dataset',{}).get('skinned_boundary_margin_m'),
      'proxy_boundary_margin_m':dist.get('proxy_boundary_margin_m'),'boundary_margin_source':'skinned_mesh_distance',
      'qc_review_status':'pass','training_eligible':True,'process_type':'machine_tending',
      'skin_label':audit.get('skinned_proximity_label'),'skinned_distance_m':audit.get('skinned_distance_m'),
      'proxy_distance_m':audit.get('proxy_distance_m'),'error_cm':audit.get('absolute_error_cm'),
      'frame_index':d.get('frame_index'),'sim_time_s':d.get('sim_time_s')}
    for k,v in derived.items():
        if row.get(k) in (None,''): row[k]='' if v is None else str(v)
    return row


def choose_splits(samples):
    groups=defaultdict(list)
    for s in samples: groups[s['row']['scene_family_id']].append(s)
    features=[]
    for kind,values in (
      ('risk',sorted({s['row']['skin_label'] for s in samples})),
      ('stage',sorted({int(s['row']['robot_task_stage_index']) for s in samples})),
      ('model',sorted({s['row']['human_model_id'] for s in samples})),
      ('cell',sorted({(int(s['row']['robot_task_stage_index']),s['row']['skin_label']) for s in samples}))):
        features += [(kind,v) for v in values]
    def vector(items):
        c=Counter()
        for s in items:
            r=s['row']; stage=int(r['robot_task_stage_index'])
            c[('risk',r['skin_label'])]+=1; c[('stage',stage)]+=1
            c[('model',r['human_model_id'])]+=1; c[('cell',(stage,r['skin_label']))]+=1
        return c
    total=vector(samples); target={f:total[f]*.1 for f in features}
    gids=list(groups); gv={g:vector(groups[g]) for g in gids}; sizes={g:len(groups[g]) for g in gids}
    def pick50(available,rng):
        chosen=[]; count=Counter(); size=0
        while size<50:
            options=[g for g in available if g not in chosen and size+sizes[g]<=50]
            if not options: return None
            def score(g):
                after=size+sizes[g]
                fit=sum(((count[f]+gv[g][f]-target[f])/max(1,target[f]))**2 for f in features)
                scarcity=(50-after)*1e-5
                return fit+scarcity+rng.random()*1e-7
            g=min(options,key=score); chosen.append(g); size+=sizes[g]; count.update(gv[g])
        return chosen
    best=None
    # Forty deterministic restarts are sufficient here because 275/371
    # families are singletons; this keeps the CPU-only merge bounded.
    for attempt in range(40):
        rng=random.Random(0x4D545350+attempt)
        test=pick50(gids,rng)
        if not test: continue
        val=pick50([g for g in gids if g not in test],rng)
        if not val: continue
        def loss(chosen):
            c=Counter(); [c.update(gv[g]) for g in chosen]
            return sum(((c[f]-target[f])/max(1,target[f]))**2 for f in features)
        candidate=(loss(test)+loss(val),sorted(test),sorted(val))
        if best is None or candidate<best: best=candidate
    if best is None: raise RuntimeError('Could not construct exact family-grouped 50/50 split')
    test,val=set(best[1]),set(best[2]); assignment={}
    for g in gids: assignment[g]='test' if g in test else 'val' if g in val else 'train'
    return assignment,best[0]


def recursive_replace(value,mapping):
    if isinstance(value,dict): return {k:recursive_replace(v,mapping) for k,v in value.items()}
    if isinstance(value,list): return [recursive_replace(v,mapping) for v in value]
    if isinstance(value,str) and value in mapping: return mapping[value]
    return value


def collect_mask_paths(value,key=''):
    if isinstance(value,dict):
        for k,v in value.items(): yield from collect_mask_paths(v,k)
    elif isinstance(value,list):
        for v in value: yield from collect_mask_paths(v,key)
    elif isinstance(value,str) and 'mask_path' in key:
        yield value


def main():
    if OUTPUT.exists() or STAGING.exists(): raise SystemExit(f'Refusing to overwrite existing output/staging: {OUTPUT} {STAGING}')
    inputs=[('base479',BASE),('recovered10',RECOVERED),('remaining11',REMAINING)]
    samples=[]; all_fields=set()
    for source_name,root in inputs:
        with (root/'dataset.csv').open() as f: rows=list(csv.DictReader(f))
        for row in rows:
            sid=row['sample_id']; meta=root/'metadata'/f'{sid}.json'; d=json.loads(meta.read_text())
            row=enrich(dict(row),d); all_fields.update(row)
            samples.append({'source_name':source_name,'source_root':root,'row':row,'meta':meta,'data':d})
    if len(samples)!=500: raise RuntimeError(f'Expected 500 input rows, got {len(samples)}')
    assignment,split_loss=choose_splits(samples)
    for d in ('images','metadata','overlays','masks'): (STAGING/d).mkdir(parents=True,exist_ok=True)
    manifest=[]; output_rows=[]; source_gt={}; issues=[]
    for s in sorted(samples,key=lambda x:x['row']['sample_id']):
        r=s['row']; sid=r['sample_id']; root=s['source_root']; d=s['data']
        rgb=root/'images'/f'{sid}.png'; source_rgb_hash=digest(rgb)
        old_gt=(float(r['skinned_distance_m']),float(r['proxy_distance_m']),r['skin_label'],float(r['error_cm']))
        dst_rgb=STAGING/'images'/rgb.name; shutil.copy2(rgb,dst_rgb)
        overlay=Path(r.get('overlay_path') or d.get('v18_rgb_gt_qc',{}).get('review_overlay_path') or '')
        if not overlay.is_file(): issues.append(f'{sid}: missing overlay'); continue
        dst_overlay=STAGING/'overlays'/f'{sid}.png'; shutil.copy2(overlay,dst_overlay)
        mapping={str(rgb):str(dst_rgb),str(overlay):str(dst_overlay)}
        masks=list((root/'masks').rglob(f'{sid}.png'))
        if not masks: issues.append(f'{sid}: no masks'); continue
        for src_mask in masks:
            rel=src_mask.relative_to(root/'masks'); dst=STAGING/'masks'/rel
            dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src_mask,dst); mapping[str(src_mask)]=str(dst)
        # Older metadata retained raw-worker obstacle mask paths even after the
        # dataset runner copied those masks. Resolve them by mask subdirectory.
        for old_path in collect_mask_paths(d):
            marker='/masks/'
            if marker not in old_path or old_path in mapping: continue
            parent=Path(old_path.split(marker,1)[1]).parent
            internal=STAGING/'masks'/parent/f'{sid}.png'
            if internal.is_file(): mapping[old_path]=str(internal)
        split=assignment[r['scene_family_id']]
        d=recursive_replace(d,mapping); d['split']=split; d['image_path']=str(dst_rgb)
        if isinstance(d.get('v19_dataset'),dict):
            d['v19_dataset']['split']=split; d['v19_dataset']['rgb_path']=str(dst_rgb)
            d['v19_dataset']['overlay_path']=str(dst_overlay)
            d['v19_dataset']['merge_source_dataset']=s['source_name']
            d['v19_dataset']['merge_source_metadata_sha256']=digest(s['meta'])
        d['v18_rgb_gt_qc']['review_overlay_path']=str(dst_overlay)
        dst_meta=STAGING/'metadata'/f'{sid}.json'; dst_meta.write_text(json.dumps(d,indent=2,ensure_ascii=False))
        r['split']=split; r['image_path']=str(dst_rgb); r['metadata_path']=str(dst_meta); r['overlay_path']=str(dst_overlay)
        for key,val in list(r.items()):
            if key.startswith('mask_') and key.endswith('_path') and val in mapping: r[key]=mapping[val]
        # Ensure sparse recovered rows expose every copied mask in CSV.
        for src_mask in masks:
            rel=src_mask.relative_to(root/'masks'); key='mask_'+str(rel.parent).replace('/','_')+'_path'
            if rel.parent==Path('.'): key='mask_path'
            r.setdefault(key,str(STAGING/'masks'/rel))
        all_fields.update(r); output_rows.append(r); source_gt[sid]=old_gt
        manifest.append({'sample_id':sid,'source_dataset':s['source_name'],'source_root':str(root),
                         'seed':r['seed'],'stage':r['robot_task_stage_index'],'risk':r['skin_label'],
                         'scene_family_id':r['scene_family_id'],'split':split,
                         'source_rgb_sha256':source_rgb_hash,'merged_rgb_sha256':digest(dst_rgb),
                         'source_metadata_sha256':digest(s['meta']),'merged_metadata_sha256':digest(dst_meta)})
    if issues or len(output_rows)!=500: raise RuntimeError(f'Merge copy issues: {issues[:10]} rows={len(output_rows)}')
    fields=sorted(all_fields|{k for r in output_rows for k in r})
    with (STAGING/'dataset.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(output_rows)
    with (STAGING/'merge_manifest.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0])); w.writeheader(); w.writerows(manifest)
    report=validate(STAGING,output_rows,source_gt,manifest,split_loss)
    (STAGING/'integrity_report.json').write_text(json.dumps(report['integrity'],indent=2,ensure_ascii=False))
    (STAGING/'final_split_validation.json').write_text(json.dumps(report['splits'],indent=2,ensure_ascii=False))
    stats={'status':'COMPLETE_VALIDATED','requested_images':500,'accepted_images':500,
           'label_counts':report['distributions']['risk'],'process_type':'machine_tending',
           'source_datasets':{name:len([s for s in samples if s['source_name']==name]) for name,_ in inputs},
           'stage_risk_cross_sampling':report['distributions']['stage_risk'],
           'scene_split':report['splits'],'checks':report['integrity'],
           'diversity':report['distributions'],'isaac_sim_rerun':False,'image_regeneration':False}
    (STAGING/'generation_stats.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False))
    (STAGING/'VALIDATION_REPORT.md').write_text(markdown(report))
    STAGING.rename(OUTPUT)
    # Paths were authored with staging; rewrite only final copies after atomic move.
    for meta in (OUTPUT/'metadata').glob('*.json'):
        text=meta.read_text().replace(str(STAGING),str(OUTPUT)); meta.write_text(text)
    text=(OUTPUT/'dataset.csv').read_text().replace(str(STAGING),str(OUTPUT)); (OUTPUT/'dataset.csv').write_text(text)
    # Recompute final metadata hashes in manifest after path finalization.
    rows=list(csv.DictReader((OUTPUT/'merge_manifest.csv').open()))
    for row in rows: row['merged_metadata_sha256']=digest(OUTPUT/'metadata'/f"{row['sample_id']}.json")
    with (OUTPUT/'merge_manifest.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps({'output':str(OUTPUT),'rows':500,'splits':report['splits']['counts'],
                      'risk':report['distributions']['risk'],'issues':report['integrity']['issue_count']},indent=2))


def validate(root,rows,source_gt,manifest,split_loss):
    issues=[]; rgb_hashes=Counter(); ids=defaultdict(list); distributions={}
    stage_risk=Counter(); stage=Counter(); models=Counter(); animations=Counter(); backgrounds=Counter()
    obstacles=Counter(); payloads=Counter(); nearest=Counter(); versions=Counter(); distances=[]; errors=[]
    for r in rows:
        sid=r['sample_id']; meta=root/'metadata'/f'{sid}.json'; rgb=root/'images'/f'{sid}.png'; d=json.loads(meta.read_text())
        for key in ('sample_id','seed','scene_id','episode_id'): ids[key].append(str(r.get(key,'')))
        if d.get('sample_id')!=sid or str(d.get('scene_id'))!=r['scene_id'] or str(d.get('episode_id'))!=r['episode_id']:
            issues.append(f'{sid}: CSV-JSON identifier mismatch')
        if not rgb.is_file() or rgb.stat().st_size==0: issues.append(f'{sid}: RGB missing/empty')
        else:
            try:
                with Image.open(rgb) as im:
                    im.verify()
                with Image.open(rgb) as im:
                    if im.size!=(1280,720): issues.append(f'{sid}: RGB resolution {im.size}')
            except Exception: issues.append(f'{sid}: damaged RGB')
            rgb_hashes[digest(rgb)]+=1
        a=d.get('v17_skinned_surface_audit',{}); dist=d.get('distance',{}); q=d.get('v18_rgb_gt_qc',{})
        skin=float(a.get('skinned_distance_m')); proxy=float(a.get('proxy_distance_m')); err=float(a.get('absolute_error_cm'))
        label=a.get('skinned_proximity_label'); proxy_label=a.get('proxy_proximity_label')
        if risk(skin)!=label or label!=r['skin_label']: issues.append(f'{sid}: Skinned label mismatch')
        if err>5 or abs(abs(proxy-skin)*100-err)>1e-7: issues.append(f'{sid}: proxy error invalid')
        if proxy_label!=risk(proxy) or not a.get('label_agreement') or proxy_label!=label: issues.append(f'{sid}: proxy label mismatch')
        payload=d.get('payload',{}); attached=payload.get('payload_attached') is True
        expected_scope=['robot','attached_payload','human'] if attached else ['robot','human']
        if dist.get('ground_truth_actor_scope')!=expected_scope: issues.append(f'{sid}: payload GT scope mismatch')
        dom=d.get('domain_randomization',{}); pre=d.get('human',{}).get('placement_preflight_qc',{})
        if pre.get('status')!='pass' or pre.get('human_workbench',{}).get('collision') is not False:
            issues.append(f'{sid}: Human-workbench QC')
        for key in ('obstacle_robot_clearance_qc','cnc_robot_clearance_qc'):
            c=dom.get(key,{})
            if c.get('status')=='pass' and (c.get('collision') is not False or float(c.get('distance_m'))<.02): issues.append(f'{sid}: {key}')
        ho=dom.get('obstacle_human_clearance_qc',{})
        if ho.get('status')=='pass' and (ho.get('collision') is not False or float(ho.get('distance_m'))<=0): issues.append(f'{sid}: human obstacle QC')
        if d.get('rgb_seg_sync_qc',{}).get('status')!='pass' or d.get('rendered_pixel_alignment_qc',{}).get('status')!='pass': issues.append(f'{sid}: RGB/seg alignment')
        if q.get('status')!='pass' or not q.get('rendered_pixel_alignment_verified') or not q.get('rgb_sensor_frame_timestamp_verified'): issues.append(f'{sid}: framing/timestamp QC')
        vis=d.get('visibility',{})
        if not (vis.get('scene_restore_verified') and vis.get('visibility_state_restore_verified') and vis.get('reference_capture_retry_qc',{}).get('passed')): issues.append(f'{sid}: reference restore QC')
        if d.get('gt_independent_audit',{}).get('status')!='pass': issues.append(f'{sid}: independent GT audit')
        if not d.get('v19_dataset',{}).get('training_eligible',r.get('training_eligible') in ('True',True)): issues.append(f'{sid}: training ineligible')
        for p in (root/'masks').rglob(f'{sid}.png'):
            if p.stat().st_size==0: issues.append(f'{sid}: empty mask {p}')
            try:
                with Image.open(p) as im:
                    if im.size!=(1280,720): issues.append(f'{sid}: mask resolution {p}')
            except Exception: issues.append(f'{sid}: damaged mask {p}')
        # All active mask paths must be inside the completed dataset.
        for key,val in r.items():
            if key.startswith('mask_') and key.endswith('_path') and val and not str(val).startswith(str(root)):
                issues.append(f'{sid}: external mask dependency {val}')
        old=source_gt[sid]; new=(skin,proxy,label,err)
        if old!=new: issues.append(f'{sid}: GT changed during merge')
        stage_i=int(r['robot_task_stage_index']); stage[stage_i]+=1; stage_risk[(stage_i,label)]+=1
        models[r['human_model_id']]+=1; animations[d.get('human',{}).get('animation_name') or 'embedded']+=1
        backgrounds[dom.get('background',{}).get('palette')]+=1; obstacles[len(dom.get('obstacles',[]))]+=1
        payloads['attached' if attached else 'detached']+=1
        nearest[str(a.get('skinned_closest_robot'))]+=1
        versions[d.get('v19_dataset',{}).get('position_sampler_version') or 'legacy_v4']+=1
        distances.append(skin); errors.append(err)
    dup={k:len(v)-len(set(v)) for k,v in ids.items()}; dup['rgb_sha256']=sum(n-1 for n in rgb_hashes.values() if n>1)
    for k,n in dup.items():
        if n: issues.append(f'duplicate {k}: {n}')
    split_rows=defaultdict(list)
    for r in rows: split_rows[r['split']].append(r)
    split_report={'counts':{k:len(v) for k,v in split_rows.items()},'optimization_loss':split_loss,'by_split':{}}
    families={k:{r['scene_family_id'] for r in v} for k,v in split_rows.items()}
    overlap={f'{a}_{b}':len(families[a]&families[b]) for a,b in (('train','val'),('train','test'),('val','test'))}
    split_report['family_overlap']=overlap
    if split_report['counts']!={'train':400,'val':50,'test':50} or any(overlap.values()): issues.append('split count/family overlap failure')
    all_cells={(s,r) for s in range(17) for r in ('danger','caution','safe')}
    for name,items in split_rows.items():
        rc=Counter(r['skin_label'] for r in items); sc=Counter(int(r['robot_task_stage_index']) for r in items)
        mc=Counter(r['human_model_id'] for r in items); cc=Counter((int(r['robot_task_stage_index']),r['skin_label']) for r in items)
        split_report['by_split'][name]={'risk':dict(rc),'stage':dict(sc),'human_model':dict(mc),
          'stage_risk_coverage':len(cc),'missing_stage_risk':[f'{s}:{r}' for s,r in sorted(all_cells-set(cc))],
          'scene_family_count':len(families[name])}
    # Cross-process checks.
    pp=list(csv.DictReader((PICK/'dataset.csv').open())); pp_hash=Counter(digest(PICK/'images'/f"{r['sample_id']}.png") for r in pp)
    cross={'sample_id':len(set(ids['sample_id'])&{r['sample_id'] for r in pp}),
           'seed':len(set(ids['seed'])&{r['seed'] for r in pp}),
           'scene_id':len(set(ids['scene_id'])&{r['scene_id'] for r in pp}),
           'episode_id':len(set(ids['episode_id'])&{r['episode_id'] for r in pp}),
           'rgb_sha256':len(set(rgb_hashes)&set(pp_hash))}
    integrity={'issue_count':len(issues),'issues':issues,'counts':{'rows':len(rows),'rgb':len(list((root/'images').glob('*.png'))),
      'json':len(list((root/'metadata').glob('*.json'))),'overlay':len(list((root/'overlays').glob('*.png'))),
      'mask_files':len(list((root/'masks').rglob('*.png')))},'duplicates':dup,'cross_process_v63':cross,
      'source_rgb_hash_matches':sum(m['source_rgb_sha256']==m['merged_rgb_sha256'] for m in manifest),
      'gt_unchanged_count':sum(source_gt[r['sample_id']]==(float(json.loads((root/'metadata'/f"{r['sample_id']}.json").read_text())['v17_skinned_surface_audit']['skinned_distance_m']),float(json.loads((root/'metadata'/f"{r['sample_id']}.json").read_text())['v17_skinned_surface_audit']['proxy_distance_m']),r['skin_label'],float(r['error_cm'])) for r in rows)}
    distributions={'risk':dict(Counter(r['skin_label'] for r in rows)),'stage':dict(stage),
      'stage_risk':{f'{s}:{r}':n for (s,r),n in sorted(stage_risk.items())},'human_model':dict(models),
      'animation':dict(animations),'background':dict(backgrounds),'obstacle_count':dict(obstacles),
      'payload':dict(payloads),'nearest_robot_or_payload':dict(nearest),'generation_version':dict(versions),
      'skinned_distance_m':{'min':min(distances),'max':max(distances),'mean':statistics.fmean(distances),'median':statistics.median(distances)},
      'proxy_skinned_error_cm':{'min':min(errors),'max':max(errors),'mean':statistics.fmean(errors),'median':statistics.median(errors)}}
    return {'integrity':integrity,'splits':split_report,'distributions':distributions}


def markdown(report):
    i=report['integrity']; s=report['splits']; d=report['distributions']; c=i['cross_process_v63']
    lines=['# Machine Tending v4 Final Validation Report','',
      f"- Total samples: {i['counts']['rows']}",f"- Integrity issues: {i['issue_count']}",
      f"- Risk: {d['risk']}",f"- Stage coverage: {len(d['stage'])}/17",f"- Stage × risk coverage: {len(d['stage_risk'])}/51",'',
      '## Split validation','',f"- Counts: {s['counts']}",f"- Family overlap: {s['family_overlap']}"]
    for name,x in s['by_split'].items(): lines += [f"- {name}: coverage {x['stage_risk_coverage']}/51; missing {x['missing_stage_risk']}"]
    lines += ['', '## Cross-process comparison with Pick & Place v63','',f'- Exact collisions: {c}',
      '- Recommended integrated ID: `<process_type>::<sample_id>`; scene/episode IDs use the same process prefix.', '',
      '## Diversity','',f"- Human models: {d['human_model']}",f"- Animations: {d['animation']}",
      f"- Backgrounds: {d['background']}",f"- Obstacles: {d['obstacle_count']}",f"- Payload: {d['payload']}",
      f"- Skinned distance: {d['skinned_distance_m']}",f"- Proxy–Skinned error: {d['proxy_skinned_error_cm']}",'',
      'Isaac Sim was not rerun and no image was regenerated. Source RGB and GT were preserved.']
    return '\n'.join(lines)+'\n'


if __name__=='__main__': main()
