# dataset.csv → 서영 QA 형식(qa_enko_v1 문형)의 2유형(distance·zone) 한·영 QA
#  질문: 서영의 v46 QA에서 가져옴 (train → train_template, val/test → heldout_paraphrase)
#  정답: skinned_distance_m → "0.1234 m" / 위험도(0.5m·1.0m 기준) → 위험·주의·안전 / danger·caution·safe
import argparse, collections, csv, json, os, random
Q5 = "/workspace/vlm-proximity/scratch/chaewon/v46_qa5/B_P1_v46_train_val_5types_20261202"
p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--name", required=True)            # v63 / mt4
p.add_argument("--tmpl_train", default=f"{Q5}/v46_train_5types_ko_en.jsonl")
p.add_argument("--tmpl_heldout", default=f"{Q5}/v46_val_5types_ko_en.jsonl")
p.add_argument("--out", default="/nfs/team/vlm-proximity/processed/qa2")
a = p.parse_args()

TYPES, LANGS = ("distance", "zone"), ("ko", "en")
T = collections.defaultdict(set)
for f, fam in ((a.tmpl_train, "train_template"), (a.tmpl_heldout, "heldout_paraphrase")):
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        if r["qa_type"] in TYPES: T[(r["qa_type"], r["language"], fam)].add(r["question"])
T = {k: sorted(v) for k, v in T.items()}
for k, v in sorted(T.items()): print("템플릿", k, f"{len(v)}개")

ZONE = {"ko": {"danger": "위험", "caution": "주의", "safe": "안전"},
        "en": {"danger": "danger", "caution": "caution", "safe": "safe"}}
lab = lambda d: "danger" if d < 0.5 else ("caution" if d < 1.0 else "safe")
rows = list(csv.DictReader(open(os.path.join(a.src, "dataset.csv"), encoding="utf-8")))
out, bad = collections.defaultdict(list), 0
for r in rows:
    s = r["split"]; fam = "train_template" if s == "train" else "heldout_paraphrase"
    d = float(r["skinned_distance_m"]); L = lab(d)
    if r.get("skin_label") and r["skin_label"] != L: bad += 1
    sid = r["sample_id"]; rng = random.Random(f"{a.name}:{sid}")
    for t in TYPES:
        for lg in LANGS:
            out[s].append(dict(
                qa_id=f"{a.name}__{sid}_{t}_{lg}", pair_id=f"{a.name}__{sid}_{t}", sample_id=sid, run_id=f"seed_{r.get('seed', '')}",
                seed=int(r["seed"]) if r.get("seed") else None,
                image_path="images/" + os.path.basename(r["image_path"]), split=s,
                evaluation_status="PILOT_ONLY", language=lg, qa_type=t, template_family=fam,
                question=rng.choice(T[(t, lg, fam)]),
                answer=f"{d:.4f} m" if t == "distance" else ZONE[lg][L],
                gt_numeric_m=d if t == "distance" else None, gt_label=L if t == "zone" else None,
                gt_component=None, gt_direction=None, gt_source="v17_skinned_surface_audit",
                skinned_distance_m=d, process=a.name,
                proxy_distance_m=float(r["proxy_distance_m"]) if r.get("proxy_distance_m") else None,
                relative_delta_x_m=None, relative_delta_y_m=None,
                direction_boundary_margin_m=None, gt_human_anatomical_part=None,
                robot_task_stage=r.get("robot_task_stage"), scene_family_id=r.get("scene_family_id")))
os.makedirs(a.out, exist_ok=True)
for s, v in sorted(out.items()):
    f = os.path.join(a.out, f"{a.name}_{s}_qa2_ko_en.jsonl")
    with open(f, "w", encoding="utf-8") as w:
        for x in v: w.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"{f}: {len(v)}줄")
print("skin_label과 거리 기준 불일치:", bad)
