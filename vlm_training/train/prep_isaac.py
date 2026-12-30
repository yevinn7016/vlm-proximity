# Isaac Sim 근접 데이터(v46) → 한·영 근접 QA
#  학습용: train_n25 / train_n50 / train_n105 (HF, prompt/completion — SAT _pc와 같은 형식)
#  평가용: eval_val.jsonl / eval_test.jsonl (이미지당 4문항: 거리·위험도 × 영어·한국어)
import argparse, csv, json, os, random
from datasets import Dataset, Features, Image, Value

p = argparse.ArgumentParser()
p.add_argument("--src", default="/workspace/vlm-proximity/scratch/yebin/sim_dev/outputs/nvidia_pick_place/v46_dataset_150")
p.add_argument("--out", default="/nfs/team/vlm-proximity/processed/isaac_v46")
p.add_argument("--gt", choices=["skinned", "proxy"], default="skinned")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

KO_LABEL = {"danger": "위험", "caution": "주의", "safe": "안전"}
Q = {
 ("dist", "en"): ["What is the minimum distance between the robot (including the gripper and any held object) and the worker in this image? Answer with a number and a unit.",
                  "How close is the worker to the robot, measured as the shortest distance between their surfaces? Answer with a number and a unit."],
 ("dist", "ko"): ["이 이미지에서 로봇(그리퍼와 들고 있는 물체 포함)과 작업자 사이의 최소 거리는 얼마인가요? 숫자와 단위로 답하세요.",
                  "작업자와 로봇의 표면 사이 가장 짧은 거리는 얼마인가요? 숫자와 단위로 답하세요."],
 ("label", "en"): ["Based on the minimum distance between the robot and the worker, classify the situation as danger (under 0.5 m), caution (0.5 m to under 1.0 m), or safe (1.0 m or more). Answer with one word.",
                   "Is this situation danger, caution, or safe? Use the minimum robot-worker distance: danger is under 0.5 m, caution is 0.5 m to under 1.0 m, safe is 1.0 m or more. Answer with one word."],
 ("label", "ko"): ["로봇과 작업자 사이의 최소 거리를 기준으로 위험(0.5m 미만), 주의(0.5m 이상 1.0m 미만), 안전(1.0m 이상) 중 하나로 분류하세요. 한 단어로 답하세요.",
                   "이 상황은 위험, 주의, 안전 중 무엇인가요? 로봇과 작업자의 최소 거리 기준: 위험은 0.5m 미만, 주의는 0.5m 이상 1.0m 미만, 안전은 1.0m 이상입니다. 한 단어로 답하세요."],
}
KINDS = [("dist", "en"), ("dist", "ko"), ("label", "en"), ("label", "ko")]
label_of = lambda d: "danger" if d < 0.5 else ("caution" if d < 1.0 else "safe")

def answer(kind, lang, d, lab):
    if kind == "dist":
        return f"The minimum distance is about {d:.2f} meters." if lang == "en" else f"최소 거리는 약 {d:.2f}미터입니다."
    return lab if lang == "en" else KO_LABEL[lab]

def load(split):
    out = []
    for r in csv.DictReader(open(os.path.join(a.src, f"{split}.csv"), encoding="utf-8")):
        d = float(r["skinned_distance_m"] if a.gt == "skinned" else r["proxy_distance_m"])
        ip = r["image_path"]
        cands = [ip, os.path.join(a.src, ip), os.path.join(a.src, "images", os.path.basename(ip))]
        img = next((c for c in cands if os.path.exists(c)), cands[-1])
        out.append(dict(sid=r["sample_id"], img=img, d=d, lab=label_of(d), csv_lab=r.get("skin_label", "")))
    return out

def gen(sub, n):
    rng = random.Random(n)
    for r in sub:
        b = open(r["img"], "rb").read()
        for kind, lang in KINDS:
            yield {"images": [{"bytes": b, "path": None}],
                   "prompt": [{"role": "user", "content": [{"type": "image", "text": None},
                                                           {"type": "text", "text": rng.choice(Q[(kind, lang)])}]}],
                   "completion": [{"role": "assistant", "content": [{"type": "text", "text": answer(kind, lang, r["d"], r["lab"])}]}]}

stats = {"gt": a.gt, "src": a.src}
splits = {s: load(s) for s in ("train", "val", "test")}
for s, rows in splits.items():
    miss = [r["img"] for r in rows if not os.path.exists(r["img"])]
    stats[s] = dict(n=len(rows), missing_images=len(miss),
                    label_mismatch_vs_csv=sum(r["lab"] != r["csv_lab"] for r in rows if r["csv_lab"]),
                    labels={l: sum(r["lab"] == l for r in rows) for l in ("danger", "caution", "safe")})
    if miss: print(f"[경고] {s}: 이미지 없음 {len(miss)}개, 예: {miss[0]}")

for s in ("val", "test"):
    with open(os.path.join(a.out, f"eval_{s}.jsonl"), "w", encoding="utf-8") as f:
        for r in splits[s]:
            if not os.path.exists(r["img"]): continue
            for kind, lang in KINDS:
                f.write(json.dumps(dict(id=f"{r['sid']}_{kind}_{lang}", split=s, image=r["img"], kind=kind, lang=lang,
                                        question=Q[(kind, lang)][0], gt_m=r["d"], gt_label=r["lab"]), ensure_ascii=False) + "\n")

MSG = [{"role": Value("string"), "content": [{"type": Value("string"), "text": Value("string")}]}]
FEAT = Features({"images": [Image()], "prompt": MSG, "completion": MSG})
train = [r for r in splits["train"] if os.path.exists(r["img"])]
random.Random(0).shuffle(train)
for n in (25, 50, 105):
    sub = train[:n]
    ds = Dataset.from_generator(gen, gen_kwargs={"sub": sub, "n": n}, features=FEAT)
    ds.save_to_disk(os.path.join(a.out, f"train_n{n}"))
    stats[f"train_n{n}"] = dict(images=len(sub), examples=len(ds))
json.dump(stats, open(os.path.join(a.out, "prep_stats.json"), "w"), indent=2, ensure_ascii=False)
print(json.dumps(stats, indent=2, ensure_ascii=False))
