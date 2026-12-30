# C의 v46 5유형 한·영 QA → LoRA 학습 형식
#  입력: C의 prompt_builder.build_prompt(qa, "B1", metadata) — 평가와 동일한 B1 v2 프롬프트
#  타깃: {"answer": "<C의 answer>"}  (B1 v2가 요구하는 JSON 형식)
import argparse, collections, json, os, sys
sys.path.insert(0, "/workspace/vlm-proximity/C_week03/baseline")
from prompt_builder import build_prompt, prompt_version
from datasets import Dataset, Features, Image, Value

p = argparse.ArgumentParser()
p.add_argument("--qa", default="/workspace/vlm-proximity/scratch/chaewon/v46_qa5/B_P1_v46_train_val_5types_20261202/v46_train_5types_ko_en.jsonl")
p.add_argument("--src", default="/workspace/vlm-proximity/scratch/yebin/sim_dev/outputs/nvidia_pick_place/v46_dataset_150")
p.add_argument("--out", default="/nfs/team/vlm-proximity/processed/isaac_v46_qa5/train")
p.add_argument("--split", default="train")
a = p.parse_args()

rows = [json.loads(l) for l in open(a.qa, encoding="utf-8")]
bad_split = [r["qa_id"] for r in rows if r["split"] != a.split]
assert not bad_split, f"{a.split}가 아닌 행 {len(bad_split)}개: {bad_split[:3]}"

def img_of(r):
    ip = r["image_path"]
    c = [ip, os.path.join(a.src, ip), os.path.join(a.src, "images", os.path.basename(ip))]
    return next((x for x in c if os.path.exists(x)), None)

def meta_of(sid):
    f = os.path.join(a.src, "metadata", f"{sid}.json")
    return json.load(open(f, encoding="utf-8")) if os.path.exists(f) else {}

ex, miss, leak, nometa = [], 0, 0, 0
for r in rows:
    img = img_of(r)
    if img is None: miss += 1; continue
    meta = meta_of(r["sample_id"]); nometa += (not meta)
    text = build_prompt(r, "B1", meta)
    g = r.get("gt_numeric_m")
    if g is not None and (f"{g:.3f}" in text or f"{g:.4f}" in text): leak += 1   # 정답 숫자가 프롬프트에 들어갔는지
    ex.append(dict(img=img, text=text, target=json.dumps({"answer": r["answer"]}, ensure_ascii=False),
                   qa_type=r["qa_type"], lang=r["language"]))

stats = dict(qa=a.qa, split=a.split, rows=len(rows), examples=len(ex), missing_images=miss,
             gt_leak_in_prompt=leak, no_metadata=nometa, images=len({e["img"] for e in ex}),
             prompt_version=prompt_version("B1"),
             by_type=dict(collections.Counter(f"{e['qa_type']}_{e['lang']}" for e in ex)))

cache = {}
def gen():
    for e in ex:
        if e["img"] not in cache: cache[e["img"]] = open(e["img"], "rb").read()
        yield {"images": [{"bytes": cache[e["img"]], "path": None}],
               "prompt": [{"role": "user", "content": [{"type": "image", "text": None},
                                                       {"type": "text", "text": e["text"]}]}],
               "completion": [{"role": "assistant", "content": [{"type": "text", "text": e["target"]}]}]}

MSG = [{"role": Value("string"), "content": [{"type": Value("string"), "text": Value("string")}]}]
ds = Dataset.from_generator(gen, features=Features({"images": [Image()], "prompt": MSG, "completion": MSG}))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
ds.save_to_disk(a.out)
json.dump(stats, open(a.out + "_stats.json", "w"), ensure_ascii=False, indent=2)
print(json.dumps(stats, ensure_ascii=False, indent=2))

seen = set()   # 유형별 예시 1개씩 (한국어)
for e in ex:
    if e["lang"] == "ko" and e["qa_type"] not in seen:
        seen.add(e["qa_type"])
        print(f"\n===== [{e['qa_type']}] 입력 =====\n{e['text']}\n----- 타깃 -----\n{e['target']}")
