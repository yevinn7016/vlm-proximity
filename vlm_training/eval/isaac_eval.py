# Isaac 근접 QA 평가: 모델 답만 저장 (채점은 eval/score_isaac.py)
import argparse, base64, io, json, os, time
from PIL import Image
from vllm import LLM, SamplingParams

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--tag", default=None)
p.add_argument("--run_name", default="isaac_v1")
p.add_argument("--data", default="/nfs/team/vlm-proximity/processed/isaac_v46")
p.add_argument("--splits", nargs="+", default=["val", "test"])
p.add_argument("--limit", type=int, default=0)
p.add_argument("--max_side", type=int, default=1280)
p.add_argument("--max_tokens", type=int, default=256)
p.add_argument("--gpu_mem", type=float, default=0.85)
p.add_argument("--trust_remote_code", action="store_true")
p.add_argument("--no_think", action="store_true")
p.add_argument("--out_root", default="/nfs/team/vlm-proximity/predictions")
a = p.parse_args()

def to_uri(path):
    img = Image.open(path).convert("RGB")
    s = a.max_side / max(img.size)
    if s < 1: img = img.resize((round(img.width * s), round(img.height * s)), Image.BICUBIC)
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=95)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

rows = []
for s in a.splits:
    rows += [json.loads(l) for l in open(os.path.join(a.data, f"eval_{s}.jsonl"), encoding="utf-8")]
if a.limit: rows = rows[:a.limit]
tag = a.tag or os.path.basename(a.model.rstrip("/"))
out_dir = os.path.join(a.out_root, a.run_name, tag); os.makedirs(out_dir, exist_ok=True)

llm = LLM(model=a.model, max_model_len=8192, gpu_memory_utilization=a.gpu_mem,
          trust_remote_code=a.trust_remote_code, limit_mm_per_prompt={"image": 1}, seed=0)
sp = SamplingParams(temperature=0, max_tokens=a.max_tokens)
cache, convs = {}, []
for r in rows:
    if r["image"] not in cache: cache[r["image"]] = to_uri(r["image"])
    convs.append([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": cache[r["image"]]}},
                                               {"type": "text", "text": r["question"]}]}])
t0 = time.time()
outs = llm.chat(convs, sp, use_tqdm=True,
                chat_template_kwargs={"enable_thinking": False} if a.no_think else None)
with open(os.path.join(out_dir, "preds_isaac.jsonl"), "w", encoding="utf-8") as f:
    for r, o in zip(rows, outs):
        f.write(json.dumps(r | {"pred": o.outputs[0].text.strip()}, ensure_ascii=False) + "\n")
print(f"완료: {len(rows)}문항, {time.time() - t0:.0f}초 → {out_dir}")
