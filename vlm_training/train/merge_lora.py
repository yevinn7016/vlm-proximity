import argparse, os, sys, torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

p = argparse.ArgumentParser()
p.add_argument("--base", default="Qwen/Qwen3-VL-4B-Instruct")
p.add_argument("--adapter", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
if not os.path.isdir(a.adapter):
    sys.exit(f"adapter 없음: {a.adapter} (학습 실패?) — 병합 건너뜀")

base = AutoModelForImageTextToText.from_pretrained(a.base, dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
model.save_pretrained(a.out)
AutoProcessor.from_pretrained(a.base).save_pretrained(a.out)
print("merged ->", a.out)
