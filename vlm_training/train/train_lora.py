import argparse, json, os, threading, time
from datetime import datetime

import pynvml
import torch
from datasets import load_from_disk
from peft import LoraConfig
from transformers import AutoModelForImageTextToText, AutoProcessor
from trl import SFTConfig, SFTTrainer


class GpuSampler(threading.Thread):
    def __init__(self, interval=5):
        super().__init__(daemon=True)
        self.interval, self.util, self.mem = interval, [], []
        self.stop_evt = threading.Event()
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(0)

    def run(self):
        while not self.stop_evt.is_set():
            self.util.append(pynvml.nvmlDeviceGetUtilizationRates(self.h).gpu)
            self.mem.append(pynvml.nvmlDeviceGetMemoryInfo(self.h).used / 2**30)
            self.stop_evt.wait(self.interval)

    def finish(self):
        self.stop_evt.set()
        self.join()
        n = max(len(self.util), 1)
        return dict(gpu_util_avg=round(sum(self.util) / n, 1),
                    gpu_util_max=max(self.util, default=0),
                    gpu_mem_peak_gb=round(max(self.mem, default=0), 1))


p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
p.add_argument("--data", default="/nfs/team/vlm-proximity/processed/sat_static_20k")
p.add_argument("--out", required=True)
p.add_argument("--rank", type=int, default=16)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--epochs", type=float, default=1)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--grad_accum", type=int, default=2)
p.add_argument("--max_steps", type=int, default=-1)  # 시험 실행 때 20 정도
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

processor = AutoProcessor.from_pretrained(a.model)
model = AutoModelForImageTextToText.from_pretrained(
    a.model, dtype=torch.bfloat16, attn_implementation="sdpa")

lora = LoraConfig(
    r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
    # 언어 모델 선형층만 (비전 인코더 'visual'은 제외 → 고정)
    target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")

import math
steps_per_epoch = math.ceil(len(load_from_disk(a.data)) / (a.bs * a.grad_accum))
total_steps = a.max_steps if a.max_steps > 0 else math.ceil(steps_per_epoch * a.epochs)
WARMUP = max(1, int(0.03 * total_steps))
print(f"total_steps={total_steps}, warmup_steps={WARMUP}")
cfg = SFTConfig(
    output_dir=a.out, num_train_epochs=a.epochs, max_steps=a.max_steps,
    per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.grad_accum,
    learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=WARMUP,
    bf16=True, gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    max_length=None,  # 이미지 토큰이 잘리지 않게
    logging_steps=10, save_steps=500, save_total_limit=2,
    dataloader_num_workers=4, report_to="none", seed=a.seed)

ds = load_from_disk(a.data)
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds,
                     processing_class=processor, peft_config=lora)
trainer.model.print_trainable_parameters()

start = datetime.now().isoformat(timespec="seconds")
sampler = GpuSampler(interval=5)
sampler.start()
t = time.time()
result = trainer.train()
gpu = sampler.finish()
trainer.save_model(os.path.join(a.out, "final"))
processor.save_pretrained(os.path.join(a.out, "final"))

summary = dict(model=a.model, data=a.data, n=len(ds), rank=a.rank, lr=a.lr, epochs=a.epochs,
               bs=a.bs, grad_accum=a.grad_accum, max_steps=a.max_steps, start=start,
               end=datetime.now().isoformat(timespec="seconds"),
               wall_s=round(time.time() - t, 1), **result.metrics, **gpu)
json.dump(summary, open(os.path.join(a.out, "train_summary.json"), "w"), indent=2, ensure_ascii=False)
print(json.dumps(summary, indent=2, ensure_ascii=False))
