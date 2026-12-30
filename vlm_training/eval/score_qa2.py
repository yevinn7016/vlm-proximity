# 2유형(distance·zone) 채점: 서영 평가 코드 결과(preds_v46_B1_*.jsonl) + qa2 정답을 qa_id로 맞춤
#  사용법: python3 eval/score_qa2.py [run_name ...]   (기본: v63test_qa2_B1v2 mt4test_qa2_B1v2)
import glob, json, os, re, sys
PRED, Q2 = "/nfs/team/vlm-proximity/predictions", "/nfs/team/vlm-proximity/processed/qa2"
GT = {}
for f in glob.glob(f"{Q2}/*_qa2_ko_en.jsonl"):
    for l in open(f, encoding="utf-8"):
        r = json.loads(l); GT[r["qa_id"]] = r
KEYS = ["raw_output", "output_text", "output", "prediction", "pred", "response",
        "model_output", "generated_text", "raw_response", "answer_text"]
def text_of(r):
    for k in KEYS:
        if isinstance(r.get(k), str): return k, r[k]
    return None, None
def ans_of(t):
    m = re.search(r'"answer"\s*:\s*"([^"]*)"', t)
    return m.group(1) if m else t
NUM = re.compile(r"(\d+(?:\.\d+)?)\s*(cm|mm|센티미터|밀리미터|m|미터)?")
def meters(t):
    m = NUM.search(t)
    if not m: return None
    v, u = float(m.group(1)), (m.group(2) or "m")
    return v * 0.01 if u in ("cm", "센티미터") else v * 0.001 if u in ("mm", "밀리미터") else v
LAB = [("danger", r"danger|위험"), ("caution", r"caution|주의"), ("safe", r"\bsafe\b|안전")]
def lab(t):
    c = [(m.start(), k) for k, p in LAB for m in [re.search(p, t, re.I)] if m]
    return min(c)[1] if c else None
lab_d = lambda d: "danger" if d < 0.5 else ("caution" if d < 1.0 else "safe")
def f1(pairs, L):
    tp = sum(p == L and g == L for p, g in pairs); fp = sum(p == L and g != L for p, g in pairs)
    fn = sum(p != L and g == L for p, g in pairs)
    pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0

runs = sys.argv[1:] or ["v63test_qa2_B1v2", "mt4test_qa2_B1v2"]
used = set()
for run in runs:
    print(f"\n### {run}")
    print(f"{'model':34} {'lang':4} {'n':>4} {'숫자응답':>6} {'MAE(m)':>7} {'±25%':>6} {'예측종류':>6} {'위험도정확':>8} {'Macro-F1':>8} {'danger재현':>8} {'거리→위험도':>9}")
    for d in sorted(glob.glob(f"{PRED}/{run}/*/")):
        tag = os.path.basename(d.rstrip("/"))
        for lang in ("en", "ko"):
            f = f"{d}preds_v46_B1_{lang}.jsonl"
            if not os.path.exists(f): continue
            D, Z = [], []
            for l in open(f, encoding="utf-8"):
                r = json.loads(l); g = GT.get(r["qa_id"])
                k, t = text_of(r); used.add(k)
                if g is None or t is None:
                    if t is None and len(used) == 1: print("  [답 칸을 못 찾음] 칸 목록:", list(r))
                    continue
                (D if g["qa_type"] == "distance" else Z).append((ans_of(t), g))
            n = max(len(D), 1)
            got = [(p, g) for p, g in ((meters(a), g) for a, g in D) if p is not None]
            mae = sum(abs(p - g["gt_numeric_m"]) for p, g in got) / max(len(got), 1)
            within = sum(abs(p - g["gt_numeric_m"]) / max(g["gt_numeric_m"], 0.05) <= 0.25 for p, g in got) / n
            kinds = len({round(p, 2) for p, _ in got})
            pairs = [(lab(a), g["gt_label"]) for a, g in Z]
            acc = sum(p == g for p, g in pairs) / max(len(pairs), 1)
            mf1 = sum(f1(pairs, L) for L in ("danger", "caution", "safe")) / 3
            dz = [p for p, g in pairs if g == "danger"]
            drec = sum(p == "danger" for p in dz) / max(len(dz), 1)
            l2 = sum(lab_d(p) == lab_d(g["gt_numeric_m"]) for p, g in got) / n
            print(f"{tag:34} {lang:4} {len(D):4} {len(got)/n:6.2f} {mae:7.3f} {within:6.3f} {kinds:6d} {acc:8.3f} {mf1:8.3f} {drec:8.3f} {l2:9.3f}")
print("\n답이 저장된 칸:", used)
