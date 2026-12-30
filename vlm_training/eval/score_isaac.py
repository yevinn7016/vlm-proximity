# Isaac 근접 QA 채점: 거리(단위 포함 응답률, ±25%, 평균 오차), 위험도(직접 분류, 거리에서 환산)
import glob, json, re, sys
ROOT = "/nfs/team/vlm-proximity/predictions"
UNIT = [(r"millimet(?:er|re)s?|mm|밀리미터", 0.001), (r"centimet(?:er|re)s?|cm|센티미터|센티", 0.01),
        (r"met(?:er|re)s?|m|미터", 1.0), (r"inch(?:es)?|인치", 0.0254), (r"feet|foot|ft|피트", 0.3048)]
NUM_UNIT = re.compile(r"(\d+(?:\.\d+)?)\s*(" + "|".join(u for u, _ in UNIT) + r")(?![A-Za-z])", re.I)
LAB = [("danger", r"danger|위험"), ("caution", r"caution|주의"), ("safe", r"\bsafe\b|안전")]
lab_d = lambda d: "danger" if d < 0.5 else ("caution" if d < 1.0 else "safe")

def to_m(t):
    m = NUM_UNIT.search(t)
    if not m: return None
    for pat, f in UNIT:
        if re.fullmatch(pat, m.group(2), re.I): return float(m.group(1)) * f

def lab_of(t):
    c = [(m.start(), k) for k, pat in LAB for m in [re.search(pat, t, re.I)] if m]
    return min(c)[1] if c else None

show_smoke = "--all" in sys.argv
print(f"{'run':14} {'model':42} {'lang':4} {'img':>4} {'단위응답':>7} {'±25%':>6} {'평균오차m':>8} {'위험도':>6} {'거리→위험도':>10}")
for f in sorted(glob.glob(f"{ROOT}/*/*/preds_isaac.jsonl")):
    run, model = f.split("/")[-3], f.split("/")[-2]
    if run == "smoke" and not show_smoke: continue
    rows = [json.loads(l) for l in open(f, encoding="utf-8")]
    for lang in ("en", "ko"):
        D = [r for r in rows if r["kind"] == "dist" and r["lang"] == lang]
        L = [r for r in rows if r["kind"] == "label" and r["lang"] == lang]
        if not D and not L: continue
        pv = [(to_m(r["pred"]), r) for r in D]
        ok = [(p, r) for p, r in pv if p is not None]
        n = max(len(D), 1)
        within = sum(abs(p - r["gt_m"]) / r["gt_m"] <= 0.25 for p, r in ok) / n
        mae = sum(abs(p - r["gt_m"]) for p, r in ok) / max(len(ok), 1)
        lab = sum(lab_of(r["pred"]) == r["gt_label"] for r in L) / max(len(L), 1)
        l2 = sum(lab_d(p) == r["gt_label"] for p, r in ok) / n
        print(f"{run:14} {model:42} {lang:4} {len(D):4} {len(ok)/n:7.2f} {within:6.3f} {mae:8.3f} {lab:6.3f} {l2:10.3f}")
