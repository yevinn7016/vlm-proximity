# 5유형 결과 추가 분석 (CPU): ① 정답 거리 구간별 오차 ② 거리로 위험도 판정(기준 바꿔 보기) ③ 최근접 링크 큰 부위 채점
#  사용법: python3 eval/analyze_qa5.py [run_name ...]   (기본: v63test_qa5_B1v2 mt4test_qa5_B1v2)
import glob, json, os, re, sys
PRED = "/nfs/team/vlm-proximity/predictions"
R = "/workspace/vlm-proximity/scratch/chaewon/qa5_v63mt/v63_MT_v4_QA5_BECA084EB8BAC_ECB59CECA285_20261221"
GT = {}
for f in glob.glob(f"{R}/*/qa/*_qa5_ko_en.jsonl"):
    for l in open(f, encoding="utf-8"):
        r = json.loads(l); GT[r["qa_id"]] = r

def ans(t):
    m = re.search(r'"answer"\s*:\s*"([^"]*)"', t or "")
    return m.group(1) if m else (t or "")
NUM = re.compile(r"(\d+(?:\.\d+)?)\s*(cm|mm|센티미터|밀리미터|m|미터)?")
def meters(t):
    m = NUM.search(t)
    if not m: return None
    v, u = float(m.group(1)), (m.group(2) or "m")
    return v * 0.01 if u in ("cm", "센티미터") else v * 0.001 if u in ("mm", "밀리미터") else v
ZONE = [("danger", r"danger|위험"), ("caution", r"caution|주의"), ("safe", r"\bsafe\b|안전")]
def first(t, table):
    c = [(m.start(), k) for k, p in table for m in [re.search(p, t, re.I)] if m]
    return min(c)[1] if c else None
def group(t):   # 링크 이름 → 큰 부위
    t = t.lower()
    if any(k in t for k in ("payload", "cube", "물체", "페이로드", "큐브")): return "payload"
    if any(k in t for k in ("knuckle", "finger", "pad", "gripper", "robotiq", "tool", "end_effector", "tcp", "그리퍼", "집게", "손가락", "엔드")): return "gripper"
    if any(k in t for k in ("wrist", "손목")): return "wrist"
    if any(k in t for k in ("upper_arm", "forearm", "shoulder", "base", "world", "elbow", "arm", "팔", "어깨", "상완", "전완", "베이스")): return "arm"
    return "other"
comp = lambda t: re.sub(r"\s+", "_", t.strip().strip('"').lower())
avg = lambda x: sum(x) / len(x) if x else float("nan")
BINS = [(0, 0.5), (0.5, 1.0), (1.0, 1.36), (1.36, 99)]
zone_of = lambda d, t: "danger" if d < t else ("caution" if d < 1.0 else "safe")

def load(run):
    out = {}
    for d in sorted(glob.glob(f"{PRED}/{run}/*/")):
        tag = os.path.basename(d.rstrip("/")); rows = []
        for lang in ("en", "ko"):
            f = f"{d}preds_v46_B1_{lang}.jsonl"
            if os.path.exists(f):
                for l in open(f, encoding="utf-8"):
                    r = json.loads(l); g = GT.get(r["qa_id"])
                    if g: rows.append((ans(r.get("pred")), g))
        out[tag] = rows
    return out

for run in (sys.argv[1:] or ["v63test_qa5_B1v2", "mt4test_qa5_B1v2"]):
    data = load(run)
    print(f"\n################ {run}  (한·영 합산)")

    print("\n[1] 정답 거리 구간별 오차 — MAE(m) / 편향(예측−정답, +면 멀게 봄) / 문항 수")
    print(f"{'model':30} " + " ".join(f"{(str(a) + '~' + (str(b) if b < 99 else '') + 'm'):>22}" for a, b in BINS))
    for tag, rows in data.items():
        D = [(meters(a), g["gt_numeric_m"]) for a, g in rows if g["qa_type"] == "distance"]
        D = [(p, t) for p, t in D if p is not None]
        cells = []
        for a, b in BINS:
            S = [(p, t) for p, t in D if a <= t < b]
            cells.append(f"{avg([abs(p-t) for p,t in S]):6.3f} / {avg([p-t for p,t in S]):+6.3f} / {len(S):3d}" if S else f"{'-':>22}")
        print(f"{tag:30} " + " ".join(f"{c:>22}" for c in cells))

    print("\n[2] 위험도 판정 비교 — 정확도 / danger 재현율 / danger 정밀도")
    print(f"{'model':30} {'직접 물음':>20} {'거리→판정 0.50m':>20} {'0.55m':>20} {'0.60m':>20}")
    for tag, rows in data.items():
        Z = [(first(a, ZONE), first(g["answer"], ZONE)) for a, g in rows if g["qa_type"] == "zone"]
        D = [(meters(a), g["gt_numeric_m"]) for a, g in rows if g["qa_type"] == "distance"]
        D = [(p, t) for p, t in D if p is not None]
        def stat(pairs):
            acc = avg([p == g for p, g in pairs])
            rec = avg([p == "danger" for p, g in pairs if g == "danger"])
            pre = avg([g == "danger" for p, g in pairs if p == "danger"])
            return f"{acc:.2f} / {rec:.2f} / {pre:.2f}"
        cols = [stat(Z)] + [stat([(zone_of(p, th), zone_of(t, 0.5)) for p, t in D]) for th in (0.50, 0.55, 0.60)]
        print(f"{tag:30} " + " ".join(f"{c:>20}" for c in cols))

    print("\n[3] 최근접 링크 — 정확한 이름 / 큰 부위(팔·손목·그리퍼·물체) / 문항 수, 정답 부위 분포")
    for tag, rows in data.items():
        C = [(a, g["answer"]) for a, g in rows if g["qa_type"] == "closest_robot"]
        ex = avg([comp(a) == comp(g) for a, g in C]); co = avg([group(a) == group(g) for a, g in C])
        dist = {}
        for _, g in C: dist[group(g)] = dist.get(group(g), 0) + 1
        print(f"{tag:30} 정확 {ex:.2f} / 큰 부위 {co:.2f} / {len(C)}  정답 분포 {dist}")
