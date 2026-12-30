# 5유형 간이 채점: 서영 평가 코드 결과(pred) + 서영 test QA 정답을 qa_id로 맞춤
#  사용법: python3 eval/score_qa5.py [run_name ...]   (기본: v63test_qa5_B1v2 mt4test_qa5_B1v2)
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
def first(t, table):
    c = [(m.start(), k) for k, p in table for m in [re.search(p, t, re.I)] if m]
    return min(c)[1] if c else None
ZONE = [("danger", r"danger|위험"), ("caution", r"caution|주의"), ("safe", r"\bsafe\b|안전")]
DIRS = [("right", r"right|오른쪽"), ("left", r"left|왼쪽"), ("front", r"front|앞"), ("behind", r"behind|back|뒤")]
comp = lambda t: re.sub(r"\s+", "_", t.strip().strip('"').lower())

def f1(pairs, L):
    tp = sum(p == L and g == L for p, g in pairs); fp = sum(p == L and g != L for p, g in pairs)
    fn = sum(p != L and g == L for p, g in pairs)
    pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0
avg = lambda x: sum(x) / len(x) if x else float("nan")

runs = sys.argv[1:] or ["v63test_qa5_B1v2", "mt4test_qa5_B1v2"]
for run in runs:
    print(f"\n### {run}")
    print(f"{'model':30} {'lang':4} | {'거리MAE':>7} {'±25%':>5} | {'구역정확':>6} {'F1':>5} {'danger':>6} | {'방향':>5} | {'링크':>5} {'(payload)':>9} | {'설명MAE':>7} {'설명구역':>6} | 실패")
    for d in sorted(glob.glob(f"{PRED}/{run}/*/")):
        tag = os.path.basename(d.rstrip("/"))
        for lang in ("en", "ko"):
            f = f"{d}preds_v46_B1_{lang}.jsonl"
            if not os.path.exists(f): continue
            S = {k: [] for k in ("dist", "zone", "dir", "comp", "comp_pl", "exd", "exz")}; bad = 0
            for l in open(f, encoding="utf-8"):
                r = json.loads(l); g = GT.get(r["qa_id"])
                if r.get("run_status", "OK") != "OK": bad += 1
                if g is None: continue
                a, t = ans(r.get("pred")), g["qa_type"]
                if t == "distance":
                    S["dist"].append((meters(a), g["gt_numeric_m"]))
                elif t == "zone":
                    S["zone"].append((first(a, ZONE), first(g["answer"], ZONE)))
                elif t == "relative_position":
                    S["dir"].append(first(a, DIRS) == first(g["answer"], DIRS))
                elif t == "closest_robot":
                    ok = comp(a) == comp(g["answer"])
                    S["comp_pl" if "payload" in g["answer"].lower() else "comp"].append(ok)
                elif t == "explanation":
                    p, gm = meters(a), meters(g["answer"])
                    if p is not None and gm is not None: S["exd"].append(abs(p - gm))
                    S["exz"].append(first(a, ZONE) == first(g["answer"], ZONE))
            dd = [(p, gt) for p, gt in S["dist"] if p is not None]
            mae = avg([abs(p - gt) for p, gt in dd])
            w25 = sum(abs(p - gt) / max(gt, 0.05) <= 0.25 for p, gt in dd) / max(len(S["dist"]), 1)
            zp = S["zone"]; zacc = avg([p == g for p, g in zp])
            mf1 = avg([f1(zp, L) for L in ("danger", "caution", "safe")])
            dz = [p for p, g in zp if g == "danger"]; drec = avg([p == "danger" for p in dz])
            pl = f"{avg(S['comp_pl']):.2f}({len(S['comp_pl'])})" if S["comp_pl"] else "-"
            print(f"{tag:30} {lang:4} | {mae:7.3f} {w25:5.2f} | {zacc:6.2f} {mf1:5.2f} {drec:6.2f} | "
                  f"{avg(S['dir']):5.2f} | {avg(S['comp']):5.2f} {pl:>9} | {avg(S['exd']):7.3f} {avg(S['exz']):6.2f} | {bad}")
