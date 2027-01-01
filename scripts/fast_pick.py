"""Pick the fastest checkpoint that keeps success (overnight fs* runs).

    python scripts/fast_pick.py --evals results/fast/eval_fs1_studio.jsonl --gen-prefix results/gen/fs1_studio_ --base CKPT \
        --cands CKPT [CKPT ...] [--margin 0.05] [--top 3] [--stage rank|final]

stage rank: candidates whose fast-set success (mean over the seeds evaluated) is at least base - margin, sorted by fast-set s per gate;
prints the top N paths (one per line) for the old_hard check.
stage final: of those, the ones whose old_hard success (gen_suite json, mean of s11/s12) is also at least base - margin; prints the
fastest (fast-set s per gate) and writes a JSON summary to --summary. Falls back to the base if none qualifies.
"""
import argparse, json, os, sys


def tag(ck):
    return ck.replace("runs/", "").replace("/", "_").replace(".pt", "")


def fast_rows(path):
    rows = {}
    for l in open(path):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if r.get("set") == "fast":
            rows.setdefault(r["checkpoint"], {})[r["seed"]] = r
    return rows


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summary(ck, rows):
    rs = list(rows.get(ck, {}).values())
    if not rs:
        return None
    return dict(success=mean([r["success_rate"] for r in rs]), s_per_gate=mean([r["s_per_gate"] for r in rs]),
                pl3_time=mean([r["pl3"]["time"].get("mean") for r in rs]), split_time=mean([r["split"]["time"].get("mean") for r in rs]),
                avg_speed=mean([r.get("avg_speed_success") for r in rs]), seeds=len(rs))


def old_hard(ck, prefix):
    p = prefix + tag(ck) + ".json"
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    return mean([r.get(f"old_hard_s{s}", {}).get("success") for s in (11, 12)])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--evals", required=True)
    p.add_argument("--gen-prefix", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--cands", nargs="+", required=True)
    p.add_argument("--margin", type=float, default=0.05)
    p.add_argument("--top", type=int, default=3)
    p.add_argument("--stage", default="rank")
    p.add_argument("--summary", default=None)
    a = p.parse_args()
    rows = fast_rows(a.evals)
    b = summary(a.base, rows)
    assert b is not None, "base not evaluated on the fast set"
    ok = []
    for c in a.cands:
        s = summary(c, rows)
        if s and s["success"] >= b["success"] - a.margin:
            ok.append((s["s_per_gate"], c, s))
    ok.sort()
    if a.stage == "rank":
        for _, c, _ in ok[:a.top]:
            print(c)
        sys.exit(0)
    bo = old_hard(a.base, a.gen_prefix)
    fin = [(spg, c, s, old_hard(c, a.gen_prefix)) for spg, c, s in ok]
    fin = [x for x in fin if x[3] is not None and bo is not None and x[3] >= bo - a.margin]
    pick = fin[0][1] if fin else a.base
    out = dict(pick=pick, base=a.base, base_fast=b, base_old_hard=bo, margin=a.margin,
               qualified=[dict(checkpoint=c, fast=s, old_hard=o) for _, c, s, o in fin],
               all=[dict(checkpoint=c, fast=summary(c, rows), old_hard=old_hard(c, a.gen_prefix)) for c in a.cands])
    if a.summary:
        json.dump(out, open(a.summary, "w"), indent=1)
    print(pick)
