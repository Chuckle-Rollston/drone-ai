"""Report for the hard-course teachers (24 Dec 2026): table, pass rule against the base, final pick.

    python scripts/hard_report.py --evals results/hard/eval_studio.jsonl --base runs/fs3a/ckpt_01000.pt --runs hd1a hd1b \
        --json runs/hard/report.json --md runs/hard/report.md

Rows: every checkpoint in the evals file of the base and the runs (mean over the seeds present). Columns: hard set success / s per gate
/ lap, multi-loop and hairpin completion and time, fast-set success and s per gate, split set success, pl3 element rate, old_hard and
gen2 (results/gen/fs_studio_<run>_ckpt_<it>.json). Pass rule against the base: old_hard and gen2 within 2 points, pl3 element rate on
the pl3 set >= 88 %, split set success within 3 points. Final: the passing checkpoint with the highest hard-set success (ties: lower s
per gate); if none passes, the highest hard-set success among the checkpoints with old_hard/gen2, marked FAILED.
"""
import argparse, json, os, re
from collections import defaultdict


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def gen_file(ck):
    t = re.sub(r"\.pt$", "", ck.replace("runs/", "").replace("/", "_"))
    return f"results/gen/fs_studio_{t}.json"


def collect(evals):
    rows = defaultdict(lambda: defaultdict(list))
    for line in open(evals):
        r = json.loads(line)
        ck, s = r["checkpoint"], r["set"]
        d = rows[ck]
        d[f"{s}.success"].append(r["success_rate"])
        d[f"{s}.spg"].append(r.get("s_per_gate"))
        d[f"{s}.lap"].append(r.get("avg_lap_s"))
        for e in ("pl3", "mloop", "split", "hairpin"):
            if e in r:
                d[f"{s}.{e}.rate"].append(r[e]["rate"])
                d[f"{s}.{e}.time"].append(r[e]["time"].get("mean"))
        for c, v in r.get("by_category", {}).items():
            d[f"{s}.cat.{c}"].append(v["success"])
    out = {}
    for ck, d in rows.items():
        o = {k: mean(v) for k, v in d.items()}
        o["seeds"] = max(len(v) for v in d.values())
        g = gen_file(ck)
        if os.path.exists(g):
            j = json.load(open(g))
            oh = [j[k]["success"] for k in ("old_hard_s11", "old_hard_s12") if k in j]
            g2 = [j[k]["success_rate"] for k in ("gen2_s11", "gen2_s12") if k in j]
            o["old_hard"], o["gen2"] = mean(oh), mean(g2)
        out[ck] = o
    return out


def passes(o, b):
    why = []
    for k, tol in (("old_hard", 0.02), ("gen2", 0.02)):
        if o.get(k) is None or b.get(k) is None:
            return None, ["no old_hard/gen2"]
        if o[k] < b[k] - tol:
            why.append(f"{k} {o[k] * 100:.1f} < base {b[k] * 100:.1f} - {tol * 100:.0f}")
    pe = o.get("pl3.pl3.rate")
    if pe is None or pe < 0.88:
        why.append(f"pl3 element {pe}")
    if o.get("split.success") is None or b.get("split.success") is None or o["split.success"] < b["split.success"] - 0.03:
        why.append(f"split-S {o.get('split.success')} vs base {b.get('split.success')}")
    return not why, why


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--evals", default="results/hard/eval_studio.jsonl")
    p.add_argument("--base", default="runs/fs3a/ckpt_01000.pt")
    p.add_argument("--runs", nargs="*", default=["hd1a", "hd1b"])
    p.add_argument("--json", default="runs/hard/report.json")
    p.add_argument("--md", default="runs/hard/report.md")
    a = p.parse_args()
    rows = collect(a.evals)
    b = rows.get(a.base, {})
    keep = [ck for ck in rows if ck == a.base or any(f"/{r}/" in ck or f"/{r}_" in ck for r in a.runs)]
    keep.sort(key=lambda c: (c != a.base, c))
    pc = lambda v: f"{v * 100:.1f}" if v is not None else "-"
    f3 = lambda v: f"{v:.3f}" if v is not None else "-"
    lines = ["| checkpoint | seeds | hard % | hard s/gate | hard lap s | moving % | long % | mloop rate / time s | hairpin rate / time s "
             "| fast % / s/gate | split % | pl3 element % | old_hard % | gen2 % | pass |", "|" + "---|" * 15]
    res = {}
    for ck in keep:
        o = rows[ck]
        ok, why = passes(o, b) if ck != a.base else (None, ["base"])
        res[ck] = dict(o, passes=ok, why=why)
        lines.append(f"| `{ck}` | {o['seeds']} | {pc(o.get('hard.success'))} | {f3(o.get('hard.spg'))} | {f3(o.get('hard.lap'))} "
                     f"| {pc(o.get('hard.cat.moving'))} | {pc(o.get('hard.cat.long'))} "
                     f"| {pc(o.get('hard.mloop.rate'))} / {f3(o.get('hard.mloop.time'))} | {pc(o.get('hard.hairpin.rate'))} / {f3(o.get('hard.hairpin.time'))} "
                     f"| {pc(o.get('fast.success'))} / {f3(o.get('fast.spg'))} | {pc(o.get('split.success'))} | {pc(o.get('pl3.pl3.rate'))} "
                     f"| {pc(o.get('old_hard'))} | {pc(o.get('gen2'))} | {'base' if ck == a.base else ('yes' if ok else ('-' if ok is None else 'no: ' + '; '.join(why)))} |")
    cand = [ck for ck in keep if ck != a.base and res[ck]["passes"]]
    status = "PASS"
    if not cand:
        cand = [ck for ck in keep if ck != a.base and res[ck].get("old_hard") is not None]
        status = "FAILED"
    final = max(cand, key=lambda c: (res[c].get("hard.success") or 0, -(res[c].get("hard.spg") or 9))) if cand else None
    out = dict(base=a.base, final=final, status=status, rows=res)
    json.dump(out, open(a.json, "w"), indent=1)
    with open(a.md, "w") as fh:
        fh.write("Hard-course teachers, Studio (MPS), seeds 11/12 where present. Pass rule against the base: old_hard and gen2 within 2 "
                 "points, pl3 element >= 88 %, split set within 3 points.\n\n" + "\n".join(lines) +
                 f"\n\n**Final: `{final}` ({status} the pass rule).**\n")
    print(open(a.md).read())
