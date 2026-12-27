"""Report for the new-element teachers (24-25 Dec 2026): table, pass rule against the base, final pick.

    python scripts/elem_report.py --evals results/elements/eval_studio.jsonl --base runs/el_base/hd1a_ckpt_01200.pt --runs el1a el1b \
        --json runs/el/report.json --md runs/el/report.md

Rows: every checkpoint of the base and the runs in the evals file (mean over the seeds present). Columns: "everything" set success /
s per gate, loop-de-loop completion and time (ldl set), horizontal-gate pass rate climbing / diving (hgate set), sliding-gate pass rate
(mgate set) and success, moving + bobbing set success, hard set success with multi-loop and hairpin completion, old_hard and gen2
(results/gen/el_studio_<run>_ckpt_<it>.json, or fs_studio_... for the base). Pass rule (coordinator, 24 Dec): old_hard and gen2
(two-seed means, Studio) within 2 points of the base. Final: the passing checkpoint with the highest everything-set success (ties:
lower s per gate); if none passes, the best among those with old_hard/gen2, marked FAILED.
"""
import argparse, json, os, re
from collections import defaultdict


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def gen_file(ck):
    t = re.sub(r"\.pt$", "", ck.replace("runs/", "").replace("/", "_"))
    for f in (f"results/gen/el_studio_{t}.json",):     # measured on this branch's code (Studio)
        if os.path.exists(f):
            return f
    return None


def collect(evals):
    rows = defaultdict(lambda: defaultdict(list))
    for line in open(evals):
        r = json.loads(line)
        ck, s = r["checkpoint"], r["set"]
        d = rows[ck]
        d[f"{s}.success"].append(r["success_rate"])
        d[f"{s}.spg"].append(r.get("s_per_gate"))
        for e in ("pl3", "mloop", "split", "hairpin", "ldl"):
            if e in r:
                d[f"{s}.{e}.rate"].append(r[e]["rate"])
                d[f"{s}.{e}.time"].append(r[e]["time"].get("mean"))
        for e, subs in (("hgate", ("climb", "dive")), ("mgate", ("updown", "sideways"))):
            if e in r:
                d[f"{s}.{e}.rate"].append(r[e]["rate"])
                for q in subs:
                    d[f"{s}.{e}.{q}"].append(r[e][q]["rate"])
        for c, v in r.get("by_category", {}).items():
            d[f"{s}.cat.{c}"].append(v["success"])
    out = {}
    for ck, d in rows.items():
        o = {k: mean(v) for k, v in d.items()}
        o["seeds"] = max(len(v) for v in d.values())
        g = gen_file(ck)
        if g:
            j = json.load(open(g))
            o["old_hard"] = mean([j[k]["success"] for k in ("old_hard_s11", "old_hard_s12") if k in j])
            o["gen2"] = mean([j[k]["success_rate"] for k in ("gen2_s11", "gen2_s12") if k in j])
        out[ck] = o
    return out


def passes(o, b):
    why = []
    for k, tol in (("old_hard", 0.02), ("gen2", 0.02)):
        if o.get(k) is None or b.get(k) is None:
            return None, ["no old_hard/gen2"]
        if o[k] < b[k] - tol:
            why.append(f"{k} {o[k] * 100:.1f} < base {b[k] * 100:.1f} - {tol * 100:.0f}")
    return not why, why


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--evals", default="results/elements/eval_studio.jsonl")
    p.add_argument("--base", default="runs/el_base/hd1a_ckpt_01200.pt")
    p.add_argument("--runs", nargs="*", default=["el1a", "el1b"])
    p.add_argument("--json", default="runs/el/report.json")
    p.add_argument("--md", default="runs/el/report.md")
    p.add_argument("--v2", action="store_true", help="read the hgate2 / everything2 sets (version-2 horizontal gates) in the hgate / everything columns")
    a = p.parse_args()
    rows = collect(a.evals)
    if a.v2:
        for o in rows.values():
            for k in [k for k in o if k.startswith(("hgate2.", "everything2."))]:
                o[k.replace("hgate2.", "hgate.").replace("everything2.", "everything.")] = o[k]
    b = rows.get(a.base, {})
    keep = [ck for ck in rows if ck == a.base or any(f"/{r}/" in ck for r in a.runs)]
    keep.sort(key=lambda c: (c != a.base, c))
    pc = lambda v: f"{v * 100:.1f}" if v is not None else "-"
    f3 = lambda v: f"{v:.3f}" if v is not None else "-"
    lines = ["| checkpoint | seeds | everything % / s/gate | ldl set % / ldl rate / time s | hgate set % / climb / dive | mgate set % / gate rate "
             "| movers % | hard % / mloop / hairpin | old_hard % | gen2 % | pass |", "|" + "---|" * 11]
    res = {}
    for ck in keep:
        o = rows[ck]
        ok, why = passes(o, b) if ck != a.base else (None, ["base"])
        res[ck] = dict(o, passes=ok, why=why)
        lines.append(f"| `{ck}` | {o['seeds']} | {pc(o.get('everything.success'))} / {f3(o.get('everything.spg'))} "
                     f"| {pc(o.get('ldl.success'))} / {pc(o.get('ldl.ldl.rate'))} / {f3(o.get('ldl.ldl.time'))} "
                     f"| {pc(o.get('hgate.success'))} / {pc(o.get('hgate.hgate.climb'))} / {pc(o.get('hgate.hgate.dive'))} "
                     f"| {pc(o.get('mgate.success'))} / {pc(o.get('mgate.mgate.rate'))} | {pc(o.get('movers.success'))} "
                     f"| {pc(o.get('hard.success'))} / {pc(o.get('hard.mloop.rate'))} / {pc(o.get('hard.hairpin.rate'))} "
                     f"| {pc(o.get('old_hard'))} | {pc(o.get('gen2'))} "
                     f"| {'base' if ck == a.base else ('yes' if ok else ('-' if ok is None else 'no: ' + '; '.join(why)))} |")
    cand = [ck for ck in keep if ck != a.base and res[ck]["passes"]]
    status = "PASS"
    if not cand:
        cand = [ck for ck in keep if ck != a.base and res[ck].get("old_hard") is not None]
        status = "FAILED"
    final = max(cand, key=lambda c: (res[c].get("everything.success") or 0, -(res[c].get("everything.spg") or 9))) if cand else None
    json.dump(dict(base=a.base, final=final, status=status, rows=res), open(a.json, "w"), indent=1)
    with open(a.md, "w") as fh:
        fh.write("New-element teachers, Studio (MPS), seeds 11/12 where present. Pass rule against the base: old_hard and gen2 within 2 "
                 "points (two-seed means). Element rates: ldl = G1 -> G5 completion once G1 is reached; hgate / mgate = share of "
                 "horizontal / sliding gates passed once reached.\n\n" + "\n".join(lines) + f"\n\n**Final: `{final}` ({status} the pass rule).**\n")
    print(open(a.md).read())
