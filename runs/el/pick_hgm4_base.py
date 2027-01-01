"""hgm4 base (26 Dec 2026): among hgm3 600, hgm3 400 and hgm2 400, those within the base rule on old_hard / gen2 (el2c 600: 87.9 / 84.5,
2 points, two-seed mean) and chatter <= 0.05 (roll and pitch per-step |da| on the level set), the one with the highest
mgate_hard + movers_hard (two-seed means). hgm2 400 if none of the hgm3 checkpoints qualify. Prints the checkpoint path, then a reason."""
import json, os, sys
EV = "results/elements/eval_studio_v2.jsonl"
cands = ["runs/hgm3/ckpt_00600.pt", "runs/hgm3/ckpt_00400.pt", "runs/hgm2/ckpt_00400.pt"]
ev, ch = {}, {}
for l in open(EV):
    d = json.loads(l)
    ev.setdefault((d["checkpoint"], d["set"]), []).append(d["success_rate"])
for l in open("results/elements/smoothness.jsonl"):
    d = json.loads(l)
    if d.get("set") == "level":
        ch.setdefault(d["checkpoint"], []).append(max(d["dact"][1], d["dact"][2]))
m = lambda xs: 100 * sum(xs) / len(xs) if xs else None
rows = []
for c in cands:
    run, it = c.split("/")[1], c.split("_")[-1][:-3]
    g = f"results/gen/el_studio_{run}_ckpt_{it}.json"
    if not os.path.exists(g):
        rows.append((c, None, "no gen_suite result")); continue
    G = json.load(open(g))
    oh = m([G[f"old_hard_s{s}"]["success"] for s in (11, 12)]); g2 = m([G[f"gen2_s{s}"]["success_rate"] for s in (11, 12)])
    mh, vh = m(ev.get((c, "mgate_hard"), [])), m(ev.get((c, "movers_hard"), []))
    cc = max(ch[c]) if c in ch else None
    ok = oh >= 85.9 and g2 >= 82.5 and (cc is None or cc <= 0.05) and mh is not None and vh is not None
    rows.append((c, (mh + vh) if ok else None, f"old_hard {oh:.1f} gen2 {g2:.1f} mgate_hard {mh} movers_hard {vh} chatter {cc}"))
good = [r for r in rows if r[1] is not None]
best = max(good, key=lambda r: r[1])[0] if good else "runs/hgm2/ckpt_00400.pt"
print(best)
for r in rows:
    print(" ", r[0], r[2], "eligible" if r[1] is not None else "not eligible", file=sys.stderr)
