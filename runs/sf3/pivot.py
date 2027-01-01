import json, collections, sys
rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "results/safety/sweep_sf3_studio.jsonl") if l.strip()]
g = collections.defaultdict(list)
for r in rows: g[(r["checkpoint"].replace("runs/", "").replace("teachers/", "").replace("/ckpt_00", " ").replace("_00", " ").replace(".pt", ""), r["set"], r["s"])].append(r)
cks = list(dict.fromkeys(k[0] for k in g)); sets = list(dict.fromkeys(k[1] for k in g))
print("set | " + " | ".join(f"{c} s0 / s1" for c in cks))
for st in sets:
    out = []
    for c in cks:
        cell = []
        for s in (0.0, 1.0):
            rr = g.get((c, st, s), [])
            cell.append(f"{100*sum(r['success_rate'] for r in rr)/len(rr):.1f} ({len(rr)})" if rr else "-")
        out.append(" / ".join(cell))
    print(st, "|", " | ".join(out))
print("level chatter roll/pitch, s/gate everything2:")
for c in cks:
    for s in (0.0, 1.0):
        rr = g.get((c, "level", s), []); ee = g.get((c, "everything2", s), [])
        if rr: print(c, s, round(sum(r["chatter"][1] for r in rr)/len(rr), 4), round(sum(r["chatter"][2] for r in rr)/len(rr), 4), "s/gate e2", round(sum(r["s_per_gate"] for r in ee)/max(1, len(ee)), 3), "level s/gate", round(sum(r["s_per_gate"] for r in rr)/len(rr), 3))
