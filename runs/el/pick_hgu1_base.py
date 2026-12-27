"""hgu1 base (26 Dec 2026): the first of hgm5 400, hgm4c 300, hgm4c 200 (preferred in that order, by mgate_hard) whose row in its report
says the full rule passes ("| yes |") and whose chatter (level set, max of roll/pitch per-step |da| over seeds) is <= 0.05. Prints the
path or nothing."""
import json, os
ch = {}
for l in open("results/elements/smoothness.jsonl"):
    d = json.loads(l)
    if d.get("set") == "level":
        ch.setdefault(d["checkpoint"], []).append(max(d["dact"][1], d["dact"][2]))
rows = {}
for md in ("runs/el/report_mgate5.md", "runs/el/report_mgate4.md"):
    if os.path.exists(md):
        for l in open(md):
            if l.startswith("| `runs/"):
                rows[l.split("`")[1]] = l.rstrip().endswith("| yes |")
for c in ("runs/hgm5/ckpt_00400.pt", "runs/hgm4c/ckpt_00300.pt", "runs/hgm4c/ckpt_00200.pt"):
    if rows.get(c) and c in ch and max(ch[c]) <= 0.05:
        print(c)
        break
