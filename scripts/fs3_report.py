"""fs3 speed teachers: per-checkpoint table and speed-vs-success curve from the Studio evaluations (no 5-point rule).

    python scripts/fs3_report.py --evals results/fast/eval_fs_studio.jsonl --base runs/fs2a/ckpt_00800.pt --arms fs3a fs3b \
        [--floor 0.5] [--gen-prefix results/gen/fs_studio_] [--json runs/fs3/report.json] [--md runs/fs3/report.md] [--png ...]

Per checkpoint (fast set, mean of seeds 11/12): success, s/gate, lap, average and top speed of successful flights, element times
(pl3 x -> x+2, split-S U -> L, completed elements of successful flights) and element rates. Per arm: the fastest checkpoint
(lowest s/gate) and the fastest with success >= floor. With --stage picks it prints those picks (one per line) and nothing else.
"""
import argparse, glob, json, os


def tag(c):
    return c.replace("runs/", "").replace("/", "_").replace(".pt", "")


def rows_for(evals, ck):
    return [r for r in evals if r.get("checkpoint") == ck and r.get("set") == "fast" and r.get("seed") in (11, 12)]


def summary(rs):
    m = lambda f: sum(f(r) for r in rs) / len(rs)
    return dict(seeds=sorted(r["seed"] for r in rs), success=m(lambda r: r["success_rate"]), s_per_gate=m(lambda r: r["s_per_gate"]),
                lap=m(lambda r: r["avg_lap_s"]), avg_speed=m(lambda r: r["avg_speed_success"]), top_speed=m(lambda r: r["top_speed_success"]),
                crash=m(lambda r: r["crash_rate"]), pl3_time=m(lambda r: r["pl3"]["time_success"]["mean"]),
                split_time=m(lambda r: r["split"]["time_success"]["mean"]), pl3_rate=m(lambda r: r["pl3"]["rate"]),
                split_rate=m(lambda r: r["split"]["rate"]))


def gen(prefix, ck):
    f = f"{prefix}{tag(ck)}.json"
    if not os.path.exists(f):
        return None
    d = json.load(open(f))
    out = {}
    for s in ("old_hard", "gen2"):
        rs = [d[k] for k in d if k.startswith(s + "_s") and isinstance(d[k], dict) and "success" in d[k]]
        if rs:
            out[s] = sum(r["success"] for r in rs) / len(rs)
            out[s + "_spg"] = sum(r["s_per_gate"] for r in rs) / len(rs)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--evals", default="results/fast/eval_fs_studio.jsonl")
    p.add_argument("--base", default="runs/fs2a/ckpt_00800.pt")
    p.add_argument("--arms", nargs="+", default=["fs3a", "fs3b"])
    p.add_argument("--floor", type=float, default=0.5)
    p.add_argument("--gen-prefix", default="results/gen/fs_studio_")
    p.add_argument("--json")
    p.add_argument("--md")
    p.add_argument("--png")
    p.add_argument("--late", type=int, default=700)
    p.add_argument("--stage", default="report", choices=["report", "picks", "student"])
    p.add_argument("--arm", default=None, help="--stage student: print this arm's checkpoint for the student")
    a = p.parse_args()
    evals = [json.loads(l) for l in open(a.evals) if l.strip()]
    table, picks = {}, {}
    for ck in [a.base] + sorted(c for arm in a.arms for c in glob.glob(f"runs/{arm}/ckpt_*.pt")):
        rs = rows_for(evals, ck)
        if len(rs) >= 2:
            table[ck] = summary(rs)
    for arm in a.arms:
        cs = {c: v for c, v in table.items() if c.startswith(f"runs/{arm}/")}
        if not cs:
            continue
        fastest = min(cs, key=lambda c: cs[c]["s_per_gate"])
        ok = [c for c in cs if cs[c]["success"] >= a.floor]
        fok = min(ok, key=lambda c: cs[c]["s_per_gate"]) if ok else None
        # checkpoint for the student: the fastest with success >= floor; else the highest-success late checkpoint (from --late on)
        late = [c for c in cs if int(c.split("_")[-1][:5]) >= a.late] or list(cs)
        stu = fok or max(late, key=lambda c: cs[c]["success"])
        picks[arm] = dict(fastest=fastest, fastest_ok=fok, student=stu,
                          student_rule="fastest with success >= floor" if fok else f"none reached the floor: highest-success checkpoint from iteration {a.late} on")
    if a.stage == "picks":
        print("\n".join(sorted({c for v in picks.values() for k, c in v.items() if c and k != "student_rule"})))
        raise SystemExit
    if a.stage == "student":
        print(picks[a.arm]["student"] if a.arm in picks else "")
        raise SystemExit
    for c in table:
        g = gen(a.gen_prefix, c)
        if g:
            table[c].update(g)
    out = dict(base=a.base, floor=a.floor, table=table, picks=picks)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    lines = ["| checkpoint | fast success | s/gate | lap s | avg / top speed m/s (succ.) | pl3 time s | split-S time s | pl3 / split rate | old_hard | gen2 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for c, v in table.items():
        mark = " **(fastest)**" if any(c == pk["fastest"] for pk in picks.values()) else ""
        mark += f" **(fastest >= {a.floor:.0%})**" if any(c == pk["fastest_ok"] for pk in picks.values()) else ""
        oh = f"{v['old_hard']:.1%}" if "old_hard" in v else "-"
        g2 = f"{v['gen2']:.1%}" if "gen2" in v else "-"
        lines.append(f"| `{c}`{mark} | {v['success']:.1%} | {v['s_per_gate']:.3f} | {v['lap']:.2f} | {v['avg_speed']:.1f} / {v['top_speed']:.1f} | "
                     f"{v['pl3_time']:.2f} | {v['split_time']:.2f} | {v['pl3_rate']:.0%} / {v['split_rate']:.0%} | {oh} | {g2} |")
    md = "\n".join(lines)
    print(md)
    print(json.dumps(picks, indent=1))
    if a.md:
        notes = "".join(f"\n- {arm}: student teacher `{v['student']}` ({v['student_rule']})" for arm, v in picks.items())
        open(a.md, "w").write(md + "\n\nPicks: " + json.dumps(picks) + "\n" + notes + "\n")
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=120)
        b = table.get(a.base)
        if b:
            ax.scatter([b["s_per_gate"]], [b["success"] * 100], marker="*", s=180, color="#444", zorder=3, label="fs2a 800 (base)")
        for arm, col in zip(a.arms, ["#1f77b4", "#d62728", "#2ca02c"]):
            cs = sorted((c for c in table if c.startswith(f"runs/{arm}/")), key=lambda c: int(c.split("_")[-1][:5]))
            if not cs:
                continue
            xs, ys = [table[c]["s_per_gate"] for c in cs], [table[c]["success"] * 100 for c in cs]
            ax.plot(xs, ys, "-o", color=col, label=arm, ms=4)
            for c, x, y in zip(cs, xs, ys):
                ax.annotate(str(int(c.split("_")[-1][:5])), (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.axhline(a.floor * 100, color="#999", ls="--", lw=0.8)
        ax.set_xlabel("fast set: seconds per gate (lower = faster)")
        ax.set_ylabel("fast set success %")
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
        ax.legend()
        ax.set_title("fs3 speed teachers: speed vs success per checkpoint (Studio, seeds 11/12)")
        fig.tight_layout()
        fig.savefig(a.png)
