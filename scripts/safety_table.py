"""Markdown tables from scripts/safety_sweep.py output: per set, one row per (checkpoint, s), means over the seeds present.

    python scripts/safety_table.py results/safety/sweep.jsonl [more.jsonl ...] [--sets old_hard everything2 level]

Columns: seeds, episodes, success, crash, s/gate, throttle, throttle > 0.9, mean speed, roll / pitch chatter, and the difference in
success to the checkpoint without the knob (s = null) on the same set and seeds, where there is one.
"""
import argparse, collections, json, os


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--sets", nargs="*", default=None)
    a = p.parse_args()
    rows = [json.loads(l) for f in a.files for l in open(f) if l.strip()]
    sets = a.sets or list(dict.fromkeys(r["set"] for r in rows))
    for st in sets:
        grp = collections.defaultdict(list)
        for r in rows:
            if r["set"] == st:
                grp[(r["checkpoint"], r["s"])].append(r)
        if not grp:
            continue
        base = {r["seed"]: r["success_rate"] for (ck, s), rs in grp.items() if s is None for r in rs}
        print(f"\n**{st}**\n")
        print("| checkpoint | s | seeds | eps | success | vs no knob | crash | s/gate | throttle | thr > 0.9 | mean v | chatter roll / pitch |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for (ck, s), rs in sorted(grp.items(), key=lambda kv: (kv[0][0], -1 if kv[0][1] is None else kv[0][1])):
            m = lambda k: sum(r[k] for r in rs) / len(rs)
            spg = [r["s_per_gate"] for r in rs if r["s_per_gate"] is not None]
            seeds = sorted(r["seed"] for r in rs)
            d = [r["success_rate"] - base[r["seed"]] for r in rs if r["seed"] in base]
            vs = f"{100 * sum(d) / len(d):+.1f}" if d and s is not None else ""
            ch = [sum(r["chatter"][i] for r in rs) / len(rs) for i in (1, 2)]
            parts = [q for q in ck.replace(".pt", "").split("/") if q not in ("runs", "remote", ".", "")]
            name = "/".join(parts[-2:])
            print(f"| {name} | {'-' if s is None else s:} | {','.join(map(str, seeds))} | {sum(r['episodes'] for r in rs)} | {100 * m('success_rate'):.1f} | "
                  f"{vs} | {100 * m('crash_rate'):.1f} | {sum(spg) / len(spg):.3f} | {m('throttle'):.3f} | {100 * m('throttle_gt09'):.1f} | "
                  f"{m('mean_speed'):.2f} | {ch[0]:.4f} / {ch[1]:.4f} |" if spg else f"| {name} | {s} | ... | no success |")


if __name__ == "__main__":
    main()
