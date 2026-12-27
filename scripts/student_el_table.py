"""Markdown table of scripts/student_el_eval.py results: one row per checkpoint (tag), means over the seeds present.
python scripts/student_el_table.py results/student_el/full.jsonl [more.jsonl ...] [--machine CharlesacStudio] [--match TEXT]
Columns (success % unless noted): everything2 (success / gate pass), ldl (success / loop-de-loop completion), mgate (success /
sliding-gate pass), movers, hard (success / multi-loop / hairpin completion), hgate2 (horizontal-gate pass), split (success /
element), pl3 element, two-gate, long, gen2, gaps 1.2 / 2 / 3 m, level no-pole (success / height drift m)."""
import argparse, json
from collections import defaultdict
# The Studio's hostname changed on 27 Dec 2026 ~12:40 (CharlesacStudio -> Charless-Mac-Studio.local); both are the same machine.
STUDIO = ("CharlesacStudio", "Charless-Mac-Studio.local")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--machine", default=None)
    p.add_argument("--match", default=None)
    a = p.parse_args()
    rows = defaultdict(lambda: defaultdict(list))         # key -> (set, field) -> values
    order = []
    for f in a.files:
        for line in open(f):
            r = json.loads(line)
            if a.machine and r.get("machine") not in (STUDIO if a.machine in STUDIO else (a.machine,)):
                continue
            key = r.get("tag") or r["checkpoint"]
            if a.match and a.match not in key and a.match not in r["checkpoint"]:
                continue
            if key not in order:
                order.append(key)
            d = rows[key]
            s = r["set"]
            d[(s, "succ")].append(r.get("success_rate"))
            d[(s, "gpr")].append(r.get("gate_pass_rate"))
            for el in ("ldl", "mgate", "mloop", "hairpin", "hgate"):
                if isinstance(r.get(el), dict) and "rate" in r[el]:
                    d[(s, el)].append(r[el]["rate"])
            if "element_rate" in r:
                d[(s, "elem")].append(r["element_rate"])
            if "height_drift_m" in r:
                d[(s, "drift")].append(r["height_drift_m"])

    def m(d, s, f, pct=True, nd=1):
        v = [x for x in d.get((s, f), []) if x is not None and x == x]
        if not v:
            return "-"
        x = sum(v) / len(v)
        return f"{100 * x:.{nd}f}" if pct else f"{x:+.2f}"
    cols = ["ckpt", "everything2 s / gpr", "ldl s / ldl", "mgate s / gate", "movers", "hard s / mloop / hairpin", "hgate2 gate",
            "split s / el", "pl3 el", "two", "long", "gen2", "gaps 1.2/2/3", "level s / drift m"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for k in order:
        d = rows[k]
        cells = [k, f"{m(d, 'everything2', 'succ')} / {m(d, 'everything2', 'gpr')}", f"{m(d, 'ldl', 'succ')} / {m(d, 'ldl', 'ldl')}",
                 f"{m(d, 'mgate', 'succ')} / {m(d, 'mgate', 'mgate')}", m(d, "movers", "succ"),
                 f"{m(d, 'hard', 'succ')} / {m(d, 'hard', 'mloop')} / {m(d, 'hard', 'hairpin')}", m(d, "hgate2", "hgate"),
                 f"{m(d, 'split', 'succ')} / {m(d, 'split', 'elem')}", m(d, "pl3", "elem"), m(d, "two", "succ"), m(d, "long", "succ"),
                 m(d, "gen2", "succ"), f"{m(d, 'gap1.2', 'succ')} / {m(d, 'gap2.0', 'succ')} / {m(d, 'gap3.0', 'succ')}",
                 f"{m(d, 'level_nopole', 'succ')} / {m(d, 'level_nopole', 'drift', pct=False)}"]
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
