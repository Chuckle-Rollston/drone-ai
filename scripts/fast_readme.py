"""Table of base vs other checkpoints from the Studio evaluations of the fs runs (fast, split, pl3 sets and gen_suite), as Markdown.

    python scripts/fast_readme.py --base CKPT --ckpts CKPT [CKPT ...] [--clips media/fast_long/clips.jsonl] > README.md
"""
import argparse, json, os


def tag(ck):
    return ck.replace("runs/", "").replace("/", "_").replace(".pt", "")


def rows(path="results/fast/eval_fs_studio.jsonl"):
    out = {}
    for l in open(path):
        try:
            r = json.loads(l)
        except Exception:
            continue
        out.setdefault((r["checkpoint"], r["set"]), []).append(r)
    return out


def m(rs, f):
    v = [f(r) for r in rs]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def fmt(x, p=1, scale=1.0):
    return "-" if x is None else f"{x * scale:.{p}f}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--clips", default=None)
    a = p.parse_args()
    R = rows()
    cks = [a.base] + a.ckpts
    print("| checkpoint | set | success % | s / gate | lap s | avg speed m/s | top speed m/s | pl3 rate % | pl3 time s | split-S rate % | split-S time s | seeds |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for ck in cks:
        for s in ("fast", "split", "pl3"):
            rs = R.get((ck, s), [])
            if not rs:
                continue
            el = lambda k, f: m(rs, lambda r: f(r[k]) if k in r else None)
            print(f"| {ck} | {s} | {fmt(m(rs, lambda r: r['success_rate']), 1, 100)} | {fmt(m(rs, lambda r: r['s_per_gate']), 3)} | "
                  f"{fmt(m(rs, lambda r: r['avg_lap_s']), 2)} | {fmt(m(rs, lambda r: r.get('avg_speed_success')), 1)} | "
                  f"{fmt(m(rs, lambda r: r.get('top_speed_success')), 1)} | {fmt(el('pl3', lambda e: e['rate']), 1, 100)} | "
                  f"{fmt(el('pl3', lambda e: e['time'].get('mean')), 2)} | {fmt(el('split', lambda e: e['rate']), 1, 100)} | "
                  f"{fmt(el('split', lambda e: e['time'].get('mean')), 2)} | {len(rs)} |")
        g = f"results/gen/fs_studio_{tag(ck)}.json"
        if os.path.exists(g):
            j = json.load(open(g))
            for s in ("old_hard", "gen2"):
                rs = [j[k] for k in (f"{s}_s11", f"{s}_s12") if k in j]
                if rs:
                    print(f"| {ck} | {s} | {fmt(m(rs, lambda r: r.get('success', r.get('success_rate'))), 1, 100)} | "
                          f"{fmt(m(rs, lambda r: r.get('s_per_gate')), 3)} | {fmt(m(rs, lambda r: r.get('avg_lap_s')), 2)} | - | - | - | - | - | - | {len(rs)} |")
    if a.clips and os.path.exists(a.clips):
        print("\n## Clips\n")
        for l in open(a.clips):
            c = json.loads(l)
            print(f"- `{os.path.basename(c['file'])}`: {c['kind']}, course {c['course']}" +
                  (f", lap {c['lap']:.2f} s" if "lap" in c else "") +
                  (f", base {c['lap_base']:.2f} s vs fast {c['lap_final']:.2f} s" if "lap_base" in c else ""))
