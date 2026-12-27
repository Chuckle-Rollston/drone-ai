"""Build runs/self_demos/line_w: every "line" success of runs/self_demos/line, linked twice when its layout is hard (<= 3 of 16 tries succeeded)."""
import glob, json, os, sys
src, dst = "runs/self_demos/line", "runs/self_demos/line_w"
os.makedirs(dst, exist_ok=True)
rows = {(r["seed"], r["layout"]): r for r in map(json.loads, open(f"{src}/analysis.jsonl"))}
n = hard = 0
for f in sorted(glob.glob(f"{src}/*.npz")):
    b = os.path.basename(f)
    seed, lay = int(b.split("_s")[1].split("_")[0]), int(b.split("_l")[1].split("_")[0])
    reps = 2 if rows[(seed, lay)]["successes"] <= 3 else 1
    hard += reps == 2
    for r in range(reps):
        d = os.path.join(dst, b if r == 0 else b.replace(".npz", "_dup.npz"))
        if not os.path.exists(d):
            os.symlink(os.path.abspath(f), d)
        n += 1
print(f"{n} links ({hard} hard flights doubled) in {dst}")
