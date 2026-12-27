"""Contact sheet of random courses from generator 2 (TrackCfg.gen = 1): top views, 3 per obstacle density class.

    python scripts/course_sheet.py --out media/course_generator/contact_sheet.png [--move 1.0] [--seed 0]
Writes the PNG and a .txt next to it with the numbers of each course. Never overwrites: refuses if the file exists.
"""
import argparse, dataclasses, os, sys

import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dronerl.coursegen import DENSITY, ELEMENTS, PATTERNS
from dronerl.track import Track, TrackCfg
from dronerl.video import top_view

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--move", type=float, default=0.0, help="share of courses with moving obstacles")
p.add_argument("--per-class", type=int, default=3)
p.add_argument("--cols", type=int, default=4)
a = p.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists; choose a new name"
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

cfg = TrackCfg(gen=1, leg_cyl=5, leg_box=2, move_share=a.move, numbers=True)
n = 64
tr = Track(n, "cpu", cfg, seed=a.seed)
tr.reset(torch.ones(n, dtype=torch.bool), torch.ones(n))
st, info = tr.state, tr.gen_stats["info"]
pick = []
for k in range(4):
    pick += torch.where(info["density"] == k)[0][:a.per_class].tolist()
W, H = 640, 540
tiles, lines = [], []
for i in pick:
    one = type(st)(**{k: v[i:i + 1] for k, v in vars(st).items()})
    g = int(st.n_gates[i])
    el = info["elements"][i, 1:g].tolist()
    pt = info["patterns"][i, 1:g].tolist()
    count = lambda xs, names: ", ".join(f"{xs.count(j)} {names[j]}" for j in range(len(names)) if xs.count(j) and names[j] != "scatter")
    obst = int(st.cyl_on[i].sum() + st.box_on[i].sum())
    moving = ""
    if a.move:
        mv = torch.cat((st.cyl_mv[i], st.box_mv[i]))[:, :2].norm(dim=-1) > 0
        moving = f", {int((mv & torch.cat((st.cyl_on[i], st.box_on[i]))).sum())} moving"
    img = top_view(one, cfg, title=f"{DENSITY[int(info['density'][i])]}", width=W, height=H - 30)
    k = min(W / img.width, (H - 30) / img.height)
    img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    tile = Image.new("RGB", (W, H), (30, 37, 46))
    tile.paste(img, ((W - img.width) // 2, 0))
    d = ImageDraw.Draw(tile)
    d.text((10, H - 24), f"{obst} obstacles{moving}; legs: {count(el, ELEMENTS)}" + (f"; {count(pt, PATTERNS)}" if count(pt, PATTERNS) else ""),
           fill=(240, 243, 247), font=ImageFont.load_default(14))
    tiles.append(tile)
    z = st.gate_pos[i, :g, 2]
    lines.append(f"course {i}: {DENSITY[int(info['density'][i])]}, {g} gates, {obst} obstacles{moving}, legs {count(el, ELEMENTS)}, "
                 f"patterns {count(pt, PATTERNS) or 'scatter only'}, gate heights {float(z.min()):.1f}-{float(z.max()):.1f} m")
cols = a.cols
rows = (len(tiles) + cols - 1) // cols
sheet = Image.new("RGB", (cols * W + (cols + 1) * 6, rows * H + (rows + 1) * 6), (10, 12, 16))
for k, t in enumerate(tiles):
    sheet.paste(t, (6 + (k % cols) * (W + 6), 6 + (k // cols) * (H + 6)))
sheet.save(a.out)
with open(os.path.splitext(a.out)[0] + ".txt", "w") as f:
    f.write(f"TrackCfg(gen=1, leg_cyl=5, leg_box=2, move_share={a.move}), difficulty 1, seed {a.seed}; rejected by validation: "
            f"{tr.gen_stats['rejected']} of {2 * n} sampled\n" + "\n".join(lines) + "\n")
print(a.out)
print("\n".join(lines))
