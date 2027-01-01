"""Stills for gate pairs and decoys (dronerl/companions.py), from the fixed test set (scripts/gate_pairs_eval.py).

    python scripts/gate_pairs_media.py --out media/gate_pairs

* top_view_clusters.png: zoomed top views of pairs and decoys: frames (real gates orange, decoys red, both drawn identically
  in the camera), pass directions, the number each shows, the facing-aware reference route of the legs into and out of the
  cluster, obstacles.
* top_view_courses.png: whole courses with every companion.
* camera_*.png: the student's 96 px camera (Sensors._shoot, appearance 0.3, numbered orange gates, LED strips) approaching a
  gate with a companion, cue on (next gate flashing: bright and dark phase) and cue off (steady LEDs), upscaled x3; raw_*.png
  are 96 px originals. Never overwrites: refuses a non-empty folder.
"""
import argparse, math, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.env import RaceEnv
from dronerl.mathutils import quat_from_euler
from dronerl.student import GateLights, Sensors
from dronerl.track import TrackCfg, TrackState

p = argparse.ArgumentParser()
p.add_argument("--out", default="media/gate_pairs")
p.add_argument("--testset", default="results/gate_pairs/testset.pt")
p.add_argument("--scale", type=int, default=3)
a = p.parse_args()
if os.path.exists(a.out) and os.listdir(a.out):
    sys.exit(f"{a.out} exists and is not empty: never overwrite media")
os.makedirs(a.out, exist_ok=True)
ts = torch.load(a.testset, weights_only=False)
ST = TrackState(**ts["state"])
REF = ts["ref"]
OUTER = 0.96
N, G = ST.gate_yaw.shape


def course(i):
    return TrackState(**{k: v[i:i + 1] for k, v in vars(ST).items()})


def number(i, c):
    return int(ST.decoy_num[i, c]) if ST.decoy_num[i, c] > 0 else c + 1


def kind(i, c):
    """Description of gate c's companion."""
    m = int(ST.mate[i, c])
    n = int(ST.n_gates[i])
    stacked = abs(float(ST.gate_pos[i, c, 2] - ST.gate_pos[i, m, 2])) > 1e-3
    if stacked:
        gap = abs(float(ST.gate_pos[i, c, 2] - ST.gate_pos[i, m, 2])) - 2 * OUTER
    else:
        gap = float((ST.gate_pos[i, c, :2] - ST.gate_pos[i, m, :2]).norm()) - 2 * OUTER
    flip = abs(math.remainder(float(ST.gate_yaw[i, c] - ST.gate_yaw[i, m]), 2 * math.pi)) > math.pi / 2
    if m >= n:
        what = f"gate {c + 1} + decoy showing {number(i, m)}"
    elif m == c + 1:
        what = f"gates {c + 1} and {m + 1} (next: hardest)"
    else:
        what = f"gates {c + 1} and {m + 1} (pair)"
    return what, f"{'stacked' if stacked else 'beside'} {gap:.1f} m, {'opposite' if flip else 'same'} facing"


def draw(ax, i, zoom=None, legs=None):
    n = int(ST.n_gates[i])
    for j in range(ST.cyl_xy.shape[1]):
        if ST.cyl_on[i, j]:
            ax.add_patch(plt.Circle(ST.cyl_xy[i, j].tolist(), float(ST.cyl_r[i, j]), color="#3a7d44"))
    for j in range(ST.box_pos.shape[1]):
        if ST.box_on[i, j]:
            c, h, y = ST.box_pos[i, j], ST.box_half[i, j], float(ST.box_yaw[i, j])
            pts = [(sx * float(h[0]), sy * float(h[1])) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
            pts = [(float(c[0]) + x * math.cos(y) - v * math.sin(y), float(c[1]) + x * math.sin(y) + v * math.cos(y)) for x, v in pts]
            ax.add_patch(plt.Polygon(pts, color="#8a5a44"))
    for k in range(n) if legs is None else legs:
        r = REF[i, k]
        ax.plot(r[:, 0], r[:, 1], "-", lw=1.2, color="#4a90d9", alpha=0.9)
    ax.plot(*ST.start_pos[i, :2].tolist(), "^", color="#2ca02c", ms=8)
    for c in range(G):
        dec = bool(ST.decoy_num[i, c] > 0)
        if c >= n and not dec:
            continue
        p, y = ST.gate_pos[i, c], float(ST.gate_yaw[i, c])
        lat = (-math.sin(y), math.cos(y))
        A = (float(p[0]) - OUTER * lat[0], float(p[1]) - OUTER * lat[1])
        B = (float(p[0]) + OUTER * lat[0], float(p[1]) + OUTER * lat[1])
        ax.plot([A[0], B[0]], [A[1], B[1]], color="#d62728" if dec else "#ff7f0e", lw=5 if zoom else 3, solid_capstyle="butt")
        L = 1.3 if zoom else 3.0
        ax.annotate("", xy=(float(p[0]) + L * math.cos(y), float(p[1]) + L * math.sin(y)), xytext=(float(p[0]), float(p[1])),
                    arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2))
        lab = f"{number(i, c)}" + (" decoy" if dec else "") + (f"\nz {float(p[2]):.1f}" if zoom else "")
        ax.text(float(p[0]) - 1.2 * math.cos(y), float(p[1]) - 1.2 * math.sin(y), lab, fontsize=9 if zoom else 7, ha="center",
                va="center", color="#d62728" if dec else "black", clip_on=True,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
    if zoom is not None:
        cx, cy, w = zoom
        ax.set_xlim(cx - w, cx + w)
        ax.set_ylim(cy - w, cy + w)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7)


# ---------------------------------------------------------------- top views
picked, seen = [], set()
want = dict(decoy=4, pair=4, hardest=4)
for i in range(N):
    n = int(ST.n_gates[i])
    for c in range(n):
        m = int(ST.mate[i, c])
        if m < 0 or (m < n and m < c):
            continue
        t = "decoy" if m >= n else "hardest" if m == c + 1 else "pair"
        if want[t] > 0 and i not in seen:
            want[t] -= 1
            picked.append((i, c, m, t))
            seen.add(i)
fig, axs = plt.subplots(3, 4, figsize=(20, 15.5))
for (i, c, m, t), ax in zip(picked, axs.flat):
    n = int(ST.n_gates[i])
    ctr = (ST.gate_pos[i, c, :2] + ST.gate_pos[i, m, :2]) / 2
    legs = sorted({k for g in (c, m) if g < n for k in (g, g + 1) if k < n})
    draw(ax, i, zoom=(float(ctr[0]), float(ctr[1]), 11.0), legs=legs)
    what, how = kind(i, c)
    ax.set_title(f"course {i}: {what}\n{how}", fontsize=10)
fig.suptitle("Gate pairs and decoys (test set): orange = gates of the sequence, red = decoy (drawn like a real gate in the camera); "
             "arrows = pass direction; blue = reference route of the legs at the cluster", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(os.path.join(a.out, "top_view_clusters.png"), dpi=80)
plt.close(fig)

fig, axs = plt.subplots(2, 3, figsize=(21, 14))
for (i, *_), ax in zip(picked[::2], axs.flat):
    draw(ax, i)
    nd = int((ST.decoy_num[i] > 0).sum())
    npairs = int(((ST.mate[i] >= 0) & (ST.mate[i] < ST.n_gates[i]) & (torch.arange(G) < ST.n_gates[i])).sum()) // 2
    ax.set_title(f"course {i}: {int(ST.n_gates[i])} gates, {npairs} pairs, {nd} decoys", fontsize=11)
fig.suptitle("Whole courses with pairs and decoys (blue: facing-aware reference route)", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(os.path.join(a.out, "top_view_courses.png"), dpi=70)
plt.close(fig)


# ---------------------------------------------------------------- student camera
K = a.scale


def camera_rows(i, g, dists, title):
    """Frames approaching gate g of course i (it is next) along its approach line, cue on (bright, dark) and off."""
    n = len(dists)
    lay = course(i)
    env = RaceEnv(n, "cpu", course_cfg=TrackCfg(layout=lay, numbers=True, leg_cyl=5, leg_box=2), seed=3, auto_reset=False)
    env.fixed_difficulty = 1.0
    env.reset_mask(torch.ones(n, dtype=torch.bool))
    env.next_gate = torch.full((n,), g)
    gp, gy = env.course.state.gate_pos[0, g], env.course.state.gate_yaw[0, g]
    fwd = torch.stack([gy.cos(), gy.sin(), torch.tensor(0.0)])
    d = torch.tensor(dists).reshape(-1, 1)
    env.sim.pos = gp - d * fwd + torch.tensor([0.0, 0.0, 0.5])
    env.sim.quat = quat_from_euler(torch.zeros(n), torch.full((n,), 0.55), gy.expand(n))
    rows = []
    for label, flash, step in (("cue ON (next gate flashing), bright phase", 1.0, 0), ("cue ON, dark phase of the flash", 1.0, 22),
                               ("cue OFF (all LEDs steady)", 0.0, 0)):
        s = Sensors(env, seed=7, leds=GateLights(p_on=1.0, p_flash=flash), window=True)
        s.r.appearance = {k: v[:1].expand_as(v).clone() if torch.is_tensor(v) and v.dim() and v.shape[0] == n else v
                          for k, v in s.r.appearance.items()}          # one look for the whole row
        s.led_level = torch.full((n,), 0.6)
        s.flash_hz = torch.full((n,), 3.0)
        s.flash_phase = torch.zeros(n)
        s.led_rgb = torch.tensor([[1.0, 0.62, 0.25]]).expand(n, 3).clone()
        env.steps = torch.full((n,), step)
        rows.append((label, s._shoot().numpy(), [f"{x:.0f} m" for x in dists]))
    return rows


def sheet(rows, path, title):
    font = ImageFont.load_default(14)
    w = max(len(r[1]) for r in rows) * (96 * K + 8) + 8
    h = 34 + len(rows) * (96 * K + 30)
    im = Image.new("RGB", (w, h), (24, 24, 28))
    dr = ImageDraw.Draw(im)
    dr.text((8, 8), title, fill=(230, 230, 230), font=font)
    y = 34
    for label, frames, captions in rows:
        dr.text((8, y), label, fill=(200, 200, 120), font=font)
        for k, (f, c) in enumerate(zip(frames, captions)):
            x = 8 + k * (96 * K + 8)
            im.paste(Image.fromarray(f).resize((96 * K, 96 * K), Image.NEAREST), (x, y + 18))
            dr.text((x + 4, y + 22), c, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        y += 96 * K + 30
    im.save(path)
    print("wrote", path)


dists = [14.0, 10.0, 7.0, 5.0, 3.5]
for t in ("decoy", "pair", "hardest"):        # camera examples: side by side, same facing, frames 1-2.5 m apart
    best = None
    for i in range(N):
        n = int(ST.n_gates[i])
        for c in range(n):
            m = int(ST.mate[i, c])
            if m < 0 or (m < n and m < c):
                continue
            if t != ("decoy" if m >= n else "hardest" if m == c + 1 else "pair"):
                continue
            what, how = kind(i, c)
            gap = float((ST.gate_pos[i, c, :2] - ST.gate_pos[i, m, :2]).norm()) - 2 * OUTER
            if how.startswith("beside") and "same" in how and gap < 2.5:
                best = (i, c, m)
                break
        if best:
            break
    i, c, m = best
    g = c if t != "hardest" else m                      # the hardest case: the later gate, beside the one just flown
    what, how = kind(i, c)
    rows = camera_rows(i, g, dists if t != "hardest" else [6.0, 5.0, 4.0, 3.0, 2.5], what)   # the loop back comes in short
    sheet(rows, os.path.join(a.out, f"camera_{t}_x{K}.png"),
          f"Student camera 96 px (x{K}), course {i}: {what}, {how}. Next gate: {g + 1}")
    Image.fromarray(rows[0][1][3]).save(os.path.join(a.out, f"raw_{t}_cue_on.png"))
    Image.fromarray(rows[2][1][3]).save(os.path.join(a.out, f"raw_{t}_cue_off.png"))
