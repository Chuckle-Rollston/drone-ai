"""Videos and top views for the shortest-path work, into a NEW folder (never overwrites media/3plus_gates).
- the same 24-gate hard course as media/3plus_gates/24_gates_hard.mp4 (seed 12345, 100 courses, the old checkpoint's median
  success), flown by the new checkpoint;
- one flight on a gap test course (dronerl/gaps.py);
- a top view of that 24-gate course with the old flight, the new flight and the shortest route.
python scripts/shortest_path_media.py NEW.pt [--old checkpoints/teacher_long.pt] [--out media/shortest_path]"""
import argparse, math, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.evaluate import choose, evaluate, flight
from dronerl.gaps import gap_course
from dronerl.policies import load_policy
from dronerl.refpath import flown_length, reference
from dronerl.track import TrackCfg, TrackState
from dronerl.video import write_replay

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--old", default="checkpoints/teacher_long.pt")
p.add_argument("--out", default="media/shortest_path")
p.add_argument("--seed", type=int, default=12345)
p.add_argument("--gap", type=float, default=2.0)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
path = lambda n: os.path.join(a.out, n)
for n in ("24_gates_hard.mp4", f"gap_{a.gap:g}m.mp4", "24_gates_hard_top.png"):
    assert not os.path.exists(path(n)), f"{path(n)} exists; choose another --out"

runs = {}
for name, ck in (("old", a.old), ("new", a.checkpoint)):
    res, tr, env, ok, lap = evaluate(load_policy(ck, a.device), 100, 1.0, a.device, a.seed, course_cfg=TrackCfg(fixed_gates=24), record=True)
    runs[name] = (res, tr, env, ok, lap)
    print(name, ck, "success", res["success_rate"], flush=True)
i = choose(runs["old"][4], runs["old"][3])                      # the episode of the 3plus_gates video
res, tr, env, ok, lap = runs["new"]
st = TrackState(**{k: v[i:i + 1].cpu() for k, v in vars(env.course.state).items()})
ref = reference(st, portal=7, reach=1)
lines = []
for name in ("old", "new"):
    r_, t_, e_, o_, l_ = runs[name]
    L = flown_length(t_["pos"][:, i:i + 1], t_["live"][:, i:i + 1], t_["gates_passed"][:, i:i + 1], st.n_gates)
    lines.append(f"{name}: {'success' if o_[i] else 'FAILED'}, lap {float(l_[i]):.2f} s, flown {float(L[0]):.1f} m, shortest route {float(ref['length'][0]):.1f} m")
    print(lines[-1], flush=True)
title = f"24 gates, hard (same course as 3plus_gates): {float(lap[i]):.2f} s" if ok[i] else "24 gates, hard (same course): crash"
write_replay(flight(tr, env, i, title), path("24_gates_hard.mp4"), slowmo=2.0, fps=30)

# top view: old flight, new flight, shortest route
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(14, 12))
for k in range(st.cyl_on.shape[1]):
    if st.cyl_on[0, k]:
        ax.add_patch(plt.Circle(st.cyl_xy[0, k].tolist(), float(st.cyl_r[0, k]), color="k"))
for k in range(st.box_on.shape[1]):
    if st.box_on[0, k]:
        c, h, y = st.box_pos[0, k], st.box_half[0, k], float(st.box_yaw[0, k])
        cs, sn = math.cos(y), math.sin(y)
        q = [(float(c[0] + cs * u * h[0] - sn * v * h[1]), float(c[1] + sn * u * h[0] + cs * v * h[1])) for u, v in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        ax.add_patch(plt.Polygon(q, color="saddlebrown"))
n = int(st.n_gates[0])
for g in range(n):
    c, y = st.gate_pos[0, g], float(st.gate_yaw[0, g])
    d = torch.tensor([-math.sin(y), math.cos(y)]) * 0.96
    ax.plot([c[0] - d[0], c[0] + d[0]], [c[1] - d[1], c[1] + d[1]], color="tab:blue", lw=3)
    ax.text(float(c[0]) + 1, float(c[1]) + 1, str(g + 1), color="tab:blue")
rp = ref["path"][0, :n].reshape(-1, 2)
ax.plot(rp[:, 0], rp[:, 1], color="tab:red", lw=1.2, ls="--", label=f"shortest route ({float(ref['length'][0]):.0f} m)")
for name, col in (("old", "tab:orange"), ("new", "tab:green")):
    t_ = runs[name][1]
    T = int(t_["live"][:, i].sum())
    P = t_["pos"][:T + 1, i]
    ax.plot(P[:, 0], P[:, 1], color=col, lw=1.6, label=f"{name}: " + lines[0 if name == "old" else 1].split(": ", 1)[1])
ax.set_aspect("equal")
ax.legend(loc="lower right")
ax.set_title("24 gates hard, seed 12345: old (teacher_long) vs new flight")
plt.tight_layout()
plt.savefig(path("24_gates_hard_top.png"), dpi=90)

# a gap test flight (median success of 64, variant 0)
st_g, geo = gap_course(a.gap, 0)
res, tr, env, ok, lap = evaluate(load_policy(a.checkpoint, a.device), 64, 1.0, a.device, 11, course_cfg=TrackCfg(layout=st_g), record=True)
j = choose(lap, ok)
if j is not None:
    write_replay(flight(tr, env, j, f"gap test, {a.gap:g} m gaps: {float(lap[j]):.2f} s"), path(f"gap_{a.gap:g}m.mp4"), slowmo=2.0, fps=30)
    print(f"gap {a.gap} m: success {res['success_rate']:.2f}, median lap {float(lap[j]):.2f} s")
with open(path("README.md"), "a") as f:
    f.write(f"## {os.path.basename(a.checkpoint)}\n\n" + "\n".join(f"- {l}" for l in lines) + "\n\n")
