"""Videos of a checkpoint on dense obstacle courses (TrackCfg leg_cyl / leg_box), into a NEW folder (never overwrites):
the best successful flights (most gaps flown through, then fastest per gate), one median success, and a top view of the best.
python scripts/dense_media.py CKPT --out media/dense_obstacles [--courses 256] [--gates 8] [--best 4] [--track leg_cyl=5 leg_box=2]"""
import argparse, math, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gap_usage import crossing, flanking_pairs
from dronerl.evaluate import choose, evaluate, flight
from dronerl.policies import load_policy
from dronerl.refpath import flown_length, reference
from dronerl.track import TrackCfg, TrackState
from dronerl.video import write_replay

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--out", required=True)
p.add_argument("--courses", type=int, default=256)
p.add_argument("--gates", type=int, default=8)
p.add_argument("--best", type=int, default=4)
p.add_argument("--seed", type=int, default=21)
p.add_argument("--track", nargs="*", default=["leg_cyl=5", "leg_box=2"])
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = p.parse_args()
tk = {k: int(v) if v.isdigit() else float(v) for k, v in (x.split("=") for x in a.track)}
os.makedirs(a.out, exist_ok=True)
path = lambda n: os.path.join(a.out, n)
names = [f"best_{k + 1}.mp4" for k in range(a.best)] + ["median.mp4", "best_1_top.png"]
for n in names:
    assert not os.path.exists(path(n)), f"{path(n)} exists; choose another --out"

res, tr, env, ok, lap = evaluate(load_policy(a.checkpoint, a.device), a.courses, 1.0, a.device, a.seed,
                                 course_cfg=TrackCfg(fixed_gates=a.gates, **tk), record=True)
print("success", res["success_rate"], "s/gate", res["s_per_gate"], flush=True)
st = TrackState(**{k: v.cpu() for k, v in vars(env.course.state).items()})
through = torch.zeros(a.courses)
pairs = torch.zeros(a.courses)
for e, g, pp, q, w in flanking_pairs(st):
    T = int(tr["live"][:, e].sum())
    c = crossing(tr["pos"][:T + 1, e, :2], pp, q)
    if c is not None:
        pairs[e] += 1
        through[e] += float(0 < c < 1)
ok_c = ok.cpu()
spg = lap.cpu() / a.gates
key = torch.where(ok_c, through * 100 - spg, torch.full_like(spg, -1e9))
order = key.argsort(descending=True)
lines = []
for k in range(a.best):
    i = int(order[k])
    if not ok_c[i]:
        break
    t = f"dense obstacles, best {k + 1}: {float(lap[i]):.2f} s, through {int(through[i])} of {int(pairs[i])} gaps"
    write_replay(flight(tr, env, i, t), path(f"best_{k + 1}.mp4"), slowmo=2.0, fps=30)
    lines.append(f"best_{k + 1}.mp4: episode {i}, lap {float(lap[i]):.2f} s ({float(spg[i]):.3f} s per gate), through {int(through[i])} of {int(pairs[i])} gaps")
    print(lines[-1], flush=True)
m = choose(lap.cpu(), ok_c)
write_replay(flight(tr, env, m, f"dense obstacles, median success: {float(lap[m]):.2f} s"), path("median.mp4"), slowmo=2.0, fps=30)
lines.append(f"median.mp4: episode {m}, lap {float(lap[m]):.2f} s, through {int(through[m])} of {int(pairs[m])} gaps")
print(lines[-1], flush=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
i = int(order[0])
s1 = TrackState(**{k: v[i:i + 1] for k, v in vars(st).items()})
ref = reference(s1, portal=7, reach=1)
fig, ax = plt.subplots(figsize=(12, 10))
for k in range(s1.cyl_on.shape[1]):
    if s1.cyl_on[0, k]:
        ax.add_patch(plt.Circle(s1.cyl_xy[0, k].tolist(), float(s1.cyl_r[0, k]), color="k"))
for k in range(s1.box_on.shape[1]):
    if s1.box_on[0, k]:
        c, h, y = s1.box_pos[0, k], s1.box_half[0, k], float(s1.box_yaw[0, k])
        cs, sn = math.cos(y), math.sin(y)
        q = [(float(c[0] + cs * u * h[0] - sn * v * h[1]), float(c[1] + sn * u * h[0] + cs * v * h[1])) for u, v in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        ax.add_patch(plt.Polygon(q, color="saddlebrown"))
n = int(s1.n_gates[0])
for g in range(n):
    c, y = s1.gate_pos[0, g], float(s1.gate_yaw[0, g])
    d = torch.tensor([-math.sin(y), math.cos(y)]) * 0.96
    ax.plot([c[0] - d[0], c[0] + d[0]], [c[1] - d[1], c[1] + d[1]], color="tab:blue", lw=3)
    ax.text(float(c[0]) + 1, float(c[1]) + 1, str(g + 1), color="tab:blue")
rp = ref["path"][0, :n].reshape(-1, 2)
L = flown_length(tr["pos"][:, i:i + 1].cpu(), tr["live"][:, i:i + 1].cpu(), tr["gates_passed"][:, i:i + 1].cpu(), s1.n_gates)
ax.plot(rp[:, 0], rp[:, 1], color="tab:red", lw=1.2, ls="--", label=f"shortest route ({float(ref['length'][0]):.0f} m)")
T = int(tr["live"][:, i].sum())
P = tr["pos"][:T + 1, i].cpu()
ax.plot(P[:, 0], P[:, 1], color="tab:green", lw=1.6, label=f"flight: {float(lap[i]):.2f} s, {float(L[0]):.0f} m, through {int(through[i])} of {int(pairs[i])} gaps")
ax.set_aspect("equal")
ax.legend(loc="best")
ax.set_title(f"dense obstacles ({tk}), best flight of {a.courses}")
plt.tight_layout()
plt.savefig(path("best_1_top.png"), dpi=90)
lines.append(f"best_1_top.png: top view of best_1 (route length {float(ref['length'][0]):.1f} m, flown {float(L[0]):.1f} m)")
with open(path("selection.txt"), "w") as f:
    f.write(f"{a.checkpoint}, {a.courses} dense courses of {a.gates} gates, seed {a.seed}, {tk}: success {res['success_rate']:.3f}\n" + "\n".join(lines) + "\n")
