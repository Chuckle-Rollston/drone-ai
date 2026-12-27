"""l1u-style flight on dense obstacle courses with wind, gusts and random pushes switched off: fly a batch (seed 11), take the
FIRST episode (lowest index) that succeeds, render it and a top view into a NEW folder, and report the batch success.
python scripts/dense_calm.py CKPT --out media/dense_calm [--episodes 512] [--seed 11]"""
import argparse, json, math, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gap_usage import crossing, flanking_pairs
from dronerl.env import EnvCfg
from dronerl.evaluate import evaluate, flight
from dronerl.physics import QuadParams
from dronerl.policies import load_policy
from dronerl.refpath import flown_length, reference
from dronerl.track import TrackCfg, TrackState
from dronerl.video import write_replay

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--out", required=True)
p.add_argument("--episodes", type=int, default=512)
p.add_argument("--seed", type=int, default=11)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
names = ("first_success.mp4", "first_success_top.png", "result.json")
for n in names:
    assert not os.path.exists(os.path.join(a.out, n)), n

params = QuadParams(wind_max=0.0, gust_std=(0.0, 0.0, 0.0))          # no steady wind, no gusts
env_cfg = EnvCfg(push_prob=0.0)                                      # no random pushes
ccfg = TrackCfg(leg_cyl=5, leg_box=2)                                # dense courses, random 3-12 gates, as in results/dense
res, tr, env, ok, lap = evaluate(load_policy(a.checkpoint, a.device), a.episodes, 1.0, a.device, a.seed, env_cfg=env_cfg,
                                 course_cfg=ccfg, record=True, params=params)
print("success", res["success_rate"], "s/gate", res["s_per_gate"], "fails", res["fail_reasons"], flush=True)
i = int(torch.where(ok)[0][0])
st = TrackState(**{k: v[i:i + 1].cpu() for k, v in vars(env.course.state).items()})
n = int(st.n_gates[0])
T = int(tr["live"][:, i].sum())
pairs = thr = 0
for e, g, pp, q, w in flanking_pairs(st):
    c = crossing(tr["pos"][:T + 1, i, :2], pp, q)
    if c is not None:
        pairs += 1
        thr += int(0 < c < 1)
ref = reference(st, portal=7, reach=1)
L = float(flown_length(tr["pos"][:, i:i + 1], tr["live"][:, i:i + 1], tr["gates_passed"][:, i:i + 1], st.n_gates)[0])
out = dict(checkpoint=a.checkpoint, seed=a.seed, episodes=a.episodes, first_success_episode=i, failed_before=int((~ok[:i]).sum()),
           lap_s=float(lap[i]), gates=n, s_per_gate=float(lap[i]) / n, gap_pairs_crossed=pairs, gap_pairs_through=thr,
           flown_m=L, route_m=float(ref["length"][0]), batch_success=res["success_rate"], batch_s_per_gate=res["s_per_gate"],
           batch_fail_reasons=res["fail_reasons"], obstacles=int(st.cyl_on.sum() + st.box_on.sum()),
           off=dict(wind_max=0.0, gust_std=[0, 0, 0], push_prob=0.0))
print(json.dumps(out), flush=True)
write_replay(flight(tr, env, i, f"dense obstacles, calm air: {float(lap[i]):.2f} s, {n} gates"), os.path.join(a.out, names[0]), slowmo=2.0, fps=30)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(12, 10))
for k in range(st.cyl_on.shape[1]):
    if st.cyl_on[0, k]:
        ax.add_patch(plt.Circle(st.cyl_xy[0, k].tolist(), float(st.cyl_r[0, k]), color="k"))
for k in range(st.box_on.shape[1]):
    if st.box_on[0, k]:
        c, h, y = st.box_pos[0, k], st.box_half[0, k], float(st.box_yaw[0, k])
        cs, sn = math.cos(y), math.sin(y)
        ax.add_patch(plt.Polygon([(float(c[0] + cs * u * h[0] - sn * v * h[1]), float(c[1] + sn * u * h[0] + cs * v * h[1]))
                                  for u, v in ((1, 1), (-1, 1), (-1, -1), (1, -1))], color="saddlebrown"))
for g in range(n):
    c, y = st.gate_pos[0, g], float(st.gate_yaw[0, g])
    d = torch.tensor([-math.sin(y), math.cos(y)]) * 0.96
    ax.plot([c[0] - d[0], c[0] + d[0]], [c[1] - d[1], c[1] + d[1]], color="tab:blue", lw=3)
    ax.text(float(c[0]) + 1, float(c[1]) + 1, str(g + 1), color="tab:blue")
rp = ref["path"][0, :n].reshape(-1, 2)
ax.plot(rp[:, 0], rp[:, 1], color="tab:red", lw=1.2, ls="--", label=f"shortest route ({out['route_m']:.0f} m)")
P = tr["pos"][:T + 1, i]
ax.plot(P[:, 0], P[:, 1], color="tab:green", lw=1.6, label=f"flight: {out['lap_s']:.2f} s, {L:.0f} m")
ax.set_aspect("equal")
ax.legend(loc="best")
ax.set_title(f"dense obstacles, calm air: episode {i} (seed {a.seed}), the first success")
plt.tight_layout()
plt.savefig(os.path.join(a.out, names[1]), dpi=90)
json.dump(out, open(os.path.join(a.out, names[2]), "w"), indent=1)
