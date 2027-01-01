"""Record episodes, print physical plausibility numbers and write a replay video.
python scripts/replay.py checkpoints/teacher.pt --out media/best [--pick best|median|fail] [--difficulty 1]"""
import argparse, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.courses import track_cfg
from dronerl.evaluate import choose, evaluate, flight
from dronerl.policies import load_policy
from dronerl.track import TrackCfg
from dronerl.video import write_gif, write_replay

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--out", default=None)
p.add_argument("--pick", default="best", choices=["best", "median", "fail"])
p.add_argument("--difficulty", type=float, default=1.0)
p.add_argument("--episodes", type=int, default=100)
p.add_argument("--seed", type=int, default=12345)
p.add_argument("--slowmo", type=float, default=2.0)
p.add_argument("--gif", action="store_true")
p.add_argument("--device", default="mps")
p.add_argument("--long", action="store_true", help="long courses of 3 to 12 gates instead of the two-gate course")
p.add_argument("--gates", type=int, default=0, help="long courses with exactly this many gates")
p.add_argument("--course", default=None, help="fly this course file (scripts/make_courses.py) in every episode")
p.add_argument("--marks", action="store_true", help="long courses: rainbow gates with symbols; a course file decides for itself")
a = p.parse_args()
res, tr, env, ok, lap = evaluate(load_policy(a.checkpoint, a.device), a.episodes, a.difficulty, a.device, a.seed, record=True,
                             course_cfg=track_cfg(a.course) if a.course else TrackCfg(fixed_gates=a.gates, marks=a.marks) if a.long or a.gates else None)
print(res)
L = tr["live"].float()
spd, act = tr["vel"].norm(dim=-1), tr["action"]
da = (act[1:] - act[:-1]).abs()
w = lambda x: ((x * L).sum() / L.sum()).item()
print(f"speed mean {w(spd):.1f} max {(spd * L).max():.1f} m/s | body rate mean {w(tr['omega'].norm(dim=-1)):.1f} max {(tr['omega'].norm(dim=-1) * L).max():.1f} rad/s")
print(f"throttle mean {w(act[..., 0]):.2f} saturated {w((act[..., 0].abs() > .99).float()):.2f} | rates saturated {w((act[..., 1:].abs() > .99).any(-1).float()):.2f}")
print(f"action change per step, mean {((da.mean(-1) * L[1:]).sum() / L[1:].sum()).item():.3f} | min altitude {torch.where(L > 0, tr['pos'][..., 2], torch.tensor(9.)).min():.2f} m")
pos, live = tr["pos"], tr["live"]
jump = (pos[1:] - pos[:-1]).norm(dim=-1) * L[1:]
print(f"largest position jump per 10 ms {jump.max():.3f} m (= {jump.max() * 100:.1f} m/s)")
i = choose(lap / env.goal.cpu(), ok if a.pick != "fail" else ~ok, "median" if a.pick == "median" else "best")
if a.out and i is not None:
    traj = flight(tr, env, i, f"episode {i}, " + (f"lap {lap[i]:.2f} s" if ok[i] else "failed"))
    write_replay(traj, a.out + ".mp4", slowmo=a.slowmo)
    if a.gif:
        write_gif(traj, a.out + ".gif")
    print("wrote", a.out, "episode", i, "steps", len(traj["pos"]))
