"""Videos for the moving-obstacle tier and generator 2, with numbered gates and LED strips (the next gate flashes).
  best_1..K.mp4    successes on moving-obstacle courses, ranked by close passes (drone within 2.5 m of an obstacle's surface
                   while it moves), then by seconds per gate
  median.mp4       the median success (by seconds per gate) on moving-obstacle courses
  generator.mp4    the median success on a generator 2 course without moving obstacles
  *_top.png        top views of the courses; README.md with the numbers; selection.json
python scripts/moving_media.py CKPT --out media/moving_obstacles [--courses 256] [--best 3] [--seed 31]
Refuses to overwrite existing files.
"""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.coursegen import DENSITY
from dronerl.evaluate import evaluate, flight
from dronerl.policies import load_policy
from dronerl.track import TrackCfg, motion_at
from dronerl.video import top_view, write_replay

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--out", required=True)
p.add_argument("--courses", type=int, default=256)
p.add_argument("--best", type=int, default=3)
p.add_argument("--seed", type=int, default=31)
p.add_argument("--min-gates", type=int, default=6)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
p.add_argument("--dry", action="store_true", help="choose and report, write no video")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
pol = load_policy(a.checkpoint, a.device)
base = dict(gen=1, leg_cyl=5, leg_box=2, min_gates=a.min_gates, numbers=True)


def fly(**extra):
    cfg = TrackCfg(**base, **extra)
    r, tr, env, ok, lap = evaluate(pol, a.courses, 1.0, a.device, a.seed, course_cfg=cfg, record=True)
    return r, tr, env, ok, lap


def close_passes(tr, st, i):
    """Moving obstacles that the drone passed within 2.5 m of (surface), while they moved, in episode i."""
    T = int(tr["live"][:, i].sum())
    pos = tr["pos"][:T, i]
    t = torch.arange(T) * 0.01
    n = 0
    for c, mv, on, R in ((st.cyl_c[i], st.cyl_mv[i], st.cyl_on[i], st.cyl_r[i]), (st.box_c[i], st.box_mv[i], st.box_on[i], st.box_half[i, :, :2].norm(dim=-1))):
        m = on & (mv[:, :2].norm(dim=-1) > 0)
        if not m.any():
            continue
        xy, _ = motion_at(c[m][None].cpu(), mv[m][None].cpu(), t[:, None])           # (T,k,2)
        d = (pos[:, None, :2] - xy).norm(dim=-1) - R[m].cpu()
        n += int((d.amin(0) < 2.5).sum())
    return n


def name(k):
    path = os.path.join(a.out, k)
    assert not os.path.exists(path), f"{path} exists"
    return path


sel, lines = {}, []
r, tr, env, ok, lap = fly(move_share=1.0)
st = type(env.course.state)(**{k: v.cpu() for k, v in vars(env.course.state).items()})
dens = env.course.gen_stats["info"]["density"].cpu()
spg = lap / st.n_gates.float()
idx = [i for i in torch.where(ok & (dens >= 2))[0].tolist()]
cp = {i: close_passes(tr, st, i) for i in idx}
ranked = sorted(idx, key=lambda i: (-cp[i], float(spg[i])))
med = sorted(idx, key=lambda i: float(spg[i]))
jobs = [(f"best_{k + 1}", i, "moving obstacles") for k, i in enumerate(ranked[:a.best])]
if med:
    jobs.append(("median", med[len(med) // 2], "moving obstacles, median"))
summary = dict(moving=dict(success=r["success_rate"], s_per_gate=r["s_per_gate"], courses=a.courses, seed=a.seed))
for key, i, what in jobs:
    mv = (torch.cat((st.cyl_mv[i], st.box_mv[i]))[:, :2].norm(dim=-1) > 0) & torch.cat((st.cyl_on[i], st.box_on[i]))
    info = dict(episode=i, gates=int(st.n_gates[i]), lap=round(float(lap[i]), 2), s_per_gate=round(float(spg[i]), 3), close_passes=cp[i],
                moving=int(mv.sum()), obstacles=int(st.cyl_on[i].sum() + st.box_on[i].sum()), density=DENSITY[int(dens[i])])
    sel[key] = info
    title = f"{what}: {info['gates']} gates, {info['moving']} of {info['obstacles']} obstacles moving"
    if not a.dry:
        f = flight(tr, env, i, title)
        f["leds"] = True
        write_replay(f, name(key + ".mp4"), fps=30)
        one = type(st)(**{k: v[i:i + 1] for k, v in vars(st).items()})
        top_view(one, env.course.cfg, title=key).save(name(key + "_top.png"))
    print(key, json.dumps(info), flush=True)

r2, tr2, env2, ok2, lap2 = fly()
st2 = type(env2.course.state)(**{k: v.cpu() for k, v in vars(env2.course.state).items()})
dens2 = env2.course.gen_stats["info"]["density"].cpu()
spg2 = lap2 / st2.n_gates.float()
idx2 = sorted([i for i in torch.where(ok2 & (dens2 >= 1))[0].tolist()], key=lambda i: float(spg2[i]))
summary["generator"] = dict(success=r2["success_rate"], s_per_gate=r2["s_per_gate"], courses=a.courses, seed=a.seed)
if idx2:
    i = idx2[len(idx2) // 2]
    info = dict(episode=i, gates=int(st2.n_gates[i]), lap=round(float(lap2[i]), 2), s_per_gate=round(float(spg2[i]), 3),
                obstacles=int(st2.cyl_on[i].sum() + st2.box_on[i].sum()), density=DENSITY[int(dens2[i])])
    sel["generator"] = info
    if not a.dry:
        f = flight(tr2, env2, i, f"generator 2 course ({info['density']} obstacles), median success")
        f["leds"] = True
        write_replay(f, name("generator.mp4"), fps=30)
        one = type(st2)(**{k: v[i:i + 1] for k, v in vars(st2).items()})
        top_view(one, env2.course.cfg, title="generator").save(name("generator_top.png"))
    print("generator", json.dumps(info), flush=True)
json.dump(dict(checkpoint=a.checkpoint, summary=summary, selection=sel), open(os.path.join(a.out, "selection.json" if not a.dry else "selection_dry.json"), "w"), indent=1)
