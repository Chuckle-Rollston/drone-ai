"""Replays of a policy on courses with 3 and more gates, plus a README with the facts of every video.
python scripts/make_long_media.py checkpoints/teacher.pt [--out media/3plus_gates] [--episodes 100]
Run it again with a better checkpoint: it replaces its own files and leaves everything else in the folder alone."""
import argparse, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import Reason
from dronerl.evaluate import choose, evaluate, flight
from dronerl.policies import load_policy
from dronerl.track import TrackCfg
from dronerl.video import write_gif, write_replay

SETTINGS = [(n, name, d) for n in (3, 6, 12, 24) for name, d in (("easy", 0.0), ("hard", 1.0))]
CRASH = (6, "hard")                                     # setting the typical crash is taken from
GIFS = ((6, "hard"), (3, "hard"), (6, "easy"), (3, "easy"))   # the first of these with a successful flight becomes the GIF

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--out", default="media/3plus_gates")
p.add_argument("--episodes", type=int, default=100, help="flights sampled per setting")
p.add_argument("--seed", type=int, default=12345)
p.add_argument("--slowmo", type=float, default=2.0)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--marks", action="store_true", help="rainbow gates with symbols and a chequered finish")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
path = lambda name: os.path.join(a.out, name)
policy = load_policy(a.checkpoint, a.device)
it = torch.load(a.checkpoint, map_location="cpu", weights_only=False).get("it")
rows, rates, gif = [], [], {}

def save(name, write, traj, n, diff, result, rate, **kw):
    write(traj, path(name), **kw)
    rows.append(f"| [{name}]({name}) | {n} | {diff} | {result} | {rate} |")
    print("wrote", path(name), "|", result, "|", rate, flush=True)

for n, diff, d in SETTINGS:
    stem = f"{n:02d}_gates_{diff}"
    for old in (stem + ".mp4", stem + ".gif", stem + "_crash.mp4"):      # nothing from an earlier checkpoint may survive
        if os.path.exists(path(old)):
            os.remove(path(old))
    res, tr, env, ok, lap = evaluate(policy, a.episodes, d, a.device, a.seed, course_cfg=TrackCfg(fixed_gates=n, marks=a.marks), record=True)
    rate = f"{int(ok.sum())} of {a.episodes} ({100 * res['success_rate']:.0f}%)"
    rates.append(f"| {n} | {diff} | {rate} | {res['gates_passed_avg']:.1f} | " + (f"{res['avg_lap_s']:.2f} s |" if ok.any() else "- |"))
    i = choose(lap, ok)
    if i is None:
        print(f"SKIPPED {stem}: no successful flight in {a.episodes}", flush=True)
    else:
        traj, result = flight(tr, env, i, f"{n} gates, {diff}: {lap[i]:.2f} s"), f"success, {lap[i]:.2f} s"
        save(stem + ".mp4", write_replay, traj, n, diff, result, rate, slowmo=a.slowmo, fps=30)
        gif[n, diff] = traj, result, rate
    if (n, diff) == CRASH:
        secs = tr["live"].sum(0) * env.cfg.dt
        i = choose(secs, tr["crashed"])
        if i is None:
            print(f"SKIPPED crash: none in {a.episodes} flights of {stem}", flush=True)
        else:
            why = Reason(int(tr["reason"][i])).name.lower().replace("_", " ")
            save(stem + "_crash.mp4", write_replay, flight(tr, env, i, f"{n} gates, {diff}: crash"), n, diff,
                 f"crash ({why}) after {secs[i]:.2f} s, {int(tr['gates'][i])} of {n} gates passed", rate, slowmo=a.slowmo, fps=30)
for n, diff in GIFS:
    if (n, diff) in gif:
        traj, result, rate = gif[n, diff]
        save(f"{n:02d}_gates_{diff}.gif", write_gif, traj, n, diff, result + " (same flight as the mp4)", rate)
        break

nl = "\n"
with open(path("README.md"), "w") as f:
    f.write(f"""# Courses with 3 and more gates

Checkpoint: `{a.checkpoint}`{f" (iteration {it})" if it is not None else ""}. Made by `scripts/make_long_media.py`, seed {a.seed}.

- Easy is difficulty 0: no obstacles, small turns. Hard is difficulty 1: obstacles, sharp turns, wind, pushes and a randomised drone.
- Success means every gate in order and direction, then slowing down without a crash. Time is from the start to the last gate.
- Each success video is the median-time flight among the successes of {a.episodes} random courses, not the best one. The crash is the one of median length.
- The mp4 files play at 1/{a.slowmo:g} speed, the GIF at real speed. {"Gates go through the rainbow in order, with symbols; the finish is chequered." if a.marks else "The last gate is blue, all others are orange."}

| Video | Gates | Difficulty | This flight | Success rate of the setting |
|---|---|---|---|---|
{nl.join(rows)}

All settings tried. One without a success has no success video.

| Gates | Difficulty | Success | Gates passed on average | Average time of successes |
|---|---|---|---|---|
{nl.join(rates)}
""")
print("wrote", path("README.md"))
