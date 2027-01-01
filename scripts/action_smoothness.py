"""How much a policy's commands chatter: mean per-step |a_t - a_{t-1}| per channel (thrust, roll, pitch, yaw) over live steps, and mean
|a|, on the level no-pole gap courses (dronerl.gaps, no obstacles) and the first 512 courses of everything2. Teachers or students.
python scripts/action_smoothness.py CKPT [CKPT ...] [--seed 11] [--out results/student_el/smoothness.jsonl]
Copied from worktree student-el (25 Dec 2026), with a teacher-only fallback for elements2. The elements-line teachers chatter 2-3x more than sp1e, the teacher every good camera student came from."""
import argparse, json, os, platform, sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
from dronerl.evaluate import evaluate
from dronerl.gaps import gap_course
from dronerl.track import TrackCfg, TrackState
import elem_eval

p = argparse.ArgumentParser()
p.add_argument("checkpoints", nargs="+")
p.add_argument("--seed", type=int, default=11)
p.add_argument("--episodes", type=int, default=512)
p.add_argument("--device", default="mps")
p.add_argument("--out", default="results/student_el/smoothness.jsonl")
a = p.parse_args()
built = [gap_course(None, v) for v in range(8)]
lvl = TrackState(**{k: torch.cat([getattr(s, k) for s, _ in built]) for k in vars(built[0][0])})
for ck in a.checkpoints:
    for name in ("level", "everything2"):
        E = a.episodes
        st = lvl if name == "level" else elem_eval.load("everything2")
        if name != "level":
            st = type(st)(**{k: v[:E] for k, v in vars(st).items()})
        if hasattr(elem_eval, "load_any"):
            pol, num = elem_eval.load_any(ck, a.device)
        else:       # elements2 copy (teachers only): elem_eval here has no load_any
            from dronerl.policies import load_policy
            pol, num = load_policy(ck, a.device), False
        r, tr, env, ok, lap = evaluate(pol, E, 1.0, a.device, a.seed, course_cfg=TrackCfg(layout=st, numbers=num), record=True)
        act, live = tr["action"].float(), tr["live"].float()
        both = live[1:] * live[:-1]
        da = ((act[1:] - act[:-1]).abs() * both[..., None]).sum((0, 1)) / both.sum()
        speed = tr["vel"].float().norm(dim=-1)
        row = dict(checkpoint=ck, set=name, seed=a.seed, machine=platform.node(), success_rate=r["success_rate"],
                   dact=[round(float(x), 4) for x in da], act_abs=[round(float(x), 3) for x in (act.abs() * live[..., None]).sum((0, 1)) / live.sum()],
                   mean_speed=round(float((speed * live).sum() / live.sum()), 2))
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
