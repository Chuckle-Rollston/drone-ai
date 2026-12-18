"""Compare checkpoints on untilted and tilted long courses (held-out seeds) and look for tilted-gate exploits.
python scripts/tilt_compare.py runs/t1_start.pt runs/t1a/best.pt --episodes 200 --json results/tilt_compare.json
Per course set: success, gates, failures; for tilted gates also how they end (crash on the frame, missed, backwards), the speed
along the pass direction at each passage (negative = wrong way round, impossible by the rules), ceiling contacts, timeouts."""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import gate_axes
from dronerl.courses import track_cfg
from dronerl.evaluate import evaluate
from dronerl.policies import load_policy
from dronerl.track import TrackCfg

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("checkpoints", nargs="+")
p.add_argument("--episodes", type=int, default=200)
p.add_argument("--seed", type=int, default=4242, help="training evaluates with seed 777")
p.add_argument("--tilt", type=float, default=0.3)
p.add_argument("--loops", type=float, default=0.0, help="also a set with this power-loop share (and --spirals), untilted")
p.add_argument("--spirals", type=float, default=0.0)
p.add_argument("--courses", nargs="*", default=[], help="course files, flown --episodes // 4 times each")
p.add_argument("--device", default="cpu")
p.add_argument("--json", default=None)
a = p.parse_args()
torch.set_num_threads(8)
names = {1: "gate frame", 2: "cylinder", 3: "box", 4: "ground", 5: "bounds", 6: "missed gate", 7: "backwards", 0: "timeout"}
sets = [("untilted", TrackCfg(), a.episodes, a.seed), (f"tilted {a.tilt:.0%}", TrackCfg(tilt_share=a.tilt), a.episodes, a.seed + 1)]
if a.loops or a.spirals:
    sets += [(f"loops {a.loops:.0%} spirals {a.spirals:.0%}", TrackCfg(loop_share=a.loops, spiral_share=a.spirals), a.episodes, a.seed + 3)]
sets += [(os.path.basename(c)[:-5], track_cfg(c), max(1, a.episodes // 4), a.seed + 2) for c in a.courses]
out = {}
for ck in a.checkpoints:
    pol = load_policy(ck, a.device)
    for name, cfg, n, seed in sets:
        r, tr, env, ok, lap = evaluate(pol, n, 1.0, a.device, seed, course_cfg=cfg, record=True)
        st = env.course.state
        tilt, yaw = st.gate_tilt.cpu(), st.gate_yaw.cpu()
        G = tilt.shape[1]
        gp = tr["gates_passed"]                                            # (T,N)
        k = gp[:-1].clamp(max=G - 1).T                                     # gate being flown at each step (N,T-1)
        passed = ((gp[1:] > gp[:-1]) & tr["live"][:-1]).T                 # evaluate keeps stepping after an episode ends: not counted
        x = gate_axes(yaw.gather(1, k), tilt.gather(1, k))[0]
        along = (tr["vel"][1:].transpose(0, 1) * x).sum(-1)
        steep = tilt.gather(1, k).abs() > 0.785
        last = tr["gates"].clamp(max=G - 1)                                # gate where each failed episode ended
        end_steep = tilt.gather(1, last[:, None])[:, 0].abs() > 0.785
        fail = ~ok
        rep = torch.cat((torch.zeros(st.gate_pos.shape[0], 1, dtype=torch.bool), (st.gate_pos.cpu()[:, 1:] - st.gate_pos.cpu()[:, :-1]).norm(dim=-1) < 5.0), 1)
        rep &= torch.arange(G)[None] < st.n_gates.cpu()[:, None]               # gates reached by a power loop
        live = tr["live"]
        zmax = torch.where(live, tr["pos"][..., 2], 0).amax(0)
        row = dict(success=r["success_rate"], gates=r["gates_passed_avg"], of=r["gates_avg"], gate_pass=r["gate_pass_rate"], s_per_gate=r["s_per_gate"],
                   fails={names[c]: v for c, v in r["fail_reasons"].items()},
                   steep_gates=int((tilt.abs() > 0.785).sum()), steep_passages=int((passed & steep).sum()),
                   steep_fails={names[c]: int(((tr["reason"] == c) & fail & end_steep).sum()) for c in names if ((tr["reason"] == c) & fail & end_steep).any()},
                   along_steep=[round(float(along[passed & steep].min()), 2), round(float(along[passed & steep].median()), 2)] if (passed & steep).any() else None,
                   along_upright=round(float(along[passed & ~steep].median()), 2),
                   ceiling=int((zmax > 7.4).sum()), timeouts=int(r["timeout_rate"] * n),
                   loops=int(rep.sum()), loops_done=int((passed & rep.gather(1, k)).sum()), loop_fails=int((fail & rep.gather(1, last[:, None])[:, 0]).sum()))
        out[f"{ck} | {name}"] = row
        print(f"{ck:28s} {name:12s} " + json.dumps(row), flush=True)
if a.json:
    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    json.dump(out, open(a.json, "w"), indent=1)
