"""Where do camera students fail on the gap test courses? (21 Dec diagnostic, no training.)

    python scripts/gap_diag.py runs/s2i/remote/best.pt runs/s2j/best.pt runs/s2l/best.pt runs/s2m/best.pt --out results/gap_diag.json

Flies the gap test (dronerl.gaps: 8 six-gate courses, a pole pair on every leg after the first, gap on the straight line) at
1.2 / 2 / 3 m and without poles, seed 11, 1000 episodes, exactly as s2f_compare (numbered gates, LEDs, window). Same env index =
same course and same noise for every checkpoint. Per failed flight: the leg it failed on (gates passed), the reason, and where:
- 'gap': within 2.5 m (along the leg) of the pair's gap centre;
- 'gate': within 1.5 m of the next gate's plane (for HIT_GATE also which bar: side / top / bottom, from the crash point in the
  gate frame);
- 'other': anywhere else.
Plus, per pair of checkpoints, how many flights flip from success to failure on the same course and seed."""
import argparse, json, math, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import Reason
from dronerl.evaluate import evaluate
from dronerl.gaps import gap_course, pair_geometry
from dronerl.student import GateLights, student_policy
from dronerl.track import TrackCfg, TrackState

p = argparse.ArgumentParser()
p.add_argument("checkpoints", nargs="+")
p.add_argument("--out", default="results/gap_diag.json")
p.add_argument("--episodes", type=int, default=1000)
p.add_argument("--device", default="mps")
a = p.parse_args()
V, E = 8, a.episodes
res = {"episodes": E, "seed": 11, "runs": {}}
oks = {}
for width in (1.2, 2.0, 3.0, None):
    built = [gap_course(width, v) for v in range(V)]
    st = TrackState(**{k: torch.cat([getattr(s, k) for s, _ in built]) for k in vars(built[0][0])})
    G = st.gate_pos.shape[1]
    var = torch.arange(E) % V
    if width is not None:
        gc = torch.cat([pair_geometry(s, torch.full((1, G), width), torch.full((1, G), g["radius"]), torch.full((1, G), g["along"]),
                                      torch.zeros(1, G))[1] for s, g in built])            # (V,G,2) gap centre per leg
    for ck in a.checkpoints:
        pol = student_policy(ck, a.device, window=True, near=(10, 4), leds=GateLights())
        r, tr, env, ok, lap = evaluate(pol, E, 1.0, a.device, 11, course_cfg=TrackCfg(layout=st, numbers=True), record=True)
        live = tr["live"]
        T = live.shape[0]
        end = live.sum(0).clamp(min=1) - 1
        crash = tr["pos"][end, torch.arange(E)]                                            # last recorded position (E,3)
        leg = tr["gates"].long()                                                           # heading for gate `leg`
        fail = ~ok
        legc = leg.clamp(max=G - 1)
        gp = st.gate_pos[var, legc]
        gy = st.gate_yaw[var, legc]
        nrm = torch.stack([gy.cos(), gy.sin()], 1)
        lat = torch.stack([-gy.sin(), gy.cos()], 1)
        rel = crash[:, :2] - gp[:, :2]
        to_plane = (rel * nrm).sum(1)
        side = (rel * lat).sum(1)
        up = crash[:, 2] - gp[:, 2]
        where = torch.full((E,), 2)                                                        # 0 gap, 1 gate, 2 other
        if width is not None:
            gcen = gc[var, legc]
            d_gap = (crash[:, :2] - gcen).norm(dim=1)
            where = torch.where(d_gap < 2.5, 0, where)
        where = torch.where((where == 2) & (to_plane.abs() < 1.5), 1, where)
        names = ("gap", "gate", "other")
        reasons = tr["reason"]
        row = {"success": round(float(ok.float().mean()), 4), "failures": int(fail.sum())}
        by = {}
        for l in range(G):
            m = fail & (leg == l)
            if not m.any():
                continue
            d = {}
            for w in range(3):
                mm = m & (where == w)
                if mm.any():
                    d[names[w]] = {Reason(int(k)).name: int(v) for k, v in zip(*torch.unique(reasons[mm], return_counts=True))}
            by[f"leg{l}"] = d
        row["by_leg"] = by
        tot = {}
        for w in range(3):
            mm = fail & (where == w)
            tot[names[w]] = {Reason(int(k)).name: int(v) for k, v in zip(*torch.unique(reasons[mm], return_counts=True))}
        row["by_place"] = tot
        hg = fail & (reasons == int(Reason.HIT_GATE))
        if hg.any():
            bar = torch.where(side[hg].abs() > 0.6, 0, torch.where(up[hg] > 0, 1, 2))
            row["hit_gate_bar"] = {"side": int((bar == 0).sum()), "top": int((bar == 1).sum()), "bottom": int((bar == 2).sum())}
            row["hit_gate_median_speed"] = round(float(tr["vel"][end, torch.arange(E)][hg].norm(dim=1).median()), 1)
            row["hit_gate_after_pair_on_leg"] = int((hg & (leg >= 1)).sum())
        res["runs"].setdefault(str(width), {})[ck] = row
        oks[(str(width), ck)] = ok
        print(width, ck, json.dumps(row), flush=True)
    base = a.checkpoints[0]
    for ck in a.checkpoints[1:]:
        o0, o1 = oks[(str(width), base)], oks[(str(width), ck)]
        res["runs"][str(width)].setdefault("flips", {})[f"{base} -> {ck}"] = {"lost": int((o0 & ~o1).sum()), "gained": int((~o0 & o1).sum())}
    json.dump(res, open(a.out + ".tmp", "w"), indent=1)
    os.replace(a.out + ".tmp", a.out)
print("GAPDIAGDONE", flush=True)
