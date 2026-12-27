"""Shortest-path report for a checkpoint on random long courses: success, time per gate, flown length against the obstacle-aware
shortest route (dronerl/refpath.py), and how often it flies between two obstacles that flank the straight line of a leg.
python scripts/gap_usage.py checkpoints/teacher_long.pt [--episodes 2000] [--seed 11] [--gates 0] [--json out.json]"""
import argparse, json, math, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.evaluate import evaluate
from dronerl.gaps import leg_ends
from dronerl.policies import load_policy
from dronerl.refpath import flown_length, reference
from dronerl.track import TrackCfg, leg_obstacles

WIDTHS = ((0, 1.5), (1.5, 2), (2, 3), (3, 4), (4, 6), (6, 99))


def flanking_pairs(st):
    """Per leg, pairs of obstacles (track.leg_obstacles) on opposite sides of the clear straight line, each within
    3 m of it, whose centre-to-centre segment crosses the line inside the leg. Yields (env, leg, centre i, centre j, width)."""
    a, b, used = leg_ends(st)
    xy, R, on, _, _, _ = leg_obstacles(st)
    on = on & used[..., None]
    D = b - a
    L = D.norm(dim=-1, keepdim=True)
    u = D / L
    nrm = torch.stack((-u[..., 1], u[..., 0]), -1)
    rel = xy - a[:, :, None]
    s, y = (rel * u[:, :, None]).sum(-1), (rel * nrm[:, :, None]).sum(-1)
    blocked = (on & (y.abs() < R + 0.17) & (s > 0) & (s < L)).any(-1)
    S = xy.shape[2]
    for i in range(S):
        for j in range(i + 1, S):
            t = y[..., i] / (y[..., i] - y[..., j])
            sc = s[..., i] + t * (s[..., j] - s[..., i])
            ok = (on[..., i] & on[..., j] & (y[..., i] * y[..., j] < 0) & ~blocked & (sc > 0) & (sc < L[..., 0])
                  & (y[..., i].abs() < 3 + R[..., i]) & (y[..., j].abs() < 3 + R[..., j]))
            w = (xy[..., i, :] - xy[..., j, :]).norm(dim=-1) - R[..., i] - R[..., j]
            for e, g in zip(*torch.where(ok)):
                yield int(e), int(g), xy[e, g, i], xy[e, g, j], float(w[e, g])


def crossing(P, p, q):
    """Where the flight P (T,2) first crosses the line through p and q, as a fraction along p->q; None if it never does."""
    d = q - p
    side = (P - p) @ torch.stack((-d[1], d[0]))
    t = ((P - p) @ d) / d.square().sum()
    ch = torch.where(side[:-1] * side[1:] < 0)[0]
    if not len(ch):
        return None
    k = ch[0]
    w = side[k] / (side[k] - side[k + 1])
    return float(t[k] + w * (t[k + 1] - t[k]))


def report(policy, episodes, seed, gates=0, device="mps", portal=5, track_kw=None):
    r, tr, env, ok, lap = evaluate(policy, episodes, 1.0, device, seed, course_cfg=TrackCfg(fixed_gates=gates, **(track_kw or {})), record=True)
    st = type(env.course.state)(**{k: v.cpu() for k, v in vars(env.course.state).items()})
    ref = reference(st, portal=portal, reach=1)
    flown = flown_length(tr["pos"], tr["live"], tr["gates_passed"], st.n_gates)
    ratio = flown / ref["length"]
    good = ok & torch.isfinite(ratio)
    rows = []
    for e, g, p, q, w in flanking_pairs(st):
        T = int(tr["live"][:, e].sum())
        c = crossing(tr["pos"][:T + 1, e, :2], p, q)
        if c is not None:
            rows.append((w, 0 < c < 1))
    w = torch.tensor([x[0] for x in rows])
    th = torch.tensor([x[1] for x in rows]).float()
    by = {f"{lo}-{hi}": (int(((w >= lo) & (w < hi)).sum()), float(th[(w >= lo) & (w < hi)].mean()) if ((w >= lo) & (w < hi)).any() else None)
          for lo, hi in WIDTHS}
    return dict(episodes=episodes, seed=seed, gates=gates or "3-12", success=r["success_rate"], crash=r["crash_rate"], s_per_gate=r["s_per_gate"],
                avg_lap_s=r["avg_lap_s"], flown_over_ref_median=float(ratio[good].median()), flown_over_ref_mean=float(ratio[good].mean()),
                gap_pairs=len(rows), through=float(th.mean()) if len(rows) else None, through_by_width=by,
                fail_reasons=r["fail_reasons"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--gates", type=int, default=0, help="fixed number of gates (0: random 3-12)")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--json", default=None)
    p.add_argument("--track", nargs="*", default=[], help="TrackCfg overrides k=v, e.g. leg_cyl=4 leg_box=2")
    a = p.parse_args()
    tk = {k: (lambda v: float(v) if "." in v else int(v))(v) for k, v in (x.split("=") for x in a.track)}
    out = report(load_policy(a.checkpoint, a.device), a.episodes, a.seed, a.gates, a.device, track_kw=tk)
    if tk:
        out["track"] = tk
    print(json.dumps(out, indent=1))
    if a.json:
        json.dump(dict(checkpoint=a.checkpoint, **out), open(a.json, "w"), indent=1)
