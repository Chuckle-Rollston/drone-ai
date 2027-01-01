"""Where and why flights fail on the sliding-gate and moving-obstacle sets (25 Dec 2026).

    python scripts/elem_failures.py CKPT [CKPT ...] --sets mgate movers --seed 11 --out results/elements/failures.jsonl

Per failed flight: crash reason; the gate it was flying to (sliding or not); where on the leg (share of the leg's plan length
flown since the previous gate). Sliding-gate frame hits (HIT_GATE while flying to a sliding gate, the drone within 1.5 m of
its plane): the drone's offset u from the opening's centre along the motion axis and the gate's velocity v along it at the
crash; "lagging" = the drone is on the side the gate is moving away from (sign u = -sign v, |u| > 0.4 m): it aimed at where the
gate was. Obstacle hits (HIT_CYLINDER / HIT_BOX): the obstacle touched (closest surface at the crash), whether it moves in plan,
bobs, or stands still, and "moved into it" = the crash point was clear of that obstacle where it stood 0.3 s earlier (clearance
> drone radius + 0.05 m): the drone flew a line that was free 0.3 s before, i.e. it did not anticipate the motion.
"""
import argparse, json, os, platform, sys
from collections import Counter

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dronerl.course import Reason, gate_axes
from dronerl.evaluate import evaluate
from dronerl.policies import load_policy
from dronerl.track import MovingTrackState, TrackCfg, gate_motion_at, motion_at, zmotion_at
import elem_eval

R_DRONE = 0.17


def box_clear(p, pos, half, yaw):
    rel = p - pos
    c, s = torch.cos(yaw), torch.sin(yaw)
    loc = torch.stack((rel[..., 0] * c + rel[..., 1] * s, rel[..., 1] * c - rel[..., 0] * s, rel[..., 2]), -1)
    q = loc.abs() - half
    return q.clamp(min=0).norm(dim=-1) + q.max(-1).values.clamp(max=0)


def obstacles_at(st, i, t):
    """Cylinder xy (C,2), radius, height, on; box pos (B,3), half, yaw, on; and plan-moving / bobbing flags, for course i at time t."""
    cxy, bpos = st.cyl_xy[i].clone(), st.box_pos[i].clone()
    cmov = torch.zeros(cxy.shape[0], dtype=torch.bool)
    bmov = torch.zeros(bpos.shape[0], dtype=torch.bool)
    bbob = torch.zeros_like(bmov)
    if isinstance(st, MovingTrackState):
        tt = torch.tensor(t)
        cxy = motion_at(st.cyl_c[i], st.cyl_mv[i], tt)[0]
        bpos[:, :2] = motion_at(st.box_c[i], st.box_mv[i], tt)[0]
        bobbing = st.box_zmv[i, :, 0] != 0
        bpos[:, 2] = torch.where(bobbing, zmotion_at(st.box_cz[i], st.box_zmv[i], tt)[0], st.box_pos[i, :, 2])
        cmov = st.cyl_mv[i, :, :2].abs().sum(-1) > 0
        bmov = st.box_mv[i, :, :2].abs().sum(-1) > 0
        bbob = bobbing
    return cxy, bpos, cmov, bmov, bbob


def clearances(st, i, t, p):
    cxy, bpos, cmov, bmov, bbob = obstacles_at(st, i, t)
    dc = (p[:2] - cxy).norm(dim=-1) - st.cyl_r[i]
    dc = torch.where(p[2] > st.cyl_h[i], torch.sqrt(dc.clamp(min=0) ** 2 + (p[2] - st.cyl_h[i]) ** 2), dc)
    dc = torch.where(st.cyl_on[i], dc, torch.full_like(dc, 99.0))
    db = box_clear(p, bpos, st.box_half[i], st.box_yaw[i])
    db = torch.where(st.box_on[i], db, torch.full_like(db, 99.0))
    return dc, db, cmov, bmov, bbob


def analyse(ckpt, kind, seed, device):
    pol = load_policy(ckpt, device)
    st = elem_eval.load(kind)
    ov = getattr(pol, "env_overrides", None)
    if ov:
        ov["route_replan"] = 20
    r, tr, env, ok, lap = evaluate(pol, len(st.n_gates), 1.0, device, seed, course_cfg=TrackCfg(layout=st), record=True,
                                   params=getattr(pol, "params", None))
    dt = env.cfg.dt
    live = tr["live"]
    T = live.shape[0]
    last = (live.long() * torch.arange(T)[:, None]).max(0).values          # last live step per episode
    sliding = (st.gate_mv[..., :3] != 0).any(-1) if isinstance(st, MovingTrackState) else torch.zeros_like(st.gate_yaw, dtype=torch.bool)
    rows = Counter()
    lag, where, into = Counter(), [], Counter()
    for i in torch.nonzero(~ok)[:, 0].tolist():
        te = int(last[i])
        t = (te + 1) * dt
        p = tr["pos"][min(te + 1, T - 1), i]
        g = int(tr["gates"][i])
        rsn = Reason(int(tr["reason"][i])).name
        G = st.gate_yaw.shape[1]
        gc = min(g, G - 1)
        prev = st.start_pos[i] if g == 0 else st.gate_pos[i, gc - 1]
        if isinstance(st, MovingTrackState) and g > 0 and sliding[i, gc - 1]:
            prev = gate_motion_at(st.gate_c[i, gc - 1], st.gate_mv[i, gc - 1], torch.tensor(t))[0]
        gpos, gvel = st.gate_pos[i, gc], torch.zeros(3)
        if sliding[i, gc]:
            gpos, gvel = gate_motion_at(st.gate_c[i, gc], st.gate_mv[i, gc], torch.tensor(t))
        leg = (gpos[:2] - prev[:2]).norm().clamp(min=1e-3)
        frac = float(((p[:2] - prev[:2]).norm() / leg).clamp(0, 1.5))
        to_sliding = bool(sliding[i, gc])
        key = f"{rsn}|{'to_sliding' if to_sliding else 'to_static'}"
        rows[key] += 1
        where.append(dict(reason=rsn, frac=round(frac, 2), to_sliding=to_sliding))
        if rsn == "HIT_GATE" and to_sliding:
            x, y, z = gate_axes(st.gate_yaw[i, gc], st.gate_pitch[i, gc], st.gate_roll[i, gc])
            if abs(float((p - gpos) @ x)) < 1.5:
                d = st.gate_mv[i, gc, :3] / st.gate_mv[i, gc, :3].norm()
                u, v = float((p - gpos) @ d), float(gvel @ d)
                axis = "updown" if abs(float(d[2])) > 0.5 else "sideways"
                if abs(u) > 0.4 and abs(v) > 0.05:
                    lag[f"{axis}|{'lagging' if u * v < 0 else 'leading'}"] += 1
                else:
                    lag[f"{axis}|central_or_still"] += 1
        if rsn in ("HIT_CYLINDER", "HIT_BOX"):
            dc, db, cmov, bmov, bbob = clearances(st, i, t, p)
            cyl = rsn == "HIT_CYLINDER"
            d = dc if cyl else db
            j = int(d.argmin())
            kindo = ("cyl" if cyl else "box") + "|" + ("moving" if (cmov[j] if cyl else bmov[j]) else ("bobbing" if (not cyl and bbob[j]) else "static"))
            dc0, db0, *_ = clearances(st, i, max(t - 0.3, 0.0), p)
            before = float((dc0 if cyl else db0)[j])
            into[f"{kindo}|{'moved_into_it' if before > R_DRONE + 0.05 else 'was_there'}"] += 1
    fr = torch.tensor([w["frac"] for w in where]) if where else torch.zeros(0)
    hist = {f"{a:.1f}-{a + 0.25:.2f}": int(((fr >= a) & (fr < a + 0.25)).sum()) for a in (0.0, 0.25, 0.5, 0.75, 1.0)}
    return dict(checkpoint=ckpt, set=kind, seed=seed, machine=platform.node(), episodes=len(ok), success=round(float(ok.float().mean()), 4),
                failures=int((~ok).sum()), by_reason_and_target=dict(rows), sliding_gate_hits=dict(lag), obstacle_hits=dict(into),
                where_on_leg=hist)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--sets", nargs="*", default=["mgate", "movers"])
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", default="results/elements/failures.jsonl")
    a = p.parse_args()
    for ck in a.checkpoints:
        for kind in a.sets:
            row = analyse(ck, kind, a.seed, a.device)
            print(json.dumps(row), flush=True)
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
