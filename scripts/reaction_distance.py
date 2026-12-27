"""At what distance does a camera student first react to the pole or block it later hits?
python scripts/reaction_distance.py runs/s2g/best.pt --episodes 1024 --out results/reaction_distance_s2g.json

Pass 1 flies the student (generator-2 mix with 5 / 2 obstacle slots per leg, numbered gates + LEDs, window + nearest 10/4, nominal
physics) and finds, for every flight that ends in HIT_CYLINDER or HIT_BOX, the obstacle it hit (the nearest switched-on obstacle
of that kind to the drone at the crash). Pass 2 repeats the same flights (same seeds; only flights whose crash step and reason
repeat exactly are used) with a second copy of the student that sees the same scene with that one obstacle removed from its
camera (IMU, counter and everything else identical, its own GRU state and frame memory), fed open loop along the real flight.
Its actions are recorded, never flown.
Reaction = the first step at which the two copies' actions differ by more than --thr (any channel), i.e. the obstacle has
started to change what the student does. Reported: horizontal distance from the camera to the obstacle surface at that step,
time before the crash, and the obstacle's apparent width in pixels at that distance at 96 px and at 192 px (pinhole,
hfov 100 deg: f = W/2 / tan 50 deg; width 2 r f / d for a pole, 2 * smaller half side for a block, a lower bound)."""
import argparse, copy, json, math, os, platform, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import Reason
from dronerl.env import RaceEnv
from dronerl.student import HFOV, MEM_SLOTS, GateLights, Sensors, student_policy
from dronerl.track import TrackCfg

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--episodes", type=int, default=1024)
p.add_argument("--seed", type=int, default=11)
p.add_argument("--thr", type=float, default=0.1)
p.add_argument("--device", default="mps")
p.add_argument("--out", required=True)
a = p.parse_args()
dev = torch.device(a.device)
CFG = TrackCfg(gen=1, old_share=0.4, leg_cyl=5, leg_box=2, numbers=True)
KW = dict(window=True, near=(10, 4), leds=GateLights())
F = {w: (w / 2) / math.tan(math.radians(HFOV / 2)) for w in (96, 192)}


def make_env():
    env = RaceEnv(a.episodes, a.device, course_cfg=CFG, seed=a.seed, auto_reset=False)
    env.fixed_difficulty = 1.0
    env.reset_mask(torch.ones(a.episodes, dtype=torch.bool, device=dev))
    return env


class Hidden(Sensors):
    """Sensors that draw the course with one obstacle per env switched off (hide_cyl / hide_box: slot index, -1 = none)."""

    def _shoot(self):
        env, st = self.env, self.env.course.state
        masked = copy.copy(st)
        C, B = st.cyl_on.shape[1], st.box_on.shape[1]
        masked.cyl_on = st.cyl_on & (torch.arange(C, device=dev)[None] != self.hide_cyl[:, None])
        masked.box_on = st.box_on & (torch.arange(B, device=dev)[None] != self.hide_box[:, None])
        env.course.state = masked
        try:
            return super()._shoot()
        finally:
            env.course.state = st


def hit_obstacle(env, reason):
    """Index of the obstacle hit (cylinder or box slot), by nearest surface to the drone."""
    st, pos = env.course.state, env.sim.pos
    dc = (st.cyl_xy - pos[:, None, :2]).norm(dim=-1) - st.cyl_r
    dc = torch.where(st.cyl_on, dc, 1e6)
    rel = pos[:, None, :2] - st.box_pos[..., :2]
    c, s = st.box_yaw.cos(), st.box_yaw.sin()
    lx, ly = c * rel[..., 0] + s * rel[..., 1], -s * rel[..., 0] + c * rel[..., 1]
    db = torch.maximum(lx.abs() - st.box_half[..., 0], ly.abs() - st.box_half[..., 1])
    db = torch.where(st.box_on, db, 1e6)
    return torch.where(reason == Reason.HIT_CYLINDER, dc.argmin(1), -1), torch.where(reason == Reason.HIT_BOX, db.argmin(1), -1)


def surface_distance(env, ci, bi):
    """Horizontal distance from the camera (drone) to the surface of the given obstacle. (N,)"""
    st, pos = env.course.state, env.sim.pos
    i = ci.clamp(min=0)
    dc = (st.cyl_xy.gather(1, i[:, None, None].expand(-1, 1, 2))[:, 0] - pos[:, :2]).norm(dim=-1) - st.cyl_r.gather(1, i[:, None])[:, 0]
    j = bi.clamp(min=0)
    bp = st.box_pos.gather(1, j[:, None, None].expand(-1, 1, 3))[:, 0]
    bh = st.box_half.gather(1, j[:, None, None].expand(-1, 1, 3))[:, 0]
    by = st.box_yaw.gather(1, j[:, None])[:, 0]
    rel = pos[:, :2] - bp[:, :2]
    lx, ly = by.cos() * rel[:, 0] + by.sin() * rel[:, 1], -by.sin() * rel[:, 0] + by.cos() * rel[:, 1]
    db = torch.stack([lx.abs() - bh[:, 0], ly.abs() - bh[:, 1]], 1).clamp(min=0).norm(dim=1)
    return torch.where(ci >= 0, dc, db)


def fly(hide=None):
    env = make_env()
    pol = student_policy(a.checkpoint, a.device, **KW)
    pol.reset(env)
    obs, _ = env.observe()
    n = env.n
    if hide is not None:
        net = pol.net
        sb = Hidden.__new__(Hidden)
        sb.hide_cyl, sb.hide_box = hide
        Sensors.__init__(sb, env, pol.seed, pol.app, memory=True, img=net.hp.get("img", 96), **pol.cam_kw)
        hb = torch.zeros(n, net.hp["hidden"], device=dev)
        fb = net.encode(sb.img)
        cache = torch.zeros(n, MEM_SLOTS, fb.shape[1], device=dev)
    live = torch.ones(n, dtype=torch.bool, device=dev)
    end_t = torch.full((n,), -1, dtype=torch.long, device=dev)
    end_r = torch.zeros(n, dtype=torch.long, device=dev)
    rows, hit = [], None
    first = True
    for t in range(int(env.goal.max()) * env.cfg.steps_per_gate + 500):
        with torch.no_grad():
            act = pol(env, obs)
            if hide is not None:
                if not first and sb.tick(torch.zeros(n, dtype=torch.bool, device=dev)):
                    fb = net.encode(sb.img)
                put = sb.captured[:, None] & (torch.arange(MEM_SLOTS, device=dev)[None] == sb.cap_slot[:, None])
                cache = torch.where(put[..., None], fb[:, None], cache)
                slot, valid, age = sb.memory_index(net.ages)
                mem = cache.gather(1, slot[..., None].expand(-1, -1, cache.shape[2]))
                v = sb.vec()
                v = torch.cat([v, sb.cam()], 1) if net.hp["cam"] else v
                ab, hb = net.core(fb, v, hb, mem, valid, age, ctr=net.ctr(pol.k_used, env.goal))
                d = surface_distance(env, *hide)
                rows.append(((act - ab).abs().amax(1), d, live.clone()))
            first = False
        obs, _, _, done, _, info = env.step(act)
        end = done & live
        end_t = torch.where(end, t, end_t)
        end_r = torch.where(end, info["reason"], end_r)
        if hide is None:
            ci, bi = hit_obstacle(env, info["reason"])
            hit = (ci, bi) if hit is None else (torch.where(end, ci, hit[0]), torch.where(end, bi, hit[1]))
        live = live & ~done
        if t % 25 == 24 and not live.any():
            break
    return end_t, end_r, hit, rows, env


t1, r1, hit, _, env1 = fly()
crash = (r1 == Reason.HIT_CYLINDER) | (r1 == Reason.HIT_BOX)
radius = env1.course.state.cyl_r.gather(1, hit[0].clamp(min=0)[:, None])[:, 0]
bh = env1.course.state.box_half.gather(1, hit[1].clamp(min=0)[:, None, None].expand(-1, 1, 3))[:, 0, :2].amin(1)
size = torch.where(hit[0] >= 0, radius, bh)                       # half width of what was hit
hide = (torch.where(crash, hit[0], -1), torch.where(crash, hit[1], -1))
t2, r2, _, rows, _ = fly(hide)
same = crash & (t2 == t1) & (r2 == r1)
diff = torch.stack([x[0] for x in rows])                            # (T,N)
dist = torch.stack([x[1] for x in rows])
T = diff.shape[0]
steps = torch.arange(T, device=dev)[:, None]
before = steps <= t1[None]
react = (diff > a.thr) & before
has = react.any(0) & same
first_t = torch.where(react, steps, T).amin(0)
d_react = dist.gather(0, first_t.clamp(max=T - 1)[None])[0]
out = dict(checkpoint=a.checkpoint, machine=platform.node(), episodes=a.episodes, seed=a.seed, thr=a.thr,
           crashes=int(crash.sum()), reproduced=int(same.sum()), cases=[])
for e in torch.nonzero(same).flatten().tolist():
    kind = "cylinder" if int(hit[0][e]) >= 0 else "box"
    c = dict(kind=kind, half_width=round(float(size[e]), 3), crash_step=int(t1[e]), reacted=bool(has[e]))
    if has[e]:
        d = max(float(d_react[e]), 0.05)
        c.update(react_step=int(first_t[e]), react_dist=round(d, 2), react_before_crash_s=round((int(t1[e]) - int(first_t[e])) * 0.01, 2),
                 px96=round(2 * float(size[e]) * F[96] / d, 2), px192=round(2 * float(size[e]) * F[192] / d, 2))
    out["cases"].append(c)


def summary(kind):
    cs = [c for c in out["cases"] if c["kind"] == kind]
    r = [c for c in cs if c["reacted"]]
    q = lambda k, f: round(float(torch.tensor([c[k] for c in r]).quantile(f)), 2) if r else None
    return dict(n=len(cs), reacted=len(r), react_dist_median=q("react_dist", 0.5), react_dist_q25=q("react_dist", 0.25),
                react_dist_q75=q("react_dist", 0.75), before_crash_s_median=q("react_before_crash_s", 0.5),
                px96_median=q("px96", 0.5), px192_median=q("px192", 0.5))


out["summary"] = {k: summary(k) for k in ("cylinder", "box")}
print(json.dumps(out["summary"], indent=1))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
