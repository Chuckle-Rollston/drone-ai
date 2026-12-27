"""Gate pairs and decoys: fixed test set and evaluation (dronerl/companions.py).

    python scripts/gate_pairs_eval.py --make-testset                        # results/gate_pairs/testset.pt (never overwritten)
    python scripts/gate_pairs_eval.py --make-testset --control --testset results/gate_pairs/control.pt   # same, no companions
    python scripts/gate_pairs_eval.py CKPT [CKPT ...] --cue on off --seeds 11 --device mps

Test set: 512 courses from generator 2 (dense 5+2 slots per leg, full difficulty, density mix and route margins 0.7 / 0.35 m
as l1u and l1x were trained), every course
with crossover pairs (pair_p 1, up to 2, 40% of them the hardest case) and decoys (decoy_p 1, up to 2), made on the CPU with
seed 2026 and stored with their facing-aware reference routes, so every checkpoint flies exactly the same courses.

Each env flies one course once (evaluate(): one episode per env, all counted). Metrics per (checkpoint, cue, seed):
* success, crash, WRONG_GATE rate (share of flights that end by flying through a wrong gate), other misses;
* correct-choice rate: of the "decisions" (moments when the next gate stands beside a companion and the flight resolves it
  either by passing the next gate or by flying through the companion: WRONG_GATE within 3 m of the companion's centre), the
  share that were the next gate. Split by companion kind (partner / decoy), the hardest case (the gate just passed is the
  next gate's partner) and frame spacing (< 1.5 m, >= 1.5 m, stacked). Decisions cut short by a crash are counted apart;
* teachers: how often a decoy / partner frame took a box slot from a real box (any, and a real box within 3 m).
Cue: the student camera's LED strips (GateLights p_on 1) with the next gate flashing (on) or steady (off). Teachers do not see
the camera, so they are run once ("-").
"""
import argparse, dataclasses, json, math, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.evaluate import evaluate
from dronerl.track import Track, TrackCfg

TESTSET = "results/gate_pairs/testset.pt"
GEN = dict(gen=1, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, pair_p=1.0, pair_max=2, pair_next=0.4, decoy_p=1.0, decoy_max=2, ref_path=True)


def make_testset(path, n=512, seed=2026, control=False):
    assert not os.path.exists(path), f"{path} exists"
    t = Track(n, "cpu", TrackCfg(**{**GEN, **(dict(pair_p=0.0, decoy_p=0.0) if control else {})}), seed=seed)
    t.reset(torch.ones(n, dtype=torch.bool), torch.ones(n))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    st = t.state
    info = {k: (v.tolist() if torch.is_tensor(v) else v) for k, v in t.comp_stats.items()} if not control else {}
    torch.save(dict(state={k: v.clone() for k, v in vars(st).items()}, ref=t.ref.clone(), gen=GEN, seed=seed, control=control,
                    info=info), path)
    if control:
        print(f"control: {n} courses, {int(st.n_gates.sum())} gates, no companions")
        return
    has = st.mate >= 0
    print(f"{n} courses, {int(st.n_gates.sum())} gates, pairs {int((has & (st.decoy_num == 0)).sum()) // 2} "
          f"(next-gate {int(t.comp_stats['next_pairs'].sum())}), decoys {int((st.decoy_num > 0).sum())}, info {t.comp_stats['stacked']} stacked, "
          f"{t.comp_stats['flipped']} flipped")


def spacing(st, cfg):
    """(N,G) metres between a gate's frame and its companion's (beside: plan; stacked: height), nan without; and stacked (N,G)."""
    outer = cfg.gate_half + cfg.gate_border
    m = st.mate.clamp(min=0)
    other = st.gate_pos.gather(1, m[..., None].expand(-1, -1, 3))
    dz = (st.gate_pos[..., 2] - other[..., 2]).abs()
    stacked = dz > 1e-3
    gap = torch.where(stacked, dz, (st.gate_pos[..., :2] - other[..., :2]).norm(dim=-1)) - 2 * outer
    return torch.where(st.mate >= 0, gap, float("nan")), stacked & (st.mate >= 0)


class Tally:
    """Wraps env.step during evaluate() and counts decisions at gates with companions."""

    KEYS = ("all", "partner", "decoy", "hardest", "gap<1.5", "gap>=1.5", "stacked")

    def __init__(self, policy):
        self.policy = policy
        for k in ("env_overrides",):
            if hasattr(policy, k):
                setattr(self, k, getattr(policy, k))

    def reset(self, env):
        if hasattr(self.policy, "reset"):
            self.policy.reset(env)
        n, d = env.n, env.device
        st = env.course.state
        self.gap, self.stacked = spacing(st, env.course.cfg)
        self.live = torch.ones(n, dtype=torch.bool, device=d)
        self.c = {k: torch.zeros(4, device=d) for k in self.KEYS}     # correct, wrong, crashed there, (unused)
        self.frames = torch.zeros(4, device=d)                         # steps, steps with a box displaced, ... near, frames shown
        step = env.step

        def wrapped(action):
            st = env.course.state
            ar = torch.arange(n, device=d)
            g = env.next_gate.clamp(max=st.gate_yaw.shape[1] - 1)
            mate = st.mate[ar, g]
            active = self.live & (env.next_gate < env.goal) & (mate >= 0)
            h = (env.next_gate - 1).clamp(min=0)
            hardest = active & (env.next_gate >= 1) & (mate == h)
            decoy = active & (st.decoy_num[ar, mate.clamp(min=0)] > 0)
            gp = self.gap[ar, g]
            stk = self.stacked[ar, g]
            mpos = st.gate_pos[ar, mate.clamp(min=0)]
            gpos = st.gate_pos[ar, g]
            out = step(action)
            done, info = out[3], out[5]
            pos = env.sim.pos
            near = ((pos - mpos).norm(dim=-1) < 3.0) | ((pos - gpos).norm(dim=-1) < 3.0)
            right = active & info["passed"]
            wrong = active & (info["reason"] == 8) & ((pos - mpos).norm(dim=-1) < 3.0)
            crash = active & info["crashed"] & near
            groups = dict(all=active, partner=active & ~decoy, decoy=decoy, hardest=hardest, stacked=stk & active)
            groups["gap<1.5"] = active & ~stk & (gp < 1.5)
            groups["gap>=1.5"] = active & ~stk & (gp >= 1.5)
            for k, m in groups.items():
                self.c[k] += torch.stack([(m & right).float().sum(), (m & wrong).float().sum(), (m & crash).float().sum(),
                                          torch.zeros((), device=d)])
            if hasattr(env.course, "boxes_displaced"):
                lv = self.live.float()
                self.frames += torch.stack([lv.sum(), (lv * (env.course.boxes_displaced > 0)).sum(),
                                            (lv * (env.course.near_boxes_displaced > 0)).sum(), (lv * env.course.frames_shown).sum()])
            self.live = self.live & ~done
            return out
        env.step = wrapped

    def __call__(self, env, obs):
        return self.policy(env, obs)

    def summary(self):
        out = {}
        for k, v in self.c.items():
            r, w, c, _ = v.tolist()
            out[k] = dict(correct=int(r), wrong=int(w), crashed=int(c), choice=round(r / (r + w), 4) if r + w else None)
        s, dsp, near, shown = self.frames.tolist()
        if s:
            out["box_slots"] = dict(steps=int(s), displaced_any=round(dsp / s, 4), displaced_within_3m=round(near / s, 4),
                                    frames_shown_per_step=round(shown / s, 3))
        return out


def load(ck, device, cue, window):
    from dronerl.policies import load_policy
    kind = torch.load(ck, map_location="cpu", weights_only=False).get("kind")
    if kind != "student":
        return load_policy(ck, device), False
    from dronerl.student import GateLights, Sensors, student_policy
    leds = GateLights(p_on=1.0, p_flash=1.0 if cue == "on" else 0.0)
    arch = torch.load(ck, map_location="cpu", weights_only=False)["hp"].get("arch")
    if arch in ("mem", "count"):
        return student_policy(ck, device, leds=leds, window=window), True
    pol = student_policy(ck, device)                    # the original Student: same LEDs drawn, through its own Sensors
    reset = pol.reset

    def reset_leds(env, pol=pol):
        reset(env)
        pol.s = Sensors(env, pol.seed, pol.app, leds=leds)
        pol.feat = pol.net.encode(pol.s.img)
    pol.reset = reset_leds
    return pol, True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="*")
    p.add_argument("--make-testset", action="store_true")
    p.add_argument("--control", action="store_true", help="with --make-testset: the same generator without pairs and decoys")
    p.add_argument("--testset", default=TESTSET)
    p.add_argument("--cue", nargs="+", default=["on", "off"])
    p.add_argument("--seeds", type=int, nargs="+", default=[11])
    p.add_argument("--courses", type=int, default=512, help="first this many courses of the test set (one env each)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--no-window", action="store_true", help="students: draw every gate instead of the near window")
    p.add_argument("--out", default="results/gate_pairs/eval.jsonl")
    p.add_argument("--label", default="")
    a = p.parse_args()
    if a.make_testset:
        make_testset(a.testset, control=a.control)
        return
    ts = torch.load(a.testset, weights_only=False)
    from dronerl.track import TrackState
    st = TrackState(**{k: v[:a.courses] for k, v in ts["state"].items()})
    gen = {k: v for k, v in ts["gen"].items() if k not in ("pair_p", "decoy_p", "ref_path")}
    ccfg = TrackCfg(**{**gen, "pair_p": 0.0, "decoy_p": 0.0}, layout=st, layout_ref=ts["ref"][:a.courses], numbers=True)
    for ck in a.checkpoints:
        for cue in a.cue:
            pol, student = load(ck, a.device, cue, not a.no_window)
            if not student and cue != a.cue[0]:
                continue
            for seed in a.seeds:
                tally = Tally(pol)
                r = evaluate(tally, a.courses, 1.0, a.device, seed, course_cfg=ccfg)
                row = dict(checkpoint=ck, label=a.label, cue=cue if student else "-", seed=seed, episodes=r["episodes"],
                           success=r["success_rate"], crash=r["crash_rate"], wrong_gate=r["fail_reasons"].get(8, 0) / r["episodes"],
                           miss_other=r["miss_rate"] - r["fail_reasons"].get(8, 0) / r["episodes"], timeout=r["timeout_rate"],
                           gate_pass_rate=r.get("gate_pass_rate"), fail_reasons=r["fail_reasons"], **tally.summary())
                print(json.dumps(row), flush=True)
                os.makedirs(os.path.dirname(a.out), exist_ok=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
