"""Compare camera students on the same layouts: two-gate and long courses, nominal and randomised conditions, and (for MemStudent)
with the old frames blanked. python scripts/compare_students.py checkpoints/student.pt runs/s2d/best.pt --episodes 2000 --seeds 11 12
CountStudent checkpoints also get counter statistics and the cases true / nocorrect / inject / inject_nocorrect / nonumbers.
--numbers renders numbered gates (needed for checkpoints trained with them). Writes one JSON row per (checkpoint, case, course, seed)."""
import argparse, json, os, sys
from dataclasses import replace

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import CourseCfg
from dronerl.evaluate import evaluate
from dronerl.physics import QuadParams
from dronerl.student import student_policy
from dronerl.track import TrackCfg

p = argparse.ArgumentParser()
p.add_argument("checkpoints", nargs="+")
p.add_argument("--episodes", type=int, default=2000)
p.add_argument("--seeds", type=int, nargs="+", default=[11, 12])
p.add_argument("--cases", nargs="+", default=["nominal", "fov", "lat35", "lat50", "blank"])
p.add_argument("--courses", nargs="+", default=["two", "long"])
p.add_argument("--out", default="results/students_compare.jsonl")
p.add_argument("--device", default="mps")
p.add_argument("--numbers", action="store_true", help="numbered gates (CourseCfg.numbers), except in the case 'nonumbers'")
p.add_argument("--window", action="store_true", help="MemStudent/CountStudent: windowed long-course frames, as in training")
a = p.parse_args()

P = QuadParams()
CASES = {   # name: (params, policy kwargs)
    "nominal": (P, {}),
    "fov": (P, dict(fov=(90.0, 110.0), tilt=(42.0, 48.0), cam_noise=(2.0, 1.0))),   # old Student sees the lens change, not the values
    "lat35": (replace(P, latency=0.035, latency_range=(0.035, 0.035)), {}),
    "lat50": (replace(P, latency=0.050, latency_range=(0.050, 0.050)), {}),
    "blank": (P, dict(blank=True)),
    "true": (P, dict(counter="true")),
    "nocorrect": (P, dict(counter_kw=dict(correct=False))),
    "inject": (P, dict(inject=1.0)),
    "inject_nocorrect": (P, dict(inject=1.0, counter_kw=dict(correct=False))),
    "nodetector": (P, dict(counter_kw=dict(thr=2.0, correct=False))),         # counter ablated: never counts, stays at 0
    "nonumbers": (P, {}),
}
COUNT_ONLY = ("true", "nocorrect", "inject", "inject_nocorrect", "nodetector")


class CounterStats:
    """Wraps a CountStudentPolicy and records, per flight while it lasts, whether its counter matched the simulator's count.
    Within 0.3 s after a true pass event the counter may lag (the detector is trained to fire within 0.1 s), so those steps
    are not judged."""

    def __init__(self, pol):
        self.pol = pol

    def reset(self, env):
        self.pol.reset(env)
        n, d = env.n, env.device
        self.live = torch.ones(n, dtype=torch.bool, device=d)
        self.since = torch.full((n,), 1000, dtype=torch.long, device=d)
        z = lambda: torch.zeros(n, dtype=torch.bool, device=d)
        self.behind, self.ahead, self.hit, self.right_end = z(), z(), z(), z()
        self.read = torch.zeros(2, device=d)            # read head: correct steps, judged steps (live, away from a pass)
        self.fires = torch.zeros(n, device=d)
        self.passes = torch.zeros(n, device=d)
        step = env.step

        def wrapped(action):
            out = step(action)
            done, info = out[3], out[5]
            self.since = torch.where(info["passed"], 1, self.since + 1)
            self.passes += (info["passed"] & self.live).float()
            self.live = self.live & ~done
            return out
        env.step = wrapped

    def __call__(self, env, obs):
        a = self.pol(env, obs)
        k, true = self.pol.k_used, env.next_gate
        judge = self.live & (self.since > 30)
        self.behind |= judge & (k < true)
        self.ahead |= judge & (k > true)
        if self.pol.inject > 0:
            self.hit |= self.pol.inj & (env.steps == self.pol.inj_at) & self.live
        self.right_end = torch.where(self.live, k == true, self.right_end)
        self.read += torch.stack([((self.pol.read_logits.argmax(-1) == true.clamp(max=self.pol.read_logits.shape[-1] - 1)) & judge).float().sum(),
                                  judge.float().sum()])
        self.fires += (self.pol.gc.fired & self.live).float()
        return a

    def summary(self):
        n = self.live.numel()
        rd, nj = self.read.tolist()
        out = dict(read_acc=rd / max(nj, 1), detector_fires=self.fires.sum().item(), true_passes=self.passes.sum().item(),
                   counter_always_right=(~self.behind & ~self.ahead).float().mean().item(), counter_ever_behind=self.behind.float().mean().item(),
                   counter_ever_ahead=self.ahead.float().mean().item())
        if self.pol.inject > 0:
            h = self.hit
            out.update(injected=int(h.sum()), recovered=(self.right_end & h).float().sum().item() / max(int(h.sum()), 1))
        return out
for ck in a.checkpoints:
    arch = torch.load(ck, map_location="cpu", weights_only=False)["hp"].get("arch")
    mem, cnt = arch in ("mem", "count"), arch == "count"
    for case in a.cases:
        params, kw = CASES[case]
        if (not mem and case == "blank") or (not cnt and case in COUNT_ONLY):
            continue
        if mem and a.window:
            kw = dict(kw, window=True)
        for course in a.courses:
            for seed in a.seeds:
                pol = student_policy(ck, a.device, **kw) if mem else student_policy(ck, a.device)
                if not mem and "fov" in kw:                      # old Student: same lens draws, nothing given to the net
                    from dronerl.student import Sensors
                    reset = pol.reset
                    def reset_fov(env, pol=pol, kw=kw):
                        pol.s = Sensors(env, pol.seed, pol.app, fov=kw["fov"], tilt=kw["tilt"])
                        pol.h = torch.zeros(env.n, pol.net.hp["hidden"], device=env.device)
                        pol.feat, pol.first = pol.net.encode(pol.s.img), True
                    pol.reset = reset_fov
                num = a.numbers and case != "nonumbers"
                ccfg = TrackCfg(numbers=num) if course == "long" else CourseCfg(numbers=num)
                if cnt:
                    pol = CounterStats(pol)
                r = evaluate(pol, a.episodes, 1.0, a.device, seed, params=params, course_cfg=ccfg)
                row = dict(checkpoint=ck, case=case, course=course, seed=seed, numbers=num, **{k: r.get(k) for k in (
                    "episodes", "success_rate", "crash_rate", "miss_rate", "timeout_rate", "avg_lap_s", "gate_pass_rate", "fail_reasons")})
                if cnt:
                    row.update(pol.summary())
                print(json.dumps(row), flush=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
