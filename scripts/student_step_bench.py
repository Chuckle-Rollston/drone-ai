"""Inference cost of camera students: time per control step (camera frame every 2nd step: render + CNN + memory + GRU) and memory.
python scripts/student_step_bench.py CKPT ... --out results/student_step_bench.json [--envs 1 64 512] [--device mps]
Flies gen-2 long courses (window + nearest 10/4, LEDs, numbers) for --steps steps after a warm-up; times the policy call only
(not the simulator), with a device sync per step. Also reports the net's parameter count, the CNN alone on one frame, and the
process's peak memory (MPS driver allocation where available)."""
import argparse, json, os, platform, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.env import RaceEnv
from dronerl.student import GateLights, student_policy
from dronerl.track import TrackCfg

p = argparse.ArgumentParser()
p.add_argument("checkpoints", nargs="+")
p.add_argument("--out", required=True)
p.add_argument("--envs", type=int, nargs="+", default=[1, 64, 512])
p.add_argument("--steps", type=int, default=200)
p.add_argument("--device", default="mps")
a = p.parse_args()
dev = torch.device(a.device)


def sync():
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


res = json.load(open(a.out)) if os.path.exists(a.out) else {}
for ck in a.checkpoints:
    pol = student_policy(ck, a.device, window=True, near=(10, 4), leds=GateLights())
    net = pol.net
    row = res.setdefault(ck, {})
    row.update(machine=platform.node(), device=a.device, img=net.hp.get("img", 96), params=sum(q.numel() for q in net.parameters()))
    for n in a.envs:
        env = RaceEnv(n, a.device, course_cfg=TrackCfg(gen=1, old_share=0.4, leg_cyl=5, leg_box=2, numbers=True), seed=3)
        env.set_curriculum(1.0)
        obs, _ = env.observe()
        pol.reset(env)
        times = []
        for t in range(a.steps + 20):
            sync()
            t0 = time.perf_counter()
            act = pol(env, obs)
            sync()
            if t >= 20:
                times.append(time.perf_counter() - t0)
            obs, *_ = env.step(act)
        img = pol.s.img[:1]
        with torch.no_grad():
            for _ in range(5):
                net.encode(img)
            sync()
            t0 = time.perf_counter()
            for _ in range(50):
                net.encode(img)
            sync()
        tt = torch.tensor(times)
        row[f"envs{n}"] = dict(ms_per_step_mean=round(1e3 * float(tt.mean()), 3), ms_per_step_median=round(1e3 * float(tt.median()), 3),
                               ms_per_frame_step=round(1e3 * float(tt[(torch.arange(len(tt)) % 2) == 0].mean()), 3),
                               cnn_ms_one_frame=round(1e3 * (time.perf_counter() - t0) / 50, 3))
        print(ck, n, row[f"envs{n}"], flush=True)
    if dev.type == "mps":
        row["mps_driver_gb_after"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
    import resource
    row["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2)    # bytes on macOS
    json.dump(res, open(a.out, "w"), indent=1)
