"""Fixed machine benchmark for the "time to learn the three-gate power loop" experiment (20 Dec 2026): run it on every machine that
trains or distils, with nothing else on its GPU, so that wall-clock times can be machine-adjusted.

    python scripts/bench_machine.py --out results/pl3/bench_<machine>.json

1. env: RaceEnv, 8192 envs, TrackCfg(**PRESETS["pl3_family"]), difficulty 1, seed 0, auto-reset; actions from a fixed generator
   (uniform in [-0.5, 0.5]) plus an ActorCritic(512, 256, 128, obstacle encoder) actor forward per step, as in a PPO rollout. 20 warm-up steps, then
   200 timed steps -> env steps/s.
2. camera: RaceEnv with 1024 envs on the same courses, Sensors (96 px, 2x2 supersampled, sliding window, numbered gates, LED strips,
   FOV 90-110, tilt 42-48), 3 warm-up frames, then 50 timed frames -> frames/s (env-frames, i.e. 1024 per call) and ms per call.
Course sampling (the bank) is setup and not timed. Each part is repeated 3 times; the median is reported.
"""
import argparse, json, os, platform, statistics, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.env import RaceEnv
from dronerl.ppo import ActorCritic
from dronerl.student import GateLights, Sensors
from dronerl.track import PRESETS, TrackCfg

p = argparse.ArgumentParser()
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
p.add_argument("--out", default=None)
a = p.parse_args()
dev = a.device
sync = torch.mps.synchronize if dev == "mps" else (torch.cuda.synchronize if dev == "cuda" else (lambda: None))
torch.manual_seed(0)
res = dict(machine=platform.node(), device=dev, torch=torch.__version__, when=time.strftime("%Y-%m-%d %H:%M:%S %Z"))

# 1. env + policy forward
t_setup = time.time()
env = RaceEnv(8192, dev, course_cfg=TrackCfg(**PRESETS["pl3_family"]), seed=0)
env.set_curriculum(1.0)
env.reset_mask(torch.ones(8192, dtype=torch.bool, device=env.device))
obs, priv = env.observe()
net = ActorCritic(env.obs_dim, env.priv_dim, raw_from=env.raw_from, obst_enc=True).to(dev)
gen = torch.Generator(device=dev).manual_seed(0)
sync()
res["env_setup_s"] = round(time.time() - t_setup, 1)
runs = []
for rep in range(3):
    for i in range(220):
        if i == 20:
            sync()
            t = time.time()
        with torch.no_grad():
            net.act_mean(obs)
        act = torch.rand(8192, 4, generator=gen, device=dev) - 0.5
        obs, priv, rew, done, timeout, info = env.step(act)
    sync()
    runs.append(200 * 8192 / (time.time() - t))
res["env_steps_per_s"] = round(statistics.median(runs))
res["env_steps_per_s_runs"] = [round(r) for r in runs]
print(json.dumps({k: res[k] for k in ("machine", "env_setup_s", "env_steps_per_s")}), flush=True)
del env, net

# 2. camera render
env = RaceEnv(1024, dev, course_cfg=TrackCfg(**PRESETS["pl3_family"], numbers=True), seed=1)
env.fixed_difficulty = 1.0
env.reset_mask(torch.ones(1024, dtype=torch.bool, device=env.device))
s = Sensors(env, seed=2, window=True, fov=(90, 110), tilt=(42, 48), memory=False, leds=GateLights(p_on=1.0, p_flash=1.0))
for _ in range(3):
    s._shoot()
runs = []
for rep in range(3):
    sync()
    t = time.time()
    for _ in range(50):
        s._shoot()
    sync()
    runs.append((time.time() - t) / 50)
ms = statistics.median(runs) * 1000
res["camera_ms_per_call_1024"] = round(ms, 1)
res["camera_frames_per_s"] = round(1024 / (ms / 1000))
res["camera_ms_runs"] = [round(r * 1000, 1) for r in runs]
print(json.dumps({k: res[k] for k in ("camera_ms_per_call_1024", "camera_frames_per_s")}), flush=True)
if a.out:
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
