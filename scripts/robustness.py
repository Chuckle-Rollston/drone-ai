"""Success outside the training distribution.  python scripts/robustness.py checkpoints/teacher.pt [--episodes 2000]"""
import argparse, os, sys
from dataclasses import replace

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.evaluate import evaluate
from dronerl.physics import QuadParams
from dronerl.policies import load_policy

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--episodes", type=int, default=2000)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = p.parse_args()
P = QuadParams()
scale = lambda t, k: tuple(k * v for v in t)
cases = {
    "training distribution": {},
    "latency 35 ms (trained 10-30)": dict(latency=0.035, latency_range=(0.035, 0.035)),
    "latency 50 ms": dict(latency=0.050, latency_range=(0.050, 0.050)),
    "motor lag 50 ms (trained 25-39)": dict(motor_tau=0.05, motor_tau_range=(0.05, 0.05)),
    "mass +15% on top of the trained +-10%": dict(mass=P.mass * 1.15),
    "mass +30%": dict(mass=P.mass * 1.30),
    "rotor thrust -15%": dict(kf=P.kf * 0.85),
    "rotor thrust +15%": dict(kf=P.kf * 1.15),
    "drag x2": dict(drag_linear=scale(P.drag_linear, 2), drag_quad=scale(P.drag_quad, 2)),
    "wind x2 (8 m/s + gusts)": dict(wind_max=8.0, gust_std=scale(P.gust_std, 2)),
    "rate loop gains -30%": dict(kp=scale(P.kp, 0.7), ki=scale(P.ki, 0.7), kd=scale(P.kd, 0.7)),
}
for name, kw in cases.items():
    r = evaluate(load_policy(a.checkpoint, a.device), a.episodes, 1.0, a.device, 21, params=replace(P, **kw))
    print(f"{name:40s} success {100 * r['success_rate']:5.1f}%  lap {r['avg_lap_s'] or float('nan'):.2f} s", flush=True)
