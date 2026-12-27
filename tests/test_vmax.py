"""Speed limit (EnvCfg.k_vmax / vmax, student-el 25 Dec 2026): cost k * max(0, |v| - vmax) per step, |v| the speed after the step.
Expected values by hand from the simulator's velocity; off (k_vmax 0) is bit-identical."""
import numpy as np

from dronerl.env import EnvCfg
from test_fast3 import GA, step


def test_speed_limit_cost_above_and_below():
    pos = (GA + np.array([-8.0, 0.0, 0.0])).tolist()             # 8 m before gate 1, in the open
    for v, k, vmax in ((20.0, 0.05, 16.0), (12.0, 0.05, 16.0), (25.0, 0.2, 10.0)):
        r1, p1, info, env = step(EnvCfg(k_vmax=k, vmax=vmax, push_prob=0.0), pos, [v, 0.0, 0.0])
        r0, *_ = step(EnvCfg(push_prob=0.0), pos, [v, 0.0, 0.0])
        assert not bool(info["crashed"][0])
        speed = float(np.linalg.norm(env.sim.vel[0].double().numpy()))
        want = k * max(0.0, speed - vmax)
        assert abs((r1 - r0) + want) < 1e-4, (v, r1 - r0, want)
        if v < vmax:
            assert r1 == r0


def test_speed_limit_off_is_identical():
    pos = (GA + np.array([-8.0, 0.0, 0.0])).tolist()
    r1, *_ = step(EnvCfg(k_vmax=0.0, vmax=5.0, push_prob=0.0), pos, [20.0, 0.0, 0.0])
    r0, *_ = step(EnvCfg(push_prob=0.0), pos, [20.0, 0.0, 0.0])
    assert r1 == r0
