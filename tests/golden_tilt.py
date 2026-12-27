"""Fingerprints of rollouts and renders, to show that the tilted-gate code leaves untilted courses bit-identical.

`python tests/golden_tilt.py write` (run on the code before tilted gates, commit d8c9b3d) stores tests/data/tilt2_golden.json;
tests/test_tilt.py recomputes the same numbers with the current code and compares them exactly. CPU only."""
import hashlib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dronerl.course import CourseCfg  # noqa: E402
from dronerl.env import EnvCfg, RaceEnv  # noqa: E402
from dronerl.render import Renderer, fpv_camera_pose  # noqa: E402
from dronerl.track import TrackCfg  # noqa: E402

PATH = os.path.join(os.path.dirname(__file__), "data", "tilt2_golden.json")


def h(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def rollout(course_cfg, n=16, steps=120, seed=3, ecfg=None):
    env = RaceEnv(n, "cpu", cfg=ecfg or EnvCfg(), course_cfg=course_cfg, seed=seed)
    env.fixed_difficulty = 1.0
    env.reset_mask(torch.ones(n, dtype=torch.bool))
    g = torch.Generator().manual_seed(seed)
    acc = hashlib.sha256()
    for _ in range(steps):
        a = (torch.rand(n, 4, generator=g) * 2 - 1) * 0.6
        a[:, 0] = a[:, 0] * 0.3 + 0.1
        obs, priv, rew, done, timeout, info = env.step(a)
        for t in (obs, priv, rew, done):
            acc.update(t.detach().cpu().float().contiguous().numpy().tobytes())
    st = env.course.state
    return dict(roll=acc.hexdigest()[:16], gate_pos=h(st.gate_pos), gate_yaw=h(st.gate_yaw)), env


def policy_rollout(path, n=32, steps=300, seed=5):
    """The l1z teacher (runs/t2a/start.pt) on generator-2 courses: passes, crashes and finishes all happen."""
    from dronerl.policies import teacher_policy
    pol = teacher_policy(path, "cpu")
    cc = TrackCfg(gen=1, old_share=0.5, gap_share=0.15, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35, max_gates=6)
    env = RaceEnv(n, "cpu", cfg=EnvCfg(k_xt=0.05, route_obs=6, route_step=2.5), course_cfg=cc, seed=seed)
    env.fixed_difficulty = 1.0
    env.reset_mask(torch.ones(n, dtype=torch.bool))
    obs, _ = env.observe()
    acc, passed = hashlib.sha256(), 0
    with torch.no_grad():
        for _ in range(steps):
            obs, priv, rew, done, timeout, info = env.step(pol(env, obs))
            for t in (obs, rew, done, env.next_gate):
                acc.update(t.detach().cpu().float().contiguous().numpy().tobytes())
            passed += int(env.next_gate.sum())
    return dict(roll=acc.hexdigest()[:16], gates=passed)


def render_fp(env):
    r = Renderer(env.course.cfg, 48, 48, 100.0, "cpu", compile=False)
    s = env.sim
    pos, quat = fpv_camera_pose(s.pos, s.quat, 45.0)
    st = env.course.state
    rgb, depth = r.render(st, pos, quat)
    return dict(rgb=h(rgb), depth=h(depth))


def fingerprints():
    out = {}
    cases = dict(
        two_gate=None,
        long_old=TrackCfg(),
        gen2=TrackCfg(gen=1, old_share=0.5, gap_share=0.15, leg_cyl=5, leg_box=2, ref_inflate=0.7, ref_inflate_min=0.35),
    )
    for name, cc in cases.items():
        ecfg = EnvCfg(k_xt=0.05, route_obs=6) if name == "gen2" else None
        fp, env = rollout(cc, ecfg=ecfg)
        fp.update(render_fp(env))
        out[name] = fp
    ck = os.path.join(os.path.dirname(__file__), "..", "runs", "t2a", "start.pt")
    if os.path.exists(ck):
        out["l1z_policy"] = policy_rollout(ck)
    return out


if __name__ == "__main__":
    fp = fingerprints()
    print(json.dumps(fp, indent=1))
    if sys.argv[1:] == ["write"]:
        json.dump(fp, open(PATH, "w"), indent=1)
