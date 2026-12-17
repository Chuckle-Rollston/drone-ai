"""Fingerprints of rollouts and renders, so that a code change can be shown to leave untilted courses bit for bit alone.
python tests/golden.py SRC OUT.json    # fingerprint the dronerl package found in SRC (e.g. an exported older commit)
tests/test_tilt.py compares the current code with tests/data/tilt0_golden.json, which was made from commit 82504d8."""
import hashlib
import json
import os
import sys

import torch

CHECKPOINT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "checkpoints", "teacher.pt")
COURSE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "media", "courses", "spiral.json")


def digest(xs):
    h = hashlib.sha256()
    for x in xs:
        x = x.detach().cpu().contiguous()
        h.update((x.float() + 0.0 if x.is_floating_point() else x.long()).numpy().tobytes())   # + 0.0: -0 and 0 are the same value
    return h.hexdigest()[:16]


def fingerprints():
    from dronerl.course import CourseCfg
    from dronerl.courses import track_cfg
    from dronerl.env import EnvCfg, RaceEnv
    from dronerl.policies import load_teacher
    from dronerl.render import Renderer
    from dronerl.track import TrackCfg

    torch.set_num_threads(1)
    net, _ = load_teacher(CHECKPOINT, "cpu")
    out = {}
    for name, ccfg, steps in (("two_gate", None, 300), ("long", TrackCfg(), 500), ("long_marks", TrackCfg(marks=True), 200),
                              ("course_file", track_cfg(COURSE), 400)):
        env = RaceEnv(32, "cpu", EnvCfg(bank_size=256), ccfg, seed=5)
        env.set_curriculum(1.0)
        env.reset_mask(torch.ones(32, dtype=torch.bool))
        obs, priv = env.observe()
        rows = {k: [] for k in ("obs", "priv", "rew", "done", "reason", "gates")}
        with torch.no_grad():
            for _ in range(steps):
                act = net.act_mean(obs) + 0.3 * torch.sin(torch.arange(32.0))[:, None]    # some noise, so that there are crashes too
                obs, priv, rew, done, _, info = env.step(act)
                for k, v in dict(obs=obs, priv=priv, rew=rew, done=done, reason=info["reason"], gates=info["gates"]).items():
                    rows[k].append(v)
        for k, v in rows.items():
            out[f"{name}/{k}"] = digest(v)
        out[f"{name}/events"] = [int(torch.stack(rows["done"]).sum()), int(torch.stack(rows["gates"])[-1].sum())]
        r = Renderer(env.course.cfg if ccfg else CourseCfg(), 48, 36, 90.0, "cpu", compile=False)
        st = env.course.state
        rgb, depth = r.render(st, env.sim.pos + torch.tensor([-2.0, 0.0, 0.6]), env.sim.quat, env.sim.pos, env.sim.quat)
        out[f"{name}/render"] = digest([rgb, depth])
    return out


if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(sys.argv[1]))
    import dronerl
    print("fingerprinting", os.path.dirname(dronerl.__file__))
    res = fingerprints()
    os.makedirs(os.path.dirname(os.path.abspath(sys.argv[2])), exist_ok=True)
    json.dump(res, open(sys.argv[2], "w"), indent=1)
    print(json.dumps(res, indent=1))
