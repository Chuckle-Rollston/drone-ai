"""Shared helper for the live-flying tests: flights flown through the whole radio pipeline by a checkpoint standing in for the pilot."""
import functools
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dronerl.courses import read_file, to_arrays
from dronerl.live import ENDED, LiveFlight, PolicyPilot
from dronerl.radio import Profile
from dronerl.track import Track, TrackCfg

ROOT = os.path.join(os.path.dirname(__file__), "..")
CKPT = os.path.join(ROOT, "checkpoints", "teacher_long.pt")


def random_course(gates=6, seed=5, difficulty=1.0):
    st = Track(1, "cpu", TrackCfg(fixed_gates=gates), seed=seed).sample(torch.tensor([difficulty]))
    return to_arrays(st, 0, name=f"random{gates}_s{seed}")


def gap_course(width="1.2", v=0):
    return read_file(os.path.join(ROOT, "media", "courses", "gaps", f"gap_{width}_v{v}.json"))


@functools.lru_cache(maxsize=None)
def _policy():
    if not os.path.exists(CKPT):
        pytest.skip("checkpoints/teacher_long.pt is needed as a stand-in pilot")
    from dronerl.policies import load_policy
    return load_policy(CKPT, "cpu")


def fly(course, profile=None, randomize=0.0, keep_obs=True, max_ticks=8000, seed=0):
    """Flies one flight with the policy pilot producing raw radio axes. Returns the LiveFlight (ended)."""
    lv = LiveFlight(course, profile or Profile(), randomize=randomize, keep_obs=keep_obs, source="policy", seed=seed)
    pilot = PolicyPilot(lv, _policy())
    for k in range(max_ticks):
        lv.tick(pilot.read(), now=k * 0.01)
        if lv.phase == ENDED:
            break
    return lv
