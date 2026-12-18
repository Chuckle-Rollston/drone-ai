"""Power loops (a gate flown twice, or the one beside it next) and tight spirals: rules, observations, drawing, sampling,
the rule check and the scripted pilot (CPU)."""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dronerl.course import Reason
from dronerl.courses import make, problems
from dronerl.env import RaceEnv
from dronerl.evaluate import evaluate
from dronerl.mathutils import quat_to_mat
from dronerl.pilot import Pilot
from dronerl.render import Renderer
from dronerl.track import Track, TrackCfg


def _loop(side=0.0, z=2.0):
    """Gates 12 m apart along x at height z; gate 3 is gate 2 again (or side metres to its left)."""
    st = make("sprint", 5, obstacles=0.0)
    x = torch.tensor([-24.0, -12, -12, 0, 12])
    st.gate_pos[0] = torch.stack((x, torch.tensor([0, 0, side, 0, 0]), torch.full((5,), z)), 1)
    st.gate_yaw[:], st.gate_tilt[:] = 0.0, 0.0
    st.start_pos[0], st.start_yaw[0] = torch.tensor([-32.0, 0, 1.25]), 0.0
    return st


def _check(st, next_gate, *pts):
    t = Track(1, "cpu", TrackCfg(layout=st))
    path = torch.tensor(pts, dtype=torch.float32) + torch.tensor([-12.0, 0, 2])        # relative to gate 2 (index 1)
    out = t.check(path[None], torch.tensor([next_gate]))
    return "crash" if out["crashed"] else "pass" if out["passed"] else Reason(int(out["reason"])).name if out["missed"] else "none"


def test_loop_rules():
    st = _loop()
    assert _check(st, 1, (-0.3, 0, 0), (0.3, 0, 0)) == "pass"                                     # first time through
    assert _check(st, 2, (0.0, 0, 0), (0.3, 0, 0)) == "none"                                      # no second pass on the same crossing
    assert _check(st, 2, (-0.3, 0, 0), (0.3, 0, 0)) == "pass"                                     # round again and through
    assert _check(st, 2, (2.0, 0, 3.6), (1.0, 0, 3.6), (-1.0, 0, 3.6)) == "none"                 # over the top, backwards above it
    assert _check(st, 2, (5.0, 0, 0), (7.5, 0, 0)) == "none"                                      # still room to pull up
    assert _check(st, 2, (7.5, 0, 0), (8.5, 0, 0)) == "MISSED_GATE"                               # flew on instead of looping
    assert _check(st, 2, (0.3, 0, 0), (-0.3, 0, 0)) == "BACKWARDS"                                # back through the opening
    assert _check(st, 2, (-0.3, 0, 1.5), (0.3, 0, 1.5)) == "MISSED_GATE"                          # second time over the frame
    assert _check(st, 2, (0.3, 3, 0), (-0.3, 3, 0)) == "MISSED_GATE"                              # back round the side, not over
    assert _check(st, 2, (0.3, 3, 0.9), (-0.3, 3, 0.9)) == "MISSED_GATE"                          # ... even high, below the frame top
    assert _check(st, 3, (-12 + 0.3, 3, 0), (-12 - 0.3, 3, 0)) == "none"                          # no such rule for an ordinary gate
    # an ordinary next gate keeps the 2 m limit
    assert _check(st, 3, (-12.0 + 2.5, 0, 0), (-12.0 + 3.0, 0, 0)) == "none"
    assert _check(st, 3, (12.0 + 1.9, 0, 0), (12.0 + 2.1, 0, 0)) == "MISSED_GATE"
    side = _loop(3.0)
    assert _check(side, 2, (-0.3, 3, 0), (0.3, 3, 0)) == "pass"                                   # the gate beside it
    assert _check(side, 2, (-0.3, 0, 0), (0.3, 0, 0)) == "MISSED_GATE"                            # the first one again


def test_loop_window_and_observations():
    st = _loop()
    env = RaceEnv(1, "cpu", course_cfg=TrackCfg(layout=st))
    env.reset_mask(torch.ones(1, dtype=torch.bool))
    origin, head = env.course.frame(torch.tensor([2]))
    assert abs(float(head[0])) < 1e-6 and torch.allclose(origin[0], torch.tensor([-20.0, 0]))    # the gate's own heading, gate at x = 8
    env.next_gate[:] = 1
    obs, _ = env.observe()
    c = obs[0, 38:62].view(2, 4, 3)
    assert torch.equal(c[0], c[1])                                                                # the window shows the gate twice: a loop


def test_loop_gate_drawn_once():
    """Gate 3 repeats gate 2: the image is the one without gate 3 (marked gates would otherwise fight over the same pixels)."""
    st = _loop()
    gone = _loop()
    gone.gate_pos[0, 2] = torch.tensor([0.0, 0, -500])
    cfg = TrackCfg(marks=True)
    r = Renderer(cfg, 64, 64, 90, "cpu")
    pos, q = torch.tensor([[-16.0, 0.3, 2.2]]), torch.tensor([[1.0, 0, 0, 0]])
    a, b = r.render(st, pos, q), r.render(gone, pos, q)
    assert (a[1][0] < 10).sum() > 100 and torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_course_rules_for_loops():
    st = _loop()
    assert problems(st) == []
    bad = _loop(1.5)
    assert any("beside it" in m for m in problems(bad))
    tilted = _loop()
    tilted.gate_tilt[0, 1:3] = 0.5
    assert any("upright" in m for m in problems(tilted))
    high = _loop(z=4.0)
    high.gate_pos[0, :, 2] = torch.tensor([2.0, 4.6, 4.6, 2, 2])
    assert any("ceiling" in m for m in problems(high))
    for shape in ("powerloop", "powerloop_side", "spiral_tight_up", "spiral_tight_down"):
        assert problems(make(shape, obstacles=1.0)) == [], shape


def test_random_loops_and_spirals():
    cfg = TrackCfg(loop_share=0.4, spiral_share=0.6, tilt_share=0.3)
    st = Track(200, "cpu", cfg, seed=4).sample(torch.ones(200))
    assert [b for i in range(200) for b in problems(st, cfg, i)] == []
    n, G = st.n_gates, st.gate_pos.shape[1]
    used = torch.arange(1, G)[None] < n[:, None]
    same = ((st.gate_pos[:, 1:] - st.gate_pos[:, :-1]).norm(dim=-1) < 1e-4) & used
    assert same.sum() > 50 and (st.gate_tilt[:, 1:][same] == 0).all() and (st.gate_tilt[:, :-1][same] == 0).all()
    # spirals: runs of >= 4 legs of 6.4 m (2 R sin 40 deg) turning 80 deg the same way, climbing or descending 0.49 m a gate
    d = st.gate_pos[:, 1:] - st.gate_pos[:, :-1]
    tight = ((d[..., :2].norm(dim=-1) - 2 * 5 * math.sin(math.radians(40))).abs() < 1e-3) & used
    assert (tight.sum(1) >= 4).sum() > 30
    i = int((tight.sum(1) >= 4).float().argmax())
    k = torch.where(tight[i])[0]
    h = torch.atan2(d[i, k, 1], d[i, k, 0])
    turn = torch.rad2deg(torch.remainder(h[1:] - h[:-1] + math.pi, 2 * math.pi) - math.pi)
    assert ((turn.abs() - 80).abs() < 0.01).all() and (turn.sign() == turn.sign()[0]).all()
    assert ((d[i, k, 2].abs() - 2.2 * 80 / 360).abs() < 1e-3).all()
    # off by default: the same seed gives the same courses with the shares at 0 as with no shares at all
    a, b = Track(64, "cpu", TrackCfg(), seed=4).sample(torch.ones(64)), Track(64, "cpu", TrackCfg(loop_share=0.0), seed=4).sample(torch.ones(64))
    assert all(torch.equal(getattr(a, k), getattr(b, k)) for k in vars(a))


def test_scripted_pilot_flies_loops_and_spirals():
    for shape in ("powerloop", "powerloop_side", "spiral_tight_up"):
        pilot = Pilot(v_max=10)
        st = make(shape, obstacles=0.0)
        r, tr, env = evaluate(pilot, 1, 0.0, "cpu", course_cfg=TrackCfg(layout=st), record=True)[:3]
        assert r["success_rate"] == 1.0 and pilot.peak[0, 0] < 5.0, (shape, r)
        if shape.startswith("powerloop"):                                                         # really over the top, upside down
            live = tr["live"][:, 0]
            up = quat_to_mat(tr["quat"][live, 0])[:, 2, 2]
            assert up.min() < -0.9 and tr["pos"][live, 0, 2].max() > float(st.gate_pos[0, 1, 2]) + 3.0
