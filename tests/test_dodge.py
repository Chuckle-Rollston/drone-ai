"""DodgePilot's collision prediction (pilot.obstacle_clearance), 27 Dec 2026. Expected values by hand: obstacle centres from
c + a sin(w t + phase) evaluated with math.sin, distances from plane geometry."""
import math

import torch

from dronerl.pilot import obstacle_clearance


def cyl(c, mv, r, h, on=True):
    t = lambda x: torch.tensor([[x]], dtype=torch.float64)
    return (t(c), t(mv), t(r), t(h), torch.tensor([[on]]))


def box(c, mv, cz, zmv, half, yaw, on=True):
    t = lambda x: torch.tensor([[x]], dtype=torch.float64)
    return (t(c), t(mv), t(cz), t(zmv), t(half), t(yaw), torch.tensor([[on]]))


def clear(p, t, c=None, b=None):
    P = torch.tensor(p, dtype=torch.float64).reshape(1, 1, 1, 3)
    T = torch.tensor([[t]], dtype=torch.float64)
    return float(obstacle_clearance(P, T, c, b)[0, 0, 0])


def test_moving_cylinder_side_top_inside():
    c = cyl([2.0, 0.0], [1.0, 0.0, math.pi, 0.0], 0.5, 3.0)
    x = 2.0 + math.sin(math.pi * 0.5)                         # centre at t = 0.5: x = 3
    assert abs(clear([4.0, 0.0, 1.0], 0.5, c) - (4.0 - x - 0.5)) < 1e-9
    assert abs(clear([4.0, 0.0, 1.0], 0.0, c) - 1.5) < 1e-9   # centre still at x = 2 at t = 0
    assert abs(clear([3.0, 0.0, 4.0], 0.5, c) - 1.0) < 1e-9   # straight above the top
    assert abs(clear([4.5, 0.0, 4.0], 0.5, c) - math.sqrt(2.0)) < 1e-9   # off the top rim: 1 m out, 1 m up
    assert abs(clear([3.2, 0.0, 1.0], 0.5, c) - (-0.3)) < 1e-9          # inside: nearest face is the side


def test_bobbing_rotated_box():
    b = box([0.0, 0.0], [0.0, 0.0, 1.0, 0.0], 2.0, [1.0, math.pi, 0.0], [1.0, 0.5, 0.5], math.pi / 2)
    z = 2.0 + math.sin(math.pi * 0.5)                         # 3 at t = 0.5
    # yaw 90 deg: the 1 m half length lies along world y, 0.5 m along world x
    assert abs(clear([0.0, 2.0, z], 0.5, b=b) - 1.0) < 1e-9
    assert abs(clear([0.9, 0.0, z], 0.5, b=b) - 0.4) < 1e-9   # unrotated this point would be inside
    assert abs(clear([0.0, 0.0, z + 1.5], 0.5, b=b) - 1.0) < 1e-9
    assert abs(clear([0.0, 0.0, 2.0 + 1.5], 0.0, b=b) - 1.0) < 1e-9     # at t = 0 the box is at z = 2


def test_off_slots_and_min_over_obstacles():
    c1 = cyl([0.0, 0.0], [0.0, 0.0, 0.0, 0.0], 0.5, 5.0, on=False)
    assert clear([1.0, 0.0, 1.0], 0.0, c1) > 100
    two = tuple(torch.cat((a, b_), 1) for a, b_ in zip(cyl([0.0, 0.0], [0, 0, 0, 0], 0.5, 5.0), cyl([3.0, 0.0], [0, 0, 0, 0], 0.5, 5.0)))
    assert abs(clear([2.0, 0.0, 1.0], 0.0, two) - 0.5) < 1e-9          # nearer of the two
    P = torch.tensor([[[[2.0, 0.0, 1.0], [1.0, 0.0, 1.0]]]], dtype=torch.float64)   # (1,1,2,3): two times
    out = obstacle_clearance(P, torch.tensor([[0.0, 1.0]], dtype=torch.float64), two, None)
    assert out.shape == (1, 1, 2) and abs(float(out[0, 0, 1]) - 0.5) < 1e-9
