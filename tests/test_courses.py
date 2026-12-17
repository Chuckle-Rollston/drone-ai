"""Courses made from geometry, their files and rules, and the rainbow marks (CPU)."""
import json
import os
import subprocess
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dronerl.courses import SHAPES, load, make, problems, save, track_cfg
from dronerl.env import RaceEnv
from dronerl.evaluate import evaluate
from dronerl.mathutils import quat_from_euler
from dronerl.render import RAINBOW, SIGN_HALF, SYMBOLS, Renderer, gate_style
from dronerl.student import AUX_DIM, Student, mark_targets
from dronerl.track import Track, TrackCfg


@pytest.mark.parametrize("shape", SHAPES)
def test_shapes_are_legal_and_survive_a_file(shape, tmp_path):
    for seed in (0, 1, 2):
        st = make(shape, obstacles=1.0, seed=seed)
        assert problems(st) == []
        assert st.n_gates[0] == SHAPES[shape][1] and st.cyl_on.any() and st.box_on.any()
        save(st, tmp_path / "c.json", shape)
        back = load(tmp_path / "c.json")
        for k in ("gate_pos", "gate_yaw", "cyl_on", "box_on", "start_pos", "start_yaw", "gate_last"):
            assert torch.allclose(getattr(st, k).float(), getattr(back, k).float(), atol=1e-3), k
        assert torch.allclose(st.cyl_xy[st.cyl_on], back.cyl_xy[back.cyl_on], atol=1e-3)
        assert torch.allclose(st.box_half[st.box_on], back.box_half[back.box_on], atol=1e-3)


def test_rule_check_accepts_every_random_course():
    t = Track(150, "cpu", TrackCfg(), seed=11)
    st = t.sample(torch.linspace(0, 1, 150))
    assert [b for i in range(150) for b in problems(st, i=i)] == []


def test_rule_check_names_each_fault(tmp_path):
    def broken(change, shape="hairpins"):
        st = make(shape, obstacles=1.0)
        change(st)
        return " ".join(problems(st))
    k = int(torch.where(make("hairpins", obstacles=1.0).cyl_on[0])[0][3])
    assert "height" in broken(lambda s: s.gate_pos[0, 3].__setitem__(2, 5.0))
    assert "does not face" in broken(lambda s: s.gate_yaw[0].__setitem__(4, s.gate_yaw[0, 4] + 2))
    assert "apart" in broken(lambda s: s.gate_pos[0, 5].add_(torch.tensor([9.0, 0, 0])))
    assert "corridor" in broken(lambda s: s.cyl_xy[0].__setitem__(k, s.gate_pos[0, k // 2, :2] + 2.9 * torch.stack((s.gate_yaw[0, k // 2].cos(), s.gate_yaw[0, k // 2].sin()))))
    assert "start" in broken(lambda s: s.cyl_xy[0].__setitem__(k, s.start_pos[0, :2]))
    assert "run-off" in " ".join(problems(make("slalom", 24)))
    with pytest.raises(ValueError, match="run-off"):
        save(make("slalom", 24), tmp_path / "x.json", "x")
    assert not (tmp_path / "x.json").exists()
    save(make("slalom"), tmp_path / "y.json", "y")
    c = json.load(open(tmp_path / "y.json"))
    c["gate_pos"][2][2] = 7.0
    json.dump(c, open(tmp_path / "y.json", "w"))
    with pytest.raises(ValueError, match="gate 3 at height"):
        load(tmp_path / "y.json")


def test_crossing_legs_are_refused():
    st = make("hairpins", obstacles=0.0)
    st.gate_pos[0, 5:, 1] -= 14.0                          # pushes the way back onto the way out
    assert "come within" in " ".join(problems(st))


def test_course_files_are_flown(tmp_path):
    for s in ("sprint", "spiral"):
        save(make(s), tmp_path / f"{s}.json", s)
    files = [tmp_path / "sprint.json", tmp_path / "spiral.json"]
    env = RaceEnv(5, "cpu", course_cfg=track_cfg(*files))
    assert env.goal.tolist() == [8, 18, 8, 18, 8] and env.course.cfg.marks
    env.course.build_bank(torch.ones(6))
    env.reset_mask(torch.ones(5, dtype=torch.bool))
    assert set(env.goal.tolist()) <= {8, 18}
    res = evaluate(lambda e, o: e.hist[:, 0], 4, device="cpu", course_cfg=track_cfg(files[0]))
    assert res["gates_avg"] == 8


def test_script(tmp_path):
    run = lambda *a: subprocess.run([sys.executable, os.path.join(ROOT, "scripts/make_courses.py"), *a, "--out", str(tmp_path)], capture_output=True, text=True)
    ok = run("oval", "--gates", "9", "--variants", "2")
    assert ok.returncode == 0 and sorted(os.listdir(tmp_path)) == ["oval_9_s0.json", "oval_9_s0.png", "oval_9_s1.json", "oval_9_s1.png"]
    bad = run("stairs", "--gates", "30")
    assert bad.returncode == 1 and "REFUSED" in bad.stdout and not (tmp_path / "stairs_30.json").exists()


# ------------------------------------------------------------------ marks
def test_marks_are_unique():
    marks = [gate_style(i, False, True) for i in range(28)]
    assert len(set(marks)) == 28
    for a, b in zip(marks, marks[1:]):
        assert a[0] != b[0] and a[1] != b[1]


def line(n, yaw=0.0):
    """n gates 12 m apart on the x axis, no obstacles."""
    st = make("sprint", n, obstacles=0.0)
    st.gate_pos[0] = torch.stack((12.0 * torch.arange(n) - 60, torch.zeros(n), torch.full((n,), 2.5)), 1)
    st.gate_yaw[:] = yaw
    return st


def look(st, i, marks, dist=4.0, behind=False):
    r = Renderer(TrackCfg(marks=marks), 200, 200, 70, "cpu")
    x = st.gate_pos[0, i] + torch.tensor([dist if behind else -dist, 0, 0.0])
    q = quat_from_euler(torch.zeros(1), torch.zeros(1), torch.full((1,), torch.pi if behind else 0.0))
    rgb, depth = r.render(st, x[None], q)
    f, d = 100 / 0.70021, dist - 0.05
    px = lambda y, z: rgb[0, int(100 - z / d * f), int(100 - y / d * f)].float() / 255
    return px, depth[0]


def test_sign_and_open_gate():
    st = line(8)
    mid = 0.96 + SIGN_HALF
    for i in range(1, 7):                                   # gate 0 is too near the start of the arena, gate 7 is the finish
        px, depth = look(st, i, True)
        near = lambda c, ref: int((torch.tensor(RAINBOW) - c / c.max()).norm(dim=1).argmin()) == ref
        assert near(px(0.86, 0), i % 7) or i % 7 == 5       # frame in the gate's colour (indigo is too dark to normalise)
        assert (px(0.9 * SIGN_HALF, mid) - px(0, mid)).abs().max() > 0.4 or SYMBOLS[i % 4] == "plain"
        assert depth[100, 100] > 5                          # the opening is open
        back, _ = look(st, i, True, behind=True)
        assert (back(0, mid) - back(0.9 * SIGN_HALF, mid)).abs().max() < 0.02      # symbols only on the approach side
    shape = lambda i: [bool((look(st, i, True)[0](y * SIGN_HALF, mid + z * SIGN_HALF) - look(st, i, True)[0](0.9 * SIGN_HALF, mid)).abs().max() > 0.3)
                       for y, z in ((0, 0), (0, 0.67), (0.55, 0.55), (0.6, -0.55))]
    assert shape(1) == [True, True, False, False]           # circle
    assert shape(2) == [True, True, False, True]            # triangle, apex up
    assert shape(3) == [True, False, True, True]            # square
    fin, _ = look(st, 7, True)
    assert (fin(0.2, mid + 0.2) - fin(-0.2, mid + 0.2)).abs().max() > 0.5          # chequered


def test_marks_leave_other_renderers_alone_and_collisions_too():
    st = line(5)
    a, _ = look(st, 1, False)
    assert a(0.86, 0)[0] > 0.6 > a(0.86, 0)[1]              # orange as before
    t = Track(1, "cpu", TrackCfg(marks=True, layout=st))
    g = st.gate_pos[0, 1]
    path = torch.stack((g + torch.tensor([-0.2, 0, 1.7]), g + torch.tensor([0.2, 0, 1.7])))[None]
    assert not t.check(path, torch.tensor([3]))["crashed"]  # flying through the sign touches nothing


def test_randomised_rainbow_never_swaps():
    r = Renderer(TrackCfg(marks=True), 8, 8, 90, "cpu")
    r.randomize_appearance(torch.ones(4000, dtype=torch.bool), 1.0)
    d = torch.cdist(r.appearance["gate"], torch.tensor(RAINBOW)[None].expand(4000, -1, -1))
    assert (d.argmin(-1) == torch.arange(7)).all()


def test_mark_targets_and_old_student_shape():
    env = RaceEnv(3, "cpu", course_cfg=TrackCfg(fixed_gates=9, marks=True))
    env.next_gate = torch.tensor([0, 5, 9])
    t = mark_targets(env)
    assert t[:, :7].argmax(1).tolist() == [0, 5, 1] and t[:, 7:].argmax(1).tolist() == [0, 1, 4]
    assert Student(hidden=256).aux[-1].out_features == AUX_DIM
