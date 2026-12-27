"""Renderer and replay tests. `python tests/test_render.py` writes the demo stills and video to media/."""
import math
import os
import subprocess
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dronerl.course import CourseCfg, CourseState  # noqa: E402
from dronerl.mathutils import quat_from_euler  # noqa: E402
from dronerl.render import FAR, Renderer, fpv_camera_pose  # noqa: E402

CFG = CourseCfg()
HAS_MPS = torch.backends.mps.is_available()


XMAX = CourseCfg().bounds_hi[0]

def make_course(gate_pos=((8, 0, 2), (22, 0, 2)), gate_yaw=(0, 0), cyl=(), box=()):
    """N=1 course. cyl: (x, y, r, h, on); box: (x, y, z, hx, hy, hz, yaw, on). Missing slots are off."""
    cyl = list(cyl) + [(0, 0, 0.1, 0.1, 0)] * (CFG.num_cyl - len(cyl))
    box = list(box) + [(0, 0, 0, 0.1, 0.1, 0.1, 0, 0)] * (CFG.num_box - len(box))
    c, b = torch.tensor([cyl]).float(), torch.tensor([box]).float()
    return CourseState(gate_pos=torch.tensor([gate_pos]).float(), gate_yaw=torch.tensor([gate_yaw]).float(),
                       cyl_xy=c[..., :2], cyl_r=c[..., 2], cyl_h=c[..., 3], cyl_on=c[..., 4] > 0,
                       box_pos=b[..., :3], box_half=b[..., 3:6], box_yaw=b[..., 6], box_on=b[..., 7] > 0,
                       start_pos=torch.zeros(1, 3), start_yaw=torch.zeros(1))


def stack(courses, device="cpu"):
    return CourseState(**{k: torch.cat([getattr(c, k) for c in courses]).to(device) for k in vars(courses[0])})


def euler(roll=0.0, pitch=0.0, yaw=0.0):
    return quat_from_euler(*(torch.tensor([float(a)]) for a in (roll, pitch, yaw)))


def shot(course, pos, quat=None, size=65, hfov=90, **kw):
    r = Renderer(CFG, size, size, hfov, "cpu")
    rgb, depth = r.render(course, torch.tensor([pos]).float(), euler() if quat is None else quat, **kw)
    return rgb[0].int(), depth[0]


def is_orange(p):
    return p[0] > 150 and p[2] < 90 and p[0] > 1.6 * p[1]


def test_gate_geometry_and_axis_depth():
    rgb, depth = shot(make_course(), (4, 0, 2))
    f, c = 32.5, 32                                  # focal length in px, centre pixel
    assert depth[c, c] == pytest.approx(XMAX - 4, abs=1e-3)           # through both openings to the far wall
    zf = 4 - CFG.gate_depth / 2                      # optical-axis depth of the front face
    k = round((CFG.gate_half + 0.6 * CFG.gate_border) / zf * f)     # pixel offset of the middle of a bar
    for i, j in ((c - k, c), (c + k, c), (c, c - k), (c, c + k), (c - k, c - k)):
        assert depth[i, j] == pytest.approx(zf, abs=1e-4), (i, j)   # same depth everywhere: axis depth, not range
        assert is_orange(rgb[i, j])
    edge = int((CFG.gate_half + CFG.gate_border) / zf * f) + 1
    assert depth[c, c + edge] > 5 and depth[c, c - edge] > 5        # just outside the frame


def test_tunnel_matches_four_bars():
    """The outer-minus-tunnel gate equals a brute-force march through the four bars, from oblique views."""
    pos, quat = (6.7, 0.9, 1.6), euler(0.3, -0.1, -0.5)
    c = make_course(gate_pos=((8, 0, 2), (300, 0, 2)), gate_yaw=(0.4, 0))
    r = Renderer(CFG, 48, 48, 100, "cpu")
    _, depth = r.render(c, torch.tensor([pos]).float(), quat)
    _, empty = r.render(make_course(gate_pos=((300, 0, 2), (300, 0, 2))), torch.tensor([pos]).float(), quat)
    from dronerl.mathutils import quat_rotate
    d = torch.stack(torch.broadcast_tensors(torch.ones(1, 1, 1), r.u, r.v), -1)[0]
    d = quat_rotate(quat.expand(48, 48, 4), d)
    t = torch.arange(0.02, 5, 0.002)
    p = torch.tensor(pos) + t[:, None, None, None] * d - torch.tensor([8.0, 0, 2])
    s, k = math.sin(0.4), math.cos(0.4)
    x, y, z = k * p[..., 0] + s * p[..., 1], k * p[..., 1] - s * p[..., 0], p[..., 2]
    m = torch.maximum(y.abs(), z.abs())
    solid = (x.abs() < CFG.gate_depth / 2) & (m > CFG.gate_half) & (m < CFG.gate_half + CFG.gate_border)
    first = torch.where(solid.any(0), t[solid.float().argmax(0)], torch.tensor(FAR))
    marched = torch.minimum(first, empty[0])
    assert (first < empty[0]).sum() > 150
    assert ((marched - depth[0]).abs() > 0.01).float().mean() < 0.005     # grazing corners only


def test_left_is_left_up_is_up():
    c = make_course(cyl=[(6, 2, 0.3, 5, 1)], box=[(6, -2, 3.5, 0.3, 0.3, 0.3, 0, 1)])
    _, d = shot(c, (2, 0, 2))
    f, mid = 32.5, 32
    j = mid - round(2 / 4 * f)
    k = (mid - j) / f                                                     # ray (1, k) against the circle at (4, 2)
    t = (4 + 2 * k - math.sqrt((4 + 2 * k) ** 2 - (1 + k * k) * (20 - 0.3 ** 2))) / (1 + k * k)
    assert d[mid, j] == pytest.approx(t, abs=1e-3)                        # cylinder at +y: left half
    i, j2 = mid - round(1.5 / 3.7 * f), mid + round(2 / 3.7 * f)
    assert d[i, j2] == pytest.approx(3.7, abs=1e-3)                       # box at -y and above: right, upper
    assert d[0, mid] == FAR and d[-1, mid] < 3                            # sky above, ground below
    assert d[-1, mid] == pytest.approx(2 / (32 / f), abs=1e-3)            # ground depth = height / tan


def test_yaw_pitch_roll_signs():
    c = make_course(gate_pos=((300, 0, 2), (300, 0, 2)), box=[(5, 5, 2, 0.5, 0.5, 0.5, math.pi / 4, 1)])
    _, d = shot(c, (0, 0, 2), euler(yaw=math.pi / 4))
    assert d[32, 32] == pytest.approx(math.hypot(5, 5) - 0.5, abs=1e-3)   # yaw left finds the box, face-on
    _, cam = fpv_camera_pose(torch.zeros(1, 3), euler(), 30.0)
    _, d = shot(c, (0, 0, 2), cam)
    assert d[32, 32] == FAR and (shot(c, (0, 0, 2))[1][32, 32] - XMAX).abs() < 1e-3     # uptilt looks above the wall
    _, d = shot(make_course(), (2, 0, 2), euler(roll=math.pi / 2))
    assert d[32, -1] < 4 < d[32, 0]               # rolled right side down: ground on the right of the image


def test_fpv_mount_offset():
    p, _ = fpv_camera_pose(torch.zeros(1, 3), euler(yaw=math.pi / 2), 20.0, offset=(0.1, 0.0, 0.02))
    assert torch.allclose(p, torch.tensor([[0.0, 0.1, 0.02]]), atol=1e-6)


def test_occlusion_and_off():
    near, far = (5, 0, 0.3, 4, 1), (6.5, 0, 0.5, 4, 1)
    for cyl in ([near, far], [far, near]):                                # independent of drawing order
        assert shot(make_course(cyl=cyl), (1, 0, 2))[1][32, 32] == pytest.approx(3.7, abs=1e-3)
    off = make_course(cyl=[near[:4] + (0,)], box=[(5, 0, 2, 1, 1, 1, 0, 0)])
    a, b = shot(off, (1, 0, 2)), shot(make_course(), (1, 0, 2))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_cylinder_cap():
    c = make_course(gate_pos=((300, 0, 2), (300, 0, 2)), cyl=[(5, 0, 0.5, 1, 1)])
    _, d = shot(c, (5, 0, 4), euler(pitch=math.pi / 2))                   # straight down
    assert d[32, 32] == pytest.approx(3.0, abs=1e-4)
    assert d[32, 0] == pytest.approx(4.0, abs=1e-3)


def test_front_and_back_and_gates_differ():
    c = make_course()
    k = 32 - round(0.9 / 3.95 * 32.5)
    front1, back1 = shot(c, (4, 0, 2))[0][k], shot(c, (12, 0, 2), euler(yaw=math.pi))[0][k]
    front2 = shot(c, (18, 0, 2))[0][k]
    strip = slice(26, 39)
    mean = lambda x: x[strip].float().mean(0)
    assert (mean(front1) - mean(back1)).abs().max() > 60
    assert (mean(front1) - mean(front2)).abs().max() > 100


def test_drone_drawn():
    a, d0 = shot(make_course(), (0, 0, 2))
    b, d1 = shot(make_course(), (0, 0, 2), drone_pos=torch.tensor([[1.0, 0, 2]]), drone_quat=euler())
    assert d0[32, 32] > 30 and 0.8 < d1[32, 32] < 1.0


def random_batch(n, device="cpu"):
    g = torch.Generator().manual_seed(1)
    u = lambda *s: torch.rand(*s, generator=g) * 2 - 1
    courses = [make_course(gate_yaw=tuple((u(2) * 0.6).tolist()),
                           cyl=[(13 + 3 * i, float(u(1)) * 4, 0.3, 3, i % 3 != 1) for i in range(4)],
                           box=[(15, float(u(1)) * 4, 1, 0.4, 0.6, 1, float(u(1)), 1)]) for _ in range(n)]
    pos = torch.stack((10 + u(n) * 12, u(n) * 4, 2.5 + u(n) * 2), 1)
    quat = quat_from_euler(u(n) * 0.7, u(n) * 0.5, u(n) * 3)
    return stack(courses, device), pos.to(device), quat.to(device)


def pick(c, i):
    return CourseState(**{k: v[i:i + 1] for k, v in vars(c).items()})


def test_batch_equals_single():
    c, p, q = random_batch(6)
    r = Renderer(CFG, 40, 30, 90, "cpu")
    rgb, depth = r.render(c, p, q)
    assert rgb.shape == (6, 30, 40, 3) and rgb.dtype == torch.uint8 and depth.shape == (6, 30, 40)
    for i in range(6):
        a, b = r.render(pick(c, i), p[i:i + 1], q[i:i + 1])
        assert torch.equal(a[0], rgb[i]) and torch.equal(b[0], depth[i])


@pytest.mark.skipif(not HAS_MPS, reason="needs MPS")
@pytest.mark.parametrize("compile", [False, True])
def test_mps_matches_cpu(compile):
    c, p, q = random_batch(16)
    rgb, depth = Renderer(CFG, 64, 64, 90, "cpu", compile=False).render(c, p, q)
    cm, pm, qm = random_batch(16, "mps")
    rgb2, depth2 = (x.cpu() for x in Renderer(CFG, 64, 64, 90, "mps", compile=compile).render(cm, pm, qm))
    # rounding can flip single pixels on silhouettes and checker edges, nothing more
    assert ((rgb.int() - rgb2.int()).abs().amax(-1) > 2).float().mean() < 2e-3
    assert ((depth - depth2).abs() > 1e-2).float().mean() < 1e-3


def test_supersample():
    c, p, q = random_batch(2)
    big, bd = Renderer(CFG, 64, 48, 90, "cpu").render(c, p, q)
    rgb, depth = Renderer(CFG, 32, 24, 90, "cpu", supersample=2).render(c, p, q)
    assert rgb.shape == (2, 24, 32, 3) and depth.shape == (2, 24, 32)
    mean = big.float().view(2, 24, 2, 32, 2, 3).mean((2, 4))
    assert (mean - rgb.float()).abs().max() <= 1.01
    assert torch.equal(depth, bd.view(2, 24, 2, 32, 2).amin((2, 4)))


def test_randomize_appearance():
    c, p, q = random_batch(4)
    r = Renderer(CFG, 32, 32, 90, "cpu")
    rgb, depth = r.render(c, p, q)
    mask = torch.tensor([True, False, True, False])
    r.randomize_appearance(mask, 1.0)
    rgb2, depth2 = r.render(c, p, q)
    assert torch.equal(depth, depth2)                                     # looks only, never geometry
    changed = (rgb != rgb2).flatten(1).any(1)
    assert torch.equal(changed, mask)
    r.randomize_appearance(torch.ones(4, dtype=torch.bool), 0.0)          # level 0 restores the default look
    assert (r.render(c, p, q)[0].int() - rgb.int()).abs().max() <= 1


# --- demo material ---------------------------------------------------------------------------------------------------

def demo_traj():
    """Smooth spline flight through both gates. Attitude follows from the acceleration, so banking looks right."""
    from dronerl.video import _smooth
    course = make_course(gate_pos=((8, 0.3, 1.6), (22, 1.5, 2.1)), gate_yaw=(0.1, 0.3),
                         cyl=[(12.3, 1.3, 0.3, 3, 1), (15.2, -1.2, 0.25, 4, 1), (18, 3.2, 0.35, 2.5, 1), (4, -1.6, 0.2, 3, 1)],
                         box=[(17.5, -0.9, 0.6, 0.5, 0.5, 0.6, -0.3, 1), (13.5, 3.4, 1, 0.4, 0.6, 1, 0.5, 1)])
    pts = torch.tensor([[0, 0, 1.0], [0.2, 0, 1.0], [3.8, -0.1, 1.3], [8, 0.3, 1.6], [12.4, -0.5, 1.5], [15.3, 0.6, 1.7],
                        [18.6, 0.8, 2.0], [22, 1.5, 2.1], [25.5, 2.6, 2.2], [27, 3.1, 2.2]])
    knots = torch.tensor([0, 0.3, 1.4, 2.2, 2.95, 3.5, 4.1, 4.7, 5.4, 5.9])
    m = torch.zeros_like(pts)
    m[1:-1] = (pts[2:] - pts[:-2]) / (knots[2:] - knots[:-2])[:, None]
    t = torch.arange(0, 5.6, 0.01)
    i = (torch.searchsorted(knots, t, right=True) - 1).clamp(0, len(knots) - 2)
    h = (knots[i + 1] - knots[i])[:, None]
    s = (t - knots[i])[:, None] / h
    pos = ((1 + 2 * s) * (1 - s) ** 2 * pts[i] + s * (1 - s) ** 2 * h * m[i] + s ** 2 * (3 - 2 * s) * pts[i + 1]
           + s ** 2 * (s - 1) * h * m[i + 1])
    pos = _smooth(pos, 0.06)
    vel = torch.gradient(pos, spacing=0.01, dim=0)[0]
    up = _smooth(torch.gradient(vel, spacing=0.01, dim=0)[0], 0.06) + torch.tensor([0, 0, 9.81])
    yaw = torch.atan2(vel[:, 1], vel[:, 0].clamp(min=0.5))
    x = up[:, 0] * yaw.cos() + up[:, 1] * yaw.sin()
    y = up[:, 1] * yaw.cos() - up[:, 0] * yaw.sin()
    quat = quat_from_euler(-torch.atan2(y, torch.hypot(x, up[:, 2])), torch.atan2(x, up[:, 2]), yaw)
    action = torch.zeros(len(t), 4)
    action[:, 0] = (up.norm(dim=1) / 9.81 * 0.6 - 1).clamp(-1, 1)
    c1, s1, c2, s2 = math.cos(0.1), math.sin(0.1), math.cos(0.3), math.sin(0.3)
    g1 = (pos[:, 0] - 8) * c1 + (pos[:, 1] - 0.3) * s1 > 0
    g2 = (pos[:, 0] - 22) * c2 + (pos[:, 1] - 1.5) * s2 > 0
    return dict(course=course, pos=pos, quat=quat, vel=vel, action=action, gates_passed=g1.long() + g2.long(),
                title="Renderer demo (scripted path)")


def test_stick_directions():
    """Each stick as drawn against what the simulated drone does with that action."""
    import numpy as np
    from dronerl.mathutils import quat_rotate
    from dronerl.physics import QuadSim
    from dronerl.video import ACCENT, _sticks

    def knobs(a):                                     # (left x, left y, right x, right y), up and right positive
        im = np.asarray(_sticks(a, lambda v: v).convert("RGB")).astype(int)
        hit, mid = np.abs(im - np.array(ACCENT)).sum(-1) < 40, im.shape[1] // 2
        out = []
        for half, cx in ((hit[:, :mid], 62), (hit[:, mid:], im.shape[1] - 62 - mid)):
            y, x = np.nonzero(half)
            out += [(x.mean() - cx) / 40, (im.shape[0] / 2 - y.mean()) / 40]
        return np.array(out)

    def fly(a):                                       # nose and left wing after 0.1 s, change of climb rate
        sim = QuadSim(1, "cpu")
        sim.reset(torch.ones(1, dtype=torch.bool), torch.tensor([[0.0, 0, 50]]), torch.zeros(1, 3), euler())
        for _ in range(10):
            sim.step(torch.tensor([a]))
        axis = lambda *v: quat_rotate(sim.quat, torch.tensor([v]))[0]
        return axis(1.0, 0, 0), axis(0, 1.0, 0), float(sim.vel[0, 2])

    hover = float(QuadSim(1, "cpu").hover_action()[0])
    near = lambda a, *want: np.abs(knobs(a) - np.array(want)).max() < 0.04
    assert near((-1, 0, 0, 0), 0, -1, 0, 0) and near((1, 0, 0, 0), 0, 1, 0, 0)
    assert near((-3, 2, 0, 0), 0, -1, 1, 0)                               # clamped like env.step does
    assert fly((1.0, 0, 0, 0))[2] > 1 and fly((-1.0, 0, 0, 0))[2] < -0.3  # throttle up climbs
    assert near((0, 0.5, 0, 0), 0, 0, 0.5, 0) and fly((hover, 0.5, 0, 0))[1][2] > 0.1      # roll stick right: left wing up
    assert near((0, 0, 0.5, 0), 0, 0, 0, 0.5) and fly((hover, 0, 0.5, 0))[0][2] < -0.1     # pitch stick up: nose down
    assert near((0, 0, 0, -0.5), 0.5, 0, 0, 0) and fly((hover, 0, 0, -0.5))[0][1] < -0.05  # yaw stick right: nose to the right


def test_write_replay_and_gif(tmp_path):
    import imageio_ffmpeg
    from dronerl.video import write_gif, write_replay
    traj = demo_traj()
    traj = {k: v[:40] if torch.is_tensor(v) else v for k, v in traj.items()}
    path = write_replay(traj, str(tmp_path / "r.mp4"), fps=25, slowmo=2.0, width=640, height=360)
    n, secs = imageio_ffmpeg.count_frames_and_secs(path)
    assert n == int(0.39 * 25 * 2) + 1 + int(0.6 * 25)
    info = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", path], capture_output=True, text=True).stderr
    assert "h264" in info and "640x360" in info
    gif = write_gif(traj, str(tmp_path / "r.gif"), width=320)
    assert 1000 < os.path.getsize(gif) < 10e6
    small = write_gif(traj, str(tmp_path / "s.gif"), width=320, max_mb=os.path.getsize(gif) / 1e6 * 0.7)
    assert os.path.getsize(small) < 0.7 * os.path.getsize(gif) + 1


def main():
    import time
    import numpy as np
    from PIL import Image
    from dronerl.video import write_gif, write_replay
    media = os.path.join(ROOT, "media")
    dev = "mps" if HAS_MPS else "cpu"
    traj = demo_traj()
    c = stack([traj["course"]] * 6, dev)
    views = (((0, 0, 1.2), (0, 0, 0)), ((9.5, 0, 1.7), (0, 0, 0.05)), ((11, -0.3, 2), (0, 0.05, math.pi)),
             ((-6, -11, 10), (0, 0.5, 0.6)), ((6.6, 1.0, 1.9), (0.2, 0.1, -0.5)), ((19.5, 0.5, 2), (-0.3, 0, 0.35)))
    p = torch.tensor([v[0] for v in views]).float().to(dev)
    q = quat_from_euler(*torch.tensor([v[1] for v in views]).float().T).to(dev)
    grid = lambda x, cols: np.concatenate([np.concatenate(list(x[i:i + cols]), 1) for i in range(0, len(x), cols)])
    rgb, depth = Renderer(CFG, 640, 400, 80, dev, compile=False).render(c, p, q)
    Image.fromarray(grid(rgb.cpu().numpy(), 3)).save(os.path.join(media, "render_stills.png"))
    r = Renderer(CFG, 64, 64, 90, dev, compile=False)
    rows = [grid(r.render(c, p, q)[0].cpu().numpy(), 6)]
    for _ in range(2):
        r.randomize_appearance(torch.ones(6, dtype=torch.bool, device=dev), 1.0)
        rows.append(grid(r.render(c, p, q)[0].cpu().numpy(), 6))
    Image.fromarray(np.concatenate(rows)).resize((6 * 256, 3 * 256), 0).save(os.path.join(media, "render_student_64px.png"))
    t = time.time()
    write_replay(traj, os.path.join(media, "render_demo.mp4"))
    print("mp4", round(time.time() - t, 1), "s")
    t = time.time()
    print(os.path.getsize(write_gif(traj, os.path.join(media, "render_demo.gif"))) / 1e6, "MB gif", round(time.time() - t, 1), "s")


if __name__ == "__main__":
    main()


def test_seven_segment_digits():
    """Every digit lights exactly the bars of the usual seven-segment table (a top, b top right, c bottom right, d bottom,
    e bottom left, f top left, g middle)."""
    from dronerl.render import DIGIT_H, DIGIT_W, DIGIT_T, _seven_segment
    table = ["abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg"]
    H, W, T = DIGIT_H / 2, DIGIT_W / 2, DIGIT_T / 2
    at = dict(a=(0, H - T), b=(W - T, H / 2), c=(W - T, -H / 2), d=(0, -H + T), e=(-W + T, -H / 2), f=(-W + T, H / 2), g=(0, 0))
    u = torch.tensor([p[0] for p in at.values()])
    w = torch.tensor([p[1] for p in at.values()])
    for dgt, lit in enumerate(table):
        got = _seven_segment(torch.full((7,), float(dgt)), u, w)
        assert "".join(k for k, on in zip(at, got.tolist()) if on) == lit, dgt
    assert not _seven_segment(torch.tensor([8.0]), torch.tensor([0.0]), torch.tensor([H / 2])).any()      # holes stay dark


def test_numbered_sign_head_on():
    """Head-on at 3 m: the middle bar of '8' is dark ink and that of '1' is the orange board; every frame is orange (no rainbow)."""
    from dronerl.render import SIGN_HALF
    cfg = CourseCfg(numbers=True)
    r = Renderer(cfg, 129, 129, 60, "cpu")
    c = stack([make_course(gate_pos=((8, 0, 2), (300, 0, -50)))] * 3)
    pos = torch.tensor([[5.0 + CFG.gate_depth / 2, 0, 2 + CFG.gate_half + CFG.gate_border + SIGN_HALF]] * 3)   # level with the sign centre
    rgb, _ = r.render(c, pos, euler().expand(3, 4), gate_num=torch.tensor([[8.0, 1], [1.0, 1], [4.0, 1]]))
    ctr = rgb[:, 64, 64].int()
    assert (ctr[0] < 40).all()                       # '8': dark middle bar
    o = ctr[1]
    assert o[0] > 150 and o[0] > o[1] + 50 > o[2] + 50, o.tolist()       # '1': no middle bar, orange board
    f = 64.5 / math.tan(math.radians(30))
    row = 64 + round((SIGN_HALF + CFG.gate_border / 2) / (3 - CFG.gate_depth / 2) * f)   # middle of the frame's top bar, below the sign
    for k in range(3):                               # gates 8, 1 and 4: all the same orange at appearance level 0
        px = rgb[k, row, 64].int()
        assert px[0] > px[1] > px[2] and px[0] > 150, px.tolist()
        assert (px - rgb[0, row, 64].int()).abs().max() <= 1


def test_numbered_gates_are_orange_variants():
    """Randomised numbered gates stay orange: hue within ORANGE_JITTER of orange (independent hue formula), and per-gate shades differ."""
    from dronerl.render import ORANGE_HSV, ORANGE_JITTER
    r = Renderer(CourseCfg(numbers=True), 8, 8, 90, "cpu")
    r.randomize_appearance(torch.ones(2000, dtype=torch.bool), 1.0)
    g = r.appearance["gate"].double()                                     # (N,7,3)
    mx, mn = g.max(-1).values, g.min(-1).values
    assert (g[..., 0] == mx).all()                                        # red channel largest: hue in the red-yellow sextant
    hue = (g[..., 1] - g[..., 2]) / (mx - mn) / 6                         # hue for r max, g >= b
    assert (g[..., 1] >= g[..., 2]).all()
    assert (hue - ORANGE_HSV[0]).abs().max() <= ORANGE_JITTER[0] + 1e-4
    assert (hue - ORANGE_HSV[0]).abs().max() > 0.8 * ORANGE_JITTER[0]     # the jitter is really used
    assert g.std(1).mean() > 0.01                                         # gates of one episode differ slightly


def test_led_glow_negative_means_no_leds():
    """gate_glow < 0 draws exactly the frame without LEDs; >= 0 changes the frame; led_rgb sets the strip colour."""
    r = Renderer(CourseCfg(numbers=True), 64, 64, 90, "cpu")
    c = stack([make_course(gate_pos=((8, 0, 2), (300, 0, -50)))])
    pos, q = torch.tensor([[4.0, 0, 2.0]]), euler()
    plain, _ = r.render(c, pos, q)
    off, _ = r.render(c, pos, q, gate_glow=torch.tensor([[-1.0, -1.0]]))
    lit, _ = r.render(c, pos, q, gate_glow=torch.tensor([[1.0, -1.0]]))
    white, _ = r.render(c, pos, q, gate_glow=torch.tensor([[1.0, -1.0]]), led_rgb=torch.tensor([1.0, 1.0, 1.0]))
    assert torch.equal(plain, off)
    assert (lit != plain).any(-1).sum() > 20
    changed = (white != lit).any(-1)
    assert changed.sum() > 20 and (white[changed].int().min(-1).values > 150).float().mean() > 0.8   # white strips


def test_number_mask_is_digits_side_by_side():
    """Reference: one centred digit for 1-9; for 10-99 the union of the tens digit centred at -DIGIT_GAP and the units digit at
    +DIGIT_GAP (reader's right), each tested on the whole board."""
    from dronerl.render import DIGIT_GAP, _seven_segment, number_mask
    u = torch.linspace(-0.75, 0.75, 151)[:, None].expand(151, 151)
    w = torch.linspace(-0.75, 0.75, 151)[None].expand(151, 151)
    for n in range(1, 100):
        num = torch.full((1, 1), float(n))
        t, d = divmod(n, 10)
        ref = (_seven_segment(torch.full((1, 1), float(d)), u, w) if t == 0 else
               _seven_segment(torch.full((1, 1), float(t)), u + DIGIT_GAP, w) | _seven_segment(torch.full((1, 1), float(d)), u - DIGIT_GAP, w))
        assert torch.equal(number_mask(num, u, w), ref), n


def test_number_flags_match_number_mask():
    """The precomputed per-gate digit flags draw exactly number_mask."""
    from dronerl.render import _number_lit, number_flags, number_mask
    u = torch.linspace(-0.75, 0.75, 101)[:, None].expand(101, 101)[None]
    w = torch.linspace(-0.75, 0.75, 101)[None].expand(101, 101)[None]
    num = torch.arange(1.0, 100.0)
    got = _number_lit(number_flags(num), u, w, lambda x: x[:, None, None])
    assert torch.equal(got, number_mask(num[:, None, None], u, w))
