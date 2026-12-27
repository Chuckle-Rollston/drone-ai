"""What the camera student sees with numbered orange gates and LED strips: contact sheets of real 96 px frames, upscaled.
python scripts/student_view_stills.py --out media/student_view_gates
Frames come from Sensors._shoot (the exact training camera, appearance level 0.3), on a generator-2 course."""
import argparse, os, sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.env import RaceEnv
from dronerl.mathutils import quat_from_euler
from dronerl.student import FRAME_EVERY, GateLights, Sensors
from dronerl.track import TrackCfg

p = argparse.ArgumentParser()
p.add_argument("--out", default="media/student_view_gates")
p.add_argument("--scale", type=int, default=3)
p.add_argument("--seed", type=int, default=4)
a = p.parse_args()
if os.path.exists(a.out) and os.listdir(a.out):
    sys.exit(f"{a.out} exists and is not empty: never overwrite media")
os.makedirs(a.out, exist_ok=True)
K = a.scale


def panel_env(n, gate=2):
    env = RaceEnv(n, "cpu", course_cfg=TrackCfg(gen=1, fixed_gates=8, leg_cyl=5, leg_box=2, numbers=True), seed=a.seed)
    env.fixed_difficulty = 1.0
    env.reset_mask(torch.zeros(n, dtype=torch.bool) | True)
    st = env.course.state                                   # every panel shows the same course (that of env 0)
    for f in vars(st):
        x = getattr(st, f)
        if torch.is_tensor(x):
            setattr(st, f, x[:1].expand_as(x).clone())
    env.next_gate = torch.full((n,), gate)
    return env


def place(env, dist, lateral=0.0, up=0.6, pitch=0.62, gate=2):
    st = env.course.state
    gp, gy = st.gate_pos[0, gate], st.gate_yaw[0, gate]
    fwd = torch.stack([gy.cos(), gy.sin(), torch.tensor(0.0)])
    left = torch.stack([-gy.sin(), gy.cos(), torch.tensor(0.0)])
    d = torch.as_tensor(dist, dtype=torch.float32).reshape(-1, 1)
    env.sim.pos = gp - d * fwd + lateral * left + torch.tensor([0, 0, up])
    n = env.n
    env.sim.quat = quat_from_euler(torch.zeros(n), torch.full((n,), pitch), gy.expand(n))


def sensors(env, fov=None, tilt=None, **led):
    s = Sensors(env, seed=7, fov=(fov, fov) if fov else None, tilt=(tilt, tilt) if tilt else None,
                leds=GateLights(p_on=1.0, p_flash=1.0, **led))
    s.led_level = torch.full((env.n,), 0.6)
    s.flash_hz = torch.full((env.n,), 3.0)
    s.flash_phase = torch.zeros(env.n)
    return s


def shoot(s, step):
    s.env.steps = torch.full((s.env.n,), step)
    return s._shoot().numpy()


def sheet(rows, path, title):
    font = ImageFont.load_default(14)
    w = max(len(r[1]) for r in rows) * (96 * K + 8) + 8
    h = 30 + len(rows) * (96 * K + 30)
    im = Image.new("RGB", (w, h), (24, 24, 28))
    dr = ImageDraw.Draw(im)
    dr.text((8, 8), title, fill=(230, 230, 230), font=font)
    y = 30
    for label, frames, captions in rows:
        dr.text((8, y), label, fill=(200, 200, 120), font=font)
        for i, (f, c) in enumerate(zip(frames, captions)):
            x = 8 + i * (96 * K + 8)
            im.paste(Image.fromarray(f).resize((96 * K, 96 * K), Image.NEAREST), (x, y + 18))
            dr.text((x + 4, y + 22), c, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        y += 96 * K + 30
    im.save(path)
    print("wrote", path)


dists = [18.0, 12.0, 8.0, 5.0, 3.0]
env = panel_env(len(dists))
place(env, dists)
s = sensors(env)
lit, dark = 0, 22            # 3 Hz, phase 0: sin(0) = 0 > -0.3 is lit; t = 0.22 s gives sin = -0.84, dark
rows = [("approach gate 3 (next, flashing): bright phase", shoot(s, lit), [f"{d:.0f} m" for d in dists]),
        ("same frames, dark phase of the flash", shoot(s, dark), [f"{d:.0f} m" for d in dists])]
# one 3 Hz cycle at the 50 Hz camera rate, 8 m out: every second frame (40 ms apart)
env1 = panel_env(1)
place(env1, 8.0)
s1 = sensors(env1)
seq = [shoot(s1, k)[0] for k in range(0, 17 * FRAME_EVERY, 2 * FRAME_EVERY)][:8]
rows.append(("one flash cycle at 8 m, frames 40 ms apart (camera 50 Hz)", seq, [f"{k * 40} ms" for k in range(len(seq))]))
# lens and tilt, LED variants
var = []
for fov, tilt, cap in ((90, 45, "FOV 90"), (110, 45, "FOV 110"), (100, 42, "tilt 42"), (100, 48, "tilt 48")):
    e = panel_env(1)
    place(e, 7.0)
    var.append((shoot(sensors(e, fov=fov, tilt=tilt), lit)[0], cap))
rows.append(("lens and camera tilt drawn per episode (7 m)", [v[0] for v in var], [v[1] for v in var]))
leds = []
e = panel_env(1)
place(e, 7.0)
s2 = sensors(e)
s2.led_on[:] = False
leds.append((shoot(s2, lit)[0], "LEDs off"))
s2 = sensors(e)
s2.flash[:] = False
leds.append((shoot(s2, lit)[0], "steady, no flash"))
s2 = sensors(e)
s2.led_rgb = torch.tensor([[1.0, 1.0, 1.0]])
leds.append((shoot(s2, lit)[0], "white LEDs"))
s2 = sensors(e)
s2.led_level[:] = 0.35
leds.append((shoot(s2, dark)[0], "dim, dark phase"))
rows.append(("per-episode LED variants (7 m)", [v[0] for v in leds], [v[1] for v in leds]))
sheet(rows, os.path.join(a.out, "contact_sheet_x3.png"), "Student camera, 96x96 px (shown x3): numbered orange gates, LED strips, next gate flashing")

# appearance randomisation (level 0.3): eight episodes, same pose
e = panel_env(8)
place(e, torch.full((8,), 7.0))
s3 = Sensors(e, seed=11, leds=GateLights(p_on=1.0, p_flash=1.0))
s3.flash_phase = torch.zeros(8)
s3.flash_hz = torch.full((8,), 3.0)
sheet([("eight episodes at appearance level 0.3 (lighting, colours, orange shade, LED colour)", shoot(s3, lit), [f"ep {i}" for i in range(8)])],
      os.path.join(a.out, "appearance_x3.png"), "Student camera, appearance randomisation with orange gates")
# raw frames
for name, f in (("raw_12m_lit.png", rows[0][1][1]), ("raw_5m_lit.png", rows[0][1][3]), ("raw_5m_dark.png", rows[1][1][3])):
    Image.fromarray(f).save(os.path.join(a.out, name))
