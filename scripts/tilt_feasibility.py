"""Can tilted gates be flown within the drone's limits? Simple numbers, then a scripted pilot (dronerl/pilot.py, no learning) on
the tilted shapes of make_courses.py and on random courses where every inner gate is tilted (obstacles removed, no wind).
CPU only.   python scripts/tilt_feasibility.py [--courses 32] [--video media/tilted/chimney_pilot.mp4]"""
import argparse, math, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import gate_axes
from dronerl.courses import make
from dronerl.evaluate import evaluate, flight
from dronerl.mathutils import quat_to_mat
from dronerl.physics import QuadParams
from dronerl.pilot import Pilot
from dronerl.track import Track, TrackCfg

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--courses", type=int, default=32, help="random tilted courses")
p.add_argument("--speeds", type=float, nargs="*", default=[6.0, 10.0, 14.0])
p.add_argument("--video", default=None, help="write a replay of --video-shape at the middle speed here")
p.add_argument("--video-shape", default="chimney")
a = p.parse_args()
torch.set_num_threads(4)

q, cfg, g = QuadParams(), TrackCfg(), 9.81
tw = 4 * q.kf * q.w_max ** 2 / (q.mass * g)
top = cfg.bounds_hi[2] - cfg.drone_radius
print(f"thrust/weight {tw:.1f}: up to {tw - 1:.1f} g upwards, {math.sqrt(tw ** 2 - 1):.1f} g sideways while holding height, at most 1 g downwards (gravity)")
for z in cfg.tilt_z:
    print(f"horizontal gate at {z:.1f} m, flown up: a climb stops only by gravity, so it passes at most sqrt(2 g h) = "
          f"{math.sqrt(2 * g * (top - z - 0.3)):.1f} m/s upwards to stay 0.3 m under the ceiling ({top:.2f} m for the drone's centre)")
for z in cfg.tilt_z:
    room = z - cfg.drone_radius - 0.3
    print(f"horizontal gate at {z:.1f} m, flown down: pull-out at {tw - 1:.0f} g net within {room:.1f} m allows {math.sqrt(2 * (tw - 1) * g * room):.1f} m/s downwards")
for v in (5.0, 10.0, 15.0):
    print(f"turning {v:.0f} m/s from level to vertical at 4 g: radius {v * v / (4 * g):.1f} m")
# power loop of radius r: at the bottom thrust = v^2/r + g <= tw g; over the top the speed must stay >= sqrt(g r) (thrust still
# pulling towards the centre, i.e. down). Coasting (no thrust along the path) loses sqrt(4 g r) of v^2 on the way up, which with
# tw = 6 leaves exactly r = v^2 / 5 g: a real loop has to keep thrusting along the climb. The top must stay under the ceiling.
for z in (1.8, 3.0, 4.0):
    print(f"power loop over a gate at {z:.1f} m: radius at most {(top - 0.3 - z) / 2:.1f} m under the ceiling")
for v in (6.0, 8.0, 10.0, 12.0):
    r = v * v / ((tw - 1) * g)
    print(f"power loop at {v:.0f} m/s: radius >= {r:.1f} m for the thrust at the bottom; over the top >= {math.sqrt(g * r):.1f} m/s")
R, step = cfg.spiral_radius, math.radians(cfg.spiral_step_deg)
print(f"tight spiral r {R:.0f} m: {math.sqrt(4 * g * R):.1f} m/s at 4 g, {math.sqrt(math.sqrt(tw ** 2 - 1) * g * R):.1f} m/s at full thrust; "
      f"gates {2 * R * math.sin(step / 2):.1f} m apart, {cfg.spiral_pitch:.1f} m a turn")


def run(name, st, speeds, record=False):
    for v in speeds:
        pil = Pilot(v_max=v)
        out = evaluate(pil, st.n_gates.shape[0], 0.0, "cpu", course_cfg=TrackCfg(layout=st), record=True)
        r, tr, env = out[:3]
        # speed along the pass direction at each passage of a tilted gate
        passed = (tr["gates_passed"][1:] > tr["gates_passed"][:-1]) & tr["live"][:-1]
        k = tr["gates_passed"][:-1].clamp(max=env.course.state.gate_tilt.shape[1] - 1)
        tilt = env.course.state.gate_tilt.cpu().gather(1, k.T).T
        x = gate_axes(env.course.state.gate_yaw.cpu().gather(1, k.T).T, tilt)[0]
        along = (tr["vel"][1:] * x).sum(-1)
        sel = passed & (tilt.abs() > 1.0)
        print(f"{name:10s} v_max {v:4.0f}: success {r['success_rate']:.0%}, gates {r['gates_passed_avg']:.1f} of {r['gates_avg']:.1f}, failures {r['fail_reasons']}, "
              f"peak thrust {pil.peak[:, 0].max():.1f} g, top speed {pil.peak[:, 1].max():.1f} m/s, tracking error <= {pil.peak[:, 2].max():.2f} m, "
              + (f"through steep gates {along[sel].min():.1f} to {along[sel].max():.1f} m/s ({int(sel.sum())} passages)" if sel.any() else
                 f"highest {tr['pos'][..., 2][tr['live']].max():.1f} m, least uprightness {quat_to_mat(tr['quat'][tr['live']])[:, 2, 2].min():+.2f}"))
        if record and a.video and v == speeds[len(speeds) // 2]:
            from dronerl.video import write_replay
            os.makedirs(os.path.dirname(a.video) or ".", exist_ok=True)
            write_replay(flight(tr, env, 0, f"scripted pilot, {name}"), a.video, device="cpu")
            print("wrote", a.video)


for shape in ("chimney", "dive", "stairwell", "loop", "powerloop", "powerloop_side", "spiral_tight_up", "spiral_tight_down"):
    run(shape, make(shape, obstacles=0.0), a.speeds, record=shape == a.video_shape)
t = Track(a.courses, "cpu", TrackCfg(tilt_share=1.0), seed=1)
st = t.sample(torch.ones(a.courses))
st.cyl_on[:], st.box_on[:] = False, False
print(f"random courses: {int((st.gate_tilt.abs() > 0).sum())} tilted gates of {int(st.n_gates.sum())}")
run("random", st, a.speeds)
t = Track(a.courses, "cpu", TrackCfg(loop_share=1.0, spiral_share=1.0), seed=3)
st = t.sample(torch.ones(a.courses))
st.cyl_on[:], st.box_on[:] = False, False
loops = int(((st.gate_pos[:, 1:] - st.gate_pos[:, :-1]).norm(dim=-1) < cfg.loop_dist).sum())
print(f"random courses: {loops} power loops, {int(((st.gate_tilt.abs() > 0.01) & (st.gate_tilt.abs() < 0.2)).any(1).sum())} tight spirals")
run("loops", st, a.speeds)
