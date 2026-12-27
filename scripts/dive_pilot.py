"""Feasibility of the dive (TrackCfg.dive_share, coursegen.add_dive): a scripted pilot (dronerl.pilot.DivePilot: smooth path through
every gate along its pass direction, speed profile within acceleration limits, geometric tracking controller; no learning) flies
hand-built courses with one dive at nominal physics (difficulty 0: no randomisation, wind or pushes) through the real checks.

    python scripts/dive_pilot.py [--out results/dive/pilot.json] [--video media/dive]

Courses: start, an ordinary gate 12 m ahead, then the dive (gate 1 12 m further, spacing h, gate 5 at dive_floor), then the finish
12 m beyond gate 5. Spacings 0.6 / 1.0 / 1.5 / 2.0 m, with the exit leg straight on or turning 40 degrees. Reports per course: success,
gates passed, failure reason, peak thrust (in g, and the share of the available maximum), peak speed, peak body rate, the speed
through gate 1 and at gate 5, and the closest approach to any gate frame (clearance of the 0.17 m drone sphere).
"""
import argparse, json, math, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import Reason
from dronerl.coursegen import dive_heights, dive_joint, dive_step
from dronerl.track import TrackCfg, TrackState


def dive_course(h, turn_deg=0.0, cfg=None, z_mid=3.5):
    """TrackState (1 course): start (0, 0, z1), gate A (12, 0, z1), dive gate 1 at (24, 0, z1) heading +x, gates 2-5 (geometry of
    coursegen._dive_build), finish 12 m beyond gate 5, turned by turn_deg."""
    cfg = cfg or TrackCfg()
    z1, z5, ok = dive_heights(torch.tensor(z_mid), torch.tensor(h), cfg)
    assert bool(ok)
    z1, z5 = float(z1), float(z5)
    J, s = dive_joint(cfg), dive_step(cfg)
    th = math.radians(turn_deg)
    gates = [(12.0, 0.0, z1), (24.0, 0.0, z1), (24 + s, 0.0, z1 - J), (24 + s, 0.0, z1 - J - h), (24 + s, 0.0, z1 - J - 2 * h),
             (24 + 2 * s, 0.0, z5), (24 + 2 * s + 12 * math.cos(th), 12 * math.sin(th), z5)]
    yaw = [0.0] * 6 + [th]
    pitch = [0.0, 0.0, -math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0, 0.0]
    G = len(gates)
    z = lambda *sh: torch.zeros(1, *sh)
    return TrackState(gate_pos=torch.tensor([gates]), gate_yaw=torch.tensor([yaw]), gate_pitch=torch.tensor([pitch]), gate_roll=z(G),
                      cyl_xy=z(2 * G, 2), cyl_r=z(2 * G) + 0.2, cyl_h=z(2 * G) + 2, cyl_on=torch.zeros(1, 2 * G, dtype=torch.bool),
                      box_pos=z(G, 3), box_half=z(G, 3) + 0.3, box_yaw=z(G), box_on=torch.zeros(1, G, dtype=torch.bool),
                      start_pos=torch.tensor([[0.0, 0.0, z1]]), start_yaw=z(), n_gates=torch.tensor([G]),
                      gate_last=torch.tensor([[0.0] * (G - 1) + [1.0]]))


def stack(states):
    return TrackState(**{k: torch.cat([getattr(s, k) for s in states]) for k in vars(states[0])})


def frame_clearance(pos, st, cfg):
    """(N,) closest distance from the drone centre to any gate frame minus the drone radius, over the recorded positions pos (T,N,3)."""
    from dronerl.course import Course, to_gate
    best = torch.full((pos.shape[1],), 1e9)
    inner, outer, dep = cfg.gate_half, cfg.gate_half + cfg.gate_border, cfg.gate_depth / 2
    for gi in range(st.gate_pos.shape[1]):
        gp = st.gate_pos[:, gi]
        trig = [f(a[:, gi]) for a in (st.gate_yaw, st.gate_pitch, st.gate_roll) for f in (torch.cos, torch.sin)]
        X, Y, Z = to_gate(*(pos - gp).unbind(-1), *trig)
        ay, az = Y.abs(), Z.abs()
        dx = torch.relu(X.abs() - dep)
        oy, oz, hole = torch.relu(ay - outer), torch.relu(az - outer), torch.relu(inner - torch.maximum(ay, az))
        d = (dx * dx + oy * oy + oz * oz + hole * hole).sqrt()
        best = torch.minimum(best, d.amin(0))
    return best - cfg.drone_radius


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/dive/pilot.json")
    p.add_argument("--video", default=None, help="folder for clips of the scripted flights (never overwrites)")
    p.add_argument("--v-max", type=float, default=10.0)
    p.add_argument("--suffix", default="", help="added to the clip file names (new files instead of earlier ones)")
    p.add_argument("--device", default="cpu", help="render device for the clips")
    a = p.parse_args()
    from dronerl.evaluate import evaluate
    from dronerl.pilot import DivePilot
    cases = [(h, t) for h in (0.6, 1.0, 1.5, 2.0) for t in (0.0, 40.0)]
    st = stack([dive_course(h, t) for h, t in cases])
    cfg = TrackCfg(layout=st)
    pilot = DivePilot(v_max=a.v_max)
    r, tr, env, ok, lap = evaluate(pilot, len(cases), 0.0, "cpu", 0, course_cfg=cfg, record=True)
    pos = tr["pos"]                                   # (T,N,3)
    live = tr["live"]
    clear = frame_clearance(torch.where(live[..., None], pos, torch.tensor(1e3)), st, cfg)
    sim = env.sim
    tmax = 4 * sim.params.kf * sim.params.w_max ** 2 / (sim.mass[:, 0] * 9.81)        # nominal thrust-to-weight
    rows = []
    gp = tr["gates_passed"]
    for i, (h, t) in enumerate(cases):
        def speed_at(gate):                           # speed when gate `gate` (0-based column) is passed
            j = int(((gp[:, i] >= gate + 1) & live[:, i]).float().argmax())
            return round(float(tr["vel"][j, i].norm()), 2)
        rows.append(dict(spacing=h, exit_turn_deg=t, success=bool(ok[i]), gates=int(tr["gates"][i]), of=int(st.n_gates[i]),
                         reason=Reason(int(tr["reason"][i])).name, peak_thrust_g=round(float(pilot.peak[i, 0]), 2),
                         thrust_to_weight=round(float(tmax[i]), 2), peak_speed=round(float(pilot.peak[i, 1]), 2),
                         peak_track_err=round(float(pilot.peak[i, 2]), 3),
                         peak_rate=round(float((tr["omega"][:, i].norm(dim=-1) * live[:, i]).max()), 2), v_gate1=speed_at(1), v_gate5=speed_at(5),
                         frame_clearance_m=round(float(clear[i]), 3), lap_s=round(float(lap[i]), 2)))
        print(json.dumps(rows[-1]), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(cases=rows, v_max=a.v_max, physics="nominal (difficulty 0)"), open(a.out, "w"), indent=1)
    if a.video:
        from dronerl.evaluate import flight
        from dronerl.video import write_replay
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        for i, (h, t) in enumerate(cases):
            if t != 0.0 or h not in (0.6, 2.0):
                continue
            for slow in (1.0, 4.0):
                name = f"pilot_dive_spacing{h:.1f}m" + ("" if slow == 1 else f"_SLOWMO_{1 / slow:g}x") + a.suffix + ".mp4"
                path = os.path.join(a.video, name)
                if os.path.exists(path):
                    print("exists, skipped:", path)
                    continue
                f = flight(tr, env, i, f"scripted pilot (no learning): dive, spacing {h:.1f} m" + ("" if slow == 1 else f", {1 / slow:g}x speed"))
                f["leds"] = True
                gp_i = tr["gates_passed"][:, i]
                s0 = int((gp_i >= 1).float().argmax()) if slow == 1 else int((gp_i >= 2).float().argmax()) - 40
                s1 = int((gp_i >= 6).float().argmax()) + (100 if slow == 1 else 40)
                for key in ("pos", "quat", "vel", "action", "gates_passed"):
                    f[key] = f[key][max(0, s0):s1]
                write_replay(f, path, slowmo=slow, device=a.device)
                print("wrote", path, flush=True)
