"""Video of a recorded flight (format v2, scripts/fly.py), with the chase view, FPV inset, map and HUD of dronerl/video.py, the camera
at the uptilt the pilot flew with. Never overwrites a file.

    python scripts/flight_replay.py FLIGHT.npz OUT.mp4 [--dive] [--slowmo 1] [--title "..."]

--dive: only from 1.5 s before the dive's gate 1 to the end of the flight (plus the final state held 0.8 s).
"""
import argparse, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.courses import from_arrays
from dronerl.demostarts import dive_gate_columns
from dronerl.flights import load_flight
from dronerl.track import TrackCfg
from dronerl.video import write_replay


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("flight")
    p.add_argument("out")
    p.add_argument("--dive", action="store_true")
    p.add_argument("--slowmo", type=float, default=1.0)
    p.add_argument("--title", default="")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"exists: {a.out}")
    f = load_flight(a.flight)
    st = from_arrays([f.course])
    off, cols = 0, {}
    for k, w in f.state_names:
        cols[k] = slice(off, off + w)
        off += w
    fin = {k: np.asarray(f.final_state)[None, cols[k]] for k in ("pos", "quat", "vel")}
    hold = 80
    pos = np.concatenate([f.pos, np.repeat(fin['pos'], hold, 0)])
    quat = np.concatenate([f.quat, np.repeat(fin['quat'], hold, 0)])
    vel = np.concatenate([f.vel, np.repeat(fin['vel'], hold, 0)])
    act = np.concatenate([f.action, np.repeat(f.action[-1:], hold, 0)])
    gp = np.concatenate([f.next_gate, np.full(hold, f.gates)])
    s0 = 0
    if a.dive:
        cols = dive_gate_columns(f.course)
        j1 = int(np.argmax(cols))
        s0 = max(0, int(np.argmax(np.asarray(f.next_gate) >= j1)) - 150)
    t = lambda x, dt=torch.float32: torch.as_tensor(x[s0:], dtype=dt)
    who = "the owner" if f.source == "human" else f.source
    title = a.title or f"{who}'s flight on {f.course.get('name') or f.info.get('course', '')}: {f.outcome.lower().replace('_', ' ')} after {f.gates} gates"
    traj = dict(course=st, cfg=TrackCfg(layout=st), cam_uptilt=float(f.info.get("uptilt", 30.0)), title=title,
                pos=t(pos), quat=t(quat), vel=t(vel), action=t(act), gates_passed=t(gp, torch.long))
    write_replay(traj, a.out, slowmo=a.slowmo, device=a.device)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
