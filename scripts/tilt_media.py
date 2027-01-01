"""Pictures and flight clips of tilted gates (test sets of scripts/tilt_eval.py). Never overwrites a file.

    python scripts/tilt_media.py stills --out media/tilted_gates                 # renderer stills: pitch / roll / both at 10-30 deg
    python scripts/tilt_media.py flights CKPT --level 30 --ok 3 --crash 1 --tag t2a --out media/tilted_gates

stills: the same gate of one test course seen from 5 m before it along the leg, at 0, 10, 20 and 30 deg (the paired sets), for
a pitch-only, a roll-only and a pitch+roll gate (chase-camera lens, 75 deg), one PNG grid.
flights: flies every course of the set once (seed 11) and writes clips of 4 s before to 1.5 s after the pass of a tilted gate
(--ok, successful flights with the most tilted gates first) or of a crash while a tilted gate was next (--crash).
"""
import argparse, json, math, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tilt_eval import gate_kinds, load
from dronerl.track import TrackCfg, TrackState

DT = 0.01


def look(fwd):
    """Quaternion (w,x,y,z) of a camera whose x axis points along fwd (3,), z up-ish (no roll)."""
    f = fwd / fwd.norm()
    yaw, pitch = math.atan2(float(f[1]), float(f[0])), math.asin(float(f[2]))
    cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(-pitch / 2), math.sin(-pitch / 2)
    return torch.tensor([cy * cp, -sy * sp, cy * sp, sy * cp])


def stills(out):
    from PIL import Image, ImageDraw
    from dronerl.render import Renderer
    sets = {lv: load(lv)[0] for lv in (0, 10, 20, 30)}
    st30 = sets[30]
    kind = gate_kinds(st30)
    picks = []
    for want in (1, 2, 3):                                          # pitch only, roll only, both: a gate that is not the first
        i, g = [int(x) for x in torch.nonzero((kind == want) & (torch.arange(kind.shape[1])[None] >= 1))[0]]
        picks.append((want, i, g))
    W, H = 400, 300
    tiles = []
    for want, i, g in picks:
        row = []
        for lv in (0, 10, 20, 30):
            st = TrackState(**{k: v[i:i + 1] for k, v in vars(sets[lv]).items()})
            cfg = TrackCfg(layout=sets[30])                         # tilted config, so the renderer draws gate_pitch / gate_roll
            r = Renderer(cfg, W, H, 75.0, "cpu", compile=False, supersample=2)
            gp = st.gate_pos[0, g]
            prev = st.gate_pos[0, g - 1]
            d = gp - prev
            d = d / d.norm()
            cam = gp - 5.0 * d + torch.tensor([0.0, 0.0, 0.4])
            rgb, _ = r.render(st, cam[None], look(gp - cam)[None])
            img = Image.fromarray(rgb[0].numpy())
            p, ro = math.degrees(float(st.gate_pitch[0, g])), math.degrees(float(st.gate_roll[0, g]))
            ImageDraw.Draw(img).text((8, 6), f"course {i} gate {g + 1}: pitch {p:+.0f}, roll {ro:+.0f} deg", fill=(255, 255, 255))
            row.append(img)
        tiles.append(row)
    grid = Image.new("RGB", (4 * W, 3 * H))
    for r_, row in enumerate(tiles):
        for c_, img in enumerate(row):
            grid.paste(img, (c_ * W, r_ * H))
    path = os.path.join(out, "stills_pitch_roll_both_0-30deg.png")
    assert not os.path.exists(path), path
    grid.save(path)
    print("wrote", path)


def flights(a):
    from dronerl.evaluate import evaluate, flight
    from dronerl.policies import load_policy
    from dronerl.video import write_replay
    st, ref = load(a.level)
    n = len(st.n_gates)
    pol = load_policy(a.checkpoint, a.device)
    r, tr, env, ok, lap = evaluate(pol, n, 1.0, a.device, a.seed, course_cfg=TrackCfg(layout=st, layout_ref=ref), record=True)
    print(f"{a.checkpoint} on {a.level} deg: success {r['success_rate']:.3f}", flush=True)
    kind = gate_kinds(st)
    gp, live, got, reason = tr["gates_passed"].cpu(), tr["live"].cpu(), tr["gates"].cpu(), tr["reason"].cpu()
    tilted = (kind > 0) & (torch.arange(kind.shape[1])[None] < st.n_gates[:, None])
    made = []

    def clip(i, ev, title, name):
        nonlocal made
        f = flight(tr, env, i, title)
        t0, t1 = max(0, ev - int(a.before / DT)), min(len(f["pos"]), ev + int(a.after / DT) + 1)
        for k in ("pos", "quat", "vel", "action", "gates_passed"):
            f[k] = f[k][t0:t1]
        path = os.path.join(a.out, name)
        if os.path.exists(path):
            print("exists, skipped:", path)
            return
        write_replay(f, path, device=a.render)
        made.append(dict(file=path, checkpoint=a.checkpoint, level=a.level, seed=a.seed, course=i, title=title,
                         success=bool(ok[i]), window_s=[round(t0 * DT, 2), round(t1 * DT, 2)]))
        print("wrote", path, flush=True)

    names = ("upright", "pitch", "roll", "both")
    order = sorted(torch.nonzero(ok)[:, 0].tolist(), key=lambda i: -int(tilted[i].sum()))
    for i in order[:a.ok]:
        g = int(torch.nonzero(tilted[i])[min(1, int(tilted[i].sum()) - 1)])      # the second tilted gate (approach in full view)
        ev = int(torch.where(gp[:, i] >= g + 1)[0][0])
        p, ro = math.degrees(float(st.gate_pitch[i, g])), math.degrees(float(st.gate_roll[i, g]))
        clip(i, ev, f"{a.tag}: gate {g + 1} tilted ({names[int(kind[i, g])]}: pitch {p:+.0f}, roll {ro:+.0f} deg), passed",
             f"{a.tag}_{a.level}deg_ok_course{i}_gate{g + 1}.mp4")
    crashed = [i for i in range(n) if not ok[i] and int(got[i]) < int(st.n_gates[i]) and bool(tilted[i, int(got[i])])]
    for i in crashed[:a.crash]:
        g = int(got[i])
        ev = int(live[:, i].sum()) - 1
        p, ro = math.degrees(float(st.gate_pitch[i, g])), math.degrees(float(st.gate_roll[i, g]))
        from dronerl.course import Reason
        clip(i, ev, f"{a.tag}: gate {g + 1} tilted (pitch {p:+.0f}, roll {ro:+.0f} deg): {Reason(int(reason[i])).name}",
             f"{a.tag}_{a.level}deg_fail_course{i}_gate{g + 1}.mp4")
    with open(os.path.join(a.out, "flights.jsonl"), "a") as fh:
        for m in made:
            fh.write(json.dumps(m) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["stills", "flights"])
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--out", default="media/tilted_gates")
    p.add_argument("--level", type=int, default=30)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--ok", type=int, default=3)
    p.add_argument("--crash", type=int, default=1)
    p.add_argument("--tag", default="t2a")
    p.add_argument("--device", default="cpu", help="for the flights")
    p.add_argument("--render", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--before", type=float, default=4.0)
    p.add_argument("--after", type=float, default=1.5)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stills(a.out) if a.mode == "stills" else flights(a)
