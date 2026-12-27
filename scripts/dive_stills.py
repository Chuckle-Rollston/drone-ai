"""Stills of a checkpoint's attitude inside the dive: chase view + FPV inset + HUD (dronerl.video frames, as in dive_media.py clips) at
the moment the drone passes the dive's gate 1, gate 2 and gate 3 and halfway between gates 2 and 3, with a caption of the attitude
there (bank, nose angle, upright / on its side / upside down; the HUD clock restarts at the slice, the caption has the flight time), for a few successful dives
(dive test set, seed 11). PNG names: <run>_it<iter>_course<i>_<moment>.png; existing files are never overwritten.

    python scripts/dive_stills.py CKPT --run dvi2b --iter 600 --out media/dive_inverted [--courses 3 17] [--n 2]
"""
import argparse, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dive_eval import element, load
from dronerl.track import TrackCfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--run", required=True)
    p.add_argument("--iter", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--courses", type=int, nargs="*", default=None)
    p.add_argument("--n", type=int, default=2, help="successful dives to show when --courses is not given (one 0.6 m, one >= 1.3 m)")
    p.add_argument("--moments", nargs="*", default=["gate1", "gate2", "gate2to3", "gate3"])
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    import imageio.v2 as iio
    from dronerl.evaluate import evaluate, flight
    from dronerl.policies import load_policy
    from dronerl.video import _frames
    os.makedirs(a.out, exist_ok=True)
    st = load()
    n = len(st.n_gates)
    r, tr, env, ok, lap = evaluate(load_policy(a.checkpoint, a.device), n, 1.0, a.device, a.seed, course_cfg=TrackCfg(layout=st, numbers=True), record=True)
    has, k, h, last = element(st)
    gp, live, got = tr["gates_passed"].cpu(), tr["live"].cpu(), tr["gates"].cpu().long()
    done = got >= k + 5
    step = lambda j: ((gp >= (k + j)[None]) & live).float().argmax(0)       # first step with k + j gates passed
    courses = a.courses
    if courses is None:
        small = [i for i in range(n) if done[i] and h[i] < 0.601][:max(1, a.n // 2)]
        large = [i for i in range(n) if done[i] and h[i] >= 1.3][:max(1, a.n - len(small))]
        courses = small + large
    for i in courses:
        t = {"gate1": int(step(1)[i]), "gate2": int(step(2)[i]), "gate3": int(step(3)[i])}
        t["gate2to3"] = (t["gate2"] + t["gate3"]) // 2
        f = flight(tr, env, i, f"{a.run} iteration {a.iter}: course {i}, dive gates {int(k[i]) + 1}-{int(k[i]) + 5} (flat spacing {float(h[i]):.1f} m)")
        f["leds"] = True
        full = {key: f[key] for key in ("pos", "quat", "vel", "action", "gates_passed")}
        for name, s in ((m, t[m]) for m in a.moments):
            path = os.path.join(a.out, f"{a.run}_it{a.iter:04d}_course{i}_{name}.png")
            if os.path.exists(path) or not (done[i] or got[i] >= k[i] + 3):
                continue
            s0 = max(0, s - 30)
            for key in full:
                f[key] = full[key][s0:s + 1]
            frame = None
            for j, fr in enumerate(_frames(f, 100, 1.0, 1280, 720, a.device)):
                frame = fr
                if j == s - s0:
                    break
            q = full["quat"][s].double().numpy()
            up = 1 - 2 * (q[1] ** 2 + q[2] ** 2)
            bank = np.degrees(np.arctan2(2 * (q[2] * q[3] + q[0] * q[1]), up))
            nose = np.degrees(-np.arcsin(np.clip(2 * (q[1] * q[3] - q[0] * q[2]), -1, 1)))
            from PIL import Image, ImageDraw, ImageFont
            img = Image.fromarray(frame)
            dr = ImageDraw.Draw(img)
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 26)
            except OSError:
                font = ImageFont.load_default()
            state = "UPSIDE DOWN" if up < -0.5 else "upright" if up > 0.5 else "on its side"
            txt = f"{name.replace('to', ' -> ')}: t = {s * 0.01:.2f} s   bank {abs(bank):.0f} deg   nose {nose:+.0f} deg (+ down)   {state}"
            dr.rectangle([16, 640, 16 + dr.textlength(txt, font=font) + 20, 676], fill=(20, 24, 30))
            dr.text((26, 643), txt, fill=(255, 215, 64), font=font)
            iio.imwrite(path, np.asarray(img))
            print(f"{path}  body z . world z {up:+.2f}  bank {abs(bank):.0f}")


if __name__ == "__main__":
    main()
