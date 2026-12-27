"""Finds which joystick axis is which stick and switch, and in which direction, and saves a radio profile (JSON).
Runs in the terminal; no window. The radio must be plugged in by USB in "USB Joystick (HID)" mode.

    .venv-fly/bin/python scripts/calibrate_radio.py                                  # -> flights/radio.json
    .venv-fly/bin/python scripts/calibrate_radio.py --rates 1.2,0.7,0.1 1.2,0.7,0.1 1.0,0.6,0.0   # your Betaflight rates
    .venv-fly/bin/python scripts/calibrate_radio.py --rate-type actual --rates 70,670,0 70,670,0 70,670,0
"""
import argparse, os, sys, time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.radio import Joystick, Profile, Rates, calibrate

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--out", default=os.path.join(ROOT, "flights", "radio.json"))
p.add_argument("--joystick", default="")
p.add_argument("--rate-type", choices=("betaflight", "actual"), default="betaflight")
p.add_argument("--rates", nargs=3, default=None, metavar=("ROLL", "PITCH", "YAW"),
               help='"rc_rate,super_rate,expo" each (Betaflight Configurator, Rates tab); default Betaflight 1.0,0.70,0.0')
p.add_argument("--throttle-curve", choices=("speed", "linear"), default="speed")
p.add_argument("--check", type=float, default=15.0, help="seconds of live stick display at the end")
a = p.parse_args()

joy = Joystick(a.joystick)
print(f"found {joy.name} with {joy.num_axes} axes\n")


def hold(prompt, secs=0.4):
    """Waits for Enter, then averages the axes over `secs` (the stick must be held still)."""
    r = input(prompt + "  [Enter]  (s = skip) ").strip().lower()
    if r == "s":
        return None
    rows, t0 = [], time.perf_counter()
    while time.perf_counter() - t0 < secs:
        rows.append(joy.read())
        time.sleep(0.005)
    return np.array(rows)


rest = hold("1. Centre roll, pitch and yaw, throttle fully DOWN, arm switch OFF (disarmed).")
if rest is None:
    sys.exit("the rest position cannot be skipped")
rest = rest.mean(0)
steps = [("throttle_up", "throttle fully UP"), ("roll_right", "roll (right stick) fully RIGHT"), ("roll_left", "roll fully LEFT"),
         ("pitch_up", "pitch (right stick) fully UP / forward"), ("pitch_down", "pitch fully DOWN / back"),
         ("yaw_left", "yaw (left stick) fully LEFT"), ("yaw_right", "yaw fully RIGHT")]
moves = {}
for i, (k, text) in enumerate(steps, 2):
    while True:
        m = hold(f"{i}. Move {text} and hold it; everything else as in step 1.")
        if m is not None:
            moves[k] = m
            break
        print("   this one is needed")
print("\nSwitches. Put the sticks back as in step 1.")
print("Optional switches (s to skip any). A switch must be assigned to its own channel in the model's MIXES page first;")
print("keep and discard can be the two ends of one 3-position switch (leave it in the MIDDLE in step 1).")
switches = {"arm": hold("9. Flip the ARM switch to ARMED (the radio thinks so; nothing flies)."),
            "reset": hold("10. RESTART COURSE: flip the switch you want for it (s to skip)."),
            "rewind": hold("11. REWIND: flip the switch you want for it (s to skip)."),
            "keep": hold("12. KEEP a flight: move that switch (s to skip; the roll stick, held right after a flight, also keeps)."),
            "discard": hold("13. DISCARD a flight: move that switch (s to skip; the roll stick, held left, also discards).")}
if switches["arm"] is None:
    print("   no arm switch: the drone counts as armed all the time")
try:
    prof = calibrate(rest, moves, switches)
except ValueError as e:
    sys.exit(f"calibration failed: {e}\nCheck that the radio is in joystick mode and the model's mixer puts each stick on its own channel.")
prof.throttle_curve = a.throttle_curve
prof.rates = Rates(kind=a.rate_type)
if a.rates:
    prof.rates = Rates(kind=a.rate_type, **{k: tuple(float(x) for x in v.split(",")) for k, v in zip(("roll", "pitch", "yaw"), a.rates)})
print("\nmapping:")
for k in ("throttle", "roll", "pitch", "yaw"):
    ax = getattr(prof, k)
    print(f"  {k:8s} axis {ax.index} (channel {ax.index + 1}){'  reversed' if ax.invert else ''}")
for k in ("arm", "reset", "rewind", "keep", "discard"):
    sw = getattr(prof, k)
    print(f"  {k:8s} " + (f"axis {sw.index} (channel {sw.index + 1}), on {'below' if sw.invert else 'above'} {sw.threshold:+.2f}" if sw else "none"))
for w in prof.rates.warnings():
    print("NOTE", w)

if a.check > 0:
    print(f"\nMove the sticks for {a.check:g} s and check the signs: roll right +, pitch forward +, yaw LEFT +, throttle -1..+1")
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < a.check:
        raw = joy.read()
        s, act = prof.sticks(raw), prof.action(raw)
        print(f"\r  thr {s['throttle']:+.2f} roll {s['roll']:+.2f} pitch {s['pitch']:+.2f} yaw {s['yaw']:+.2f}  armed {str(prof.armed(raw)):5s} "
              f"reset {str(prof.reset_on(raw)):5s} " + " ".join(f"{k} {bool(getattr(prof, k)(raw))!s:5s}" for k in ("rewind", "keep", "discard") if getattr(prof, k)) + " -> action {np.array2string(act, precision=2, sign='+')}   ", end="", flush=True)
        time.sleep(0.03)
    print()
prof.save(a.out)
print(f"saved {a.out}")
joy.close()
