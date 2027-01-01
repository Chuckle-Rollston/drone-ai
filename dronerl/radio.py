"""RC radio as a USB joystick: channel mapping, Betaflight rates and the conversion to the simulator's action.

An EdgeTX radio in "USB Joystick (HID)" mode (classic) reports the outputs of channels 1-8 of the selected model as eight axes,
after the model's mixer, reversals and limits. Which axis is which stick (AETR or TAER order) and its direction therefore depend on
the model, so a Profile, written by scripts/calibrate_radio.py, stores per stick the axis, direction, ends and centre, plus the arm
and reset switches and the rates.

Raw axis values are floats in [-1, 1] (SDL's int16 / 32767.5). Sticks are mapped to [-1, 1] with the simulator's conventions:
    throttle  -1 = stick down, +1 = stick up
    roll      +1 = stick right  -> roll right   (+roll = right side down)
    pitch     +1 = stick up     -> nose down    (+pitch = nose DOWN, so stick forward is positive, as on a real quad)
    yaw       +1 = stick LEFT   -> turn left    (+yaw = turn left; the usual transmitter reports right as positive)

Rates. Stick deflection to rotation rate as Betaflight computes it (src/main/fc/rc.c, the BETAFLIGHT and ACTUAL rate types),
in deg/s, then divided by the simulator's max_rate (12, 12, 6 rad/s = 688, 688, 344 deg/s) to give the action. Betaflight's default
rates (RC rate 1.0, super rate 0.70, expo 0 on all three axes; 667 deg/s at full stick) exceed the simulator's yaw limit, so yaw is
clipped at 344 deg/s from about 74 % stick (see Rates.warnings). The simulator's max_rate is part of the physics every policy was
trained with, so it is not raised here; QuadParams(max_rate=...) would change it, for humans and policies alike.

Throttle. "speed" (default): the stick sets the motor speed fraction between idle and full, as an ESC does with Betaflight's motor
output, so a 6:1 quad hovers at about 32 % stick as real 5-inch quads do (20-35 %). It is converted to the simulator's thrust action,
which is linear in rotor speed squared. "linear": the stick is the action itself (hover at about 17 % stick).
Betaflight's thr_mid/thr_expo, RC smoothing, feedforward and deadband are not modelled.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field

import numpy as np

STICKS = ("throttle", "roll", "pitch", "yaw")
RC_RATE_INCREMENTAL = 14.54     # Betaflight: rc rates above 2.0 grow faster
BF_MAX_RATE = 1998.0            # deg/s, Betaflight's limit on any configured rate


# ------------------------------------------------------------------ rates (deg/s), Betaflight formulas
def betaflight_rate(x, rc_rate=1.0, super_rate=0.70, expo=0.0):
    """Betaflight rate type BETAFLIGHT. x in [-1,1] -> deg/s."""
    x = np.clip(np.asarray(x, dtype=np.float64), -1, 1)
    a = np.abs(x)
    if expo:
        x = x * a ** 3 * expo + x * (1 - expo)
    rc = rc_rate + RC_RATE_INCREMENTAL * (rc_rate - 2.0) if rc_rate > 2.0 else rc_rate
    r = 200.0 * rc * x
    if super_rate:
        r = r / np.clip(1.0 - a * super_rate, 0.01, 1.0)
    return np.clip(r, -BF_MAX_RATE, BF_MAX_RATE)


def actual_rate(x, center=70.0, max_rate=670.0, expo=0.0):
    """Betaflight rate type ACTUAL (default since 4.3: center 70, max 670, expo 0). x in [-1,1] -> deg/s."""
    x = np.clip(np.asarray(x, dtype=np.float64), -1, 1)
    a = np.abs(x)
    e = a * (x ** 5 * expo + x * (1 - expo))
    return np.clip(x * center + max(0.0, max_rate - center) * e, -BF_MAX_RATE, BF_MAX_RATE)


@dataclass
class Rates:
    """kind "betaflight": (rc_rate, super_rate, expo) per axis; kind "actual": (center deg/s, max deg/s, expo) per axis."""
    kind: str = "betaflight"
    roll: tuple = (1.0, 0.70, 0.0)
    pitch: tuple = (1.0, 0.70, 0.0)
    yaw: tuple = (1.0, 0.70, 0.0)

    def deg_s(self, axis, x):
        f = {"betaflight": betaflight_rate, "actual": actual_rate}[self.kind]
        return f(x, *getattr(self, axis))

    def stick_for(self, axis, deg_s, iters=50):
        """Inverse of deg_s by bisection (rates are odd and increasing in the stick): the deflection that commands deg_s."""
        target = np.asarray(deg_s, dtype=np.float64)
        lo, hi = np.full_like(target, -1.0), np.full_like(target, 1.0)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            up = self.deg_s(axis, mid) < target
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        return 0.5 * (lo + hi)

    def warnings(self, max_rate_rad=(12.0, 12.0, 6.0)):
        """Axes whose full-stick rate exceeds the simulator's max_rate, with the stick deflection where clipping starts."""
        out = []
        for axis, lim in zip(("roll", "pitch", "yaw"), max_rate_rad):
            top, lim_d = float(self.deg_s(axis, 1.0)), math.degrees(lim)
            if top > lim_d + 0.5:
                out.append(f"{axis}: your rates give {top:.0f} deg/s at full stick, the simulated quad's limit is {lim_d:.0f} deg/s; "
                           f"commands are clipped from {100 * float(self.stick_for(axis, lim_d)):.0f} % stick")
        return out


# ------------------------------------------------------------------ channel mapping
@dataclass
class Axis:
    """One stick: joystick axis index, direction, and the raw values at the stick's ends and centre (as calibrated)."""
    index: int
    invert: bool = False
    lo: float = -1.0
    mid: float = 0.0
    hi: float = 1.0

    def __call__(self, raw, centred=True):
        """raw (..., A) -> stick in [-1,1]. centred: piecewise linear through mid (sticks that spring back); else linear lo..hi."""
        v = np.asarray(raw, dtype=np.float64)[..., self.index]
        if centred:
            up, down = max(self.hi - self.mid, 1e-6), max(self.mid - self.lo, 1e-6)
            x = np.where(v >= self.mid, (v - self.mid) / up, (v - self.mid) / down)
        else:
            x = 2 * (v - self.lo) / max(self.hi - self.lo, 1e-6) - 1
        x = np.clip(x, -1.0, 1.0)
        return -x if self.invert else x


@dataclass
class Switch:
    """An AUX channel used as a switch: on when the raw value is above `threshold` (below, if invert)."""
    index: int
    threshold: float = 0.0
    invert: bool = False

    def __call__(self, raw):
        on = np.asarray(raw)[..., self.index] > self.threshold
        return ~on if self.invert else on


@dataclass
class Profile:
    """Stick mapping, switches and rates. Default: EdgeTX AETR order (ch1 aileron, ch2 elevator, ch3 throttle, ch4 rudder,
    ch5 arm), no reversals, rudder reported right-positive. Run scripts/calibrate_radio.py rather than trusting it."""
    name: str = "default AETR"
    throttle: Axis = field(default_factory=lambda: Axis(2))
    roll: Axis = field(default_factory=lambda: Axis(0))
    pitch: Axis = field(default_factory=lambda: Axis(1))
    yaw: Axis = field(default_factory=lambda: Axis(3, invert=True))
    arm: Switch | None = field(default_factory=lambda: Switch(4))
    reset: Switch | None = None            # restart the course (the flight in progress is discarded unless it was a success)
    rewind: Switch | None = None           # go back a few seconds (scripts/fly.py --rewind)
    keep: Switch | None = None             # after a flight: keep it (the roll stick, held right, does the same)
    discard: Switch | None = None          # after a flight: discard it (roll stick held left)
    rates: Rates = field(default_factory=Rates)
    throttle_curve: str = "speed"          # "speed" or "linear", see the module docstring
    deadband: float = 0.0                  # fraction of stick travel around centre that reads as zero (roll, pitch, yaw)

    def sticks(self, raw):
        """raw axes (..., A) -> dict of sticks in [-1,1] (throttle -1 = down)."""
        out = {"throttle": self.throttle(raw, centred=False)}
        for k in ("roll", "pitch", "yaw"):
            x = getattr(self, k)(raw)
            if self.deadband > 0:
                x = np.sign(x) * np.clip((np.abs(x) - self.deadband) / (1 - self.deadband), 0, 1)
            out[k] = x
        return out

    def action(self, raw, max_rate=(12.0, 12.0, 6.0), w_min=340.0, w_max=2703.0):
        """raw axes (..., A) -> simulator action (..., 4) in [-1,1], float32. Rates beyond max_rate (rad/s) are clipped."""
        s = self.sticks(raw)
        thr = s["throttle"]
        if self.throttle_curve == "speed":
            w = w_min + 0.5 * (thr + 1) * (w_max - w_min)
            thr = 2 * (w * w - w_min ** 2) / (w_max ** 2 - w_min ** 2) - 1
        elif self.throttle_curve != "linear":
            raise ValueError(f"throttle_curve must be 'speed' or 'linear', not {self.throttle_curve!r}")
        rates = [np.radians(self.rates.deg_s(k, s[k])) / m for k, m in zip(("roll", "pitch", "yaw"), max_rate)]
        return np.clip(np.stack([thr, *rates], -1), -1, 1).astype(np.float32)

    def armed(self, raw):
        return True if self.arm is None else bool(self.arm(raw))

    def reset_on(self, raw):
        return False if self.reset is None else bool(self.reset(raw))

    # ---------------------------------------------------------------- files
    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        d = dict(d)
        for k in STICKS:
            if k in d:
                d[k] = Axis(**d[k])
        for k in ("arm", "reset", "rewind", "keep", "discard"):
            if d.get(k) is not None:
                d[k] = Switch(**d[k])
        if "rates" in d:
            d["rates"] = Rates(**{k: tuple(v) if isinstance(v, list) else v for k, v in d["rates"].items()})
        return Profile(**d)

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump(self.to_dict(), f, indent=1)
        os.replace(path + ".tmp", path)

    @staticmethod
    def load(path):
        with open(path) as f:
            return Profile.from_dict(json.load(f))


# ------------------------------------------------------------------ calibration (pure functions; the interactive script feeds them)
def detect_axis(rest, moved):
    """Axis that a movement changed most. rest (A,), moved (K,A) samples taken while the stick moved.
    Returns (index, the extreme reached as signed raw value, change), the extreme being the sample furthest from rest."""
    rest, moved = np.asarray(rest, dtype=np.float64), np.asarray(moved, dtype=np.float64)
    dev = moved - rest
    i = int(np.abs(dev).max(0).argmax())
    k = int(np.abs(dev[:, i]).argmax())
    return i, float(moved[k, i]), float(dev[k, i])


def calibrate(rest, moves, switch_moves=None):
    """Builds a Profile from recorded samples. rest (A,): all sticks centred, throttle DOWN.
    moves: dict with arrays (K,A) recorded while the pilot moved one stick to one end, keys
        throttle_up, roll_right, roll_left, pitch_up, pitch_down, yaw_left, yaw_right.
    switch_moves: optional dict arm, reset, rewind, keep, discard -> (K,A) recorded after flipping that switch to its ON position (or None to skip).
    Raises ValueError if two sticks share an axis or a stick did not move."""
    rest = np.asarray(rest, dtype=np.float64)
    axes, used = {}, {}

    def ends(key_pos, key_neg, name, centred=True):
        i, v_pos, d_pos = detect_axis(rest, moves[key_pos])
        if abs(d_pos) < 0.3:
            raise ValueError(f"{name}: no axis moved by more than 15 % of its range; is the radio in joystick mode?")
        if i in used:
            raise ValueError(f"{name} moved axis {i}, which {used[i]} uses already")
        used[i] = name
        if key_neg is None:                                       # throttle: rest is the low end
            lo = rest[i]
            return Axis(i, invert=v_pos < lo, lo=min(lo, v_pos), hi=max(lo, v_pos))
        neg = np.asarray(moves[key_neg], dtype=np.float64)[:, i]
        v_neg = float(neg[np.abs(neg - rest[i]).argmax()])
        if (v_pos - rest[i]) * (v_neg - rest[i]) > 0:
            raise ValueError(f"{name}: both directions moved axis {i} the same way")
        invert = v_pos < rest[i]
        return Axis(i, invert=invert, lo=min(v_pos, v_neg), mid=float(rest[i]), hi=max(v_pos, v_neg))

    axes["throttle"] = ends("throttle_up", None, "throttle")
    axes["roll"] = ends("roll_right", "roll_left", "roll")
    axes["pitch"] = ends("pitch_up", "pitch_down", "pitch")
    axes["yaw"] = ends("yaw_left", "yaw_right", "yaw")
    sw = {}
    for name, samples in (switch_moves or {}).items():
        if samples is None:
            sw[name] = None
            continue
        i, v, d = detect_axis(rest, samples)
        if abs(d) < 0.3:
            raise ValueError(f"{name} switch: no axis changed; assign the switch to a channel in the model's mixer")
        if i in used and {used[i], name} != {"keep", "discard"}:      # keep and discard may share a 3-position switch
            raise ValueError(f"{name} switch moved axis {i}, which {used[i]} uses already")
        used[i] = name
        sw[name] = Switch(i, threshold=float(rest[i] + 0.5 * d), invert=d < 0)
    return Profile(name="calibrated", **axes, **{k: sw.get(k) for k in ("arm", "reset", "rewind", "keep", "discard")})


# ------------------------------------------------------------------ input devices
class Joystick:
    """The radio through SDL2 (PySDL2 + pysdl2-dll). read() -> axes (A,) float in [-1,1] sampled now."""

    def __init__(self, name_hint="", index=None):
        import ctypes
        os.environ.setdefault("PYSDL2_DLL_PATH", "")
        import sdl2
        self.sdl, self._ct = sdl2, ctypes
        # SDL's default macOS backend (GameController framework) does not list generic HID joysticks such as EdgeTX radios to a
        # command-line program; the IOKit backend does.
        sdl2.SDL_SetHint(b"SDL_JOYSTICK_MFI", b"0")
        sdl2.SDL_SetHint(sdl2.SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, b"1")
        if sdl2.SDL_WasInit(sdl2.SDL_INIT_JOYSTICK) == 0 and sdl2.SDL_InitSubSystem(sdl2.SDL_INIT_JOYSTICK | sdl2.SDL_INIT_EVENTS) != 0:
            raise RuntimeError(f"SDL joystick init failed: {sdl2.SDL_GetError().decode()}")
        import time
        t0 = time.perf_counter()
        while sdl2.SDL_NumJoysticks() == 0 and time.perf_counter() - t0 < 1.0:   # devices arrive through the event loop
            sdl2.SDL_PumpEvents()
            time.sleep(0.01)
        names = [sdl2.SDL_JoystickNameForIndex(i).decode(errors="replace") for i in range(sdl2.SDL_NumJoysticks())]
        if not names:
            raise RuntimeError("no joystick found. Plug the radio in by USB and choose 'USB Joystick (HID)' on its screen.")
        if index is None:
            match = [i for i, n in enumerate(names) if name_hint.lower() in n.lower()]
            if not match:
                raise RuntimeError(f"no joystick name contains {name_hint!r}; found {names}")
            index = match[0]
        self.handle = sdl2.SDL_JoystickOpen(index)
        if not self.handle:
            raise RuntimeError(f"cannot open joystick {index}: {sdl2.SDL_GetError().decode()}")
        self.name = names[index]
        self.num_axes = sdl2.SDL_JoystickNumAxes(self.handle)

    def read(self):
        s = self.sdl
        s.SDL_JoystickUpdate()
        return np.array([(s.SDL_JoystickGetAxis(self.handle, i) + 0.5) / 32767.5 for i in range(self.num_axes)], dtype=np.float32)

    def close(self):
        self.sdl.SDL_JoystickClose(self.handle)


class ScriptedJoystick:
    """Stands in for the radio: plays raw axes from an array (T,A), one row per read(), or from a callable f(k) -> (A,).
    After the end it repeats the last row."""

    def __init__(self, source, num_axes=8):
        self.source, self.k, self.num_axes, self.name = source, 0, num_axes, "scripted"

    def read(self):
        if callable(self.source):
            v = self.source(self.k)
        else:
            v = self.source[min(self.k, len(self.source) - 1)]
        self.k += 1
        return np.asarray(v, dtype=np.float32)

    def close(self):
        pass


def raw_for(profile: Profile, sticks: dict, num_axes=8, arm=True, reset=False, rewind=False, keep=False, discard=False):
    """Inverse of Profile.sticks for scripted input: raw axes that produce these stick values (throttle -1..1, others -1..1) and
    switch positions (switches that share a channel, such as keep/discard on one 3-position switch, are set off first)."""
    raw = np.zeros(num_axes, dtype=np.float64)
    for k in STICKS:
        ax, x = getattr(profile, k), float(sticks.get(k, -1.0 if k == "throttle" else 0.0))
        x = -x if ax.invert else x
        if k == "throttle":
            raw[ax.index] = ax.lo + 0.5 * (x + 1) * (ax.hi - ax.lo)
        else:
            raw[ax.index] = ax.mid + (x * (ax.hi - ax.mid) if x >= 0 else x * (ax.mid - ax.lo))
    pairs = sorted(((profile.arm, arm), (profile.reset, reset), (profile.rewind, rewind), (profile.keep, keep), (profile.discard, discard)),
                   key=lambda p: p[1])
    for sw, on in pairs:
        if sw is not None:
            raw[sw.index] = (sw.threshold + 0.5) if on != sw.invert else (sw.threshold - 0.5)
    return np.clip(raw, -1, 1).astype(np.float32)


def thrust_to_stick(action_thrust, curve="speed", w_min=340.0, w_max=2703.0):
    """Throttle stick (-1..1) that gives this thrust action (inverse of the throttle curve)."""
    a = np.asarray(action_thrust, dtype=np.float64)
    if curve == "linear":
        return a
    w = np.sqrt(w_min ** 2 + 0.5 * (a + 1) * (w_max ** 2 - w_min ** 2))
    return 2 * (w - w_min) / (w_max - w_min) - 1
