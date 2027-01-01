"""Fly the simulated drone live with an RC radio (USB joystick), in an FPV window, and record every flight.

    .venv-fly/bin/python scripts/fly.py                          # random 12-gate courses; N = next course
    .venv-fly/bin/python scripts/fly.py --course hard24          # the 24-gate hard course of media/3plus_gates
    .venv-fly/bin/python scripts/fly.py --course gaps            # gap test courses (two cylinders on the line of every leg)
    .venv-fly/bin/python scripts/fly.py --course media/courses/oval.json
    .venv-fly/bin/python scripts/fly.py --course dive-practice    # gate, dive (5 gates, flat ones 2 m apart), exit gate; no obstacles
    .venv-fly/bin/python scripts/fly.py --course dive             # the 512 dive test courses (results/dive/dive.pt), N/B = next/prev,
                                                                  # each started --dive-lead m before the dive's gate 1

Arm (switch, throttle down), raise the throttle to take off. After a flight ends the picture freezes and asks: roll stick RIGHT
(held 0.4 s) or Enter/S = keep, roll stick LEFT or Backspace/D = discard, pitch stick BACK or Z/Left = rewind --rewind seconds and
fly on from there; disarming takes the default (successes kept, crashes discarded). Z also rewinds during a flight. R restarts the
course, Space pauses, N/B next/previous course, 1/2/3 speed 100/50/25 %, M map, H help, Esc quit. Optional radio switches for
rewind, keep, discard and restart come from scripts/calibrate_radio.py. Only kept flights are written, to flights/<course>/ as demo
format v2 (dronerl/flights.py); dive courses to flights/dive/<course>/ and flights/dive_practice_<spacing>m/. Flat (dive) gates keep
their pitch in the physics, the picture, the map (drawn as squares) and the saved file.

Physics, crash and gate rules are the training environment's (RaceEnv, one env, CPU, 100 Hz, one radio sample per step). The
picture comes from the ray-caster the policies' camera uses, compiled for the CPU and drawn in a second process (dronerl/fpv.py),
so drawing never holds up the physics and the GPU stays free for training.
--headless: no window and no SDL video (for tests and benchmarks; needs --pilot or --script). --pilot dive: the scripted dive pilot
(dronerl/pilot.py DivePilot) flies instead of a person, to check the pipeline on dive courses.
"""
import argparse, ctypes, glob, math, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.courses import read_file, to_arrays
from dronerl import divecourses
from dronerl.flights import save_flight
from dronerl.fpv import FPVProcess
from dronerl.live import ARMED, ENDED, FLYING, READY, REWOUND, LiveFlight, Pacer, PolicyPilot
from dronerl.radio import Joystick, Profile, Rates, ScriptedJoystick
from dronerl.track import Track, TrackCfg
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--course", default="random", help="random | hard24 | gaps | dive | dive-practice | a course .json | a folder of them")
    p.add_argument("--dive-set", default=os.path.join(ROOT, divecourses.SET_PATH), help="--course dive: the course set")
    p.add_argument("--dive-first", type=int, default=0, help="--course dive: first course of the set (N adds one)")
    p.add_argument("--dive-lead", type=float, default=17.0, help="--course dive: start this far (m, along the course) before the dive")
    p.add_argument("--dive-spacing", type=float, default=2.0, help="--course dive-practice: spacing of the flat gates, 0.6 to 2.0 m")
    p.add_argument("--seed", type=int, default=1, help="random courses: first seed (N adds one)")
    p.add_argument("--gates", type=int, default=12, help="random courses: number of gates")
    p.add_argument("--difficulty", type=float, default=1.0, help="random courses: turns, heights and obstacles (0..1)")
    p.add_argument("--randomize", type=float, default=0.0, help="domain randomisation of the quad, wind and pushes (0 = nominal, calm)")
    p.add_argument("--profile", default=os.path.join(ROOT, "flights", "radio.json"), help="from scripts/calibrate_radio.py")
    p.add_argument("--rates", nargs=3, default=None, metavar=("ROLL", "PITCH", "YAW"),
                   help='override the profile rates, each "rc_rate,super_rate,expo" (Betaflight) or "center,max,expo" with --rate-type actual')
    p.add_argument("--rate-type", choices=("betaflight", "actual"), default=None)
    p.add_argument("--joystick", default="", help="part of the joystick name (default: the first one)")
    p.add_argument("--res", default="640x480", help="rendered resolution")
    p.add_argument("--scale", type=float, default=2.0, help="window size = res x scale")
    p.add_argument("--fov", type=float, default=110.0, help="horizontal field of view, degrees")
    p.add_argument("--uptilt", type=float, default=30.0, help="camera uptilt, degrees")
    p.add_argument("--device", default="cpu", help="where pictures are drawn: cpu (default, leaves the GPU to training) or mps")
    p.add_argument("--threads", type=int, default=8, help="CPU threads for drawing")
    p.add_argument("--out", default=os.path.join(ROOT, "flights"))
    p.add_argument("--pilot", default="", help="no radio: this checkpoint flies (recorded as source=policy), to test the pipeline; "
                   "'dive' = the scripted dive pilot")
    p.add_argument("--script", default="", help="no radio: replay raw axes from a .npy (T,A) file, one row per step")
    p.add_argument("--headless", action="store_true", help="no window (tests, benchmarks)")
    p.add_argument("--seconds", type=float, default=0, help="quit after this long")
    p.add_argument("--screenshot", default="", help="save the last frame with its HUD to this PNG when quitting")
    p.add_argument("--screenshot-at", type=float, nargs="*", default=[], metavar="S",
                   help="with --screenshot: instead save the first frame drawn at or after each of these flight times (s), "
                        "to <screenshot>_<S>s.png")
    p.add_argument("--present-ms", type=float, default=0.0, help="--headless: make each frame cost this long, as a vsync-blocked "
                   "present does (e.g. 16.7 for a 60 Hz display), to test the pacing")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--rewind", type=float, default=2.0, help="seconds a rewind goes back")
    p.add_argument("--countdown", type=float, default=1.0, help="seconds frozen after a rewind before the flight goes on")
    p.add_argument("--keep-discards", action="store_true", help="write discarded flights to <out>/_discarded/ instead of dropping them")
    a = p.parse_args()
    torch.set_num_threads(1)          # the physics is many tiny ops: one thread is fastest and leaves the cores to the drawing process
    if a.headless and not (a.pilot or a.script):
        sys.exit("--headless needs --pilot or --script")


    # ------------------------------------------------------------------ courses
    def course_list():
        if a.course in ("random", "dive", "dive-practice"):
            return None
        if a.course == "hard24":
            return [os.path.join(ROOT, "media", "courses", "hard24.json")]
        if a.course == "gaps":
            return sorted(glob.glob(os.path.join(ROOT, "media", "courses", "gaps", "*.json")))
        if os.path.isdir(a.course):
            return sorted(glob.glob(os.path.join(a.course, "*.json")))
        return [a.course]


    FILES = course_list()
    DIVES = divecourses.load_set(a.dive_set) if a.course == "dive" else None


    def course_at(k):
        if a.course == "dive-practice":
            c = divecourses.practice(a.dive_spacing)
            c["folder"] = c["name"]
            return c
        if DIVES is not None:
            return divecourses.set_course(DIVES, (a.dive_first + k) % len(DIVES.n_gates), lead=a.dive_lead)
        if FILES is None:
            seed = a.seed + k
            st = Track(1, "cpu", TrackCfg(fixed_gates=a.gates), seed=seed).sample(torch.tensor([a.difficulty]))
            return to_arrays(st, 0, name=f"random{a.gates}_d{a.difficulty:g}_s{seed}")
        path = FILES[k % len(FILES)]
        c = read_file(path)
        c["name"] = c["name"] or os.path.splitext(os.path.basename(path))[0]
        return c


    # ------------------------------------------------------------------ radio profile
    profile = Profile.load(a.profile) if os.path.exists(a.profile) else None
    if profile is None:
        print(f"no radio profile at {a.profile}: using EdgeTX AETR defaults. Run scripts/calibrate_radio.py first.")
        profile = Profile()
    if a.rates:
        profile.rates = Rates(kind=a.rate_type or profile.rates.kind,
                              **{k: tuple(float(x) for x in v.split(",")) for k, v in zip(("roll", "pitch", "yaw"), a.rates)})
    elif a.rate_type:
        profile.rates.kind = a.rate_type
    for w in profile.rates.warnings():
        print("NOTE", w)

    W, H = (int(x) for x in a.res.split("x"))
    WW, WH = int(W * a.scale), int(H * a.scale)
    UI = WW / 1280


    def font(size):
        for f in ("/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/SFNSMono.ttf", "/Library/Fonts/Arial.ttf"):
            if os.path.exists(f):
                return ImageFont.truetype(f, max(8, int(size * UI)))
        return ImageFont.load_default()


    F_HUD, F_MID, F_BIG = font(20), font(24), font(34)


    def text_image(lines, f, pad=10, bg=(10, 14, 20, 150), fg=(240, 243, 247, 255), rest=None):
        """Lines of text on a dark panel; `rest`: another font for every line after the first."""
        lines = [l for l in lines if l is not None] or [""]
        fonts = [f] + [rest or f] * (len(lines) - 1)
        d0 = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        boxes = [d0.textbbox((0, 0), l or " ", font=fo) for l, fo in zip(lines, fonts)]
        hs = [b[3] + 6 for b in boxes]
        img = Image.new("RGBA", (max(b[2] for b in boxes) + 2 * pad, sum(hs) + 2 * pad), bg)
        d = ImageDraw.Draw(img)
        y = pad
        for l, fo, h in zip(lines, fonts, hs):
            d.text((pad, y), l, font=fo, fill=fg)
            y += h
        return img


    MAP = int(260 * UI)


    class Map:
        """Top-down picture of the course; the drone is added when drawing."""

        def __init__(self, c):
            pts = np.concatenate([c["gate_pos"][:, :2], c["start_pos"][None, :2]])
            self.lo = pts.min(0) - 6
            self.k = (MAP - 20) / max(pts.max(0) + 6 - self.lo)
            self.c, self.next, self.img = c, -1, None

        def px(self, x, y):
            return 10 + (x - self.lo[0]) * self.k, MAP - 10 - (y - self.lo[1]) * self.k

        def image(self, nxt):
            if nxt == self.next:
                return self.img, False
            self.next, c = nxt, self.c
            img = Image.new("RGBA", (MAP, MAP), (10, 14, 20, 160))
            d = ImageDraw.Draw(img)
            for cy in c["cylinders"]:
                if not np.isnan(cy).any():
                    x, y = self.px(cy[0], cy[1])
                    r = max(2, cy[2] * self.k)
                    d.ellipse((x - r, y - r, x + r, y + r), fill=(200, 60, 70, 255))
            for b in c["boxes"]:
                if not np.isnan(b).any():
                    cs, sn = math.cos(b[6]), math.sin(b[6])
                    d.polygon([self.px(b[0] + cs * u * b[3] - sn * v * b[4], b[1] + sn * u * b[3] + cs * v * b[4])
                               for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))], fill=(150, 110, 80, 255) if b[2] - b[5] < 0.05 else (120, 120, 150, 255))
            n = len(c["gate_yaw"])
            pitch = np.asarray(c.get("gate_pitch", np.zeros(n)))
            order = sorted(range(n), key=lambda i: (i == nxt, -i))          # the next gate on top (a dive stacks gates)
            for i in order:
                g, yaw = c["gate_pos"][i], c["gate_yaw"][i]
                h = 0.96 * self.k + 2
                dx, dy = -math.sin(yaw) * h, -math.cos(yaw) * h
                x, y = self.px(g[0], g[1])
                col = (255, 214, 64, 255) if i == nxt else (90, 150, 255, 255) if i == n - 1 else (255, 120, 30, 255) if i > nxt else (110, 110, 110, 255)
                if abs(pitch[i]) > math.radians(60):                        # a flat gate seen from above: a square
                    cs, sn = math.cos(yaw), math.sin(yaw)
                    d.polygon([self.px(g[0] + 0.96 * (cs * u - sn * v), g[1] + 0.96 * (sn * u + cs * v)) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
                              outline=col, width=max(2, int(3 * UI)))
                else:
                    d.line((x - dx, y - dy, x + dx, y + dy), fill=col, width=max(2, int(3 * UI)))
            self.img = img
            return img, True


    def stick_boxes(sk):
        """[(box x, y, size, dot x, y)] for the two sticks, mode 2: throttle/yaw left, pitch/roll right."""
        out = []
        for j, (hx, vy) in enumerate(((-sk["yaw"], sk["throttle"]), (sk["roll"], sk["pitch"]))):
            bx, by, bs = WW / 2 + (j - 1) * 110 * UI + 10 * UI, WH - 110 * UI, 90 * UI
            out.append((bx, by, bs, bx + bs / 2 * (1 + float(hx)), by + bs / 2 * (1 - float(vy))))
        return out


    class Headless:
        """Keeps the last frame; a screenshot composes it with the HUD in PIL as the window would show it."""

        def __init__(self):
            self.last = None

        def keys(self):
            return []

        def show(self, img, hud, message, cmap, nxt, drone_xy, sk, show_map):
            self.last = (img.copy(), hud, message, cmap, nxt, drone_xy, sk, show_map)
            if a.present_ms:
                time.sleep(a.present_ms / 1e3)

        def screenshot(self, path):
            img, hud, message, cmap, nxt, drone_xy, sk, show_map = self.last
            out = Image.fromarray(img).resize((WW, WH), Image.BILINEAR).convert("RGBA")
            out.alpha_composite(text_image(hud, F_HUD), (int(8 * UI), int(8 * UI)))
            if message:
                m = text_image(message.split("\n"), F_BIG, rest=F_HUD)
                out.alpha_composite(m, ((WW - m.width) // 2, int(WH * 0.38)))
            d = ImageDraw.Draw(out)
            if show_map:
                mx = int(WW - MAP - 8 * UI)
                out.alpha_composite(cmap.image(nxt)[0], (mx, int(8 * UI)))
                x, y = cmap.px(*drone_xy)
                r = max(3, int(4 * UI))
                d.rectangle((mx + x - r, 8 * UI + y - r, mx + x + r, 8 * UI + y + r), fill=(80, 255, 120))
            if sk:
                for bx, by, bs, cx, cy in stick_boxes(sk):
                    d.rectangle((bx, by, bx + bs, by + bs), outline=(255, 255, 255))
                    d.rectangle((cx - 4 * UI, cy - 4 * UI, cx + 4 * UI, cy + 4 * UI), fill=(255, 214, 64))
            out.convert("RGB").save(path)

        def close(self):
            pass


    class Window:
        """SDL2 window (PySDL2, CC0; SDL2 binaries from pysdl2-dll, zlib licence). No vsync, for the lowest latency."""

        def __init__(self):
            import sdl2
            self.s = s = sdl2
            s.SDL_SetHint(s.SDL_HINT_RENDER_SCALE_QUALITY, b"1")
            if s.SDL_InitSubSystem(s.SDL_INIT_VIDEO | s.SDL_INIT_EVENTS) != 0:
                sys.exit(f"SDL video init failed: {s.SDL_GetError().decode()}")
            self.win = s.SDL_CreateWindow(b"dronerl fly", s.SDL_WINDOWPOS_CENTERED, s.SDL_WINDOWPOS_CENTERED, WW, WH, s.SDL_WINDOW_SHOWN)
            self.ren = s.SDL_CreateRenderer(self.win, -1, s.SDL_RENDERER_ACCELERATED)
            s.SDL_RenderSetLogicalSize(self.ren, WW, WH)
            s.SDL_SetRenderDrawBlendMode(self.ren, s.SDL_BLENDMODE_BLEND)
            self.fpv = s.SDL_CreateTexture(self.ren, s.SDL_PIXELFORMAT_RGB24, s.SDL_TEXTUREACCESS_STREAMING, W, H)
            self.cache = {}
            self.ev = s.SDL_Event()
            self.names = {s.SDLK_ESCAPE: "quit", s.SDLK_q: "quit", s.SDLK_SPACE: "pause", s.SDLK_p: "pause", s.SDLK_r: "restart",
                          s.SDLK_n: "next", s.SDLK_b: "prev", s.SDLK_1: "speed1", s.SDLK_2: "speed2", s.SDLK_3: "speed3",
                          s.SDLK_m: "map", s.SDLK_h: "help", s.SDLK_RETURN: "keep", s.SDLK_KP_ENTER: "keep", s.SDLK_s: "keep",
                          s.SDLK_BACKSPACE: "discard", s.SDLK_d: "discard", s.SDLK_z: "rewind", s.SDLK_LEFT: "rewind"}

        def keys(self):
            s, out = self.s, []
            while s.SDL_PollEvent(ctypes.byref(self.ev)):
                if self.ev.type == s.SDL_QUIT:
                    out.append("quit")
                elif self.ev.type == s.SDL_KEYDOWN and self.ev.key.keysym.sym in self.names:
                    out.append(self.names[self.ev.key.keysym.sym])
            return out

        def texture(self, slot, key, make):
            """Texture from a PIL RGBA image, rebuilt only when key changes."""
            s = self.s
            old = self.cache.get(slot)
            if old and old[0] == key:
                return old[1:]
            if old:
                s.SDL_DestroyTexture(old[1])
            img = make()
            arr = np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
            tex = s.SDL_CreateTexture(self.ren, s.SDL_PIXELFORMAT_RGBA32, s.SDL_TEXTUREACCESS_STATIC, arr.shape[1], arr.shape[0])
            s.SDL_UpdateTexture(tex, None, arr.ctypes.data_as(ctypes.c_void_p), arr.shape[1] * 4)
            s.SDL_SetTextureBlendMode(tex, s.SDL_BLENDMODE_BLEND)
            self.cache[slot] = (key, tex, arr.shape[1], arr.shape[0])
            return tex, arr.shape[1], arr.shape[0]

        def blit(self, tex, x, y, w, h):
            self.s.SDL_RenderCopy(self.ren, tex, None, self.s.SDL_Rect(int(x), int(y), int(w), int(h)))

        def show(self, img, hud, message, cmap, nxt, drone_xy, sk, show_map):
            s = self.s
            s.SDL_UpdateTexture(self.fpv, None, img.ctypes.data_as(ctypes.c_void_p), W * 3)
            s.SDL_RenderClear(self.ren)
            self.blit(self.fpv, 0, 0, WW, WH)
            t = self.texture("hud", tuple(hud), lambda: text_image(hud, F_HUD))
            self.blit(t[0], 8 * UI, 8 * UI, t[1], t[2])
            if message:
                t = self.texture("msg", message, lambda: text_image(message.split("\n"), F_BIG, rest=F_HUD))
                self.blit(t[0], (WW - t[1]) / 2, WH * 0.38, t[1], t[2])
            if show_map:
                mx = WW - MAP - 8 * UI
                t = self.texture("map", (id(cmap), nxt), lambda: cmap.image(nxt)[0])
                self.blit(t[0], mx, 8 * UI, MAP, MAP)
                x, y = cmap.px(*drone_xy)
                r = max(3, int(4 * UI))
                s.SDL_SetRenderDrawColor(self.ren, 80, 255, 120, 255)
                s.SDL_RenderFillRect(self.ren, s.SDL_Rect(int(mx + x - r), int(8 * UI + y - r), 2 * r, 2 * r))
            if sk:
                for bx, by, bs, cx, cy in stick_boxes(sk):
                    s.SDL_SetRenderDrawColor(self.ren, 255, 255, 255, 120)
                    s.SDL_RenderDrawRect(self.ren, s.SDL_Rect(int(bx), int(by), int(bs), int(bs)))
                    s.SDL_SetRenderDrawColor(self.ren, 255, 214, 64, 255)
                    s.SDL_RenderFillRect(self.ren, s.SDL_Rect(int(cx - 4 * UI), int(cy - 4 * UI), int(8 * UI), int(8 * UI)))
            s.SDL_RenderPresent(self.ren)

        def screenshot(self, path):
            s, ow, oh = self.s, ctypes.c_int(), ctypes.c_int()
            s.SDL_GetRendererOutputSize(self.ren, ctypes.byref(ow), ctypes.byref(oh))
            if ow.value <= 0 or oh.value <= 0:         # some drivers (dummy) report no size
                ow.value, oh.value = WW, WH
            buf = np.zeros((oh.value, ow.value, 3), dtype=np.uint8)
            s.SDL_RenderReadPixels(self.ren, None, s.SDL_PIXELFORMAT_RGB24, buf.ctypes.data_as(ctypes.c_void_p), ow.value * 3)
            Image.fromarray(buf).save(path)

        def close(self):
            self.s.SDL_DestroyWindow(self.win)
            self.s.SDL_Quit()


    # ------------------------------------------------------------------ set-up
    pilot_policy = None
    if a.pilot == "dive":
        pilot_policy = divecourses.ScriptedDive()
    elif a.pilot:
        from dronerl.policies import load_policy
        pilot_policy = load_policy(a.pilot, "cpu")
    screen = Headless() if a.headless else Window()
    fpv = FPVProcess(W, H, a.fov, a.uptilt, a.device, a.threads)
    course_idx, speed = 0, 1.0


    def start(k):
        c = course_at(k)
        lv = LiveFlight(c, profile, randomize=a.randomize, seed=1000 + k, source="policy" if (a.pilot or a.script) else "human",   # only a real radio makes "human" flights
                        rewind_s=a.rewind, countdown_s=a.countdown,
                        info=dict(fov=a.fov, uptilt=a.uptilt, input="pilot " + os.path.basename(a.pilot) if a.pilot else "script " + os.path.basename(a.script) if a.script else "radio"))
        print(f"course {c['name']}: {len(c['gate_yaw'])} gates. Preparing the picture...", flush=True)
        t0 = time.perf_counter()
        fpv.set_course(c)
        print(f"ready ({time.perf_counter() - t0:.1f} s)", flush=True)
        return c, lv, Map(c)


    course, live, cmap = start(course_idx)
    if a.pilot:
        joy = PolicyPilot(live, pilot_policy)
    elif a.script:
        joy = ScriptedJoystick(np.load(a.script))
    else:
        try:
            joy = Joystick(a.joystick)
            print(f"radio: {joy.name}, {joy.num_axes} axes")
        except RuntimeError as e:
            fpv.close()
            sys.exit(str(e))

    paused, show_map, show_help, running = False, True, False, True
    dt = live.env.cfg.dt
    fps, frames, fps_t = 0.0, 0, time.perf_counter()
    lat, step_ms, draw_ms, ticks, late, jitter = [], [], [], 0, 0, []
    saved_msg, saved_t, pauses, raw = "", 0.0, 0, np.zeros(8, dtype=np.float32)
    pending = None            # (tick read time) of the state being drawn


    def settle(choice=None):
        """Deals with the ended flight: writes it if kept (or to _discarded/ with --keep-discards), then restarts the course.
        Nothing is written before the choice, and each file appears whole (written to .tmp, then renamed)."""
        nonlocal saved_msg, saved_t
        if live.phase in (FLYING, REWOUND):
            live._end("stopped")
        f = live.flight() if live.phase == ENDED else None
        choice = choice or live.pending or live.default_choice()
        if f is not None and not a.no_save and len(f) >= 20 and (choice == "keep" or a.keep_discards):
            f.info.update(time_scale=speed, pauses=pauses)
            sub = os.path.join(course["folder"], course["name"]) if course.get("folder") not in (None, course["name"]) else course["name"] or "course"
            folder = os.path.join(a.out, sub) if choice == "keep" else os.path.join(a.out, "_discarded", sub)
            path = os.path.join(folder, time.strftime("%Y%m%d-%H%M%S") + f"_{f.outcome.lower()}.npz")
            try:
                save_flight(path, f)
                where = os.path.relpath(path, ROOT) if path.startswith(ROOT) else path
                saved_msg = f"KEPT: {where}" if choice == "keep" else f"discarded (copy in {where})"
            except Exception as e:                  # a failed save must not end the session
                saved_msg = f"NOT saved: {e}"
        elif f is not None:
            saved_msg = "discarded" if choice != "keep" else "too short, not saved"
        if f is not None:
            print(saved_msg, f"({f.outcome}, {len(f) / 100:.2f} s, gates {f.gates}/{f.n_gates}, rewinds {len(live.rewinds)}, speed x{speed:g})", flush=True)
            saved_t = time.perf_counter()
        live.restart()


    def change_course(step):
        nonlocal course, live, cmap, course_idx, joy
        settle()
        course_idx += step
        if fpv.busy:
            fpv.wait()
        course, live, cmap = start(course_idx)
        if a.pilot:
            joy = PolicyPilot(live, pilot_policy)


    t_begin = time.perf_counter()
    pacer = Pacer(dt, t_begin)
    shots = sorted(a.screenshot_at)
    while running:
        for k in screen.keys():
            if k == "quit":
                running = False
            elif k == "pause":
                paused = not paused
                pauses += paused and live.phase == FLYING
            elif k == "restart":
                settle()
            elif k in ("keep", "discard", "rewind"):
                live.decide(k)
            elif k in ("next", "prev"):
                change_course(1 if k == "next" else -1)
                pacer.hold(time.perf_counter())
            elif k.startswith("speed") and live.phase != FLYING:          # one speed per flight, so the file can say which
                speed = {"speed1": 1.0, "speed2": 0.5, "speed3": 0.25}[k]
            elif k == "map":
                show_map = not show_map
            elif k == "help":
                show_help = not show_help
        now = time.perf_counter()
        if a.seconds and now - t_begin > a.seconds:
            break
        if paused:
            pacer.hold(now)
        elif (n_due := pacer.due(now, speed)):
            # Physics is locked to the wall clock: every 10 ms step that is due runs now (one radio sample each), however long the
            # last frame took to present. More than 10 steps behind (a stall: saving a file, a new course) the backlog is dropped,
            # not run fast (live.Pacer; the radio branch's fix for the owner's "everything speeds up").
            for batch in range(1, n_due + 1):
                jitter.append((time.perf_counter() - (pacer.next - (n_due - batch + 1) * dt / speed)) * 1e3)
                raw = joy.read()
                t_in = time.perf_counter()
                live.tick(raw, t_in)
                step_ms.append((time.perf_counter() - t_in) * 1e3)
                ticks += 1
                if live.phase == ENDED and live.pending:
                    break
            if not fpv.busy:                         # the drawing process is free: give it the newest state
                s = live.env.sim
                fpv.request(s.pos[0].numpy(), s.quat[0].numpy(), t_in)
        elif paused and not fpv.busy:
            s = live.env.sim
            fpv.request(s.pos[0].numpy(), s.quat[0].numpy(), None)
        if live.phase == ENDED and live.pending:
            settle(live.pending)
        done = fpv.ready()
        if done is not None:
            tag, secs = done
            draw_ms.append(secs * 1e3)
            s = live.env.sim
            v = float(s.vel[0].norm())
            hud = [f"{live.gates}/{live.n_gates} gates   {live.flight_time:6.2f} s",
                   f"{v:5.1f} m/s {v * 3.6:4.0f} km/h  alt {float(s.pos[0, 2]):4.1f} m",
                   f"{course['name'][:32]}" + (f"  x{speed:g}" if speed != 1 else "") + (f"  rand {a.randomize:g}" if a.randomize else ""),
                   f"{fps:4.0f} fps  latency {np.mean(lat[-50:]) if lat else 0:4.1f} ms"]
            if show_help:
                hud += ["", "arm (throttle down), throttle up to start", "Z: rewind   R: restart   Space: pause",
                        "after a flight: Enter keep, Backspace discard", "  (or roll stick right / left; disarm = default)",
                        "N/B: next/prev course  1/2/3: speed", "M: map  H: help  Esc: quit"]
            lines = live.status_lines()
            message = "PAUSED" if paused else "\n".join(lines) if lines else live.message
            if saved_msg and live.phase in (READY, ARMED) and now - saved_t < 4:
                message = saved_msg + "\n" + message
            screen.show(fpv.image, hud, message, cmap, live.gates, (float(s.pos[0, 0]), float(s.pos[0, 1])),
                        profile.sticks(raw), show_map)
            while a.screenshot and shots and live.phase in (FLYING, ENDED) and live.flight_time >= shots[0]:
                shot = a.screenshot[:-4] if a.screenshot.endswith(".png") else a.screenshot
                shot = f"{shot}_{shots.pop(0):g}s.png"
                screen.screenshot(shot)
                print(f"screenshot {shot} at {live.flight_time:.2f} s: pos {np.round(s.pos[0].numpy(), 2).tolist()}, "
                      f"gates {live.gates}/{live.n_gates}", flush=True)
            if tag is not None:
                lat.append((time.perf_counter() - tag) * 1e3)
            frames += 1
            if now - fps_t >= 1.0:
                fps, frames, fps_t = frames / (now - fps_t), 0, now
        if not done and not paused:
            wait = pacer.next - time.perf_counter()
            if wait > 0.002:
                time.sleep(0.001)

    if live.phase in (FLYING, REWOUND, ENDED):
        settle()
    if a.screenshot and not a.screenshot_at and screen is not None and (a.headless is False or screen.last is not None):
        screen.screenshot(a.screenshot)
        print("screenshot", a.screenshot)
    run = time.perf_counter() - t_begin
    if lat:
        L, J = np.array(lat[5:] or lat), np.array(jitter)
        print(f"{ticks} physics steps in {run:.1f} s ({ticks / run:.1f}/s at speed {speed:g}), {pacer.dropped} backlogs dropped, step lateness p99 "
              f"{np.percentile(J, 99):.2f} ms; step {np.mean(step_ms):.2f} ms (p99 {np.percentile(step_ms, 99):.2f}); "
              f"{len(draw_ms)} frames ({len(draw_ms) / run:.0f} fps), drawing {np.mean(draw_ms):.2f} ms; "
              f"radio sample to frame {'ready' if a.headless else 'presented'}: mean {L.mean():.1f} ms, p95 {np.percentile(L, 95):.1f} ms, max {L.max():.1f} ms")
    joy.close()
    fpv.close()
    screen.close()


if __name__ == "__main__":      # the drawing process imports this file again
    main()
