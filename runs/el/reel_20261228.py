"""Daily reel 28 Dec 2026 (work of 27 Dec): same format as runs/el/reel_20261227.py in worktree student-el (each clip cut, scaled/padded
to 1280x720 at 50 fps, H.264 crf 22, PIL title cards and a caption strip burned into every clip, joined with the concat demuxer).
Refuses to overwrite the output. Off-screen only. Reads clips from the main repo's media/.

    nice -n 15 .venv/bin/python runs/el/reel_20261228.py
"""
import json, os, subprocess, tempfile

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

MAIN = "/Users/charlesrollston/Desktop/Python.nosync/drone-ai"
OUT = os.environ.get("REEL_OUT", MAIN + "/media/daily_reel/reel_20261228.mp4")
FF = imageio_ffmpeg.get_ffmpeg_exe()
W, H, FPS = 1280, 720, 50
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"
assert not os.path.exists(OUT), f"{OUT} exists"
TMP = tempfile.mkdtemp(prefix="reel28_", dir=os.environ.get("REEL_TMP"))


def font(size, bold=False):
    return ImageFont.truetype(FONT, size, index=1 if bold else 0)


def card(lines, path):
    im = Image.new("RGB", (W, H), (14, 18, 28))
    d = ImageDraw.Draw(im)
    hs = [font(s, b).getbbox(t or " ")[3] + s * 0.45 for t, s, b, _ in lines]
    y = (H - sum(hs)) / 2
    for (t, s, b, c), h in zip(lines, hs):
        f = font(s, b)
        d.text(((W - d.textlength(t, font=f)) / 2, y), t, font=f, fill=c)
        y += h
    im.save(path)


def strip(text, path, cx=W / 2, left_min=0):
    im = Image.new("RGBA", (W, 56), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    f = font(26, True)
    tw = d.textlength(text, font=f)
    x0 = max(left_min, cx - tw / 2 - 18)
    d.rounded_rectangle((x0, 6, x0 + tw + 36, 50), 10, fill=(0, 0, 0, 170))
    d.text((x0 + 18, 12), text, font=f, fill=(255, 255, 255, 255))
    im.save(path)


ENC = ["-c:v", "libx264", "-crf", "22", "-preset", "medium", "-pix_fmt", "yuv420p", "-r", str(FPS), "-an"]
segs, listing = [], []


def add_card(lines, sec=2.5):
    p = os.path.join(TMP, f"c{len(segs):02d}.png")
    o = os.path.join(TMP, f"s{len(segs):02d}.mp4")
    card(lines, p)
    subprocess.run([FF, "-loglevel", "error", "-loop", "1", "-framerate", str(FPS), "-t", str(sec), "-i", p, "-vf", "format=yuv420p",
                    *ENC, o], check=True)
    segs.append(o)


def add_clip(path, caption, maxsec=10.0, full=True, note=""):
    """full: a 1280x720 teacher replay (caption over the chase view, right of its label); else a wide side-by-side (letterboxed,
    caption centred in the bottom bar)."""
    assert os.path.exists(path), path
    p = os.path.join(TMP, f"t{len(segs):02d}.png")
    o = os.path.join(TMP, f"s{len(segs):02d}.mp4")
    strip(caption, p, *((440, 130) if full else (W / 2, 0)))
    fc = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1[v];"
          f"[v][1:v]overlay=0:{H - 60}[o]")
    subprocess.run([FF, "-loglevel", "error", "-t", str(maxsec), "-i", path, "-i", p, "-filter_complex", fc, "-map", "[o]", *ENC, o],
                   check=True)
    segs.append(o)
    listing.append((path.replace(MAIN + "/", ""), caption, note))


def clips(folder):
    return [json.loads(l) for l in open(os.path.join(folder, "clips.jsonl")) if l.strip()]


WHITE, GREY, ACC = (255, 255, 255), (170, 180, 195), (120, 200, 255)

# ---- intro
add_card([("Daily reel  28 Dec 2026", 64, True, WHITE), ("work of 27 Dec: the safety knob, horizontal gates, elements", 34, False, GREY),
          ("", 20, False, GREY), ("safety knob: one input, 0 = race (fastest) ... 1 = safest", 28, False, GREY),
          ("teacher = privileged-state pilot (PPO)    student = 96 px camera + IMU (DAgger)", 26, False, GREY)], 4.0)

# ---- 1 safety knob
add_card([("1  The safety knob", 60, True, ACC), ("same course, same start and gusts: only the knob differs", 32, False, GREY),
          ("left s = 0 (race)    right s = 1 (safe)", 30, False, GREY)])
K = MAIN + "/media/safety_knob_sf1c_20261227"
add_card([("Teacher sf1c 600", 48, True, WHITE), ("mixed elements course (256 courses, seed 11)", 30, False, GREY),
          ("s = 0: success 66.0 %, 0.805 s/gate     s = 1: success 68.8 %, 0.862 s/gate", 30, False, GREY)])
for f, c in [("sf1c_everything2_course172_16gates_faster_s0_vs_s1.mp4", "sf1c: 16 gates, race 13.79 s vs safe 15.78 s"),
             ("sf1c_everything2_course134_9gates_median_s0_vs_s1.mp4", "sf1c: median course, 7.27 s vs 7.92 s"),
             ("sf1c_everything2_course6_6gates_safe_finishes_s0_vs_s1.mp4", "sf1c: race setting hits a gate, safe setting finishes")]:
    add_clip(f"{K}/{f}", c, 12, full=False, note="existing knob clip (27 Dec)")
S = MAIN + "/media/safety_knob_student_s4k_20261227"
add_card([("Camera student s4k with the knob", 48, True, WHITE), ("96 px camera + IMU; panel shows what the student sees", 30, False, GREY),
          ("two-gate 43.4 % / 1.52 s (s=0)  vs  48.8 % / 1.59 s (s=1)", 30, False, GREY),
          ("level course 0.664 vs 0.712 s/gate", 30, False, GREY)])
for f, c in [("two_gate_faster_s0_vs_s1.mp4", "s4k two-gate: 1.49 s (s=0) vs 1.61 s (s=1)"),
             ("level_faster_s0_vs_s1.mp4", "s4k level course: 4.37 s vs 4.80 s"),
             ("long_safe_finishes_s0_vs_s1.mp4", "s4k long course: s=0 crashes at gate 4, s=1 finishes 12 gates")]:
    add_clip(f"{S}/{f}", c, 12, full=False, note="existing student knob clip (27 Dec)")

# ---- 2 climbing horizontal gates
C = MAIN + "/media/hgate_climb_sf3h_400_20261228"
add_card([("2  Climbing horizontal gates: sf3h 400", 52, True, ACC), ("new knob-teacher candidate (fine-tuned from sf3b 400)", 30, False, GREY),
          ("climb-only courses at s = 1: 65.1 %  (sf3b 400: 57.4 %)", 32, True, WHITE),
          ("climbing gates passed 88.4 %  (sf3b: 82.3 %)     diving gates: parked", 30, False, GREY)], 3.5)
for n in clips(C):
    f = f"{C}/{n['file']}"
    if n["kind"] == "success":
        add_clip(f, f"sf3h 400: {n['climbs']} climbing gates, {n['result']} (climb-only 65.1 %)", 10, note="new render, M1 Pro, seed 11")
    elif n["kind"] == "base_fails_teacher_passes":
        add_clip(f, "sf3b 400 (left) fails, sf3h 400 (right) passes: same course", 12, full=False, note="new render, M1 Pro, seed 11")
    else:
        add_clip(f, f"sf3h 400: s=0 {n['left']['result']} vs s=1 {n['right']['result']}", 12, full=False, note="new render, M1 Pro, seed 11")

# ---- 3 elements, sf3b 400
E = MAIN + "/media/sf3b_400_elements_20261228"
EV = dict(ldl=("loop-de-loop", "82.3 %"), mloop=("multi-loop", "84.9 %"), hairpin=("hairpins", "78.2 %"), movers=("moving obstacles", "76.9 %"))
add_card([("3  Elements: sf3b 400, the knob teacher", 52, True, ACC), ("flown at s = 1; success on each element set (seeds 11/12)", 30, False, GREY),
          ("loop-de-loop 82.3   multi-loop 84.9   hairpin 78.2   moving obstacles 76.9", 30, True, WHITE)], 3.5)
for n in clips(E):
    name, ev = EV.get(n["set"], ("moving gates", f"{n['set_success_subset'] * 100:.1f} % on 256 courses"))
    add_clip(f"{E}/{n['file']}", f"sf3b 400: {name}, {n['of']} gates (success {ev})", 10, note=f"new render, M1 Pro, seed 31, {n['set']}")

add_card([("State of play", 52, True, WHITE), ("knob teacher sf3b 400; sf3h 400 sent to the student line as a candidate", 28, False, GREY),
          ("sf3h 400: climb-only 65.1 vs 57.4 %, other sets within ~2 points", 28, False, GREY),
          ("moving-obstacle line closed (sf3a-g); dives parked", 28, False, GREY),
          ("camera students now take the knob as an input (s4k)", 28, False, GREY)], 4.5)

lst = os.path.join(TMP, "list.txt")
with open(lst, "w") as fh:
    fh.writelines(f"file '{s}'\n" for s in segs)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
assert not os.path.exists(OUT)
subprocess.run([FF, "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", "-movflags", "+faststart", OUT], check=True)
with open(os.path.join(TMP, "listing.tsv"), "w") as fh:
    fh.writelines(f"{a}\t{b}\t{c}\n" for a, b, c in listing)
print(OUT, len(segs), "segments,", len(listing), "clips; listing:", os.path.join(TMP, "listing.tsv"))
