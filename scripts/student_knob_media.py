"""Side-by-side clips of a safety-knob camera student at two knob values on the same courses, each side with the student's own
96 px camera frame (27 Dec 2026; adapted from safety_media.py (teacher only) and student_media.py). Never overwrites media.

    python scripts/student_knob_media.py CKPT --out media/safety_knob_student_NAME_DATE --label "s4k last600" [--s 0 1] [--seed 11]

Per setting it flies every course at each knob value with the same seed (the knob has its own random stream, so courses, start states
and disturbances are identical; only the student's knob input differs), picks courses, then re-flies the batch recording the student's
frames for the picked envs only and checks that the picked flights repeat exactly. Picks: "faster" = both succeed with the largest
lap-time gain at the low value; "safe_finishes" = the low value crashes and the high value finishes (the one with the most gates).
Left: low value, right: high value, real time (50 fps); the shorter flight holds its last frame. Writes README.md and clips.jsonl.
"""
import argparse, itertools, json, os, sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
from dronerl.course import CourseCfg, Reason
from dronerl.evaluate import evaluate, flight
from dronerl.gaps import gap_course
from dronerl.student import GateLights, student_policy
from dronerl.track import TrackCfg, TrackState
from dronerl import video
from dronerl.video import ACCENT, DT, MUTED, PANEL, TEXT
import elem_eval

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--out", required=True)
p.add_argument("--label", required=True)
p.add_argument("--s", type=float, nargs=2, default=[0.0, 1.0])
p.add_argument("--seed", type=int, default=11)
p.add_argument("--only", default="", help="comma-separated settings: two_gate,level,long,everything2")
p.add_argument("--ck2", default=None, help="compare mode (28 Dec 2026): left = CKPT at the first --s, right = CK2 at the second "
               "--s; a student without the knob ignores its s. Picks: faster = both succeed, right faster; safe_finishes = left crashes, "
               "right finishes. The layouts of both sides are checked to be identical")
p.add_argument("--names", nargs=2, default=None, help="compare mode: side labels (default: file names)")
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = p.parse_args()
if os.path.exists(a.out) and os.listdir(a.out) and not a.only:
    sys.exit(f"{a.out} exists and is not empty: never overwrite media")
os.makedirs(a.out, exist_ok=True)
FPS, W, H, SC, PW = 50, 960, 540, 3, 312          # per side: replay W x H + student panel PW wide (96 px frame shown 3x)
LEDS = GateLights(p_on=1.0, p_flash=1.0)
LO, HI = a.s


CKS = (a.checkpoint, a.ck2 or a.checkpoint)
NAMES = a.names or ([os.path.basename(os.path.dirname(c)) or c for c in CKS] if a.ck2 else None)


class Rec:
    def __init__(self, s, sel=None, side=None):
        ck = CKS[0 if side is None else side]
        self.pol = student_policy(ck, a.device, safety=s, window=True, near=(10, 4), leds=LEDS)
        assert a.ck2 or self.pol.net.hp.get("knob"), f"{ck} has no safety knob"
        self.env_overrides = dict(getattr(self.pol, "env_overrides", {}))
        self.sel, self.img, self.k = sel, [], []

    def reset(self, env):
        self.pol.reset(env)

    def __call__(self, env, obs):
        act = self.pol(env, obs)
        if self.sel is not None:
            self.img.append(self.pol.s.img[self.sel].cpu())
            self.k.append(self.pol.k_used[self.sel].cpu())
        return act


def fly(s, n, cfg, motion, elem, sel=None, side=None):
    rec = Rec(s, sel, side)
    if motion:
        rec.env_overrides["route_replan"] = 20
    kw = dict(params=getattr(rec.pol, "params", None)) if elem else {}
    res, tr, env, ok, lap = evaluate(rec, n, 1.0, a.device, a.seed, course_cfg=cfg, record=True, **kw)
    return res, tr, env, ok.cpu(), lap.cpu(), tr["live"].sum(0).cpu(), rec


def side(traj, imgs, ks, n_gates, s, name=None):
    """Replay frames of one flight with the student panel; yields frames forever after the end (last frame held)."""
    font, small, big = ImageFont.load_default(16), ImageFont.load_default(14), ImageFont.load_default(20)
    last = None
    for f, frame in enumerate(video._frames(traj, FPS, 1.0, W, H, a.device)):
        t = min(int(f / (FPS * DT) + 1e-3), len(imgs) - 1)
        c = Image.new("RGB", (W + PW, H), PANEL)
        c.paste(Image.fromarray(frame), (0, 0))
        d = ImageDraw.Draw(c)
        x0 = W + 12
        if name:
            d.text((x0, 10), name, fill=ACCENT, font=big)
            d.text((x0, 36), f"safety knob s = {s:g}" if "knob" in name else "", fill=MUTED, font=small)
        else:
            d.text((x0, 10), f"SAFETY KNOB s = {s:g}", fill=ACCENT, font=big)
            d.text((x0, 36), "0 = fastest, 1 = safest", fill=MUTED, font=small)
        d.text((x0, 58), "what the student sees (96 px, 3x)", fill=MUTED, font=small)
        c.paste(Image.fromarray(imgs[t].numpy()).resize((96 * SC, 96 * SC), Image.NEAREST), (x0, 78))
        y = 78 + 96 * SC + 12
        d.text((x0, y), f"gate counter: {int(ks[t])} of {n_gates}", fill=TEXT, font=font)
        for line in ("Inputs: camera, IMU,", "last action, knob s.", "No map or positions.", "Real time"):
            y += 22
            d.text((x0, y), line, fill=ACCENT if line == "Real time" else TEXT, font=small)
        last = np.asarray(c)
        yield last
    while True:
        yield last


rows, made = [], []


def setting(stem, title, n, cfg, motion=False, elem=False, kinds=("faster", "safe_finishes")):
    rl, tl, el, okl, lapl, endl, _ = fly(LO, n, cfg, motion, elem, side=0)
    rh, th, eh, okh, laph, endh, _ = fly(HI, n, cfg, motion, elem, side=1)
    if a.ck2:
        same = torch.equal(el.course.state.gate_pos.cpu(), eh.course.state.gate_pos.cpu())
        print("layouts identical on both sides:", same, flush=True)
        assert same, "compare mode needs identical layouts"
    sp = lambda r: f"{r['s_per_gate']:.3f} s/gate" if r.get("s_per_gate") else f"avg lap {r.get('avg_lap_s') or float('nan'):.2f} s"
    lab = (lambda k: NAMES[k]) if a.ck2 else (lambda k: f"s={(LO, HI)[k]:g}")
    summ = (f"{lab(0)}: success {100 * rl['success_rate']:.1f} %, {sp(rl)}; "
            f"{lab(1)}: success {100 * rh['success_rate']:.1f} %, {sp(rh)} ({n} flights)")
    print(stem, summ, flush=True)
    picks = []
    both = torch.where(okl & okh)[0]
    if "faster" in kinds and len(both):
        gain = (lapl[both] - laph[both]) if a.ck2 else (laph[both] - lapl[both])     # compare mode: the right side faster
        picks.append(("faster", int(both[gain.argmax()])))
    saved = torch.where(~okl & okh)[0]
    if "safe_finishes" in kinds and len(saved):
        g = el.goal.cpu()[saved]
        picks.append(("safe_finishes", int(saved[g.argmax()])))
    rows.append((title, summ))
    if not picks:
        print("SKIPPED", stem, flush=True)
        return
    sel = torch.tensor([i for _, i in picks], device=a.device)
    passes = [fly(s, n, cfg, motion, elem, sel, side=k) for k, s in enumerate((LO, HI))]
    for j, (why, i) in enumerate(picks):
        sides, res = [], []
        for (r0, ok0, lap0, end0, tr0), (r, tr, env, ok, lap, end, rec), s in zip(((rl, okl, lapl, endl, tl), (rh, okh, laph, endh, th)),
                                                                                  passes, (LO, HI)):
            if bool(ok[i]) != bool(ok0[i]) or int(end[i]) != int(end0[i]):
                print("WARNING: pass 2 differs", stem, why, i, s, flush=True)
            ng = int(env.goal[i])
            top = float(tr["vel"][:, i].norm(dim=-1)[tr["live"][:, i]].max())
            out = f"success, lap {float(lap[i]):.2f} s" if bool(ok[i]) else \
                f"crash ({Reason(int(tr['reason'][i])).name}) after {int(end[i]) * DT:.2f} s, {int(tr['gates'][i])} of {ng} gates"
            nm = NAMES[len(sides)] if a.ck2 else None
            traj = flight(tr, env, i, f"{nm}: {out}" if nm else f"{a.label}, safety {s:g}: {out}")
            traj["leds"] = True
            T = traj["pos"].shape[0]
            sides.append(side(traj, [x[j] for x in rec.img[:T]], [x[j] for x in rec.k[:T]], ng, s, nm))
            res.append(dict(s=s, result=out, top=round(top, 1), steps=T))
        nf = max(int((r["steps"] - 1) * DT * FPS) + 1 for r in res) + FPS // 2
        name = f"{stem}_{why}_{NAMES[0]}_vs_{NAMES[1]}.mp4".replace(" ", "_") if a.ck2 else f"{stem}_{why}_s{LO:g}_vs_s{HI:g}.mp4"
        path = os.path.join(a.out, name)
        if os.path.exists(path):
            print("exists, kept", path, flush=True)
            continue
        video._encode((np.concatenate([next(sides[0]), next(sides[1])], 1) for _ in range(nf)), path, FPS, (2 * (W + PW), H), crf=20)
        print("wrote", path, flush=True)
        made.append(dict(file=name, setting=title, course=i, gates=int(passes[0][2].goal[i]), why=why, lo=res[0], hi=res[1],
                         ckpt=a.checkpoint, seed=a.seed))


def level_cfg():
    built = [gap_course(None, v) for v in range(8)]
    st = TrackState(**{k: torch.cat([getattr(s, k) for s, _ in built]) for k in vars(built[0][0])})
    return TrackCfg(layout=st, numbers=True)


def elem_cfg(kind, first):
    st = elem_eval.load(kind)
    st = type(st)(**{k: v[:first] for k, v in vars(st).items()})
    return TrackCfg(layout=st, numbers=True), bool(elem_eval.tags(st)["any_motion"].any()), len(st.n_gates)


jobs = {
    "two_gate": lambda: setting("two_gate", "two-gate", 256, CourseCfg(numbers=True), kinds=("faster",)),
    "level": lambda: setting("level", "level course (no poles)", 256, level_cfg(), kinds=("faster",)),
    "long": lambda: setting("long", "generator-2 long course (3-12 gates)", 512,
                            TrackCfg(gen=1, old_share=0.5, leg_cyl=5, leg_box=2, gap_share=0.15, numbers=True)),
    "everything2": lambda: (lambda cfg, mo, n: setting("everything2", "elements course (everything2 set)", n, cfg, mo, True,
                                                       kinds=("safe_finishes",)))(*elem_cfg("everything2", 512)),
}
for k, fn in jobs.items():
    if not a.only or k in a.only.split(","):
        fn()
with open(os.path.join(a.out, "clips.jsonl"), "a") as fh:
    for m in made:
        fh.write(json.dumps(m) + "\n")
with open(os.path.join(a.out, "README.md"), "a") as fh:
    fh.write(f"# {a.label}: safety knob s = {LO:g} (left) vs s = {HI:g} (right), camera student\n\n"
             f"Checkpoint `{a.checkpoint}`, seed {a.seed}. Same courses, start states and disturbances on both sides; only the student's "
             "knob input differs. Each side shows the replay and the student's own 96 px camera frame. Real time.\n\n"
             "Whole batch per setting:\n\n" + "".join(f"- {t}: {s}\n" for t, s in rows) +
             "\n| clip | setting | why | left | right |\n|---|---|---|---|---|\n")
    for m in made:
        fh.write(f"| [{m['file']}]({m['file']}) | {m['setting']}, {m['gates']} gates | {m['why']} | {m['lo']['result']}, top "
                 f"{m['lo']['top']} m/s | {m['hi']['result']}, top {m['hi']['top']} m/s |\n")
