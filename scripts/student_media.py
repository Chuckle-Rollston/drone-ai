"""Videos of a camera student (MemStudent/CountStudent) with what it actually sees: the standard replay (chase view, FPV,
top view, HUD, sticks) plus a side panel with the student's own 96 px camera frame (Sensors: numbered orange gates, LED strips,
appearance randomisation, one frame late, 50 Hz), enlarged 4x with no smoothing, and its own gate counter.
python scripts/student_media.py runs/s2i/remote/best.pt --out media/student_s2i

Pass 1 flies a batch and picks episodes; pass 2 re-flies the same batch (same seeds) recording the student's frames for the
picked episodes only, and checks that each picked flight repeats exactly (same outcome, same lap / end step). Real time
(50 fps = one camera frame per video frame) unless --slowmo > 1, which is then in the file name (SLOWMO). LEDs: lit, next gate
flashing, in every clip (GateLights p_on=1, p_flash=1). Never overwrites: refuses a non-empty folder."""
import argparse, json, os, sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import CourseCfg, Reason
from dronerl.evaluate import evaluate, flight
from dronerl.gaps import classify, gap_course
from dronerl.student import GateLights, student_policy
from dronerl.track import TrackCfg, TrackState
from dronerl import video
from dronerl.video import ACCENT, DT, HOLD, MUTED, PANEL, TEXT

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--out", required=True)
p.add_argument("--device", default="mps")
p.add_argument("--slowmo", type=float, default=1.0)
p.add_argument("--only", default="")
p.add_argument("--label", default="s2i (96 px student)", help="name shown in each clip's title")
p.add_argument("--safety", type=float, default=None, help="knob students fly at this fixed s (default: drawn per episode)")
p.add_argument("--note", default="", help="extra line(s) for the student panel, separated by |")
a = p.parse_args()
if os.path.exists(a.out) and os.listdir(a.out) and not a.only:
    sys.exit(f"{a.out} exists and is not empty: never overwrite media")
os.makedirs(a.out, exist_ok=True)
FPS, SCALE, PW = 50, 4, 416
LEDS = GateLights(p_on=1.0, p_flash=1.0)
ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
IT = ck.get("it")


class Rec:
    """Wraps the student policy; records the frame it used (and its gate counter) at every step for the selected envs."""

    def __init__(self, ck_path, sel=None):
        self.pol = student_policy(ck_path, a.device, safety=a.safety, window=True, near=(10, 4), leds=LEDS)
        self.env_overrides = getattr(self.pol, "env_overrides", {})
        self.sel, self.img, self.k = sel, [], []

    def reset(self, env):
        self.pol.reset(env)

    def __call__(self, env, obs):
        act = self.pol(env, obs)
        if self.sel is not None:
            self.img.append(self.pol.s.img[self.sel].cpu())
            self.k.append(self.pol.k_used[self.sel].cpu())
        return act


def fly(name, n, seed, course_cfg, sel=None):
    rec = Rec(a.checkpoint, sel)
    res, tr, env, ok, lap = evaluate(rec, n, 1.0, a.device, seed, course_cfg=course_cfg, record=True)
    end = tr["live"].sum(0)
    return res, tr, env, ok, lap, end, rec


def panel_frames(traj, imgs, ks, n_gates):
    """The standard replay frames with the student panel on the right."""
    T = traj["pos"].shape[0]
    font = ImageFont.load_default(17)
    small = ImageFont.load_default(15)
    big = ImageFont.load_default(21)
    n = max(1, int((T - 1) * DT * FPS * a.slowmo) + 1)
    s = (torch.arange(n) / (FPS * a.slowmo * DT)).clamp(max=T - 1)
    f = 0
    last = None
    for frame in video._frames(traj, FPS, a.slowmo, 1280, 720, a.device):
        t = int(s[min(f, n - 1)] + 1e-3)
        t = min(t, len(imgs) - 1)
        canvas = Image.new("RGB", (1280 + PW, 720), PANEL)
        canvas.paste(Image.fromarray(frame), (0, 0))
        dr = ImageDraw.Draw(canvas)
        x0 = 1280 + 16
        dr.text((x0, 14), "WHAT THE STUDENT SEES", fill=ACCENT, font=big)
        dr.text((x0, 42), "its 96 x 96 px camera, shown 4x, 50 Hz", fill=MUTED, font=small)
        im = Image.fromarray(imgs[t].numpy()).resize((96 * SCALE, 96 * SCALE), Image.NEAREST)
        canvas.paste(im, (x0, 66))
        dr.rectangle([x0 - 2, 64, x0 + 96 * SCALE + 1, 66 + 96 * SCALE + 1], outline=(62, 70, 82), width=2)
        y = 66 + 96 * SCALE + 16
        dr.text((x0, y), f"Student's own gate counter: {int(ks[t])} of {n_gates} passed", fill=TEXT, font=font)
        y += 34
        for line in ("The policy flies from ONLY:", "  - this camera image (and still frames", "    from 2, 3, 4, 5 and 10 s ago)",
                     "  - the IMU (gyro + accelerometer)", "  - its own last action",
                     "No position, map or gate coordinates.", "Chase view, FPV and top view: for you only.",
                     *[x for x in a.note.split("|") if x],
                     "Real time" if a.slowmo == 1 else f"SLOW MOTION {a.slowmo:g}x"):
            dr.text((x0, y), line, fill=ACCENT if line.startswith(("Real", "SLOW")) else MUTED if line.startswith(("Chase", "No ")) else TEXT,
                    font=small if a.note else font)
            y += 19 if a.note else 25
        last = np.asarray(canvas)
        f += 1
        yield last


def write(traj, imgs, ks, n_gates, stem):
    name = stem + ("_SLOWMO" if a.slowmo > 1 else "") + ".mp4"
    path = os.path.join(a.out, name)
    video._encode(panel_frames(traj, imgs, ks, n_gates), path, FPS, (1280 + PW, 720), crf=19)
    print("wrote", path, flush=True)
    return name


rows = []


def clip(stem, course_cfg, n, seed, picks, setting, track=None):
    """picks: function(res, tr, env, ok, lap, end) -> list of (env index, label). Writes one video per pick."""
    res, tr, env, ok, lap, end, _ = fly(stem, n, seed, course_cfg)
    chosen = picks(res, tr, env, ok, lap, end)
    chosen = [(i, lab) for i, lab in chosen if i is not None]
    if not chosen:
        print("SKIPPED", stem, "no suitable flight", flush=True)
        rows.append(f"| - | {setting} | {seed} | none found in {n} flights | | |")
        return
    sel = torch.tensor([i for i, _ in chosen], device=a.device)
    _, tr2, env2, ok2, lap2, end2, rec = fly(stem, n, seed, course_cfg, sel)
    rate = f"{100 * res['success_rate']:.1f}% of {n}"
    for j, (i, lab) in enumerate(chosen):
        same = bool(ok[i] == ok2[i]) and int(end[i]) == int(end2[i]) and int(tr["reason"][i]) == int(tr2["reason"][i])
        if not same:
            print("WARNING: pass 2 differs for", stem, i, flush=True)
        n_gates = int(env2.goal[i])
        if ok2[i]:
            outcome, lapt = "success", f"{float(lap2[i]):.2f} s"
        else:
            why = Reason(int(tr2["reason"][i])).name
            outcome, lapt = f"{why} after {int(end2[i]) * DT:.2f} s, {int(tr2['gates'][i])} of {n_gates} gates", "-"
        title = f"{a.label}: {lab}"
        traj = flight(tr2, env2, i, title)
        traj["leds"] = True
        T = traj["pos"].shape[0]
        imgs = [x[j] for x in rec.img[:T]]
        ks = [x[j] for x in rec.k[:T]]
        name = write(traj, imgs, ks, n_gates, f"{stem}_{lab.split(':')[0].replace(' ', '_').lower()}")
        rows.append(f"| [{name}]({name}) | {setting}, {n_gates} gates | {seed} (episode {i}) | {outcome} | {lapt} | "
                    f"{'real time' if a.slowmo == 1 else f'slow motion {a.slowmo:g}x'} | {rate} |")


def best_and_median(res, tr, env, ok, lap, end):
    idx = torch.where(ok)[0]
    if not len(idx):
        return []
    order = idx[lap[idx].argsort()]
    return [(int(order[0]), "best: fastest success"), (int(order[len(order) // 2]), "median: typical success")]


def best_and_crash(res, tr, env, ok, lap, end):
    out = []
    idx = torch.where(ok)[0]
    if len(idx):                                   # the longest course flown to the end (most gates), fastest among those
        g = env.goal.cpu()[idx]
        top = idx[g == g.max()]
        out.append((int(top[lap[top].argsort()][0]), "best: full success on the longest course"))
    cr = torch.where(tr["crashed"])[0]
    if len(cr):
        g = tr["gates"][cr].float()
        order = cr[g.argsort()]
        out.append((int(order[len(order) // 2]), "crash: typical failure"))
    return out


jobs = {
    "two_gate": lambda: clip("two_gate", CourseCfg(numbers=True), 256, 11, best_and_median, "two-gate"),
    "long": lambda: clip("gen2_long", TrackCfg(gen=1, old_share=0.5, leg_cyl=5, leg_box=2, gap_share=0.15, numbers=True), 512, 11,
                         best_and_crash, "generator-2 long course (3-12 gates)"),
}


def gap_job():
    built = [gap_course(2.0, v) for v in range(8)]
    st = TrackState(**{k: torch.cat([getattr(s, k) for s, _ in built]) for k in vars(built[0][0])})
    geos = [g for _, g in built]
    cfg = TrackCfg(layout=st, numbers=True)

    def pick(res, tr, env, ok, lap, end):
        crossed, through, _ = classify(tr["pos"], tr["live"], st, geos, torch.arange(len(ok)) % 8)
        threaded = crossed.any(1) & (through | ~crossed).all(1)        # crossed a pair's line and went between every pair it met
        good = torch.where(ok & threaded)[0]
        if not len(good):
            return []
        order = good[lap[good].argsort()]
        return [(int(order[len(order) // 2]), "success: threads the 2 m gap")]
    clip("gap_2m", cfg, 256, 11, pick, "gap test, 2 m between two poles")


def pairs_job():
    ts = torch.load("results/gate_pairs/testset.pt", weights_only=False)
    N = 512
    st = TrackState(**{k: v[:N] for k, v in ts["state"].items()})
    gen = {k: v for k, v in ts["gen"].items() if k not in ("pair_p", "decoy_p", "ref_path")}
    cfg = TrackCfg(**{**gen, "pair_p": 0.0, "decoy_p": 0.0}, layout=st, layout_ref=ts["ref"][:N], numbers=True)

    def pick(res, tr, env, ok, lap, end):
        idx = torch.where(ok)[0]
        if not len(idx):
            return []
        n_mates = torch.stack([(st.mate[i, :int(st.n_gates[i])] >= 0).sum() for i in idx.tolist()])
        best = idx[n_mates == n_mates.max()]
        order = best[lap[best].argsort()]
        return [(int(order[0]), f"success: picks the flashing gate ({int(n_mates.max())} gates with a look-alike beside them)")]
    clip("gate_pairs", cfg, N, 11, pick, "gate-pair test set (look-alike gates and decoys), cue on")


def loop_job():
    """Three-gate power loop (results/pl3/family.pt): a full success, else a flight that completes the loop and fails later."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from pl3_eval import element
    st = TrackState(**torch.load("results/pl3/family.pt", weights_only=False)["state"])
    cfg = TrackCfg(layout=st, numbers=True)
    _, k, _, _ = element(st)

    def pick(res, tr, env, ok, lap, end):
        done = tr["gates"].long() >= k + 3
        good = torch.where(ok & done)[0]
        if len(good):
            order = good[lap[good].argsort()]
            return [(int(order[len(order) // 2]), "success: full course with the power loop (median time)")]
        good = torch.where(done)[0]
        return [(int(good[0]), "loop completed (fails later)")] if len(good) else []
    clip("power_loop", cfg, len(st.n_gates), 11, pick, "three-gate power loop family test set")


def split_job():
    """Split-S (results/split/split.pt): median-time full success, else a flight that completes the split-S and fails later."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from split_eval import element
    st = TrackState(**torch.load("results/split/split.pt", weights_only=False)["state"])
    cfg = TrackCfg(layout=st, numbers=True)
    _, U, _, _ = element(st)

    def pick(res, tr, env, ok, lap, end):
        done = tr["gates"].long().cpu() >= U + 2
        good = torch.where(ok.cpu() & done)[0]
        if len(good):
            order = good[lap.cpu()[good].argsort()]
            return [(int(order[len(order) // 2]), "success: full course with the split-S (median time)")]
        good = torch.where(done)[0]
        return [(int(good[0]), "split-S completed (fails later)")] if len(good) else []
    clip("split_s", cfg, len(st.n_gates), 11, pick, "split-S test set")


def elem_job(kind, stem, setting, done_fn, what):
    """Elements test sets (scripts/elem_eval.py): median-time full success whose element was completed, else a flight that completes
    the element and fails later, else the flight that got furthest."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import elem_eval
    st = elem_eval.load(kind)
    cfg = TrackCfg(layout=st, numbers=True)

    def pick(res, tr, env, ok, lap, end):
        got = tr["gates"].long().cpu()
        done = done_fn(st, got)
        okc, lapc = ok.cpu(), lap.cpu()
        good = torch.where(okc & done)[0]
        if len(good):
            order = good[lapc[good].argsort()]
            return [(int(order[len(order) // 2]), f"success: full course with {what} (median time)")]
        good = torch.where(done)[0]
        if len(good):
            return [(int(good[0]), f"{what} completed (fails later)")]
        return [(int(got.argmax()), "furthest flight")]
    clip(stem, cfg, len(st.n_gates), 11, pick, setting)


def _ldl_done(st, got):
    from dronerl.track import ldl_first
    J = ldl_first(st)
    return (J >= 0) & (got >= J + 5)


def _mgate_done(st, got):
    sl = (st.gate_mv[..., :3] != 0).any(-1)
    col = torch.arange(sl.shape[1])[None]
    return (sl & (got[:, None] >= col + 1)).any(1)


def _mloop_done(st, got):
    from dronerl.track import element_runs
    x, last, L = element_runs(st)
    return (L >= 2) & (x >= 0) & (got >= last + 1)


def _hairpin_done(st, got):
    from dronerl.track import hairpin_legs
    hp = hairpin_legs(st)
    A = torch.where(hp.any(1), hp.float().argmax(1) - 1, -1)
    return (A >= 0) & (got >= A + 2)


def _hgate_done(st, got):
    from dronerl.track import hgates
    hg = hgates(st)
    col = torch.arange(hg.shape[1])[None]
    return (hg & (got[:, None] >= col + 1)).any(1)


def _moving_done(st, got):
    return torch.ones_like(got, dtype=torch.bool)


jobs["ldl"] = lambda: elem_job("ldl", "loop_de_loop", "loop-de-loop test set (5 gates: vertical, horizontal, vertical, horizontal, "
                               "vertical)", _ldl_done, "the loop-de-loop")
jobs["mgate"] = lambda: elem_job("mgate", "sliding_gates", "sliding-gate test set", _mgate_done, "sliding gates")
jobs["movers"] = lambda: elem_job("movers", "moving_obstacles", "moving obstacles + bobbing blocks test set", _moving_done,
                                  "moving obstacles and bobbing blocks")
jobs["mloop"] = lambda: elem_job("mloop", "multi_loop", "multi-loop test set", _mloop_done, "a multi-gate power loop")
jobs["hairpin"] = lambda: elem_job("hairpin", "hairpin", "180 deg hairpin test set", _hairpin_done, "the hairpin")
jobs["hgate"] = lambda: elem_job("hgate2", "horizontal_gate", "horizontal-gate test set (1-2 flat gates per course)", _hgate_done,
                                 "a horizontal gate")
def hgclimb_job():
    """Climbing horizontal gates (hgate2 set, 28 Dec 2026): the median-time full success that passed a climbing flat gate, and the
    flight that passed the most climbing flat gates among those that fail later (most gates flown as the tie-break)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import elem_eval
    from dronerl.track import hgates
    st = elem_eval.load("hgate2")
    cfg = TrackCfg(layout=st, numbers=True)
    climb = hgates(st) & (st.gate_pitch > 0)
    col = torch.arange(climb.shape[1])[None]

    def pick(res, tr, env, ok, lap, end):
        got = tr["gates"].long().cpu()
        n = (climb & (got[:, None] >= col + 1)).sum(1)
        okc, lapc, out = ok.cpu(), lap.cpu(), []
        good = torch.where(okc & (n > 0))[0]
        if len(good):
            order = good[lapc[good].argsort()]
            out.append((int(order[len(order) // 2]), "success: full course through climbing horizontal gates (median time)"))
        rest = torch.where(~okc & (n > 0))[0]
        if len(rest):
            key = n[rest] * 100 + got[rest]
            out.append((int(rest[key.argmax()]), "climb: climbing horizontal gates passed (fails later)"))
        return out
    clip("horizontal_gate_climb", cfg, len(st.n_gates), 11, pick, "horizontal-gate test set (hgate2), climbing gates")


jobs["hgclimb"] = hgclimb_job
jobs["loop"] = loop_job
jobs["split"] = split_job
jobs["gap"] = gap_job
jobs["pairs"] = pairs_job
for k, fn in jobs.items():
    if a.only and k not in a.only.split(","):
        continue
    fn()
    json.dump(rows, open(os.path.join(a.out, ".rows_" + k + ".json"), "w"))
    rows.clear()
