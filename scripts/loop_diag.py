"""Why do camera students fail the same-gate power loop? (21 Dec diagnostic, no training.)

    python scripts/loop_diag.py --student runs/s2m/best.pt --teacher runs/teachers/sp1e_ckpt_00400.pt --out media/student_loop_diagnostic

On the loop test set (results/loops/loops.pt, seed 11, as loop_eval.py):
1. teacher and student fly every course; the student is recorded step by step: its own gate counter k, the true count, the pass
   detector probability, the read head's top class and probability, and whether the looped gate's centre is inside the camera's
   field of view (100 deg square image, 45 deg uptilt, as in the evaluation).
2. Per flight that reached the loop (passed the looped gate once): what happened after the first pass -- how far past the plane it
   went, how high above the gate centre it climbed, whether it ever turned back (velocity along the gate normal < 0), and the
   failure reason; the same numbers for the teacher's loops.
3. Ablation: the student with the simulator's true counter (counter='true'), to separate counter errors from flying.
4. Media: for one course where the teacher loops and the student fails on the loop, a video of both flights one after the other
   (teacher first, then the student with its own camera frame, counter and read head), and a contact sheet of the student's frames
   around the moment it should turn back. Writes loop_diag.json in --out. Never overwrites: refuses a non-empty folder.
"""
import argparse, json, math, os, sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import Reason
from dronerl.evaluate import evaluate, flight
from dronerl.mathutils import quat_rotate_inv
from dronerl.policies import load_policy
from dronerl.render import fpv_camera_pose
from dronerl.student import HFOV, GateLights, student_policy
from dronerl.track import TrackCfg, TrackState, loop_legs
from dronerl import video
from dronerl.video import ACCENT, DT, MUTED, PANEL, TEXT

p = argparse.ArgumentParser()
p.add_argument("--student", default="runs/s2m/best.pt")
p.add_argument("--teacher", default="runs/teachers/sp1e_ckpt_00400.pt")
p.add_argument("--out", default="media/student_loop_diagnostic")
p.add_argument("--seed", type=int, default=11)
p.add_argument("--device", default="mps")
a = p.parse_args()
if os.path.exists(a.out) and os.listdir(a.out):
    sys.exit(f"{a.out} exists and is not empty: never overwrite media")
os.makedirs(a.out, exist_ok=True)
dev = a.device

st = TrackState(**torch.load("results/loops/loops.pt", weights_only=False)["state"])
N = len(st.n_gates)
J = loop_legs(st).float().argmax(1)                       # gate J is the second visit of gate J - 1
ar = torch.arange(N)
gpos = st.gate_pos[ar, J - 1]                            # (N,3) looped gate centre
yaw = st.gate_yaw[ar, J - 1]
nrm = torch.stack([yaw.cos(), yaw.sin(), torch.zeros_like(yaw)], 1)


class Rec:
    """Student policy plus per-step records (all envs): own counter, true count, pass prob, read class/prob, gate in view."""

    def __init__(self, counter="own", frames_for=None):
        self.pol = student_policy(a.student, dev, window=True, near=(10, 4), leds=GateLights(), counter=counter)
        self.frames_for = frames_for
        self.log = {k: [] for k in ("k", "true", "pass", "read", "readp", "view", "ang")}
        self.img = []
        heads = self.pol.net.heads

        def wrap(h, vec, feat):
            pl, rl = heads(h, vec, feat)
            self._pl = torch.sigmoid(pl)
            return pl, rl
        self.pol.net.heads = wrap

    def reset(self, env):
        self.pol.reset(env)
        self.g = gpos.to(env.device)

    def __call__(self, env, obs):
        act = self.pol(env, obs)
        pr, c = torch.softmax(self.pol.read_logits, -1).max(-1)
        cp, cq = fpv_camera_pose(env.sim.pos, env.sim.quat, self.pol.s.tilt)
        d = quat_rotate_inv(cq, self.g - cp)                         # looped gate centre in the camera frame (x forward)
        half = math.radians(HFOV) / 2
        h_ang = torch.atan2(d[:, 1], d[:, 0]).abs()
        v_ang = torch.atan2(d[:, 2], d[:, 0]).abs()
        view = (d[:, 0] > 0) & (h_ang < half) & (v_ang < half)
        ang = torch.atan2(d[:, 1:].norm(dim=1), d[:, 0])                     # angle off the camera axis
        for k, v in (("k", self.pol.k_used), ("true", env.next_gate), ("pass", self._pl), ("read", c), ("readp", pr),
                     ("view", view), ("ang", ang)):
            self.log[k].append(v.detach().clone())
        if self.frames_for is not None:
            self.img.append(self.pol.s.img[self.frames_for].cpu())
        return act


def after_loop_stats(tr, ok):
    """Per flight: reached (passed the looped gate once), looped (passed it again), and after the first pass: max overshoot along
    the normal, max height above the gate centre, turned back (normal velocity < -1 m/s), steps from first pass to the end."""
    gates = tr["gates_passed"].long().cpu()                            # (T,N) count after each step
    live = tr["live"].cpu()
    T = gates.shape[0]
    got = tr["gates"].long().cpu()
    reached = got >= J
    looped = got >= J + 1
    t1 = torch.where(gates >= J[None], torch.arange(T)[:, None], T).amin(0)          # first step with the first visit done
    t2 = torch.where(gates >= (J + 1)[None], torch.arange(T)[:, None], T).amin(0)
    pos, vel = tr["pos"].cpu(), tr["vel"].cpu()
    rel = pos - gpos[None]
    along = (rel * nrm[None]).sum(-1)
    vn = (vel * nrm[None]).sum(-1)
    t = torch.arange(T)[:, None]
    win = (t >= t1[None]) & (t < t2[None]) & live
    neg = torch.tensor(-1e9)
    over = torch.where(win, along, neg).amax(0)
    high = torch.where(win, rel[..., 2], neg).amax(0)
    back = (torch.where(win, vn, torch.tensor(1e9)) < -1.0).any(0)
    return dict(reached=reached, looped=looped, t1=t1, t2=t2, over=over, high=high, back=back, end=live.sum(0))


def summary(s, ok, reason, mask_name):
    m = s["reached"] & ~s["looped"] & ~ok
    out = {"flights": N, "reached": int(s["reached"].sum()), "looped": int(s["looped"].sum()),
           "loop_rate": round(float(s["looped"].sum() / s["reached"].sum().clamp(min=1)), 4)}
    for name, sel in (("looped", s["looped"]), ("failed_on_loop", m)):
        if sel.any():
            out[name] = {"n": int(sel.sum()), "median_overshoot_m": round(float(s["over"][sel].median()), 2),
                         "median_height_above_gate_m": round(float(s["high"][sel].median()), 2),
                         "share_turned_back": round(float(s["back"][sel].float().mean()), 3),
                         "share_climbed_above_frame_top": round(float((s["high"][sel] > 0.86).float().mean()), 3)}
    rs = reason.cpu()[m]
    out["failed_on_loop_reasons"] = {Reason(int(k)).name: int(v) for k, v in zip(*torch.unique(rs, return_counts=True))}
    return out


cfg = TrackCfg(layout=st, numbers=True)
res = {}

# ---- teacher
tp = load_policy(a.teacher, dev)
r, trT, envT, okT, lapT = evaluate(tp, N, 1.0, dev, a.seed, course_cfg=TrackCfg(layout=st), record=True)
okT = okT.cpu()
sT = after_loop_stats(trT, okT)
res["teacher"] = {"success": r["success_rate"], **summary(sT, okT, trT["reason"], "teacher")}
print("teacher", json.dumps(res["teacher"]), flush=True)

# ---- student, own counter and true counter
runs = {}
for counter in ("own", "true"):
    rec = Rec(counter)
    r, tr, env, ok, lap = evaluate(rec, N, 1.0, dev, a.seed, course_cfg=cfg, record=True)
    ok = ok.cpu()
    s = after_loop_stats(tr, ok)
    out = {"success": r["success_rate"], **summary(s, ok, tr["reason"], counter)}
    L = {k: torch.stack(v).cpu() for k, v in rec.log.items()}            # (T,N)
    T = L["k"].shape[0]
    t = torch.arange(T)[:, None]
    m = s["reached"] & ~s["looped"] & ~ok
    # counter state on the loop leg: from the first pass to the end (failed flights) -- is k right (== J, heading for the 2nd visit)?
    win = (t >= s["t1"][None] + 1) & (t < s["end"][None])
    for name, sel in (("looped", s["looped"]), ("failed_on_loop", m)):
        if not sel.any():
            continue
        w = win & sel[None]
        if name == "looped":
            w = w & (t < s["t2"][None])
        kk = L["k"]
        out.setdefault(name, {}).update({
            "counter_right_on_loop_leg": round(float((kk == J[None])[w].float().mean()), 3),
            "counter_ahead_on_loop_leg": round(float((kk > J[None])[w].float().mean()), 3),
            "counter_behind_on_loop_leg": round(float((kk < J[None])[w].float().mean()), 3),
            "read_says_second_visit": round(float((L["read"] == J[None])[w].float().mean()), 3),
            "read_says_next_gate": round(float((L["read"] == J[None] + 1)[w].float().mean()), 3),
            "gate_in_view_share_of_loop_leg": round(float(L["view"][w].float().mean()), 3),
            "flights_never_seeing_gate_on_loop_leg": round(float((~(L["view"] & w).any(0))[sel].float().mean()), 3),
        })
    res[f"student_{counter}"] = out
    runs[counter] = (r, tr, env, ok, lap, s, L)
    print(f"student {counter}", json.dumps(out), flush=True)

# ---- pick one course: teacher loops and succeeds, student (own counter) reaches the loop and fails on it, the commonest reason
r, tr, env, ok, lap, s, L = runs["own"]
fail = s["reached"] & ~s["looped"] & ~ok
cand = torch.where(fail & sT["looped"] & okT)[0]
if len(cand):
    common = torch.mode(tr["reason"].cpu()[cand]).values
    cand = cand[tr["reason"].cpu()[cand] == common]
    i = int(cand[len(cand) // 2])
    res["picked"] = {"course": i, "loop_gate_visits": [int(J[i]), int(J[i]) + 1], "n_gates": int(st.n_gates[i]),
                     "student_reason": Reason(int(tr["reason"][i])).name, "teacher_lap_s": round(float(lapT[i]), 2)}
    # timeline of the student on that course from 0.2 s before the first pass to the end
    t1, e = int(s["t1"][i]), int(s["end"][i])
    pos, vel = tr["pos"][:, i].cpu(), tr["vel"][:, i].cpu()
    line = []
    for tt in range(max(0, t1 - 20), e, 5):
        rel = pos[tt] - gpos[i]
        line.append({"t_s": round(tt * DT, 2), "since_pass_s": round((tt - t1) * DT, 2), "k": int(L["k"][tt, i]),
                     "true": int(L["true"][tt, i]), "pass_p": round(float(L["pass"][tt, i]), 2), "read": int(L["read"][tt, i]),
                     "read_p": round(float(L["readp"][tt, i]), 2), "gate_in_view": bool(L["view"][tt, i]),
                     "off_axis_deg": round(math.degrees(float(L["ang"][tt, i])), 1),
                     "along_m": round(float((rel * nrm[i]).sum()), 2), "above_m": round(float(rel[2]), 2),
                     "v_normal": round(float((vel[tt] * nrm[i]).sum()), 1)})
    res["picked"]["student_timeline"] = line
    # teacher's turn-back moment on that course (highest point between its two passes), for the contact sheet
    tT1, tT2 = int(sT["t1"][i]), int(sT["t2"][i])
    zT = trT["pos"][tT1:tT2, i, 2].cpu()
    res["picked"]["teacher_apex_since_pass_s"] = round(float(zT.argmax()) * DT, 2)
    res["picked"]["teacher_loop_time_s"] = round((tT2 - tT1) * DT, 2)
    json.dump(res, open(os.path.join(a.out, "loop_diag.json"), "w"), indent=1)

    # ---- media: re-fly the student recording frames for env i (same seed: identical flight; checked)
    rec = Rec("own", frames_for=i)
    r2, tr2, env2, ok2, lap2 = evaluate(rec, N, 1.0, dev, a.seed, course_cfg=cfg, record=True)
    same = int(tr2["reason"][i]) == int(tr["reason"][i]) and int(tr2["live"][:, i].sum()) == int(tr["live"][:, i].sum())
    res["picked"]["refly_identical"] = same
    L2 = {k: torch.stack(v)[:, i].cpu() for k, v in rec.log.items()}
    imgs = rec.img
    font, small, big = ImageFont.load_default(17), ImageFont.load_default(15), ImageFont.load_default(21)
    W, PW = 1280, 416

    def frames(traj, student):
        T = traj["pos"].shape[0]
        n = max(1, int((T - 1) * DT * 50) + 1)
        f = 0
        for fr in video._frames(traj, 50, 1.0, W, 720, dev):
            t = min(int(min(f, n - 1) * 2), T - 1, len(imgs) - 1 if student else T - 1)
            cv = Image.new("RGB", (W + PW, 720), PANEL)
            cv.paste(Image.fromarray(fr), (0, 0))
            dr = ImageDraw.Draw(cv)
            x0 = W + 16
            if student:
                dr.text((x0, 14), "STUDENT: WHAT IT SEES", fill=ACCENT, font=big)
                dr.text((x0, 42), "96 x 96 px camera, shown 4x, 50 Hz", fill=MUTED, font=small)
                im = Image.fromarray(imgs[t].numpy()).resize((384, 384), Image.NEAREST)
                cv.paste(im, (x0, 66))
                y = 466
                k, tru = int(L2["k"][t]), int(L2["true"][t])
                for txt, col in ((f"own gate counter: {k}   (true: {tru})", TEXT if k == tru else ACCENT),
                                 (f"read head: gate {int(L2['read'][t])} next  (p {float(L2['readp'][t]):.2f})", TEXT),
                                 (f"pass detector: {float(L2['pass'][t]):.2f}", TEXT),
                                 (f"looped gate in camera view: {'yes' if bool(L2['view'][t]) else 'NO'}", TEXT),
                                 (f"  {math.degrees(float(L2['ang'][t])):.0f} deg off the camera axis", MUTED),
                                 (f"gates {int(J[i])} and {int(J[i]) + 1} are the same gate (loop)", MUTED),
                                 ("Real time", ACCENT)):
                    dr.text((x0, y), txt, fill=col, font=font)
                    y += 28
            else:
                dr.text((x0, 14), "TEACHER (sp1e)", fill=ACCENT, font=big)
                y = 60
                for txt in ("Privileged state: exact pose,", "velocity, gate corners, obstacles.", "No camera.", "",
                            f"Gates {int(J[i])} and {int(J[i]) + 1} are the same gate:", "through it, up and over the top,",
                            "and through it again.", "", "Next: the student on the same", "course, same seed.", "", "Real time"):
                    dr.text((x0, y), txt, fill=ACCENT if txt == "Real time" else TEXT, font=font)
                    y += 28
            f += 1
            yield np.asarray(cv)

    trajT = flight(trT, envT, i, f"teacher sp1e: power loop, success ({float(lapT[i]):.2f} s)")
    why = Reason(int(tr2["reason"][i])).name
    trajS = flight(tr2, env2, i, f"student s2m: fails on the loop ({why})")
    trajS["leds"] = True

    def both():
        yield from frames(trajT, False)
        yield from frames(trajS, True)
    path = os.path.join(a.out, "loop_teacher_then_student.mp4")
    video._encode(both(), path, 50, (W + PW, 720), crf=19)
    print("wrote", path, flush=True)

    # contact sheet: student frames every 0.1 s from the first pass for 1.2 s, with counter / read / in-view
    t1 = int(s["t1"][i])
    ts = [t for t in range(t1, t1 + 121, 10) if t < len(imgs)]
    cols = 5
    rows_ = (len(ts) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 200, rows_ * 250), PANEL)
    dr = ImageDraw.Draw(sheet)
    for n_, t in enumerate(ts):
        x, y = (n_ % cols) * 200 + 4, (n_ // cols) * 250 + 4
        sheet.paste(Image.fromarray(imgs[t].numpy()).resize((192, 192), Image.NEAREST), (x, y))
        dr.text((x, y + 196), f"+{(t - t1) * DT:.1f} s  k={int(L2['k'][t])} true={int(L2['true'][t])}", fill=TEXT, font=small)
        dr.text((x, y + 214), f"read {int(L2['read'][t])} ({float(L2['readp'][t]):.2f})  "
                f"{'in view' if L2['view'][t] else 'OUT of view'}", fill=MUTED, font=small)
    sheet.save(os.path.join(a.out, "student_frames_after_first_pass.png"))

json.dump(res, open(os.path.join(a.out, "loop_diag.json"), "w"), indent=1)
print("LOOPDIAGDONE", flush=True)
