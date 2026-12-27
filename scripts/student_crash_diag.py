"""Where camera students hit gate frames: on the level no-pole gap courses (dronerl.gaps, 8 variants, no obstacles) and on a test set,
per HIT_GATE crash the impact point in the gate's frame (lateral y, height z relative to the opening centre, which bar), the speed and
the angle of approach; plus the same speeds for a teacher on the same courses.
python scripts/student_crash_diag.py STUDENT.pt [--teacher T.pt] [--set level|split|everything2 ...] [--episodes 1024] [--seed 11]"""
import argparse, json, os, platform, sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
from dronerl.course import Reason
from dronerl.evaluate import evaluate
from dronerl.gaps import gap_course
from dronerl.track import TrackCfg, TrackState
import elem_eval

p = argparse.ArgumentParser()
p.add_argument("student")
p.add_argument("--teacher", default=None)
p.add_argument("--set", default="level")
p.add_argument("--episodes", type=int, default=1024)
p.add_argument("--seed", type=int, default=11)
p.add_argument("--device", default="mps")
p.add_argument("--out", default="results/student_el/crash_diag.jsonl")
a = p.parse_args()


def course():
    if a.set == "level":
        built = [gap_course(None, v) for v in range(8)]
        return TrackState(**{k: torch.cat([getattr(s, k) for s, _ in built]) for k in vars(built[0][0])})
    return elem_eval.load(a.set)


def fly(ck):
    pol, numbers = elem_eval.load_any(ck, a.device)
    st = course()
    E = a.episodes if a.set == "level" else len(st.n_gates)
    r, tr, env, ok, lap = evaluate(pol, E, 1.0, a.device, a.seed, course_cfg=TrackCfg(layout=st, numbers=numbers), record=True)
    return r, tr, env, ok, lap


def analyse(tag, r, tr, env, ok, lap):
    pos, live = tr["pos"].cpu(), tr["live"].cpu()
    T, N = live.shape
    end = live.sum(0).clamp(min=1) - 1
    n = torch.arange(N)
    reason = tr["reason"].cpu()
    st = env.course.state
    gp = tr["gates"].cpu().long()                                   # gates passed by the end
    p_end = pos[end, n]                                             # last recorded position
    p_prev = pos[(end - 5).clamp(min=0), n]
    v = (p_end - p_prev) / (5 * env.cfg.dt)
    speed = v.norm(dim=-1)
    sp_all = (pos[1:] - pos[:-1]).norm(dim=-1) / env.cfg.dt          # (T-1,N)
    mean_speed = (sp_all * live[1:]).sum(0) / live[1:].sum(0).clamp(min=1)
    out = dict(tag=tag, set=a.set, seed=a.seed, machine=platform.node(), episodes=N, success=float(ok.float().mean()),
               mean_speed_all=round(float(mean_speed.mean()), 2),
               fail_reasons={Reason(int(q)).name: int(c) for q, c in zip(*torch.unique(reason[~ok.cpu()], return_counts=True))})
    hg = (reason == int(Reason.HIT_GATE)) & ~ok.cpu()
    if hg.any():
        # the gate hit: the nearest gate (by centre) to the crash point among the next gate and the one before it
        G = st.gate_pos.shape[1]
        cand = torch.stack([gp.clamp(max=G - 1), (gp - 1).clamp(min=0)], 1)          # (N,2)
        gpos = st.gate_pos.cpu()[n[:, None], cand]                                  # (N,2,3)
        d = (gpos - p_end[:, None]).norm(dim=-1)
        j = cand[n, d.argmin(1)]
        c = st.gate_pos.cpu()[n, j]
        yaw = st.gate_yaw.cpu()[n, j]
        fwd = torch.stack([yaw.cos(), yaw.sin()], 1)
        left = torch.stack([-yaw.sin(), yaw.cos()], 1)
        rel = p_end - c
        lat = (rel[:, :2] * left).sum(1)
        along = (rel[:, :2] * fwd).sum(1)
        up = rel[:, 2]
        H = 0.76
        bar = torch.where(up > H - 0.2, 0, torch.where(up < -H + 0.2, 1, torch.where(lat > 0, 2, 3)))     # top, bottom, left, right
        names = ["top", "bottom", "left", "right"]
        sel = hg
        out["hit_gate"] = dict(n=int(sel.sum()), bar={names[k]: int((bar[sel] == k).sum()) for k in range(4)},
                               speed_median=round(float(speed[sel].median()), 2), lat_abs_median=round(float(lat[sel].abs().median()), 2),
                               up_median=round(float(up[sel].median()), 2), along_median=round(float(along[sel].median()), 2),
                               approach_deg_median=round(float(torch.rad2deg(torch.atan2((v[sel, :2] * left[sel]).sum(1).abs(),
                                                                                            (v[sel, :2] * fwd[sel]).sum(1).abs())).median()), 1),
                               gate_index={int(q): int(cn) for q, cn in zip(*torch.unique(j[sel], return_counts=True))})
    print(json.dumps(out), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(out) + "\n")


analyse(a.student, *fly(a.student))
if a.teacher:
    analyse(a.teacher, *fly(a.teacher))
