"""Where a pilot fails at horizontal gates (28 Dec 2026): hgate2 test set (results/elements/hgate2.pt, 512 courses), one flight each.
Per horizontal gate reached (the gate before it was passed): passed or not, the crash reason when the flight ended heading for it,
and whether the gate was in the 96 px student camera's view on the approach (from the previous gate to the pass / crash): the gate
centre and its four corners projected into the camera (FLU camera frame, square image, nominal lens 100 deg, uptilt 45 deg, as the
student is evaluated). No occlusion test (obstacles can still hide a gate that is "in view"). Also where the drone was at the end
of failed approaches, relative to the flat opening: height below / above the gate plane and horizontal offset from the gate centre.

    python scripts/hgate_diag.py CKPT [CKPT ...] [--safety 1] [--seed 11] [--out results/student_el/hgate_diag.jsonl]
Teachers and camera students both work (students as in elem_eval: window, nearest 10/4 obstacles, LEDs, numbered gates)."""
import argparse, json, math, os, platform, sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
from dronerl.course import Reason
from dronerl.evaluate import evaluate
from dronerl.mathutils import quat_rotate_inv
from dronerl.render import fpv_camera_pose
from dronerl.track import TrackCfg, hgates
import elem_eval

HALF = 0.76                                   # half opening (m)


def gate_points(st, j):
    """(N,5,3) centre and four opening corners of gate column j. Gate frame: yaw about z, then pitch; the opening spans the gate's
    lateral axis and its rotated vertical axis (the corner set is symmetric, so the pitch sign convention does not matter)."""
    c = st.gate_pos[:, j]
    y, p = st.gate_yaw[:, j], st.gate_pitch[:, j]
    lat = torch.stack([-torch.sin(y), torch.cos(y), torch.zeros_like(y)], -1)
    up = torch.stack([torch.sin(p) * torch.cos(y), torch.sin(p) * torch.sin(y), torch.cos(p)], -1)
    pts = [c] + [c + HALF * (a * lat + b * up) for a in (-1, 1) for b in (-1, 1)]
    return torch.stack(pts, 1)


def in_view(pos, quat, pts, hfov=100.0, tilt=45.0):
    """(T,5) bool: point in the camera image. pos (T,3), quat (T,4), pts (5,3)."""
    cp, cq = fpv_camera_pose(pos, quat, tilt)
    d = quat_rotate_inv(cq[:, None].expand(-1, pts.shape[0], -1).reshape(-1, 4),
                        (pts[None] - cp[:, None]).reshape(-1, 3)).view(pos.shape[0], pts.shape[0], 3)
    t = math.tan(math.radians(hfov) / 2)
    x = d[..., 0]
    return (x > 0.05) & (d[..., 1].abs() < t * x) & (d[..., 2].abs() < t * x)


def run(ck, safety, seed, dev):
    pol, numbers = elem_eval.load_any(ck, dev)
    if safety is not None and getattr(pol, "env_overrides", {}).get("safety"):
        pol.env_overrides["safety_fixed"] = float(safety)
    st = elem_eval.load("hgate2")
    r, tr, env, ok, lap = evaluate(pol, len(st.n_gates), 1.0, dev, seed, course_cfg=TrackCfg(layout=st, numbers=numbers), record=True,
                                   params=getattr(pol, "params", None))
    hg = hgates(st)
    g = tr["gates_passed"].long()                     # (T,N) gates passed so far
    live = tr["live"]
    got = tr["gates"].long()
    rows = []
    for i in range(len(st.n_gates)):
        for j in torch.where(hg[i])[0].tolist():
            if got[i] < j:
                continue                              # never reached
            steps = torch.where(live[:, i] & (g[:, i] == j))[0]
            if not len(steps):
                continue
            pts = gate_points(st, j)[i]
            v = in_view(tr["pos"][steps, i], tr["quat"][steps, i], pts)
            passed = bool(got[i] >= j + 1)
            last = steps[-1]
            p_end, c = tr["pos"][last, i], st.gate_pos[i, j]
            row = dict(env=i, gate=j, climb=bool(st.gate_pitch[i, j] > 0), passed=passed, steps=len(steps),
                       centre_seen=float(v[:, 0].float().mean()), any_seen=float(v.any(1).float().mean()),
                       centre_seen_last50=float(v[-50:, 0].float().mean()), any_seen_last50=float(v[-50:].any(1).float().mean()),
                       dz_end=float(p_end[2] - c[2]), dxy_end=float((p_end[:2] - c[:2]).norm()),
                       speed_end=float(tr["vel"][last, i].norm()))
            if not passed:
                row["reason"] = Reason(int(tr["reason"][i])).name if not bool(ok[i]) else "?"
            rows.append(row)
    return r, rows


def summary(rows):
    def agg(rs):
        n = len(rs)
        m = lambda k: round(sum(x[k] for x in rs) / max(n, 1), 3)
        return dict(n=n, centre_seen=m("centre_seen"), any_seen=m("any_seen"), centre_seen_last50=m("centre_seen_last50"),
                    any_seen_last50=m("any_seen_last50"), approach_s=round(m("steps") * 0.01, 2))
    out = {}
    for lab, f in (("climb", lambda x: x["climb"]), ("dive", lambda x: not x["climb"])):
        rs = [x for x in rows if f(x)]
        if not rs:
            continue
        fails = [x for x in rs if not x["passed"]]
        reasons = {}
        for x in fails:
            reasons[x["reason"]] = reasons.get(x["reason"], 0) + 1
        never = [x for x in fails if x["any_seen"] == 0]
        out[lab] = dict(reached=len(rs), pass_rate=round(sum(x["passed"] for x in rs) / len(rs), 3),
                        passed=agg([x for x in rs if x["passed"]]), failed=agg(fails), fail_reasons=reasons,
                        failed_never_in_view=len(never),
                        failed_end=dict(dz_mean=round(sum(x["dz_end"] for x in fails) / max(len(fails), 1), 2),
                                        below_plane=sum(x["dz_end"] < 0 for x in fails),
                                        dxy_mean=round(sum(x["dxy_end"] for x in fails) / max(len(fails), 1), 2),
                                        within_1m=sum(x["dxy_end"] < 1.0 for x in fails),
                                        speed_mean=round(sum(x["speed_end"] for x in fails) / max(len(fails), 1), 1)))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--safety", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out", default="results/student_el/hgate_diag.jsonl")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    for ck in a.checkpoints:
        r, rows = run(ck, a.safety, a.seed, a.device)
        s = summary(rows)
        rec = dict(checkpoint=ck, safety=a.safety, seed=a.seed, machine=platform.node(), success_rate=r["success_rate"], **s)
        print(json.dumps(rec, indent=1), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        with open(a.out.replace(".jsonl", "_rows.jsonl"), "a") as f:
            for x in rows:
                f.write(json.dumps(dict(checkpoint=ck, **x)) + "\n")
