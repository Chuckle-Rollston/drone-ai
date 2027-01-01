"""Geometry preview of the new elements (24 Dec 2026): a scripted (kinematic, not simulated) flight round a loop-de-loop on the ldl
test set, and a teacher's real flights on the horizontal-gate, sliding-gate and moving-obstacle sets.

    python scripts/elem_preview.py --out media/elements_preview_20261224 [--ckpt CKPT] [--courses 128]

The scripted flight follows the loop's circle (radius R, drift applied evenly) at constant speed, body x along the velocity and
body z toward the loop's centre (upright on the straights); gate passes come from the course's own check (course.py rules), so
the HUD counter shows what the rules accept. Refuses to overwrite files.
"""
import argparse, json, math, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.evaluate import evaluate, flight
from dronerl.track import Track, TrackCfg, hgates, ldl_first
from dronerl.video import write_replay
import elem_eval

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--ckpt", default=None, help="teacher for the real flights (none: scripted loop only)")
p.add_argument("--courses", type=int, default=128)
p.add_argument("--seed", type=int, default=31)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
notes = []


def safe(name):
    path = os.path.join(a.out, name)
    assert not os.path.exists(path), f"{path} exists"
    return path


def mat_to_quat(R):
    """(T,3,3) body -> world rotation matrices -> (T,4) quaternions (w, x, y, z) (Shepperd, via the largest diagonal term)."""
    out = []
    for M in R:
        tr = float(M[0, 0] + M[1, 1] + M[2, 2])
        if tr > 0:
            s = math.sqrt(tr + 1.0) * 2
            q = (0.25 * s, (M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s)
        else:
            i = int(torch.argmax(torch.diagonal(M)))
            j, k = (i + 1) % 3, (i + 2) % 3
            s = math.sqrt(1.0 + float(M[i, i] - M[j, j] - M[k, k])) * 2
            q = [0.0] * 4
            q[0] = float(M[k, j] - M[j, k]) / s
            q[1 + i] = 0.25 * s
            q[1 + j] = float(M[j, i] + M[i, j]) / s
            q[1 + k] = float(M[k, i] + M[i, k]) / s
        out.append(torch.tensor([float(x) for x in q]))
    return torch.stack(out)


# ------------------------------------------------------------------ scripted loop-de-loop
st = elem_eval.load("ldl")
J = ldl_first(st)
pick = int(torch.nonzero(J >= 0)[3, 0])
one = type(st)(**{k: v[pick:pick + 1].clone() for k, v in vars(st).items()})
k = int(J[pick])
P = one.gate_pos[0, k:k + 5]
y0 = float(one.gate_yaw[0, k])
f = torch.tensor([math.cos(y0), math.sin(y0), 0.0])
l = torch.tensor([-math.sin(y0), math.cos(y0), 0.0])
up = torch.tensor([0.0, 0.0, 1.0])
R = float(P[2, 2] - P[0, 2]) / 2
e, s = float((P[4] - P[0]) @ f), float((P[4] - P[0]) @ l)
v, dt, lead = 6.0, 0.01, 8.0
pts, zax = [], []
for d in torch.arange(-lead, 0, v * dt):                          # level approach to G1
    pts.append(P[0] + d * f)
    zax.append(up)
L = 2 * math.pi * R
for th in torch.arange(0, 2 * math.pi, v * dt / R):              # the loop, drift spread evenly
    fr = float(th) / (2 * math.pi)
    pts.append(P[0] + (R * math.sin(th) + e * fr) * f + s * fr * l + R * (1 - math.cos(th)) * up)
    zax.append(-math.sin(th) * f + math.cos(th) * up)            # toward the centre
for d in torch.arange(0, lead, v * dt):                           # level exit through G5 and on
    pts.append(P[4] + d * f)
    zax.append(up)
pos = torch.stack(pts)
vel = torch.zeros_like(pos)
vel[1:-1] = (pos[2:] - pos[:-2]) / (2 * dt)
vel[0], vel[-1] = vel[1], vel[-2]
x = vel / vel.norm(dim=1, keepdim=True)
z = torch.stack(zax)
z = z - (z * x).sum(1, keepdim=True) * x
z = z / z.norm(dim=1, keepdim=True)
y = torch.cross(z, x, dim=1)
quat = mat_to_quat(torch.stack((x, y, z), 2))
tr = Track(1, "cpu", TrackCfg(layout=one))
ng = torch.tensor([k])
gates = [k]
for i in range(len(pos) - 1):
    out = tr.check(pos[i:i + 2][None], ng)
    if bool(out["crashed"] | out["missed"]):
        print("scripted path fails the rules at", i, out)
        break
    ng = ng + out["passed"].long()
    gates.append(int(ng))
gates = torch.tensor(gates + [gates[-1]] * (len(pos) - len(gates)))
traj = dict(course=one, cfg=tr.cfg, cam_uptilt=45.0, pos=pos, quat=quat, vel=vel, action=torch.zeros(len(pos), 4),
            gates_passed=gates, title=f"Loop-de-loop geometry (scripted path)  R {R:.1f} m")
for slow, name in ((1.0, "ldl_scripted_realtime.mp4"), (2.0, "ldl_scripted_0.5x.mp4")):
    write_replay(traj, safe(name), slowmo=slow, device=a.device)
notes.append(dict(file="ldl_scripted_*.mp4", course=pick, set="results/elements/ldl.pt", radius=round(R, 2), drift_side=round(s, 2),
                  drift_fwd=round(e, 2), gates_passed=int(gates[-1] - k), speed=v))
print(notes[-1], flush=True)

# ------------------------------------------------------------------ real flights of a teacher
if a.ckpt:
    from dronerl.policies import load_policy
    pol = load_policy(a.ckpt, a.device)
    for kind, title in (("hgate", "Horizontal gates"), ("mgate", "Sliding gates"), ("movers", "Moving + bobbing obstacles"),
                        ("ldl", "Loop-de-loop")):
        st = elem_eval.load(kind)
        st = type(st)(**{kk: vv[:a.courses] for kk, vv in vars(st).items()})
        ov = getattr(pol, "env_overrides", None)
        if ov:
            ov["route_replan"] = 20
        r, trj, env, ok, lap = evaluate(pol, a.courses, 1.0, a.device, a.seed, course_cfg=TrackCfg(layout=st), record=True,
                                        params=getattr(pol, "params", None))
        got = trj["gates"]
        if kind == "ldl":
            J = ldl_first(st)
            score = (got - J).clamp(min=0).float() + 100 * ok.float()
        else:
            score = got.float() + 100 * ok.float()
        i = int(score.argmax())
        tag = "success" if ok[i] else f"best_attempt_{int(got[i])}of{int(st.n_gates[i])}"
        name = f"{kind}_{os.path.basename(os.path.dirname(a.ckpt))}_{tag}_course{i}.mp4"
        write_replay(flight(trj, env, i, f"{title}: {os.path.basename(os.path.dirname(a.ckpt))} (teacher before training on it)"),
                     safe(name), device=a.device)
        notes.append(dict(file=name, set=kind, success_rate_subset=round(r["success_rate"], 3), courses=a.courses, seed=a.seed))
        print(notes[-1], flush=True)
with open(safe("clips.jsonl"), "w") as fh:
    for n in notes:
        fh.write(json.dumps(n) + "\n")
