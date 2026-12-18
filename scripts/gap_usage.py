"""On random training-distribution courses: when a gap flanks the straight line of a leg, does the policy fly through it?"""
import sys, os, torch
sys.path.insert(0, os.getcwd())
from dronerl.evaluate import evaluate
from dronerl.policies import load_policy
from dronerl.track import TrackCfg
from dronerl.gaps import leg_ends
pol = load_policy(sys.argv[1], "mps"); E = int(sys.argv[2]) if len(sys.argv) > 2 else 512
r, tr, env, ok, lap = evaluate(pol, E, 1.0, "mps", 11, course_cfg=TrackCfg(), record=True)
st = type(env.course.state)(**{k: v.cpu() for k, v in vars(env.course.state).items()})
a, b, used = leg_ends(st); N, G = used.shape
xy = torch.stack((st.box_pos[:, :, :2], st.cyl_xy[:, 0::2], st.cyl_xy[:, 1::2]), 2)
R = torch.stack((st.box_half[..., :2].norm(dim=-1), st.cyl_r[:, 0::2], st.cyl_r[:, 1::2]), 2)
on = torch.stack((st.box_on, st.cyl_on[:, 0::2], st.cyl_on[:, 1::2]), 2) & used[..., None]
D = b - a; L = D.norm(dim=-1, keepdim=True); u = D / L; nrm = torch.stack((-u[..., 1], u[..., 0]), -1)
rel = xy - a[:, :, None]; s = (rel * u[:, :, None]).sum(-1); y = (rel * nrm[:, :, None]).sum(-1)
blocked = (on & (y.abs() < R + 0.17) & (s > 0) & (s < L)).any(-1)
pos, live = tr["pos"][..., :2], tr["live"]
def crosses(p, q, e):      # does flight e cross segment p-q (2,) ?
    T = int(live[:, e].sum()); P = pos[:T + 1, e]
    d = q - p; n = torch.tensor([-d[1], d[0]])
    side = ((P - p) * n).sum(-1); t = ((P - p) * d).sum(-1) / d.square().sum()
    ch = (side[:-1] * side[1:] < 0)
    if not ch.any(): return None
    w = side[:-1] / (side[:-1] - side[1:]); tc = t[:-1] + w * (t[1:] - t[:-1])
    return tc[ch]
rows = []
for e in range(N):
    for g in range(int(st.n_gates[e])):
        if blocked[e, g]: continue
        for i in range(3):
            for j in range(i + 1, 3):
                if not (on[e, g, i] and on[e, g, j] and y[e, g, i] * y[e, g, j] < 0): continue
                if y[e, g, i].abs() > 3 + R[e, g, i] or y[e, g, j].abs() > 3 + R[e, g, j]: continue
                t = y[e, g, i] / (y[e, g, i] - y[e, g, j]); sc = s[e, g, i] + t * (s[e, g, j] - s[e, g, i])
                if not (0 < sc < L[e, g, 0]): continue
                w = float((xy[e, g, i] - xy[e, g, j]).norm() - R[e, g, i] - R[e, g, j])
                tc = crosses(xy[e, g, i], xy[e, g, j], e)
                if tc is None: continue           # never reached
                through = bool(((tc > 0) & (tc < 1)).any())
                rows.append((w, through))
w = torch.tensor([r_[0] for r_ in rows]); t = torch.tensor([r_[1] for r_ in rows]).float()
print("success", r["success_rate"], "gap pairs reached", len(rows))
for lo, hi in ((0, 1.5), (1.5, 2), (2, 3), (3, 4), (4, 6), (6, 99)):
    m = (w >= lo) & (w < hi)
    if m.any(): print(f"width {lo}-{hi} m: {int(m.sum())} pairs, through {t[m].mean():.3f}")
