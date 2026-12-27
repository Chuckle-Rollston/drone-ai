"""Approach height and speed before each gate on the no-pole gap test courses (21 Dec diagnostic).
python scripts/gap_height.py CKPT [CKPT ...]  (camera students; teachers: see LOG 21 Dec)"""
import sys, torch
sys.path.insert(0, ".")
from dronerl.evaluate import evaluate
from dronerl.gaps import gap_course
from dronerl.student import GateLights, student_policy
from dronerl.track import TrackCfg, TrackState
built = [gap_course(None, v) for v in range(8)]
st = TrackState(**{k: torch.cat([getattr(s, k) for s, _ in built]) for k in vars(built[0][0])})
print("gate z", st.gate_pos[:, :6, 2].tolist()[0])
E = 1000; var = torch.arange(E) % 8
for ck in sys.argv[1:]:
    pol = student_policy(ck, "mps", window=True, near=(10, 4), leds=GateLights())
    r, tr, env, ok, lap = evaluate(pol, E, 1.0, "mps", 11, course_cfg=TrackCfg(layout=st, numbers=True), record=True)
    pos, vel, gp, live = tr["pos"], tr["vel"], tr["gates_passed"].long(), tr["live"]
    T = pos.shape[0]
    rows = []
    for g in range(1, 6):   # crossing of gate g's plane: step where gates_passed goes to g+1 or the end on leg g
        gpos = st.gate_pos[var, g]; yaw = st.gate_yaw[var, g]
        n = torch.stack([yaw.cos(), yaw.sin()], 1)
        along = ((pos[..., :2] - gpos[None, :, :2]) * n[None]).sum(-1)     # (T,E)
        onleg = (gp == g) & live
        # height above gate centre and vertical speed when 3 m and 0.5 m before the plane
        for d in (6.0, 3.0, 0.5):
            m = onleg & (along > -d - 0.3) & (along < -d + 0.3)
            dz = torch.where(m, pos[..., 2] - gpos[None, :, 2], torch.nan)
            vz = torch.where(m, vel[..., 2], torch.nan)
            sp = torch.where(m, vel.norm(dim=-1), torch.nan)
            rows.append((g, d, float(dz.nanmean()), float(vz.nanmean()), float(sp.nanmean())))
    print(ck, "succ", r["success_rate"])
    for g, d, dz, vz, sp in rows:
        print(f"  gate{g} {d:3.1f} m before: dz {dz:+.2f} m  vz {vz:+.2f}  speed {sp:.1f}")
