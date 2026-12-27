"""Where and how flights fail inside the loop-de-loop (ldl set): per checkpoint, for flights that passed G1 of the element and did not
finish it, the gate they were heading for, crash reason, speed, height relative to G1 and the body's up-vector (inverted or not) at the
end, plus the climb made after G1 and whether the next gate's centre was inside the camera's field of view in the last 0.3 s.
Usage: ldl_diag.py CKPT... [--seed 11] [--out results/student_el/ldl_diag.jsonl]"""
import argparse, json, math, os, platform, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import elem_eval
from dronerl.evaluate import evaluate
from dronerl.track import TrackCfg, ldl_first
from dronerl.course import Reason
from dronerl.mathutils import quat_rotate

p = argparse.ArgumentParser()
p.add_argument("checkpoints", nargs="+")
p.add_argument("--seed", type=int, default=11)
p.add_argument("--device", default="mps")
p.add_argument("--out", default="results/student_el/ldl_diag.jsonl")
a = p.parse_args()

for ck in a.checkpoints:
    pol, numbers = elem_eval.load_any(ck, a.device)
    st = elem_eval.load("ldl")
    r, tr, env, ok, lap = evaluate(pol, len(st.n_gates), 1.0, a.device, a.seed, course_cfg=TrackCfg(layout=st, numbers=numbers),
                                   record=True, params=getattr(pol, "params", None))
    st = env.course.state
    J = ldl_first(st).cpu()
    pos, q, vel, live = (tr[k].cpu() for k in ("pos", "quat", "vel", "live"))
    got = tr["gates_passed"].cpu().long()                  # (T,N)
    T, N = live.shape
    n = torch.arange(N)
    end = live.sum(0).clamp(min=1).long() - 1
    fin = got[end, n]
    has = J >= 0
    reached = has & (fin >= J + 1)
    done = has & (fin >= J + 5)
    fail = reached & ~done & ~ok.cpu()
    gp = st.gate_pos.cpu()
    G = gp.shape[1]
    tgt = (fin).clamp(max=G - 1)                           # gate being flown at the end
    k_in = (fin - J).clamp(0, 4)                           # 1 = heading for G2 (first flat gate) ...
    up = quat_rotate(q.reshape(-1, 4), torch.tensor([0., 0., 1.]).expand(T * N, 3)).reshape(T, N, 3)
    fw = quat_rotate(q.reshape(-1, 4), torch.tensor([1., 0., 0.]).expand(T * N, 3)).reshape(T, N, 3)
    z1 = gp[n, J.clamp(min=0), 2]
    # time G1 was passed
    tG1 = torch.where((got > J[None]).any(0), (got > J[None]).float().argmax(0), T - 1)
    climb = torch.stack([(torch.where((torch.arange(T)[:, None] >= tG1[None]) & live.bool(), pos[..., 2], -1e9)).max(0).values]).squeeze(0) - z1
    # camera axis: forward tilted up 45 deg in the body x-z plane
    ca, sa = math.cos(math.radians(45)), math.sin(math.radians(45))
    cam = ca * fw + sa * up
    vis = []
    for i in torch.nonzero(fail).flatten().tolist():
        t0 = max(int(end[i]) - 30, 0)
        d = gp[i, int(tgt[i])][None] - pos[t0:int(end[i]) + 1, i]
        cosang = (d * cam[t0:int(end[i]) + 1, i]).sum(-1) / d.norm(dim=-1).clamp(min=1e-6)
        vis.append(float((cosang > math.cos(math.radians(45))).float().mean()))
    f = fail
    reason = tr["reason"].cpu()
    out = dict(checkpoint=ck, seed=a.seed, machine=platform.node(), courses=int(has.sum()), reached=int(reached.sum()),
               element_rate=round(float(done.sum() / reached.sum().clamp(min=1)), 4), failed=int(f.sum()),
               heading_for={f"G{k + 1}": int(((k_in == k) & f).sum()) for k in range(1, 5)},
               reasons={Reason(int(u)).name: int(c) for u, c in zip(*torch.unique(reason[f], return_counts=True))})
    for k in (1, 2, 3):
        m = f & (k_in == k)
        if m.sum() < 3:
            continue
        e = end[m]
        out[f"to_G{k + 1}"] = dict(
            n=int(m.sum()),
            speed_end=round(float(vel[e, n[m]].norm(dim=-1).median()), 2),
            dz_end_vs_G1=round(float((pos[e, n[m], 2] - z1[m]).median()), 2),
            up_z_end=round(float(up[e, n[m], 2].median()), 2),
            inverted_share=round(float((up[e, n[m], 2] < 0).float().mean()), 2),
            max_climb_after_G1=round(float(climb[m].median()), 2),
            gate_dist_end=round(float((gp[n[m], tgt[m]] - pos[e, n[m]]).norm(dim=-1).median()), 2),
            gate_dz_end=round(float((gp[n[m], tgt[m], 2] - pos[e, n[m], 2]).median()), 2),
            target_in_view_last03s=round(float(torch.tensor([v for v, mm in zip(vis, (k_in[f] == k).tolist()) if mm]).mean()), 2))
    # successful element flights, for reference
    okm = done
    if okm.any():
        out["ok_ref"] = dict(n=int(okm.sum()), max_climb_after_G1=round(float(climb[okm].median()), 2))
    print(json.dumps(out))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(out) + "\n")
