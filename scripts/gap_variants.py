"""Through-rate on the gap test per course variant: variant 0 (the course of the owner's recorded flights) vs variants 1-7. Usage: gap_variants.py CKPT EPISODES SEED [ref_inflate=X]"""
import sys, os, json, torch
sys.path.insert(0, os.getcwd())
from dronerl.gaps import gap_course, classify
from dronerl.track import TrackState, TrackCfg
from dronerl.evaluate import evaluate
from dronerl.policies import load_policy
ck, E, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
extra = dict(a.split("=") for a in sys.argv[4:])
pol = load_policy(ck, "mps")
if "ref_inflate" in extra and getattr(pol, "env_overrides", None) is not None:
    pol.env_overrides["ref_inflate"] = float(extra["ref_inflate"])
out = {}
for w in (1.2, 2.0, 3.0):
    built = [gap_course(w, v) for v in range(8)]
    st = TrackState(**{k: torch.cat([getattr(s, k) for s, _ in built]) for k in vars(built[0][0])})
    r, tr, _, ok, _ = evaluate(pol, E, 1.0, "mps", seed, course_cfg=TrackCfg(layout=st), record=True)
    var = torch.arange(E) % 8
    crossed, through, lat = classify(tr["pos"], tr["live"], st, [g for _, g in built], var)
    v0 = (var == 0)[:, None].expand_as(crossed)
    ok = torch.as_tensor(ok).bool().cpu() if not isinstance(ok, torch.Tensor) else ok.bool().cpu()
    row = dict(success=r["success_rate"], lap=r["avg_lap_s"],
               through_v0=float(through[v0 & crossed].sum() / max(int((v0 & crossed).sum()), 1)),
               through_other=float(through[~v0 & crossed].sum() / max(int((~v0 & crossed).sum()), 1)),
               success_v0=float(ok[var == 0].float().mean()), success_other=float(ok[var != 0].float().mean()))
    out[str(w)] = row
    print(w, json.dumps(row), flush=True)
