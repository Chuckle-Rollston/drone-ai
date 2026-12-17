"""Path length, success and lap time of several policies on the same layouts (same seed, pushes included).
python scripts/compare_paths.py a.pt b.pt [--gates 3 6 12] [--difficulty 0 1] [--episodes 200] [--seed 5 6] [--json out.json]

ratio = metres flown to the last gate / shortest path through the openings less the drone radius. The shortest path ignores
obstacles, so it is a lower bound; "blocked" is the share of layouts where it runs into one. Ratio and lap: successful flights.
The lines "vs" compare with the first checkpoint, +- 1.96 standard errors; ratio and lap only over layouts both completed,
because each policy's own successes are the easier layouts. "two-gate view" is what a planner that only ever knows the next two
gates, like the policy, would fly at best."""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl import path
from dronerl.evaluate import evaluate
from dronerl.policies import load_policy
from dronerl.track import TrackCfg

p = argparse.ArgumentParser()
p.add_argument("checkpoints", nargs="+")
p.add_argument("--gates", type=int, nargs="+", default=[3, 6, 12])
p.add_argument("--difficulty", type=float, nargs="+", default=[0.0, 1.0])
p.add_argument("--episodes", type=int, default=200)
p.add_argument("--seed", type=int, nargs="+", default=[5])
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--json", default=None)
a = p.parse_args()
NAMES = {0: "timeout", 1: "gate frame", 2: "cylinder", 3: "box", 4: "ground", 5: "bounds", 6: "missed gate", 7: "backwards"}


def mean(x):
    x = x.double()
    return (x.mean().item(), 1.96 * (x.std() / len(x) ** 0.5).item()) if len(x) > 1 else (float("nan"), float("nan"))


rows = []
for d in a.difficulty:
    for g in a.gates:
        runs, base = [], None
        for c in a.checkpoints:
            parts, extra = [], []
            for s in a.seed:
                _, r, env = evaluate(load_policy(c, a.device), a.episodes, d, a.device, s, course_cfg=TrackCfg(fixed_gates=g), detail=True)
                parts.append(r)
                if base is None:
                    line, L = path.course_line(env.course)
                    extra.append((path.blocked(env.course, line).cpu(), (path.short_sighted(env.course) / L).cpu()))
            r = {k: torch.cat([x[k] for x in parts]) for k in parts[0]}
            if base is None:
                base, (blk, see2) = r, (torch.cat(x) for x in zip(*extra))
                print(f"\n{g} gates, difficulty {d:g}, {len(blk)} layouts: shortest path {r['shortest'].mean():.1f} m, blocked {100 * blk.float().mean():.0f}%, "
                      f"two-gate view {see2.mean():.4f}")
            assert torch.allclose(r["shortest"], base["shortest"]), "layouts differ"
            ok, ratio = r["success"], r["flown"] / r["shortest"]
            row = dict(checkpoint=c, gates=g, difficulty=d, episodes=len(ok), success=mean(ok), ratio=mean(ratio[ok]), excess_m=mean((r["flown"] - r["shortest"])[ok]),
                       lap=mean(r["lap"][ok]), ratio_clear=mean(ratio[ok & ~blk]), ratio_blocked=mean(ratio[ok & blk]),
                       failures={NAMES[int(i)]: int((r["reason"][~ok] == i).sum()) for i in r["reason"][~ok].unique()})
            show = lambda k, m=1, n=3: f"{m * row[k][0]:.{n}f}+-{m * row[k][1]:.{n}f}"
            print(f"  {c:40s} success {show('success', 100, 1)}%  ratio {show('ratio')} (clear {row['ratio_clear'][0]:.3f}, blocked {row['ratio_blocked'][0]:.3f})  "
                  f"excess {show('excess_m', 1, 2)} m  lap {show('lap', 1, 2)} s\n  {'':26s}failures: " + (", ".join(f"{k} {v}" for k, v in row["failures"].items()) or "none"))
            if r is not base:
                both = ok & base["success"]
                row.update(n_both=int(both.sum()), d_success=mean(ok.double() - base["success"].double()), d_ratio=mean((ratio - base["flown"] / base["shortest"])[both]),
                           d_lap=mean((r["lap"] - base["lap"])[both]))
                print(f"  {'':26s}vs first: success {show('d_success', 100, 1)} points, on {row['n_both']} shared layouts ratio {show('d_ratio', 1, 4)}, lap {show('d_lap')} s")
            rows.append(row)
if a.json:
    json.dump(rows, open(a.json, "w"), indent=1)
