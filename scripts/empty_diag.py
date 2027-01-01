"""Why does a checkpoint fail on courses without obstacles? (1) the gap test's control courses (gaps.gap_course(None), 8 variants),
(2) random hard long courses with every obstacle switched off, against the same layouts with obstacles on. Per failed flight: reason,
gate index (gates passed before the failure, and whether it was after the last gate), speed at the failure. Optional videos.
python scripts/empty_diag.py CKPT [CKPT ...] --episodes 2000 --seed 11 [--media DIR --media-ckpt CKPT] [--json out.json]"""
import argparse, collections, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.course import Reason
from dronerl.evaluate import evaluate, flight
from dronerl.gaps import gap_course
from dronerl.policies import load_policy
from dronerl.track import Track, TrackCfg, TrackState

p = argparse.ArgumentParser()
p.add_argument("checkpoints", nargs="+")
p.add_argument("--episodes", type=int, default=2000)
p.add_argument("--seed", type=int, default=11)
p.add_argument("--media", default=None)
p.add_argument("--media-ckpt", default=None)
p.add_argument("--json", default=None)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = p.parse_args()

NAMES = {int(r): r.name for r in Reason}


def layouts():
    built = [gap_course(None, v)[0] for v in range(8)]
    gap_empty = TrackState(**{k: torch.cat([getattr(s, k) for s in built]) for k in vars(built[0])})
    tr = Track(a.episodes, "cpu", TrackCfg(), seed=1000 + a.seed)
    rnd = tr.sample(torch.ones(a.episodes))
    off = TrackState(**vars(rnd))
    off.cyl_on = torch.zeros_like(rnd.cyl_on)
    off.box_on = torch.zeros_like(rnd.box_on)
    return {"gap_control_empty": gap_empty, "random_hard_obstacles_on": rnd, "random_hard_obstacles_off": off}


def failures(tr, env, ok, n_gates):
    T = tr["live"].sum(0)                                   # steps flown
    rows = []
    for i in torch.where(~ok)[0].tolist():
        t = max(int(T[i]) - 1, 0)
        v = float(tr["vel"][t, i].norm())
        g = int(tr["gates"][i])
        rows.append(dict(ep=i, reason=NAMES.get(int(tr["reason"][i]), "NONE (no crash: braking rule / timeout)") if tr["crashed"][i] or int(tr["reason"][i]) else "NONE (no crash: braking rule / timeout)",
                        gates_passed=g, after_last=g >= int(n_gates[i]), speed=round(v, 2), z=round(float(tr["pos"][t, i, 2]), 2)))
    return rows


def summary(rows, n):
    out = dict(failures=len(rows), rate=len(rows) / n)
    out["by_reason"] = dict(collections.Counter(r["reason"] for r in rows).most_common())
    out["by_gate"] = dict(sorted(collections.Counter(("after last" if r["after_last"] else f"next gate {r['gates_passed'] + 1}") for r in rows).items(), key=lambda x: str(x[0])))
    sp = torch.tensor([r["speed"] for r in rows]) if rows else torch.zeros(0)
    out["speed_median"] = float(sp.median()) if len(sp) else None
    out["speed_quartiles"] = [round(float(x), 1) for x in sp.quantile(torch.tensor([0.25, 0.75]))] if len(sp) else None
    out["by_reason_gate"] = dict(collections.Counter(f"{r['reason']} @ {"after last" if r["after_last"] else r["gates_passed"] + 1}" for r in rows).most_common(8))
    return out


L = layouts()
report = {}
for ck in a.checkpoints:
    pol = load_policy(ck, a.device)
    report[ck] = {}
    for name, st in L.items():
        n = a.episodes
        r, tr, env, ok, lap = evaluate(pol, n, 1.0, a.device, a.seed, course_cfg=TrackCfg(layout=st), record=True)
        rows = failures(tr, env, ok, env.course.state.n_gates.cpu())
        s = summary(rows, n)
        s.update(success=r["success_rate"], s_per_gate=r.get("s_per_gate"), avg_top_speed=r["avg_top_speed"])
        report[ck][name] = s
        print(ck, name, json.dumps(s), flush=True)
        if a.media and ck == a.media_ckpt and name == "gap_control_empty":
            os.makedirs(a.media, exist_ok=True)
            crashes = [x for x in rows if not x["after_last"]] + [x for x in rows if x["after_last"]]
            # three failures of different kinds where possible
            pick, seen = [], set()
            for x in crashes:
                key = (x["reason"], x["after_last"])
                if key not in seen:
                    pick.append(x); seen.add(key)
                if len(pick) == 3:
                    break
            for x in crashes:
                if len(pick) >= 3:
                    break
                if x not in pick:
                    pick.append(x)
            for k, x in enumerate(pick):
                out = os.path.join(a.media, f"failure_{k + 1}.mp4")
                assert not os.path.exists(out), out
                title = f"no obstacles: {x['reason'].split(' ')[0]} {'after the last gate' if x['after_last'] else 'at gate ' + str(x['gates_passed'] + 1)}, {x['speed']:.1f} m/s"
                from dronerl.video import write_replay
                write_replay(flight(tr, env, x["ep"], title), out, slowmo=2.0, fps=30)
                print("media", out, json.dumps(x), flush=True)
                report[ck].setdefault("media", []).append(dict(file=os.path.basename(out), **x))
if a.json:
    json.dump(report, open(a.json, "w"), indent=1)
