"""Clips of a new-element teacher (24-25 Dec 2026): for each element set, one success (the course with the most of the element)
and one typical failure, flown by the teacher, plus the same courses flown by the base for comparison when it failed them.

    python scripts/elem_media.py --ckpt runs/el1a/ckpt_01200.pt --base runs/el_base/hd1a_ckpt_01200.pt --out media/elements_el1a_1200_20261225

Writes <set>_<run>_<kind>_course<i>.mp4 (real time) and a 0.5x copy of each success, clips.jsonl and README.md. Refuses to overwrite.
Off-screen rendering only.
"""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dronerl.evaluate import evaluate, flight
from dronerl.policies import load_policy
from dronerl.track import TrackCfg, ldl_first, hgates, MovingTrackState
import elem_eval

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--base", default=None)
p.add_argument("--out", required=True)
p.add_argument("--report", default=None, help="markdown table to quote in the README")
p.add_argument("--sets", nargs="*", default=["ldl", "hgate", "mgate", "movers", "everything"])
p.add_argument("--courses", type=int, default=256)
p.add_argument("--index-suffix", default="", help="clips<suffix>.jsonl / README<suffix>.md: add sets to a folder that has its index")
p.add_argument("--seed", type=int, default=31)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
tag = lambda c: os.path.basename(os.path.dirname(c)) + ("_" + os.path.basename(c)[5:-3].lstrip("0") if "ckpt_" in c else "")
TITLE = dict(ldl="Loop-de-loop", hgate="Horizontal gates", mgate="Sliding gates", movers="Moving + bobbing obstacles", everything="Mixed course", hgate2="Horizontal gates", everything2="Mixed course", hairpin="Hairpins", mloop="Multi-loop", hard="Hard course")
notes = []


def safe(name):
    path = os.path.join(a.out, name)
    assert not os.path.exists(path), f"{path} exists"
    return path


def fly(ckpt, st):
    pol = load_policy(ckpt, a.device)
    ov = getattr(pol, "env_overrides", None)
    if ov:
        ov["route_replan"] = 20
    return evaluate(pol, len(st.n_gates), 1.0, a.device, a.seed, course_cfg=TrackCfg(layout=st), record=True,
                    params=getattr(pol, "params", None))


def amount(kind, st):
    """How much of the set's element each course has (picks the showcase)."""
    if kind == "ldl":
        return (ldl_first(st) >= 0).float()
    if kind in ("hgate", "hgate2"):
        return hgates(st).sum(1).float()
    if kind == "mgate" and isinstance(st, MovingTrackState):
        return (st.gate_mv[..., :3] != 0).any(-1).sum(1).float()
    if kind == "movers" and isinstance(st, MovingTrackState):
        return (st.box_zmv[..., 0] != 0).sum(1).float() + (st.cyl_mv[..., :2] != 0).any(-1).sum(1).float() + (st.box_mv[..., :2] != 0).any(-1).sum(1).float()
    t = elem_eval.tags(st)
    return sum(t[k].float() for k in ("ldl", "hgate", "moving", "bobbing", "mgate", "split", "hairpin")) + (t["loops"] > 0).float()


for kind in a.sets:
    st = elem_eval.load(kind)
    st = type(st)(**{k: v[:a.courses] for k, v in vars(st).items()})
    r, tr, env, ok, lap = fly(a.ckpt, st)
    am = amount(kind, st)
    got = tr["gates"]
    picks = []
    if ok.any():
        sc = torch.where(ok, am * 100 + st.n_gates.float(), -1.0)
        picks.append(("success", int(sc.argmax())))
    if (~ok).any():     # typical failure: the failed flight whose gate count is the median among failures
        fi = torch.nonzero(~ok)[:, 0]
        fr = got[fi].float() / st.n_gates[fi].float()
        picks.append(("typical_failure", int(fi[fr.argsort()[len(fi) // 2]])))
    base_ok = None
    if a.base:
        _, btr, benv, bok, _ = fly(a.base, st)
        base_ok = bok
    for what, i in picks:
        name = f"{kind}_{tag(a.ckpt)}_{what}_course{i}.mp4"
        tl = f"{TITLE[kind]}: {tag(a.ckpt)}" + ("" if ok[i] else f" ({int(got[i])}/{int(st.n_gates[i])} gates)")
        f = flight(tr, env, i, tl)
        write = __import__("dronerl.video", fromlist=["write_replay"]).write_replay
        write(f, safe(name), device=a.device)
        if what == "success":
            write(f, safe(name.replace(".mp4", "_0.5x.mp4")), slowmo=2.0, device=a.device)
        n = dict(file=name, set=kind, course=i, success=bool(ok[i]), gates=int(got[i]), of=int(st.n_gates[i]),
                 set_success_subset=round(r["success_rate"], 3), courses=a.courses, seed=a.seed)
        if base_ok is not None:
            n["base_success_same_course"] = bool(base_ok[i])
            if what == "success" and not base_ok[i]:
                bn = f"{kind}_{tag(a.base)}_same_course{i}.mp4"
                write(flight(btr, benv, i, f"{TITLE[kind]}: {tag(a.base)} (base) on the same course"), safe(bn), device=a.device)
                n["base_clip"] = bn
        notes.append(n)
        print(n, flush=True)
with open(safe(f"clips{a.index_suffix}.jsonl"), "w") as fh:
    for n in notes:
        fh.write(json.dumps(n) + "\n")
with open(safe(f"README{a.index_suffix}.md"), "w") as fh:
    fh.write(f"# New-element teacher `{a.ckpt}`\n\nClips rendered off-screen (Studio), seed {a.seed}, first {a.courses} courses of each "
             f"results/elements set; route re-planned every 20 steps as in the evaluations. For each set: one success (the course "
             f"with the most of the element; real time and 0.5x) and one typical failure (median gates among the failures)"
             + (f"; where the base `{a.base}` failed the success course, its flight on it too" if a.base else "") + ".\n\n")
    for n in notes:
        fh.write(f"- `{n['file']}`: {n['set']} course {n['course']}, {'success' if n['success'] else 'failure'} "
                 f"({n['gates']}/{n['of']} gates); set success on these courses {n['set_success_subset'] * 100:.1f} %"
                 + (f"; base {'passed' if n.get('base_success_same_course') else 'failed'} this course" if 'base_success_same_course' in n else "")
                 + (f" (`{n['base_clip']}`)" if n.get("base_clip") else "") + "\n")
    if a.report and os.path.exists(a.report):
        fh.write("\n## Evaluation (Studio)\n\n" + open(a.report).read())
