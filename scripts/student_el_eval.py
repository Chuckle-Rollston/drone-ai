"""Camera-student evaluation on the elements test sets plus the older student sets (student-el line, 25 Dec 2026).
One machine per comparison; every row records the machine.

    python scripts/student_el_eval.py CKPT [CKPT ...] --suite full  [--seeds 11 12] [--out-dir results/student_el] [--tag NAME]
    python scripts/student_el_eval.py CKPT [CKPT ...] --suite curve [--seeds 11]

full:  elements sets ldl, mgate, movers, everything2, hard (mloop / hairpin by category), hgate2 (scripts/elem_eval.py);
       split (split_eval), pl3 / control / family (pl3_eval); two-gate (2000 episodes), long and gen-2 (2000, original sampler /
       s2f mix), gap test 1.2 / 2 / 3 m (1000 each), level no-pole gap courses (1024) with height drift (gaps.height_drift).
curve: the quick per-checkpoint set (seed 11 by default): everything2, ldl, mgate, movers, hard, split, two-gate (1000),
       level no-pole (512).
Students fly with the observation window, nearest 10 cylinders / 4 boxes, GateLights and numbered gates (as s2f_compare).
Output: <out-dir>/<suite>.jsonl, one row per (checkpoint, set, seed).
"""
import argparse, json, os, platform, sys, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from dronerl.course import CourseCfg
from dronerl.evaluate import evaluate
from dronerl.gaps import gap_course, gap_eval, height_drift
from dronerl.student import GateLights, student_policy
from dronerl.track import TrackCfg, TrackState
import elem_eval, pl3_eval, split_eval

KEEP = ("success_rate", "crash_rate", "miss_rate", "timeout_rate", "gate1_rate", "avg_lap_s", "gate_pass_rate", "s_per_gate",
        "fail_reasons", "through", "cylinder_crash")
MIX = dict(gen=1, old_share=0.5, leg_cyl=5, leg_box=2, gap_share=0.15)         # s2f_compare's gen-2 mix


def pol_of(ck, dev):
    hp = torch.load(ck, map_location="cpu", weights_only=False)["hp"]
    new = hp.get("arch") in ("count", "mem")
    return student_policy(ck, dev, **(dict(window=True, near=(10, 4), leds=GateLights()) if new else {})), dict(numbers=True) if new else {}


def level(pol, num, E, dev, seed):
    built = [gap_course(None, v) for v in range(8)]
    st = TrackState(**{k: torch.cat([getattr(s, k) for s, _ in built]) for k in vars(built[0][0])})
    e, tr, _, _, _ = evaluate(pol, E, 1.0, dev, seed=seed, course_cfg=TrackCfg(layout=st, **num), record=True)
    out = {k: e[k] for k in KEEP if k in e}
    out["height_drift_m"] = height_drift(tr["pos"], tr["live"], tr["gates_passed"], st, torch.arange(E) % 8)
    return out


def jobs(ck, suite, seeds, dev):
    """(set, seed, fn) for one checkpoint. Student policies are built lazily and shared."""
    cache = {}

    def P():
        if "p" not in cache:
            cache["p"] = pol_of(ck, dev)
        return cache["p"]
    el = ["everything2", "ldl", "mgate", "movers", "hard"] + (["hgate2"] if suite == "full" else [])
    for kind in el:
        for s in seeds:
            yield kind, s, lambda kind=kind, s=s: elem_eval.run(ck, kind, s, dev)
    for s in seeds:
        yield "split", s, lambda s=s: split_eval.run(ck, s, dev)
    if suite == "full":
        for kind in ("pl3", "control", "family"):
            for s in seeds:
                yield kind, s, lambda kind=kind, s=s: pl3_eval.run(ck, kind, s, dev)
    E2 = 2000 if suite == "full" else 1000
    for s in seeds:
        yield "two", s, lambda s=s: (lambda p, n: {k: v for k, v in evaluate(p, E2, 1.0, dev, s, course_cfg=CourseCfg(**n)).items()
                                                  if k in KEEP})(*P())
    if suite == "full":
        for s in seeds:
            yield "long", s, lambda s=s: (lambda p, n: {k: v for k, v in evaluate(p, 2000, 1.0, dev, s, course_cfg=TrackCfg(**n)).items()
                                                       if k in KEEP})(*P())
            yield "gen2", s, lambda s=s: (lambda p, n: {k: v for k, v in evaluate(p, 2000, 1.0, dev, s, course_cfg=TrackCfg(**MIX, **n)).items()
                                                       if k in KEEP})(*P())
        for w in (1.2, 2.0, 3.0):
            yield f"gap{w}", seeds[0], lambda w=w: (lambda p, n: {k: v for k, v in gap_eval(p, w, 1000, device=dev, seed=seeds[0],
                                                                                              track_kw=n)[0].items() if k in KEEP})(*P())
    for s in seeds:
        yield "level_nopole", s, lambda s=s: level(*P(), 1024 if suite == "full" else 512, dev, s)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--suite", choices=("full", "curve"), default="curve")
    p.add_argument("--seeds", type=int, nargs="*", default=None)
    p.add_argument("--only", default="", help="comma-separated set names to run (default all of the suite)")
    p.add_argument("--tag", default="", help="label stored in each row (e.g. run and iteration)")
    p.add_argument("--out-dir", default="results/student_el")
    p.add_argument("--safety", type=float, default=None, help="knob students (hp knob) fly at this fixed safety value s in [0, 1] "
                   "(0 fastest, 1 safest) on every set; default: drawn per episode. Ignored by students without the knob")
    p.add_argument("--blank", action="store_true", help="memory ablation (27 Dec 2026): MemStudent/CountStudent fly with every old "
                   "still frame marked missing (MemStudentPolicy blank=True); rows record blank=true")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    if a.safety is not None:                       # every set builds its student through dronerl.student.student_policy (elem_eval,
        import dronerl.student as _st              # pl3_eval, split_eval import it inside their functions): pin the knob there
        _orig = _st.student_policy
        _st.student_policy = student_policy = lambda path, device, safety=None, **kw: _orig(path, device, a.safety if safety is None
                                                                                              else safety, **kw)
    if a.blank:                                    # same hook as --safety: every student is built through dronerl.student.student_policy
        import dronerl.student as _st
        _orig_b = _st.student_policy
        _st.student_policy = student_policy = lambda path, device, **kw: _orig_b(path, device, **{**kw, "blank": True})
    seeds = a.seeds or ([11, 12] if a.suite == "full" else [11])
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"{a.suite}.jsonl")
    only = set(a.only.split(",")) if a.only else None
    for ck in a.checkpoints:
        for kind, s, fn in jobs(ck, a.suite, seeds, a.device):
            if only and kind not in only:
                continue
            t = time.time()
            r = fn()
            row = dict(checkpoint=ck, tag=a.tag, set=kind, seed=s, machine=platform.node(), device=a.device, **({"safety": a.safety} if a.safety is not None else {}),
                       **({"blank": True} if a.blank else {}), **r)
            row["seconds"] = round(time.time() - t)
            print(json.dumps({k: v for k, v in row.items() if not isinstance(v, dict)}), flush=True)
            with open(out, "a") as f:
                f.write(json.dumps(row, default=float) + "\n")
