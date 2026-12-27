"""Clips of a dive teacher on the dive test set (results/dive/dive.pt, scripts/dive_eval.py). Never overwrites a file.

    python scripts/dive_media.py CKPT --run dv1a --iter 300 --out media/dive_teacher_dv1a        # success / typical failure / best attempt
    python scripts/dive_media.py CKPT --run dv1a --iter 300 --out DIR --course 17 --name prog_    # one given course (progression clips)
    python scripts/dive_media.py --concat OUT.mp4 A.mp4 B.mp4 ...                               # join clips one after the other

Flies every course once (seed 11) and writes real-time clips (chase view, FPV inset, top-down map, HUD; numbered gates with LED strips,
the next gate flashing) from 1.5 s before the dive's gate 1 to 1.5 s after gate 5, or 0.8 s past the end of the flight:
- success: the successful flight (whole course) with the median element time (gate 1 to gate 5), if any;
- typical failure: a failed flight with the median number of gates passed among the failures (the earliest such course);
- best attempt: the flight that got furthest into the dive, the quickest element among those, unless it is the success already shown
  (then the next one).
Each clip is appended to OUT/flights.jsonl (run, iteration, course, outcome, reason, gates passed, the dive's gates, spacing) and the
whole-set numbers (success, element rate, per-gate rates) to OUT/summary.jsonl.
"""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dive_eval import element, load
from dronerl.course import Reason
from dronerl.track import TrackCfg

DT = 0.01


def concat(out, parts):
    import imageio.v2 as iio
    assert not os.path.exists(out), f"exists: {out}"
    w = iio.get_writer(out, fps=50, codec="libx264", quality=None, ffmpeg_params=["-crf", "19", "-pix_fmt", "yuv420p"])
    for p in parts:
        for fr in iio.get_reader(p):
            w.append_data(fr)
    w.close()
    print("wrote", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--run", default="")
    p.add_argument("--iter", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--course", type=int, default=None, help="render only this course")
    p.add_argument("--name", default="", help="file name prefix")
    p.add_argument("--concat", nargs="+", default=None, help="OUT.mp4 then the clips to join")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    if a.concat:
        concat(a.concat[0], a.concat[1:])
        sys.exit()
    os.makedirs(a.out, exist_ok=True)
    from dronerl.evaluate import evaluate, flight
    from dronerl.policies import load_policy
    from dronerl.video import write_replay
    st = load()
    n = len(st.n_gates)
    r, tr, env, ok, lap = evaluate(load_policy(a.checkpoint, a.device), n, 1.0, a.device, a.seed, course_cfg=TrackCfg(layout=st, numbers=True), record=True)
    has, k, h, last = element(st)
    gp, live, got, reason = tr["gates_passed"].cpu(), tr["live"].cpu(), tr["gates"].cpu().long(), tr["reason"].cpu()
    reached, done = got >= k, got >= k + 5
    step = lambda j: ((gp >= (k + j)[None]) & live).float().argmax(0)       # first step with k + j gates passed
    t1, t5 = step(0), step(5)
    t1 = torch.where(k == 0, 0, t1)
    end = live.sum(0)
    into = (got - k).clamp(min=-1, max=5)                                   # gates of the dive passed (-1: never reached gate 1)
    dur = torch.where(done, (t5 - t1).float() * DT, 1e9)
    summ = dict(run=a.run, iteration=a.iter, checkpoint=a.checkpoint, seed=a.seed, success=r["success_rate"],
                element_rate=round(float((done & reached).sum() / reached.sum().clamp(min=1)), 4),
                gate_rates=[round(float((got >= k + j + 1).sum() / (got >= k + j).sum().clamp(min=1)), 4) for j in range(5)])
    print(json.dumps(summ), flush=True)
    if a.course is None:
        with open(os.path.join(a.out, "summary.jsonl"), "a") as f:
            f.write(json.dumps(summ) + "\n")
    made = []

    def clip(i, kind):
        res = "success" if ok[i] else Reason(int(reason[i])).name
        name = f"{a.name}{a.run}_it{a.iter:04d}_{kind}_course{i}_{res}_dive{into[i].clamp(min=0)}of5.mp4"
        path = os.path.join(a.out, name)
        if os.path.exists(path):
            print("exists, skipped:", path)
            return
        g1 = int(k[i]) + 1
        title = (f"{a.run} iteration {a.iter}: {kind}, course {i}, dive gates {g1}-{g1 + 4} (flat spacing {float(h[i]):.1f} m), "
                 + ("success" if ok[i] else f"{res} after {int(got[i])} gates"))
        f = flight(tr, env, i, title)
        f["leds"] = True
        s0 = max(0, int(t1[i]) - 150)
        s1 = min(int(end[i]), int(t5[i]) + 150) if done[i] else int(end[i])
        s1 = max(s1, s0 + 50)
        for key in ("pos", "quat", "vel", "action", "gates_passed"):
            f[key] = f[key][s0:s1]
        write_replay(f, path, device=a.device)
        made.append(dict(file=name, run=a.run, iteration=a.iter, kind=kind, course=i, outcome=res, gates_passed=int(got[i]),
                         gates_total=int(st.n_gates[i]), dive_gates=[g1, g1 + 4], dive_gates_passed=int(into[i].clamp(min=0)),
                         spacing_m=round(float(h[i]), 2), element_s=None if not done[i] else round(float(dur[i]), 2),
                         seed=a.seed, checkpoint=a.checkpoint))
        print("wrote", path, flush=True)

    if a.course is not None:
        clip(a.course, "course")
    else:
        succ = [i for i in torch.argsort(torch.where(ok, dur, 1e9)).tolist() if ok[i]]
        pick = succ[len(succ) // 2] if succ else None
        if pick is not None:
            clip(pick, "success")
        fail = (~ok).nonzero()[:, 0]
        if len(fail):
            med = got[fail].float().median()
            i = int(fail[(got[fail].float() - med).abs().argmin()])
            clip(i, "typical_failure")
        score = into.float() * 1000 - torch.where(done, dur, 0.0)                    # furthest into the dive, then quickest
        for i in torch.argsort(score, descending=True).tolist():
            if i != pick:
                clip(i, "best_attempt")
                break
    with open(os.path.join(a.out, "flights.jsonl"), "a") as fh:
        for m in made:
            fh.write(json.dumps(m) + "\n")
