"""Attitude through the dive: does the pilot fly it inverted (the owner's style) or spin first and dive upright?

    python scripts/dive_attitude.py CKPT [CKPT ...] [--owner flights/dive] [--seed 11] [--device mps] [--plot OUT.png] [--out results/dive/attitude.jsonl]

Checkpoints fly the dive test set (results/dive/dive.pt, one episode per course, full difficulty, as scripts/dive_eval.py); only
flights that pass the dive's gate 1 count. Owner flights (format v2, --owner) are taken as recorded. Per pilot:
  * inverted_g1_g4: share of the time between passing gate 1 and passing the last flat gate (gate 4; or the end of the flight if it
    ends first) with body z pointing down (body z . world z < 0);
  * up_g1_g4: mean body z . world z over that window (+1 upright, -1 upside down);
  * roll_before_g1: total roll rotation (integral of |body roll rate|, degrees) in the 1 s before gate 1, and its signed sum;
    one full spin = 360;
  * roll_g1_g5: total |roll| rotation from gate 1 to gate 5 (or the end);
  * a profile: median body z . world z and median roll angle (atan2 of body y . world z, body z . world z: the bank about the body x
    axis, 0 upright, +-180 inverted) on a time grid from 1 s before gate 1 to 1 s after it.
"""
import argparse, json, math, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GRID = np.arange(-100, 101, 5)            # steps relative to the gate-1 pass


def rotm(q):
    w, x, y, z = (q[..., i] for i in range(4))
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def roll_rate(q, dt=0.01):
    """(T-1,) body roll rate (rad/s) between consecutive unit quaternions (w, x, y, z), body -> world."""
    a, b = q[:-1], q[1:]
    w1, x1, y1, z1 = (a[:, i] for i in range(4))
    w2, x2, y2, z2 = (b[:, i] for i in range(4))
    # d = conj(a) * b: rotation from frame a to frame b, in body a coordinates
    dw = w1 * w2 + x1 * x2 + y1 * y2 + z1 * z2
    dx = w1 * x2 - x1 * w2 - y1 * z2 + z1 * y2
    s = np.sign(dw + 1e-12)
    return 2 * s * dx / dt


def one(q, t1, t4, t5):
    """Metrics of one flight: q (T,4), t1/t4/t5 sample indices of the gate-1 / gate-4 / gate-5 pass (t4, t5 may be None)."""
    R = rotm(q)
    up = R[:, 2, 2]                                  # body z . world z
    bank = np.degrees(np.arctan2(R[:, 2, 1], R[:, 2, 2]))
    rr = np.abs(roll_rate(q)) * 0.01
    end4 = t4 if t4 is not None else len(q)
    end5 = t5 if t5 is not None else len(q)
    w = slice(t1, max(t1 + 1, end4))
    a = max(0, t1 - 100)
    prof_up = np.array([up[t1 + k] if 0 <= t1 + k < len(q) else np.nan for k in GRID])
    prof_bank = np.array([bank[t1 + k] if 0 <= t1 + k < len(q) else np.nan for k in GRID])
    return dict(inverted=float((up[w] < 0).mean()), up=float(up[w].mean()), roll_before=float(np.degrees(rr[a:t1].sum())),
                roll_before_signed=float(np.degrees((roll_rate(q) * 0.01)[a:t1].sum())), roll_dive=float(np.degrees(rr[t1:end5].sum()))), prof_up, prof_bank


def summarise(name, rows, profs):
    pu = np.stack([p[0] for p in profs])
    pb = np.stack([p[1] for p in profs])
    med = lambda k: round(float(np.median([r[k] for r in rows])), 3)
    out = dict(pilot=name, flights=len(rows), inverted_g1_g4=round(float(np.mean([r["inverted"] for r in rows])), 3),
               flights_mostly_inverted=round(float(np.mean([r["inverted"] > 0.5 for r in rows])), 3), up_g1_g4=med("up"),
               roll_before_g1_deg=med("roll_before"), roll_before_g1_signed_deg=med("roll_before_signed"), roll_g1_g5_deg=med("roll_dive"),
               spin_before_g1=round(float(np.mean([r["roll_before"] > 300 for r in rows])), 3))
    return out, np.nanmedian(pu, 0), np.nanmedian(np.abs(pb), 0)


def policy_flights(ckpt, seed, device):
    from dive_eval import element, load
    from dronerl.evaluate import evaluate
    from dronerl.policies import load_policy
    from dronerl.track import TrackCfg
    st = load()
    r, tr, env, ok, lap = evaluate(load_policy(ckpt, device), len(st.n_gates), 1.0, device, seed, course_cfg=TrackCfg(layout=st), record=True)
    has, k, h, last = element(st)
    gp, live = tr["gates_passed"].cpu(), tr["live"].cpu()
    quat = tr["quat"].cpu().double().numpy()
    got = tr["gates"].cpu().long()
    rows, profs = [], []
    for i in range(len(k)):
        if got[i] < k[i] + 1:
            continue
        first = lambda j: int(((gp[:, i] >= k[i] + j) & live[:, i]).float().argmax()) if got[i] >= k[i] + j else None
        T = int(live[:, i].sum())
        m, pu, pb = one(quat[:T, i], first(1), first(4), first(5))
        rows.append(m)
        profs.append((pu, pb))
    return rows, profs


def owner_flights(folder):
    from dronerl.demostarts import dive_gate_columns
    from dronerl.flights import load_flights
    _, fl = load_flights(folder)
    rows, profs = [], []
    for f in fl:
        if f.source != "human":
            continue
        cols = dive_gate_columns(f.course)
        j1 = int(np.argmax(cols))
        ng = np.asarray(f.next_gate)
        first = lambda j: int(np.argmax(ng >= j1 + j)) if f.gates >= j1 + j else None
        if first(1) is None:
            continue
        m, pu, pb = one(np.asarray(f.quat, dtype=np.float64), first(1), first(4), first(5))
        rows.append(m)
        profs.append((pu, pb))
    return rows, profs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="*")
    p.add_argument("--owner", default="")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--plot", default="")
    p.add_argument("--out", default="results/dive/attitude.jsonl")
    a = p.parse_args()
    curves = []
    todo = [(os.path.basename(c).replace(".pt", ""), lambda c=c: policy_flights(c, a.seed, a.device)) for c in a.checkpoints]
    if a.owner:
        todo.append(("owner", lambda: owner_flights(a.owner)))
    for name, get in todo:
        rows, profs = get()
        if not rows:
            print(json.dumps(dict(pilot=name, flights=0)))
            continue
        s, cu, cb = summarise(name, rows, profs)
        s["seed"] = a.seed if name != "owner" else None
        print(json.dumps(s), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(s) + "\n")
        curves.append((name, cu, cb, s["flights"]))
    if a.plot and curves:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        t = GRID / 100
        for name, cu, cb, n in curves:
            ax[0].plot(t, cu, label=f"{name} ({n})")
            ax[1].plot(t, cb, label=f"{name} ({n})")
        ax[0].axhline(0, color="k", lw=0.6)
        ax[0].set(xlabel="s after passing the dive's gate 1", ylabel="body z . world z (median)", title="+1 upright, -1 upside down")
        ax[1].set(xlabel="s after passing the dive's gate 1", ylabel="|bank| deg (median)", title="0 upright, 180 inverted")
        for x in ax:
            x.axvline(0, color="gray", lw=0.6, ls="--")
            x.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=110)
        print("plot", a.plot)


if __name__ == "__main__":
    main()
