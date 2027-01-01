"""Cuts a recorded flight (format v2) short, keeping the part before something went wrong, e.g. all gates passed and then a crash
into the ceiling because the drone was not braked. The original file is left alone unless --move-original.

    .venv-fly/bin/python scripts/trim_flight.py flights/gap_1.2_v0/20261218-150227_out_of_bounds.npz            # at the last gate
    .venv-fly/bin/python scripts/trim_flight.py FILE --gate 4        # just after gate 4
    .venv-fly/bin/python scripts/trim_flight.py FILE --seconds 12.5  # at 12.5 s

The cut keeps samples up to and including the command that passed the gate (or up to the given time); final_state becomes the
recorded state after that command, outcome "trimmed", and info records the original outcome and the cut. Samples after the last gate
are never used as training starts anyway; behaviour cloning uses every kept sample.
"""
import argparse, dataclasses, os, shutil, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.flights import load_flight, save_flight


def trim(f, gate=None, seconds=None):
    """The flight cut after the command that passed `gate` (1-based; default the last one passed) or after `seconds`."""
    passed = np.nonzero(np.diff(np.concatenate([f.next_gate, [f.gates]])) > 0)[0]     # command t passes a gate
    if seconds is not None:
        end = int(round(seconds * 100))
    else:
        g = f.gates if gate is None else gate
        if g < 1 or g > len(passed):
            raise SystemExit(f"the flight passed {len(passed)} gates; cannot cut at gate {g}")
        end = int(passed[g - 1]) + 1
    if not 20 <= end <= len(f):
        raise SystemExit(f"cut at sample {end} of {len(f)}: need at least 20 and at most all samples")
    final = f.sim_state[end] if end < len(f) else f.final_state
    gates = int(f.next_gate[end]) if end < len(f) else f.gates
    cut = {k: getattr(f, k)[:end] for k in ("pos", "quat", "vel", "omega", "action", "sim_state", "hist", "next_gate", "steps",
                                             "since_last", "raw", "wall")}
    info = dict(f.info, trimmed=dict(original_outcome=f.outcome, samples=len(f), kept=end))
    return dataclasses.replace(f, **cut, final_state=final, gates=gates, outcome="trimmed", info=info,
                               lap=f.lap if gates == f.n_gates else float("nan"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("flight")
    p.add_argument("--gate", type=int, default=None)
    p.add_argument("--seconds", type=float, default=None)
    p.add_argument("--out", default=None, help="default: next to the original, ending in _trimmed.npz")
    p.add_argument("--move-original", action="store_true", help="move the original to flights/_discarded/ afterwards")
    a = p.parse_args()
    f = load_flight(a.flight)
    t = trim(f, a.gate, a.seconds)
    out = a.out or a.flight[:-4] + "_trimmed.npz"
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; not overwritten")
    save_flight(out, t)
    print(f"{out}: {len(t) / 100:.2f} s of {len(f) / 100:.2f} s, {t.gates}/{t.n_gates} gates, was {f.outcome}")
    if a.move_original:
        folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(a.flight))), "_discarded", os.path.basename(os.path.dirname(os.path.abspath(a.flight))))
        os.makedirs(folder, exist_ok=True)
        shutil.move(a.flight, os.path.join(folder, os.path.basename(a.flight)))
        print("moved the original to", folder)


if __name__ == "__main__":
    main()
