"""Make courses from plain geometry: one JSON file and one top view per course. CPU only, no policy, no training.
python scripts/make_courses.py                                                 # every shape with its default size
python scripts/make_courses.py slalom spiral --gates 12 --leg 13 --obstacles 1 --variants 5 --out my_courses
Illegal courses are not written; their broken rules are printed and the exit code is 1.
Fly and film them:
python scripts/evaluate.py checkpoints/teacher.pt --course media/courses/slalom.json
python scripts/replay.py checkpoints/teacher.pt --course media/courses/slalom.json --out media/slalom"""
import argparse, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.courses import SHAPES, load, make, save
from dronerl.track import TrackCfg
from dronerl.video import top_view

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("shapes", nargs="*", help=f"any of {', '.join(SHAPES)}; default all")
p.add_argument("--gates", type=int, default=0, help="number of gates, default depends on the shape")
p.add_argument("--leg", type=float, default=12.0, help="metres between gates, 10 to 18")
p.add_argument("--obstacles", type=float, default=0.5, help="0 = none, 1 = up to three on every leg")
p.add_argument("--seed", type=int, default=0, help="obstacles; seeds above 0 also vary size, side and height")
p.add_argument("--variants", type=int, default=1, help="courses per shape, with consecutive seeds")
p.add_argument("--plain", action="store_true", help="orange gates and a blue finish instead of rainbow colours and symbols")
p.add_argument("--no-pictures", action="store_true")
p.add_argument("--out", default="media/courses")
a = p.parse_args()
if unknown := set(a.shapes) - set(SHAPES):
    p.error(f"unknown shape {', '.join(sorted(unknown))}; choose from {', '.join(SHAPES)}")
if a.gates and a.gates < TrackCfg.min_gates:
    p.error(f"at least {TrackCfg.min_gates} gates")
os.makedirs(a.out, exist_ok=True)
bad = 0
for shape in a.shapes or SHAPES:
    for seed in range(a.seed, a.seed + a.variants):
        name = shape + (f"_{a.gates}" if a.gates else "") + (f"_s{seed}" if a.variants > 1 or seed else "")
        path = os.path.join(a.out, name)
        t0 = time.perf_counter()
        st = make(shape, a.gates, a.leg, a.obstacles, seed)
        try:
            save(st, path + ".json", name, not a.plain)
        except ValueError as err:
            bad += 1
            print("REFUSED", err)
            continue
        t1 = time.perf_counter()
        if not a.no_pictures:
            top_view(load(path + ".json"), TrackCfg(marks=not a.plain), name).save(path + ".png")
        t2 = time.perf_counter()
        n, obst = int(st.n_gates[0]), int(st.cyl_on.sum() + st.box_on.sum())
        print(f"{path}.json  {n} gates, {obst} obstacles, course {1e3 * (t1 - t0):.0f} ms, picture {1e3 * (t2 - t1):.0f} ms")
sys.exit(bad > 0)
