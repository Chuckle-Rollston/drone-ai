"""Stage 2: DAgger distillation of the teacher into a camera + IMU student.
python scripts/distill.py --name s2 --teacher checkpoints/teacher_vision.pt --arch old                     # the original student
python scripts/distill.py --name s2d --arch mem --graft checkpoints/student.pt --horizon 100 --chunks 16 \\
    --teacher checkpoints/teacher_vision.pt --long --long-teacher checkpoints/teacher_long.pt --fov 90 110

--arch mem trains MemStudent: newest frame + still frames from 2-10 s ago (dronerl/student.py). The frame ring buffer and the GRU
state are carried across training windows and cleared only when an episode resets. Old frames enter as cached, detached CNN features;
at the start of every iteration the cache is re-encoded with the current weights, so it always matches the net being trained.
With --long, a share of the envs fly long courses (--long-share) and the rest the two-gate course, each with its own teacher.

s2f (continue s2e on orange numbered gates with LEDs, teacher with a live route, generator-2 mix):
python scripts/distill.py --name s2f --arch count --init runs/s2e/best.pt --teacher runs/teachers/l1x_best.pt --long --long-share 1 \
    --window --leds --numbers --replan 10 --track gen=1 old_share=0.5 leg_cyl=5 leg_box=2 gap_share=0.15 ...
--init loads a checkpoint's weights into the same architecture (built from its hp) and keeps the warm-up schedule (--resume skips it).
A route-observing teacher (route_obs) gets its EnvCfg / TrackCfg overrides (policies.env_overrides) on its env group; --replan sets
its live route interval. --leds draws LED strips (student.GateLights: per-episode on/off, next-gate flash toggle, level, colour)."""
import argparse, json, math, os, shutil, subprocess, sys, time

import psutil
import torch

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, root)
import dataclasses

from dronerl.course import CourseCfg
from dronerl.env import EnvCfg, RaceEnv
from dronerl.evaluate import evaluate
from dronerl.physics import params_from
from dronerl.policies import env_overrides, load_teacher
from dronerl.student import (AUX_DIM, EXTRA_DIM, FRAME_EVERY, K_MAX, MARK_DIM, MEM_SLOTS, PASS_WINDOW, CountStudent, CountStudentPolicy,
                             GateCounter, GateLights, MemStudent, MemStudentPolicy, Sensors, Student, StudentPolicy, aux_targets, extra_targets,
                             mark_targets)
from dronerl.track import TrackCfg, TrackState
from dronerl.student import graft_knob, knob_feature, widen_hidden, replay_memory, loop_step_weight, weighted_mse

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--teacher", required=True, help="teacher for the two-gate course (and for long courses without --long-teacher)")
p.add_argument("--arch", choices=("old", "mem", "count"), default="mem", help="count: MemStudent + gate counter, pass detector, read head")
p.add_argument("--init-mem", default=None, help="--arch count: start from this MemStudent checkpoint (zero weights on the counter)")
p.add_argument("--numbers", action="store_true", help="numbered, colour-coded gates (CourseCfg.numbers) on both course types")
p.add_argument("--own-from", type=float, default=0.0, help="--arch count: share of episodes flown on the student's own counter at the start")
p.add_argument("--own-to", type=float, default=0.8, help="... and after --own-iters (scheduled sampling; the rest use the true count)")
p.add_argument("--own-iters", type=int, default=300)
p.add_argument("--inject", type=float, default=0.05, help="--arch count: share of episodes whose counter is pushed one gate wrong")
p.add_argument("--w-pass", type=float, default=0.5)
p.add_argument("--w-read", type=float, default=0.2)
p.add_argument("--enc", default="base", help="--arch mem: CNN (base | slim | dw), see student.encoder")
p.add_argument("--graft", default=None, help="--arch mem: start from this Student checkpoint (needs --enc base)")
p.add_argument("--envs", type=int, default=1024)
p.add_argument("--horizon", type=int, default=48, help="training window in steps; multiple of FRAME_EVERY")
p.add_argument("--iters", type=int, default=6000)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--chunks", type=int, default=4, help="minibatches per epoch, split by env")
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--warm", type=int, default=150, help="iterations over which the teacher's share of control fades to 0")
p.add_argument("--difficulty", type=float, default=1.0)
p.add_argument("--resume", default=None)
p.add_argument("--eval-every", type=int, default=200)
p.add_argument("--eval-episodes", type=int, default=512)
p.add_argument("--max-rss-gb", type=float, default=44)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--long", action="store_true", help="long courses; needs a teacher trained on them")
p.add_argument("--long-share", type=float, default=1.0, help="with --long: share of envs on long courses, the rest fly the two-gate course")
p.add_argument("--long-teacher", default=None, help="with --long: teacher for the long courses (default --teacher)")
p.add_argument("--max-gates", type=int, default=12, help="with --long: the renderer's cost grows with this")
p.add_argument("--marks", action="store_true", help="with --long: rainbow gates with symbols, and the next gate's mark as an extra target")
p.add_argument("--window", action="store_true", help="--arch mem, long courses: draw only the objects near the drone (~5x faster frames)")
p.add_argument("--fov", type=float, nargs=2, default=None, help="horizontal FOV range in degrees, drawn per episode (default: fixed 100)")
p.add_argument("--tilt", type=float, nargs=2, default=None, help="camera uptilt range in degrees, drawn per episode (default: fixed 45)")
p.add_argument("--cam-noise", type=float, nargs=2, default=(0.0, 0.0), help="std (deg) of the FOV and tilt given to the net (--arch mem)")
p.add_argument("--init", default=None, help="start from this student checkpoint's weights (same architecture, warm-up kept)")
p.add_argument("--near", type=int, nargs=2, default=None, help="with --window: draw only the nearest N cylinders and M boxes that are on")
p.add_argument("--grow", type=int, default=1, help="--arch mem/count: 2 = 192 px camera with a function-preserving input layer "
               "(MemStudent grow); --init from a 96 px checkpoint keeps its behaviour at the start")
p.add_argument("--grow-lr-mult", type=float, default=3.0, help="learning-rate factor for the layers added by --grow")
p.add_argument("--leds", action="store_true", help="LED strips on the gates, next gate flashing on a per-episode toggle (GateLights)")
p.add_argument("--replan", type=int, default=None, help="route teachers: live route every N steps (EnvCfg.route_replan)")
p.add_argument("--track", nargs="*", default=[], help="TrackCfg overrides for the long courses, e.g. gen=1 old_share=0.5 leg_cyl=5")
p.add_argument("--set", nargs="*", default=[], help="EnvCfg overrides for every group, e.g. bank_steps=7200")
p.add_argument("--pair-next-ramp", type=int, default=0, help="gate pairs: pair_next rises from --pair-next-from to the --track value "
               "over this many iterations (takes effect at bank renewals), as train.py")
p.add_argument("--pair-next-from", type=float, default=0.05)
p.add_argument("--save-every", type=int, default=0, help="also keep ckpt_<iter>.pt every this many iterations")
p.add_argument("--loop-weight", type=float, default=1.0, help="imitation-loss weight of steps heading for the second visit of a "
               "same-gate power loop (student.loop_step_weight); 1 = off, as before")
p.add_argument("--sel-extra", action="store_true", help="selection eval also flies the level gap course without poles (success and "
               "height drift, gaps.height_drift) and the loop test set (loop rate); score += 0.25 * each")
p.add_argument("--sel-elem", type=int, default=0, help="with --sel-extra: drop the same-gate loop term and instead fly this many "
               "courses of an elements mix (scripts/elem_eval 'everything' recipe, own seed 4747, not a test set); score += 0.25 * success + 0.5 * gate pass rate")
p.add_argument("--knob", action="store_true", help="--arch mem/count: the safety knob (26 Dec 2026). The student gets env.safety as the "
               "last column of its vector input (zero-initialised weights: --init from a checkpoint without it flies identically at first); "
               "every teacher must be knob-aware (trained with EnvCfg.safety) and labels at the same per-episode value. Episodes draw s "
               "as the teacher's EnvCfg (safety_ends at 0 or 1, else uniform); selection evals draw it too")
p.add_argument("--phys", nargs="*", default=[], help="override QuadParams fields, e.g. latency_walk=0.004 latency_jitter=0.002 tw_range=4,8")
p.add_argument("--mem-grad", action="store_true", help="--arch mem/count (27 Dec 2026): train the CNN through the old still "
               "frames too. The ring buffer at each window start is re-encoded with gradients and the frames stored during the window "
               "reuse their (gradient-carrying) encodings (student.replay_memory); default: cached detached features")
p.add_argument("--widen", type=int, default=0, help="--init with --arch mem/count: widen the GRU to this many units, function-preserving "
               "(student.widen_hidden: the widened net flies exactly as the checkpoint; 27 Dec 2026)")
p.add_argument("--seed", type=int, default=0, help="run seed: torch seed and environment/sensor seeds offset by 1000*seed (0 = the "
               "historical runs, bit-identical)")
p.add_argument("--compile", action="store_true", help="MPS: torch.compile the environments' per-step code (sets DRONERL_COMPILE=1, "
               "as train.py --compile). The Metal renderer, physics and course kernels are on by default on MPS; DRONERL_FUSED=0 "
               "turns every fused path off")
a = p.parse_args()
if a.compile:
    os.environ["DRONERL_COMPILE"] = "1"

assert a.horizon % FRAME_EVERY == 0
mem = a.arch in ("mem", "count")
count = a.arch == "count"
if a.marks and not a.long:
    p.error("--marks needs --long")
if a.graft and (not mem or a.enc != "base"):
    p.error("--graft needs --arch mem --enc base")
if a.knob and not mem:
    p.error("--knob needs --arch mem or count")
out = os.path.join("runs", a.name)
os.makedirs(out, exist_ok=True)
shutil.copytree(os.path.join(root, "dronerl"), os.path.join(out, "src"), dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
try:
    a.git = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=root, capture_output=True, text=True).stdout.strip()
except OSError:
    a.git = None
json.dump(vars(a), open(os.path.join(out, "args.json"), "w"), indent=1)
print("args", json.dumps(vars(a)), flush=True)
torch.manual_seed(a.seed)
dev = torch.device(a.device)

params = params_from(a.phys)
cam = dict(fov=tuple(a.fov) if a.fov else None, tilt=tuple(a.tilt) if a.tilt else None, cam_noise=tuple(a.cam_noise))
win = dict(window=a.window) if mem else {}
if a.near:
    win["near"] = tuple(a.near)
if a.leds:
    if not mem:
        p.error("--leds needs --arch mem or count")
    win["leds"] = GateLights()


def cfg_kw(items, cls):
    out = {}
    for kv in items:
        k, v = kv.split("=")
        old = getattr(cls(), k)
        out[k] = (v in ("1", "true", "True") if isinstance(old, bool) else tuple(float(x) for x in v.split(",")) if isinstance(old, tuple)
                  else type(old)(float(v)))
    return out


env_set = cfg_kw(a.set, EnvCfg)


def track_kw(items):
    kw = cfg_kw(items, TrackCfg)
    if a.pair_next_ramp:                    # the first bank already starts low
        global pn_final
        pn_final, kw["pair_next"] = kw.get("pair_next", TrackCfg().pair_next), a.pair_next_from
    return kw


def _unused(items):
    out = {}
    for kv in items:
        k, v = kv.split("=")
        old = getattr(TrackCfg(), k)
        out[k] = tuple(float(x) for x in v.split(",")) if isinstance(old, tuple) else type(old)(float(v)) if not isinstance(old, bool) else v in ("1", "true", "True")
    return out


class Group:
    """One RaceEnv (two-gate or long) with its own sensors and teacher."""

    def __init__(self, n, ccfg, teacher_path, seed):
        self.teacher, ck = load_teacher(teacher_path, a.device)
        ov = env_overrides(ck)                          # what a route-observing teacher's observation needs
        if ov and a.replan is not None:
            ov["route_replan"] = a.replan
        tk = {k: ov.pop(k) for k in ("ref_inflate", "ref_inflate_min") if k in ov}
        if a.knob and not ov.get("safety"):
            raise SystemExit(f"--knob: {teacher_path} was not trained with the safety knob (EnvCfg.safety)")
        if not a.knob and ov.pop("safety", False):   # a knob teacher for a student without the knob: label at the neutral value
            ov["safety"], ov["safety_fixed"] = True, 0.5
        if set(ov) - {"safety", "safety_fixed", "safety_obs"} and not isinstance(ccfg, TrackCfg):
            raise SystemExit(f"{teacher_path} observes the route, which exists on long courses only")
        if tk:
            ccfg = dataclasses.replace(ccfg, **tk)
        self.ccfg, self.ecfg = ccfg, dataclasses.replace(EnvCfg(), **env_set, **ov)
        print("group", type(ccfg).__name__, n, "teacher", teacher_path, "env overrides", ov, "track", tk, flush=True)
        self.env = env = RaceEnv(n, a.device, self.ecfg, course_cfg=ccfg, params=params, seed=seed)
        env.max_difficulty = a.difficulty
        if env.long:
            env.renew_bank()
        env.reset_mask(torch.ones(n, dtype=torch.bool, device=dev))
        self.obs, _ = env.observe()
        self.sens = Sensors(env, seed=seed + 1, memory=mem, img=96 * a.grow, **(cam if mem else dict(fov=cam["fov"], tilt=cam["tilt"])), **win)
        self.done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.passed = torch.zeros(n, dtype=torch.bool, device=dev)

    def targets(self):
        x = [aux_targets(self.env)]
        if a.marks:
            x.append(mark_targets(self.env))
        if mem:
            x.append(extra_targets(self.obs))
        return torch.cat(x, 1)

    def inputs(self):
        v = self.sens.vec()
        v = torch.cat([v, self.sens.cam()], 1) if mem else v
        return torch.cat([v, knob_feature(self.env.safety)], 1) if a.knob else v   # the knob, last (the teacher sees the same s)


n_long = round(a.envs * a.long_share) if a.long else 0
groups = []
if n_long < a.envs:
    groups.append(Group(a.envs - n_long, CourseCfg(numbers=True) if a.numbers else None, a.teacher, 100 + 1000 * a.seed))
if n_long:
    groups.append(Group(n_long, TrackCfg(max_gates=a.max_gates, marks=a.marks, numbers=a.numbers, **track_kw(a.track)),
                        a.long_teacher or a.teacher, 200 + 1000 * a.seed))
cat = lambda xs: xs[0] if len(xs) == 1 else torch.cat(xs)
aux_dim = AUX_DIM + MARK_DIM * a.marks
gk = dict(grow=a.grow) if a.grow != 1 else {}
if a.init:
    init_hp = torch.load(a.init, map_location="cpu", weights_only=False)["hp"]
    if init_hp.get("action_refinement", False):
        gk["action_refinement"] = True
if a.knob:
    gk["knob"] = True
if a.widen:
    gk["hidden"] = a.widen
net = (CountStudent(aux=aux_dim + EXTRA_DIM, enc=a.enc, **gk) if count else MemStudent(aux=aux_dim + EXTRA_DIM, enc=a.enc, **gk) if mem
       else Student(aux=aux_dim)).to(dev)
if a.init:                                  # same architecture as the checkpoint, its weights, fresh schedule
    ck = torch.load(a.init, map_location=dev, weights_only=False)
    want = {k: v for k, v in ck["hp"].items() if k != "arch" and not (a.widen and k == "hidden")}
    if ck["hp"].get("arch", "old") != a.arch or {k: net.hp.get(k) for k in want} != want:
        sys.exit(f"--init {a.init}: hp {ck['hp']} differ from the net built here {net.hp}")
    sd = ck["net"]
    if a.knob and not ck["hp"].get("knob"):                 # the knob added to a checkpoint without it: one zero input column
        sd = graft_knob(sd)
        print("knob grafted onto", a.init, "(zero column in vec.0.weight)", flush=True)
    if a.widen and ck["hp"].get("hidden", 256) != a.widen:  # wider GRU, function-preserving (new units read out through zero columns)
        sd = widen_hidden(sd, a.widen, torch.Generator().manual_seed(1234 + a.seed))
        print("GRU widened", ck["hp"].get("hidden", 256), "->", a.widen, "(function-preserving)", flush=True)
    res = net.load_state_dict(sd, strict=False)             # growing: only the new input layer is missing (kept at its init)
    if res.unexpected_keys or any(not k.startswith(("pre_", "det_in")) for k in res.missing_keys):
        sys.exit(f"--init {a.init}: unexpected {res.unexpected_keys}, missing {res.missing_keys}")
    if res.missing_keys:
        print("grown from a 96 px net; new layers", res.missing_keys, flush=True)
    print("init from", a.init, "iteration", ck.get("it"), flush=True)
if a.init_mem:
    ck = torch.load(a.init_mem, map_location=dev, weights_only=False)
    old = MemStudent(**{k: v for k, v in ck["hp"].items() if k != "arch"}).to(dev)
    old.load_state_dict(ck["net"])
    net.graft_mem(old)
if a.graft:
    ck = torch.load(a.graft, map_location=dev, weights_only=False)
    old = Student(**ck["hp"]).to(dev)
    old.load_state_dict(ck["net"])
    net.graft(old)
if a.resume:
    net.load_state_dict(torch.load(a.resume, map_location=dev, weights_only=False)["net"])
grown = a.grow != 1
if grown:                                   # the layers added by growth learn faster (--grow-lr-mult)
    new = {id(q) for q in net.grow_params()}
    opt = torch.optim.AdamW([dict(params=[q for q in net.parameters() if id(q) not in new]),
                             dict(params=net.grow_params(), lr=a.lr * a.grow_lr_mult)], lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(i, a.iters) / a.iters)))
else:
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, a.lr * 0.05)
h = torch.zeros(a.envs, net.hp["hidden"], device=dev)
best, t0 = -1e9, time.time()
use_teacher = torch.ones(a.envs, dtype=torch.bool, device=dev)
log = open(os.path.join(out, "metrics.jsonl"), "a")
idx = torch.arange(MEM_SLOTS, device=dev)


def save(path, **kw):
    torch.save(dict(net=net.state_dict(), hp=net.hp, kind="student", teacher=a.teacher, args=vars(a), **kw), path + ".tmp")
    os.replace(path + ".tmp", path)


def policy():
    pol = CountStudentPolicy(net, **cam, **win) if count else MemStudentPolicy(net, **cam, **win) if mem else StudentPolicy(net)
    if a.knob:                                  # selection evals: the knob drawn per episode as in training
        pol.env_overrides = dict(safety=True)
    return pol


if count:                                   # the student's own counter, and per episode: own or true counter, injected error
    gc = GateCounter(a.envs, dev)
    own = torch.zeros(a.envs, dtype=torch.bool, device=dev)
    inj = torch.zeros(a.envs, dtype=torch.bool, device=dev)
    inj_at = torch.zeros(a.envs, dtype=torch.long, device=dev)
    inj_sign = torch.ones(a.envs, dtype=torch.long, device=dev)
    since = torch.full((a.envs,), 1000, dtype=torch.long, device=dev)       # steps since the last true pass event


def draw_episode(mask, p_own):
    global own, inj, inj_at, inj_sign
    r = torch.rand(a.envs, 4, device=dev)
    new_inj = r[:, 1] < a.inject
    inj = torch.where(mask, new_inj, inj)
    own = torch.where(mask, (r[:, 0] < p_own) | new_inj, own)               # an injected error is only meaningful on the own counter
    inj_at = torch.where(mask, 50 + (r[:, 2] * 450).long(), inj_at)
    inj_sign = torch.where(mask, torch.where(r[:, 3] < 0.5, -1, 1), inj_sign)


@torch.no_grad()
def encode_memory():
    """CNN features of every frame in the ring buffers, with the current weights. (N, MEM_SLOTS, feat)"""
    img = cat([g.sens.mem_img for g in groups]).flatten(0, 1)
    return torch.cat([net.encode(x) for x in img.split(4096)]).view(a.envs, MEM_SLOTS, -1)


def memory():
    slot, valid, age = (cat(x) for x in zip(*(g.sens.memory_index(net.ages) for g in groups)))
    if a.mem_grad:
        slots.append(slot)
    return cache.gather(1, slot[..., None].expand(-1, -1, cache.shape[2])), valid, age


def sel_extra(ev):
    """--sel-extra: level gap course without poles (dronerl.gaps, 8 variants) and the loop test set (results/loops/loops.pt)."""
    from dronerl.gaps import gap_course, height_drift
    from dronerl.track import loop_legs
    E = a.eval_episodes
    built = [gap_course(None, v) for v in range(8)]
    st = TrackState(**{k: torch.cat([getattr(s, k) for s, _ in built]) for k in vars(built[0][0])})
    e, tr, _, _, _ = evaluate(policy(), E, 1.0, a.device, seed=777, course_cfg=TrackCfg(layout=st, numbers=a.numbers), record=True)
    drift = height_drift(tr["pos"], tr["live"], tr["gates_passed"], st, torch.arange(E) % 8)
    ev["level_nopole"] = dict(success_rate=e["success_rate"], height_drift_m=drift)
    print("EVAL level_nopole", json.dumps({k: round(v, 3) for k, v in ev["level_nopole"].items()}), flush=True)
    if a.sel_elem:                                  # student-el: elements instead of the same-gate loop (kept out of student mixes)
        e3 = evaluate(policy(), len(sel_courses.n_gates), 1.0, a.device, seed=777,
                      course_cfg=TrackCfg(layout=sel_courses, numbers=a.numbers))
        ev["sel_elem"] = {k: e3[k] for k in ("success_rate", "gate_pass_rate", "s_per_gate") if k in e3}
        print("EVAL sel_elem", json.dumps({k: round(v, 3) for k, v in ev["sel_elem"].items() if v is not None}), flush=True)
        return 0.25 * e["success_rate"] + 0.25 * e3["success_rate"] + 0.5 * e3["gate_pass_rate"]
    ls = TrackState(**torch.load("results/loops/loops.pt", weights_only=False)["state"])
    ls = TrackState(**{k: v[:E] for k, v in vars(ls).items()})
    e2, tr2, _, _, _ = evaluate(policy(), E, 1.0, a.device, seed=777, course_cfg=TrackCfg(layout=ls, numbers=a.numbers), record=True)
    J = loop_legs(ls).float().argmax(1)
    got = tr2["gates"].long()
    rate = float((got >= J + 1).sum() / (got >= J).sum().clamp(min=1))
    ev["loops"] = dict(success_rate=e2["success_rate"], loop_rate=rate, reached=int((got >= J).sum()))
    print("EVAL loops", json.dumps({k: round(v, 3) for k, v in ev["loops"].items()}), flush=True)
    return 0.25 * e["success_rate"] + 0.25 * rate


def run_eval(it):
    """Selection eval (seed 777, random lens); best.pt by score. With --init it also runs once before training (it 0)."""
    global best
    net.eval()
    score, ev = 0.0, {}
    for g in groups:                                # the selection score weighs both course types equally
        e = evaluate(policy(), a.eval_episodes, 1.0, a.device, seed=777, course_cfg=g.ccfg)
        tag = "long" if g.env.long else "two"
        ev[tag] = e
        score += (e["success_rate"] - 0.05 * (e["avg_lap_s"] or 10) / (e.get("gates_avg") or 2) * 2) / len(groups)
        print(f"EVAL {tag} d=1", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()
                                             if k != "success_by_gates"}), flush=True)
    if a.sel_extra:
        score += sel_extra(ev)
    print("EVAL score", round(score, 4), flush=True)
    log.write(json.dumps(dict(it=it, eval=ev, score=score)) + "\n"); log.flush()
    if it > 0 and score > best:
        best = score
        save(os.path.join(out, "best.pt"), it=it, eval=ev)


sel_courses = None
if a.sel_elem:                                      # fixed selection courses with every element and motion kind (CPU, built once)
    sys.path.insert(0, os.path.join(root, "scripts"))
    import elem_eval
    from dronerl.track import as_moving, pad_state
    _st = elem_eval._take(elem_eval._draw(a.sel_elem + a.sel_elem // 10 + 8, 4747, ldl_share=0.35, hg_share=0.2, mloop_share=0.3,
                                          pl3_share=0.3, split_share=0.5, split_pl3=True, hp_share=0.3, vmove_share=0.5, mg_share=0.4,
                                          move_share=0.2, long_share=0.2), a.sel_elem)
    sel_courses = pad_state(as_moving(_st), elem_eval.G)
    print("sel_elem courses", a.sel_elem, "gates", float(sel_courses.n_gates.float().mean()), flush=True)

if a.init:
    run_eval(0)


for it in range(1, a.iters + 1):
    if a.pair_next_ramp and it <= a.pair_next_ramp + 25 and (it - 1) % 25 == 0:
        x = min(1.0, (it - 1) / a.pair_next_ramp)
        for g in groups:
            if g.env.long:
                g.env.course.cfg.pair_next = g.ccfg.pair_next = (1 - x) * a.pair_next_from + x * pn_final
                print(f"pair_next {g.ccfg.pair_next:.3f}", flush=True)
    beta = 0.0 if a.resume else max(0.0, 1 - it / max(a.warm, 1e-9))
    imgs, vecs, acts, auxs, resets, mems, valids, ages = [], [], [], [], [], [], [], []
    ctrs, plabs, rlabs = [], [], []
    wts = []
    p_own = a.own_from + (a.own_to - a.own_from) * min(1.0, it / max(a.own_iters, 1))
    if count and it == 1:
        draw_episode(torch.ones(a.envs, dtype=torch.bool, device=dev), p_own)
    ctr_ok = torch.zeros(2, device=dev)
    h0 = h.clone()
    net.eval()
    with torch.no_grad():
        if mem:
            cache = encode_memory()
        if a.mem_grad:
            MI0, puts, slots, chk_f = cat([g.sens.mem_img for g in groups]), [], [], []
            chk_m0 = cache.clone() if it == 1 else None
        for t in range(a.horizon):                      # horizon is a multiple of FRAME_EVERY, so images align
            if t % FRAME_EVERY == 0:
                img = cat([g.sens.img for g in groups])
                imgs.append(img)
                feat = net.encode(img)
                if mem:                                 # the frame just delivered may be a new still frame: cache its feature
                    cap, slot = (cat(x) for x in zip(*((g.sens.captured, g.sens.cap_slot) for g in groups)))
                    put = cap[:, None] & (idx[None] == slot[:, None])
                    cache = torch.where(put[..., None], feat[:, None], cache)
                    if a.mem_grad:
                        puts.append(put)
                        if it == 1:
                            chk_f.append(feat)
            v = cat([g.inputs() for g in groups])
            done = cat([g.done for g in groups])
            resets.append(done)
            h = h * (~done)[:, None]
            if count:
                true_k, goal = cat([g.env.next_gate for g in groups]), cat([g.env.goal for g in groups])
                steps = cat([g.env.steps for g in groups])
                hit = own & inj & (steps == inj_at)                         # push the counter one gate wrong
                gc.k = torch.minimum((gc.k + torch.where(hit, inj_sign, 0)).clamp(min=0), goal)
                kf = torch.where(own, gc.k, true_k)
                ctr = net.ctr(kf, goal)
                ctrs.append(ctr)
                plabs.append(((since >= 1) & (since <= PASS_WINDOW)).float())
                rlabs.append(true_k.clamp(max=K_MAX))
                ctr_ok += torch.stack([((kf == true_k) & own).float().sum(), own.float().sum()])
                m = memory()
                mems.append(m[0]); valids.append(m[1]); ages.append(m[2])
                mu, h = net.core(feat, v, h, *m, ctr=ctr)
                pl, rl = net.heads(h, v, feat)
                gc.update(pl, rl, goal)
            elif mem:
                m = memory()
                mems.append(m[0]); valids.append(m[1]); ages.append(m[2])
                mu, h = net.core(feat, v, h, *m)
            else:
                mu, h = net.core(feat, v, h)
            ta = cat([g.teacher.act_mean(g.obs).clamp(-1, 1) for g in groups])
            vecs.append(v); acts.append(ta); auxs.append(cat([g.targets() for g in groups]))
            if a.loop_weight != 1:
                wts.append(cat([loop_step_weight(g.env.course.state, g.env.next_gate, a.loop_weight) if g.env.long
                                else torch.ones(g.env.n, device=dev) for g in groups]))
            act = torch.where(use_teacher[:, None], ta, mu) + 0.05 * torch.randn_like(mu)
            k = 0
            for g in groups:
                g.obs, _, _, g.done, _, info = g.env.step(act[k:k + g.env.n])
                g.passed = info["passed"]
                k += g.env.n
            done = cat([g.done for g in groups])
            if count:
                passed = cat([g.passed for g in groups])
                since = torch.where(done, 1000, torch.where(passed, 1, since + 1))
                gc.reset(done)
                gc.k = torch.where(done, cat([g.env.next_gate for g in groups]), gc.k)    # in-flight (mid_start) resets begin past gate 0
                draw_episode(done, p_own)
                gc.k = torch.where(own, gc.k, cat([g.env.next_gate for g in groups]))
            use_teacher = torch.where(done, torch.rand(a.envs, device=dev) < beta, use_teacher)
            for g in groups:
                g.sens.tick(g.done)
    I, V, A, X, Z = (torch.stack(x) for x in (imgs, vecs, acts, auxs, resets))
    W = torch.stack(wts) if wts else None
    if mem:
        M, Q, G = (torch.stack(x) for x in (mems, valids, ages))
        del cache
        if a.mem_grad:
            PUT, SL = torch.stack(puts), torch.stack(slots)
            if it == 1:                                 # the replay must rebuild exactly what the rollout read
                err = (replay_memory(chk_m0, torch.stack(chk_f), PUT, SL) - M).abs().max().item()
                print(f"mem-grad replay check: max |replay - rollout| = {err:.2e}", flush=True)
                if err > 1e-4:
                    sys.exit("mem-grad replay does not match the rollout memory")
            del M, mems, puts, slots, chk_f
            mems = []
    if count:
        C, PL, RL = (torch.stack(x) for x in (ctrs, plabs, rlabs))
    net.train()
    tot = torch.zeros(4, device=dev)
    for _ in range(a.epochs):
        for j in torch.randperm(a.envs, device=dev).chunk(a.chunks):
            f = net.encode(I[:, j].flatten(0, 1)).view(len(imgs), len(j), -1)
            lp = lr = torch.zeros((), device=dev)
            if mem:                                     # the same as the loop below, with the h-free parts batched over time
                fr = f.repeat_interleave(FRAME_EVERY, 0)
                if a.mem_grad:
                    m0 = net.encode(MI0[j].flatten(0, 1)).view(len(j), MEM_SLOTS, -1)
                    Mj = replay_memory(m0, f, PUT[:, j], SL[:, j])
                else:
                    Mj = M[:, j]
                mu, hs = net.unroll(fr, V[:, j], h0[j], Mj, Q[:, j], G[:, j], Z[:, j], ctr=C[:, j] if count else None)
                la = (mu - A[:, j]).square().mean() if W is None else weighted_mse(mu, A[:, j], W[:, j])
                lx = (net.aux(hs) - X[:, j]).square().mean()
                if count:
                    pl, rl = net.heads(hs, V[:, j], fr)
                    lp = torch.nn.functional.binary_cross_entropy_with_logits(pl, PL[:, j])
                    lr = torch.nn.functional.cross_entropy(rl.flatten(0, 1), RL[:, j].flatten())
            else:
                hh, la, lx = h0[j], 0.0, 0.0
                for t in range(a.horizon):
                    hh = hh * (~Z[t, j])[:, None]
                    mu, hh = net.core(f[t // FRAME_EVERY], V[t, j], hh)
                    la = la + (mu - A[t, j]).square().mean()
                    lx = lx + (net.aux(hh) - X[t, j]).square().mean()
                la, lx = la / a.horizon, lx / a.horizon
            opt.zero_grad(set_to_none=True)
            (la + 0.5 * lx + a.w_pass * lp + a.w_read * lr).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += torch.stack([la.detach(), lx.detach(), lp.detach(), lr.detach()]) / (a.epochs * a.chunks)
    loop_share_steps = float((W > 1).float().mean()) if W is not None else 0.0
    if a.mem_grad:
        del MI0, PUT, SL
    del I, V, A, X, Z, W, wts, imgs, vecs, acts, auxs, resets, mems, valids, ages, ctrs, plabs, rlabs
    sched.step()
    if it % 10 == 0:
        la, lx, lp, lr = tot.tolist()
        rss, gpu = psutil.Process().memory_info().rss / 1e9, torch.mps.driver_allocated_memory() / 1e9 if dev.type == "mps" else 0.0
        row = dict(it=it, t=round(time.time() - t0), beta=round(beta, 2), act_loss=la, aux_loss=lx, rss=rss, gpu=gpu)
        if a.loop_weight != 1:
            row.update(loop_steps=loop_share_steps)
        if grown:                           # is the detail path being used? (det_in starts at 0; the old first conv for scale)
            row.update(det_in_norm=net.det_in.weight.norm().item(), pre_det_norm=net.pre_det.weight.norm().item(),
                       pre_avg_dev=(net.pre_avg.weight - 0.25).norm().item(), conv1_norm=net.cnn[0].weight.norm().item())
        msg = f"it {it} t {row['t']}s beta {beta:.2f} act {la:.4f} aux {lx:.4f}"
        if grown:
            msg += f" det_in {row['det_in_norm']:.4f} pre_det {row['pre_det_norm']:.3f}"
        if count:
            ok, n_own = ctr_ok.tolist()
            row.update(pass_loss=lp, read_loss=lr, p_own=p_own, own_counter_right=ok / max(n_own, 1))
            msg += f" pass {lp:.4f} read {lr:.4f} own {p_own:.2f} counter-right {ok / max(n_own, 1):.3f}"
        for g in groups:
            s, tag = g.env.pop_stats(), "long" if g.env.long else "two"
            row[tag] = s
            msg += f" | {tag} succ {s['success']:.3f} crash {s['crash']:.3f} miss {s['miss']:.3f} gates {s['gates']:.2f} lap {s['lap']:.2f}"
        if a.loop_weight != 1:
            msg += f" | loop steps {loop_share_steps:.4f}"
        log.write(json.dumps(row) + "\n"); log.flush()
        print(msg + f" | rss {rss:.1f} gpu {gpu:.1f}", flush=True)
        if not la == la:
            sys.exit("NaN loss")
        if rss + gpu > a.max_rss_gb:
            save(os.path.join(out, "last.pt"), it=it)
            sys.exit("memory limit reached")
    if a.save_every and it % a.save_every == 0:
        save(os.path.join(out, f"ckpt_{it:05d}.pt"), it=it)
    if it % a.eval_every == 0 or it == a.iters:
        save(os.path.join(out, "last.pt"), it=it)
        run_eval(it)

