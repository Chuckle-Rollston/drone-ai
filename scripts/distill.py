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
import argparse, json, os, shutil, subprocess, sys, time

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
from dronerl.track import TrackCfg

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
p.add_argument("--leds", action="store_true", help="LED strips on the gates, next gate flashing on a per-episode toggle (GateLights)")
p.add_argument("--replan", type=int, default=None, help="route teachers: live route every N steps (EnvCfg.route_replan)")
p.add_argument("--track", nargs="*", default=[], help="TrackCfg overrides for the long courses, e.g. gen=1 old_share=0.5 leg_cyl=5")
p.add_argument("--set", nargs="*", default=[], help="EnvCfg overrides for every group, e.g. bank_steps=7200")
p.add_argument("--save-every", type=int, default=0, help="also keep ckpt_<iter>.pt every this many iterations")
p.add_argument("--phys", nargs="*", default=[], help="override QuadParams fields, e.g. latency_walk=0.004 latency_jitter=0.002 tw_range=4,8")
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
out = os.path.join("runs", a.name)
os.makedirs(out, exist_ok=True)
shutil.copytree(os.path.join(root, "dronerl"), os.path.join(out, "src"), dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
try:
    a.git = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=root, capture_output=True, text=True).stdout.strip()
except OSError:
    a.git = None
json.dump(vars(a), open(os.path.join(out, "args.json"), "w"), indent=1)
print("args", json.dumps(vars(a)), flush=True)
torch.manual_seed(0)
dev = torch.device(a.device)

params = params_from(a.phys)
cam = dict(fov=tuple(a.fov) if a.fov else None, tilt=tuple(a.tilt) if a.tilt else None, cam_noise=tuple(a.cam_noise))
win = dict(window=a.window) if mem else {}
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
    return cfg_kw(items, TrackCfg)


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
        if ov and not isinstance(ccfg, TrackCfg):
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
        self.sens = Sensors(env, seed=seed + 1, memory=mem, **(cam if mem else dict(fov=cam["fov"], tilt=cam["tilt"])), **win)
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
        return torch.cat([v, self.sens.cam()], 1) if mem else v


n_long = round(a.envs * a.long_share) if a.long else 0
groups = []
if n_long < a.envs:
    groups.append(Group(a.envs - n_long, CourseCfg(numbers=True) if a.numbers else None, a.teacher, 100))
if n_long:
    groups.append(Group(n_long, TrackCfg(max_gates=a.max_gates, marks=a.marks, numbers=a.numbers, **track_kw(a.track)),
                        a.long_teacher or a.teacher, 200))
cat = lambda xs: xs[0] if len(xs) == 1 else torch.cat(xs)
aux_dim = AUX_DIM + MARK_DIM * a.marks
net = (CountStudent(aux=aux_dim + EXTRA_DIM, enc=a.enc) if count else MemStudent(aux=aux_dim + EXTRA_DIM, enc=a.enc) if mem
       else Student(aux=aux_dim)).to(dev)
if a.init:                                  # same architecture as the checkpoint, its weights, fresh schedule
    ck = torch.load(a.init, map_location=dev, weights_only=False)
    want = {k: v for k, v in ck["hp"].items() if k != "arch"}
    if ck["hp"].get("arch", "old") != a.arch or {k: net.hp[k] for k in want} != want:
        sys.exit(f"--init {a.init}: hp {ck['hp']} differ from the net built here {net.hp}")
    net.load_state_dict(ck["net"])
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
    if count:
        return CountStudentPolicy(net, **cam, **win)
    return MemStudentPolicy(net, **cam, **win) if mem else StudentPolicy(net)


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
    return cache.gather(1, slot[..., None].expand(-1, -1, cache.shape[2])), valid, age


for it in range(1, a.iters + 1):
    beta = 0.0 if a.resume else max(0.0, 1 - it / max(a.warm, 1e-9))
    imgs, vecs, acts, auxs, resets, mems, valids, ages = [], [], [], [], [], [], [], []
    ctrs, plabs, rlabs = [], [], []
    p_own = a.own_from + (a.own_to - a.own_from) * min(1.0, it / max(a.own_iters, 1))
    if count and it == 1:
        draw_episode(torch.ones(a.envs, dtype=torch.bool, device=dev), p_own)
    ctr_ok = torch.zeros(2, device=dev)
    h0 = h.clone()
    net.eval()
    with torch.no_grad():
        if mem:
            cache = encode_memory()
        for t in range(a.horizon):                      # horizon is a multiple of FRAME_EVERY, so images align
            if t % FRAME_EVERY == 0:
                img = cat([g.sens.img for g in groups])
                imgs.append(img)
                feat = net.encode(img)
                if mem:                                 # the frame just delivered may be a new still frame: cache its feature
                    cap, slot = (cat(x) for x in zip(*((g.sens.captured, g.sens.cap_slot) for g in groups)))
                    put = cap[:, None] & (idx[None] == slot[:, None])
                    cache = torch.where(put[..., None], feat[:, None], cache)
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
                draw_episode(done, p_own)
                gc.k = torch.where(own, gc.k, cat([g.env.next_gate for g in groups]))
            use_teacher = torch.where(done, torch.rand(a.envs, device=dev) < beta, use_teacher)
            for g in groups:
                g.sens.tick(g.done)
    I, V, A, X, Z = (torch.stack(x) for x in (imgs, vecs, acts, auxs, resets))
    if mem:
        M, Q, G = (torch.stack(x) for x in (mems, valids, ages))
        del cache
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
                mu, hs = net.unroll(fr, V[:, j], h0[j], M[:, j], Q[:, j], G[:, j], Z[:, j], ctr=C[:, j] if count else None)
                la, lx = (mu - A[:, j]).square().mean(), (net.aux(hs) - X[:, j]).square().mean()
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
    del I, V, A, X, Z, imgs, vecs, acts, auxs, resets, mems, valids, ages, ctrs, plabs, rlabs
    sched.step()
    if it % 10 == 0:
        la, lx, lp, lr = tot.tolist()
        rss, gpu = psutil.Process().memory_info().rss / 1e9, torch.mps.driver_allocated_memory() / 1e9 if dev.type == "mps" else 0.0
        row = dict(it=it, t=round(time.time() - t0), beta=round(beta, 2), act_loss=la, aux_loss=lx, rss=rss, gpu=gpu)
        msg = f"it {it} t {row['t']}s beta {beta:.2f} act {la:.4f} aux {lx:.4f}"
        if count:
            ok, n_own = ctr_ok.tolist()
            row.update(pass_loss=lp, read_loss=lr, p_own=p_own, own_counter_right=ok / max(n_own, 1))
            msg += f" pass {lp:.4f} read {lr:.4f} own {p_own:.2f} counter-right {ok / max(n_own, 1):.3f}"
        for g in groups:
            s, tag = g.env.pop_stats(), "long" if g.env.long else "two"
            row[tag] = s
            msg += f" | {tag} succ {s['success']:.3f} crash {s['crash']:.3f} miss {s['miss']:.3f} gates {s['gates']:.2f} lap {s['lap']:.2f}"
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
        net.eval()
        score, ev = 0.0, {}
        for g in groups:                                # the selection score weighs both course types equally
            e = evaluate(policy(), a.eval_episodes, 1.0, a.device, seed=777, course_cfg=g.ccfg)
            tag = "long" if g.env.long else "two"
            ev[tag] = e
            score += (e["success_rate"] - 0.05 * (e["avg_lap_s"] or 10) / (e.get("gates_avg") or 2) * 2) / len(groups)
            print(f"EVAL {tag} d=1", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()
                                                 if k != "success_by_gates"}), flush=True)
        print("EVAL score", round(score, 4), flush=True)
        log.write(json.dumps(dict(it=it, eval=ev, score=score)) + "\n"); log.flush()
        if score > best:
            best = score
            save(os.path.join(out, "best.pt"), it=it, eval=ev)
