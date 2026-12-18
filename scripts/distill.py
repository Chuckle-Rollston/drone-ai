"""Stage 2: DAgger distillation of the teacher into a camera + IMU student.
python scripts/distill.py --name s2 --teacher checkpoints/teacher_vision.pt --arch old                     # the original student
python scripts/distill.py --name s2d --arch mem --graft checkpoints/student.pt --horizon 100 --chunks 16 \\
    --teacher checkpoints/teacher_vision.pt --long --long-teacher checkpoints/teacher_long.pt --fov 90 110

--arch mem trains MemStudent: newest frame + still frames from 2-10 s ago (dronerl/student.py). The frame ring buffer and the GRU
state are carried across training windows and cleared only when an episode resets. Old frames enter as cached, detached CNN features;
at the start of every iteration the cache is re-encoded with the current weights, so it always matches the net being trained.
With --long, a share of the envs fly long courses (--long-share) and the rest the two-gate course, each with its own teacher."""
import argparse, json, os, shutil, subprocess, sys, time

import psutil
import torch

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, root)
from dronerl.env import RaceEnv
from dronerl.evaluate import evaluate
from dronerl.physics import params_from
from dronerl.policies import load_teacher
from dronerl.student import (AUX_DIM, EXTRA_DIM, FRAME_EVERY, MARK_DIM, MEM_SLOTS, MemStudent, MemStudentPolicy, Sensors, Student,
                             StudentPolicy, aux_targets, extra_targets, mark_targets)
from dronerl.track import TrackCfg

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--teacher", required=True, help="teacher for the two-gate course (and for long courses without --long-teacher)")
p.add_argument("--arch", choices=("old", "mem"), default="mem")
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
p.add_argument("--device", default="mps")
p.add_argument("--long", action="store_true", help="long courses; needs a teacher trained on them")
p.add_argument("--long-share", type=float, default=1.0, help="with --long: share of envs on long courses, the rest fly the two-gate course")
p.add_argument("--long-teacher", default=None, help="with --long: teacher for the long courses (default --teacher)")
p.add_argument("--max-gates", type=int, default=12, help="with --long: the renderer's cost grows with this")
p.add_argument("--marks", action="store_true", help="with --long: rainbow gates with symbols, and the next gate's mark as an extra target")
p.add_argument("--window", action="store_true", help="--arch mem, long courses: draw only the objects near the drone (~5x faster frames)")
p.add_argument("--fov", type=float, nargs=2, default=None, help="horizontal FOV range in degrees, drawn per episode (default: fixed 100)")
p.add_argument("--tilt", type=float, nargs=2, default=None, help="camera uptilt range in degrees, drawn per episode (default: fixed 45)")
p.add_argument("--cam-noise", type=float, nargs=2, default=(0.0, 0.0), help="std (deg) of the FOV and tilt given to the net (--arch mem)")
p.add_argument("--phys", nargs="*", default=[], help="override QuadParams fields, e.g. latency_walk=0.004 latency_jitter=0.002 tw_range=4,8")
a = p.parse_args()

assert a.horizon % FRAME_EVERY == 0
mem = a.arch == "mem"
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


class Group:
    """One RaceEnv (two-gate or long) with its own sensors and teacher."""

    def __init__(self, n, ccfg, teacher_path, seed):
        self.ccfg = ccfg
        self.env = env = RaceEnv(n, a.device, course_cfg=ccfg, params=params, seed=seed)
        env.max_difficulty = a.difficulty
        if env.long:
            env.renew_bank()
        env.reset_mask(torch.ones(n, dtype=torch.bool, device=dev))
        self.obs, _ = env.observe()
        self.teacher, _ = load_teacher(teacher_path, a.device)
        self.sens = Sensors(env, seed=seed + 1, memory=mem, **(cam if mem else dict(fov=cam["fov"], tilt=cam["tilt"])), **win)
        self.done = torch.zeros(n, dtype=torch.bool, device=dev)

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
    groups.append(Group(a.envs - n_long, None, a.teacher, 100))
if n_long:
    groups.append(Group(n_long, TrackCfg(max_gates=a.max_gates, marks=a.marks), a.long_teacher or a.teacher, 200))
cat = lambda xs: xs[0] if len(xs) == 1 else torch.cat(xs)
aux_dim = AUX_DIM + MARK_DIM * a.marks
net = (MemStudent(aux=aux_dim + EXTRA_DIM, enc=a.enc) if mem else Student(aux=aux_dim)).to(dev)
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
    return MemStudentPolicy(net, **cam, **win) if mem else StudentPolicy(net)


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
            if mem:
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
                g.obs, _, _, g.done, _, _ = g.env.step(act[k:k + g.env.n])
                k += g.env.n
            done = cat([g.done for g in groups])
            use_teacher = torch.where(done, torch.rand(a.envs, device=dev) < beta, use_teacher)
            for g in groups:
                g.sens.tick(g.done)
    I, V, A, X, Z = (torch.stack(x) for x in (imgs, vecs, acts, auxs, resets))
    if mem:
        M, Q, G = (torch.stack(x) for x in (mems, valids, ages))
        del cache
    net.train()
    tot = torch.zeros(2, device=dev)
    for _ in range(a.epochs):
        for j in torch.randperm(a.envs, device=dev).chunk(a.chunks):
            f = net.encode(I[:, j].flatten(0, 1)).view(len(imgs), len(j), -1)
            if mem:                                     # the same as the loop below, with the h-free parts batched over time
                mu, hs = net.unroll(f.repeat_interleave(FRAME_EVERY, 0), V[:, j], h0[j], M[:, j], Q[:, j], G[:, j], Z[:, j])
                la, lx = (mu - A[:, j]).square().mean(), (net.aux(hs) - X[:, j]).square().mean()
            else:
                hh, la, lx = h0[j], 0.0, 0.0
                for t in range(a.horizon):
                    hh = hh * (~Z[t, j])[:, None]
                    mu, hh = net.core(f[t // FRAME_EVERY], V[t, j], hh)
                    la = la + (mu - A[t, j]).square().mean()
                    lx = lx + (net.aux(hh) - X[t, j]).square().mean()
                la, lx = la / a.horizon, lx / a.horizon
            opt.zero_grad(set_to_none=True)
            (la + 0.5 * lx).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += torch.stack([la.detach(), lx.detach()]) / (a.epochs * a.chunks)
    del I, V, A, X, Z, imgs, vecs, acts, auxs, resets, mems, valids, ages
    sched.step()
    if it % 10 == 0:
        la, lx = tot.tolist()
        rss, gpu = psutil.Process().memory_info().rss / 1e9, torch.mps.driver_allocated_memory() / 1e9 if dev.type == "mps" else 0.0
        row = dict(it=it, t=round(time.time() - t0), beta=round(beta, 2), act_loss=la, aux_loss=lx, rss=rss, gpu=gpu)
        msg = f"it {it} t {row['t']}s beta {beta:.2f} act {la:.4f} aux {lx:.4f}"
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
    if it % a.eval_every == 0 or it == a.iters:
        save(os.path.join(out, "last.pt"), it=it)
        net.eval()
        score, ev = 0.0, {}
        for g in groups:                                # the selection score weighs both course types equally
            e = evaluate(policy(), a.eval_episodes, 1.0, a.device, seed=777, course_cfg=g.ccfg)
            tag = "long" if g.ccfg is not None else "two"
            ev[tag] = e
            score += (e["success_rate"] - 0.05 * (e["avg_lap_s"] or 10) / (e.get("gates_avg") or 2) * 2) / len(groups)
            print(f"EVAL {tag} d=1", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()
                                                 if k != "success_by_gates"}), flush=True)
        print("EVAL score", round(score, 4), flush=True)
        log.write(json.dumps(dict(it=it, eval=ev, score=score)) + "\n"); log.flush()
        if score > best:
            best = score
            save(os.path.join(out, "best.pt"), it=it, eval=ev)
