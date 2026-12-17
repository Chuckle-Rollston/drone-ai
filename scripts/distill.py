"""Stage 2: DAgger distillation of the teacher into a camera + IMU student.
python scripts/distill.py --name s2 --teacher checkpoints/teacher.pt"""
import argparse, json, os, shutil, sys, time

import psutil
import torch

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, root)
from dronerl.env import RaceEnv
from dronerl.evaluate import evaluate
from dronerl.policies import load_teacher
from dronerl.student import AUX_DIM, FRAME_EVERY, MARK_DIM, Sensors, Student, StudentPolicy, aux_targets, mark_targets
from dronerl.track import TrackCfg

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--teacher", required=True)
p.add_argument("--envs", type=int, default=1024)
p.add_argument("--horizon", type=int, default=48)
p.add_argument("--iters", type=int, default=6000)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--chunks", type=int, default=4, help="minibatches per epoch, split by env")
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--warm", type=int, default=150, help="iterations over which the teacher's share of control fades to 0")
p.add_argument("--difficulty", type=float, default=1.0)
p.add_argument("--resume", default=None)
p.add_argument("--eval-every", type=int, default=200)
p.add_argument("--max-rss-gb", type=float, default=44)
p.add_argument("--device", default="mps")
p.add_argument("--long", action="store_true", help="long courses; needs a teacher trained on them")
p.add_argument("--max-gates", type=int, default=12, help="with --long: the renderer's cost grows with this")
p.add_argument("--marks", action="store_true", help="with --long: rainbow gates with symbols, and the next gate's mark as an extra target")
a = p.parse_args()

out = os.path.join("runs", a.name)
os.makedirs(out, exist_ok=True)
shutil.copytree(os.path.join(root, "dronerl"), os.path.join(out, "src"), dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
torch.manual_seed(0)
if a.marks and not a.long:
    p.error("--marks needs --long")
ccfg = TrackCfg(max_gates=a.max_gates, marks=a.marks) if a.long else None
env = RaceEnv(a.envs, a.device, course_cfg=ccfg, seed=100)
env.max_difficulty = a.difficulty
if a.long:
    env.renew_bank()
targets = lambda: torch.cat([aux_targets(env), mark_targets(env)], 1) if a.marks else aux_targets(env)
env.reset_mask(torch.ones(a.envs, dtype=torch.bool, device=env.device))
obs, _ = env.observe()
teacher, _ = load_teacher(a.teacher, a.device)
net = Student(aux=AUX_DIM + MARK_DIM * a.marks).to(a.device)
if a.resume:
    net.load_state_dict(torch.load(a.resume, map_location=a.device, weights_only=False)["net"])
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, a.lr * 0.05)
sens = Sensors(env, seed=1)
h = torch.zeros(a.envs, net.hp["hidden"], device=env.device)
feat = None
best, t0 = -1e9, time.time()
done = torch.zeros(a.envs, dtype=torch.bool, device=env.device)
use_teacher = torch.ones(a.envs, dtype=torch.bool, device=env.device)
log = open(os.path.join(out, "metrics.jsonl"), "a")


def save(path, **kw):
    torch.save(dict(net=net.state_dict(), hp=net.hp, kind="student", teacher=a.teacher, **kw), path + ".tmp")
    os.replace(path + ".tmp", path)


for it in range(1, a.iters + 1):
    beta = 0.0 if a.resume else max(0.0, 1 - it / a.warm)
    imgs, vecs, acts, auxs, resets = [], [], [], [], []
    h0 = h.clone()
    with torch.no_grad():
        for t in range(a.horizon):                      # horizon is a multiple of FRAME_EVERY, so images align
            if t % FRAME_EVERY == 0:
                imgs.append(sens.img)
                feat = net.encode(sens.img)
            v = sens.vec()
            resets.append(done)
            h = h * (~done)[:, None]
            mu, h = net.core(feat, v, h)
            ta = teacher.act_mean(obs).clamp(-1, 1)
            vecs.append(v); acts.append(ta); auxs.append(targets())
            act = torch.where(use_teacher[:, None], ta, mu) + 0.05 * torch.randn_like(mu)
            obs, _, _, done, _, _ = env.step(act)
            use_teacher = torch.where(done, torch.rand(a.envs, device=env.device) < beta, use_teacher)
            sens.tick(done)
    I, V, A, X, Z = (torch.stack(x) for x in (imgs, vecs, acts, auxs, resets))
    tot = torch.zeros(2, device=env.device)
    for _ in range(a.epochs):
        for j in torch.randperm(a.envs, device=env.device).chunk(a.chunks):
            f = net.encode(I[:, j].flatten(0, 1)).view(len(imgs), len(j), -1)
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
    sched.step()
    if it % 10 == 0:
        s, (la, lx) = env.pop_stats(), tot.tolist()
        rss, gpu = psutil.Process().memory_info().rss / 1e9, torch.mps.driver_allocated_memory() / 1e9
        row = dict(it=it, t=round(time.time() - t0), beta=round(beta, 2), act_loss=la, aux_loss=lx, rss=rss, gpu=gpu, **s)
        log.write(json.dumps(row) + "\n"); log.flush()
        print(f"it {it} t {row['t']}s beta {beta:.2f} act {la:.4f} aux {lx:.4f} succ {s['success']:.3f} g1 {s['gate1']:.3f} crash {s['crash']:.3f} "
              f"miss {s['miss']:.3f} lap {s['lap']:.2f} rss {rss:.1f} gpu {gpu:.1f}", flush=True)
        if not la == la:
            sys.exit("NaN loss")
        if rss + gpu > a.max_rss_gb:
            save(os.path.join(out, "last.pt"), it=it)
            sys.exit("memory limit reached")
    if it % a.eval_every == 0 or it == a.iters:
        save(os.path.join(out, "last.pt"), it=it)
        e = evaluate(StudentPolicy(net), 512, 1.0, a.device, seed=777, course_cfg=ccfg)
        score = e["success_rate"] - 0.05 * (e["avg_lap_s"] or 10)
        print("EVAL d=1", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()}), "score", round(score, 3), flush=True)
        if score > best:
            best = score
            save(os.path.join(out, "best.pt"), it=it, eval=e)
