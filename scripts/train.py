"""Stage 1: PPO on privileged state.  python scripts/train.py --name stage1"""
import argparse, json, math, os, shutil, subprocess, sys, time

import psutil
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dronerl.env import EnvCfg, RaceEnv
from dronerl.evaluate import evaluate
from dronerl.ppo import PPO, ActorCritic, PPOCfg
from dronerl.physics import params_from
from dronerl.track import TrackCfg

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--envs", type=int, default=8192)
p.add_argument("--iters", type=int, default=3000)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--resume", default=None)
p.add_argument("--start-difficulty", type=float, default=0.0)
p.add_argument("--up", type=float, default=0.70, help="success rate needed to raise the difficulty")
p.add_argument("--eval-every", type=int, default=100)
p.add_argument("--lr-decay-from", type=int, default=0, help="iteration from which lr_max decays linearly to lr_min")
p.add_argument("--obst-enc", nargs="?", const="pool", default="", choices=["", "pool", "rel", "pool+rel"],
               help="obstacle encoder: pool (per-slot, pooled; the flag alone), rel (relational, shared by actor and critic), "
                    "pool+rel (graft rel onto a pool checkpoint)")
p.add_argument("--retry", type=float, default=0.0, help="probability of re-flying a failed layout")
p.add_argument("--final-std", type=float, default=0.0, help="anneal the action std cap to this during lr decay")
p.add_argument("--reset-std", type=float, default=0.0, help="set the policy's action std to this after loading")
p.add_argument("--critic-warmup", type=int, default=0, help="iterations that train only the critic (use after behaviour cloning)")
p.add_argument("--lap-weight", type=float, default=0.05, help="checkpoint score = success - this x lap time (long: 2 x s per gate)")
p.add_argument("--gap-eval", type=int, default=0, help="at each eval also fly this many episodes on the 2 m gap test courses")
p.add_argument("--max-rss-gb", type=float, default=44)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--long", action="store_true", help="long courses of 3 to 12 gates")
p.add_argument("--track", nargs="*", default=[], help="override TrackCfg fields, e.g. max_gates=8")
p.add_argument("--phys", nargs="*", default=[], help="override QuadParams fields, e.g. latency_walk=0.004 latency_jitter=0.002 tw_range=3,10")
p.add_argument("--set", nargs="*", default=[], help="override EnvCfg/PPOCfg fields, e.g. r_time=0.02 gamma=0.997")
a = p.parse_args()

torch.manual_seed(a.seed)
ecfg, pcfg = EnvCfg(), PPOCfg()
for kv in a.set:
    k, v = kv.split("=")
    c = next((c for c in (ecfg, pcfg) if hasattr(c, k)), None)
    assert c is not None, f"unknown field {k}"
    setattr(c, k, tuple(float(x) for x in v.split(",")) if isinstance(getattr(c, k), tuple) else type(getattr(c, k))(float(v)))
out = os.path.join("runs", a.name)
os.makedirs(out, exist_ok=True)
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
shutil.copytree(os.path.join(root, "dronerl"), os.path.join(out, "src"), dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
git = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=root, capture_output=True, text=True).stdout.strip()
print("commit", git, "args", vars(a), flush=True)
ccfg = TrackCfg() if a.long else None
for kv in a.track:
    k, v = kv.split("=")
    setattr(ccfg, k, type(getattr(ccfg, k))(float(v)))
qp = params_from(a.phys)
env = RaceEnv(a.envs, a.device, ecfg, ccfg, qp, seed=a.seed)
env.set_curriculum(a.start_difficulty)
env.retry_prob = a.retry
net = ActorCritic(env.obs_dim, env.priv_dim, thrust_bias=env.sim.hover_action().mean().item(), raw_from=env.raw_from, obst_enc=a.obst_enc).to(a.device)
best, it0 = -1e9, 0
ppo = PPO(env, net, pcfg)
if a.resume:
    ck = torch.load(a.resume, map_location=a.device, weights_only=False)
    missing = net.load_state_dict(ck["net"], strict=False)
    assert all(k.startswith(("enc_", "rel.")) for k in missing.missing_keys) and not missing.unexpected_keys, missing
    if "opt" in ck and not missing.missing_keys:
        ppo.opt.load_state_dict(ck["opt"])
        ppo.lr = ck["lr"]
    if a.critic_warmup:    # the stored rate is the previous run's final, tiny one, and it does not adapt during the warm-up
        ppo.lr = pcfg.lr
        for g in ppo.opt.param_groups:
            g["lr"] = ppo.lr
    env.set_curriculum(a.start_difficulty if a.long else max(a.start_difficulty, ck.get("difficulty", 0.0)))
if a.reset_std:                # more exploration at the start of a fine-tune; the std cap still applies
    with torch.no_grad():
        net.log_std.fill_(math.log(a.reset_std))
    pcfg.max_log_std = max(pcfg.max_log_std, math.log(a.reset_std))
env.reset_mask(torch.ones(a.envs, dtype=torch.bool, device=env.device))
ppo.obs, ppo.priv = env.observe()


def save(path, **kw):
    torch.save(dict(net=net.state_dict(), hp=net.hp, opt=ppo.opt.state_dict(), lr=ppo.lr, difficulty=env.max_difficulty,
                    env_cfg=vars(ecfg), ppo_cfg=vars(pcfg), track_cfg={k: v for k, v in vars(ccfg).items() if k != "layout"} if ccfg else None, phys=vars(qp), **kw), path + ".tmp")
    os.replace(path + ".tmp", path)


log = open(os.path.join(out, "metrics.jsonl"), "a")
ema, stepped, batches, t0, LR_MAX = None, -99, 0, time.time(), pcfg.lr_max
for it in range(1, a.iters + 1):
    t = time.time()
    if a.lr_decay_from and it > a.lr_decay_from:
        pcfg.lr_max = max(pcfg.lr_min, LR_MAX * (a.iters - it) / (a.iters - a.lr_decay_from))
        ppo.lr = min(ppo.lr, pcfg.lr_max)
        if a.final_std:
            x = (it - a.lr_decay_from) / (a.iters - a.lr_decay_from)
            pcfg.max_log_std = (1 - x) * math.log(0.35) + x * math.log(a.final_std)
            pcfg.min_log_std = min(pcfg.min_log_std, pcfg.max_log_std - 0.3)
    ppo.critic_only = it <= a.critic_warmup
    D = ppo.collect()
    m = ppo.update(D)
    s = env.pop_stats()
    # Just after a step up, the first flights to finish at the new level are early crashes and short courses: let one typical
    # long flight pass before counting, and ask for three batches before the next step.
    settle = int((6 + 14 * env.max_difficulty) * 48 / pcfg.horizon) if a.long else 0
    if s["hard_episodes"] > 200 and it - stepped > settle:
        batches += 1
        ema = s["hard_success"] if ema is None else 0.9 * ema + 0.1 * s["hard_success"]
        if ema > a.up and env.max_difficulty < 1 and batches >= (3 if a.long else 1):
            env.set_curriculum(min(1.0, env.max_difficulty + 0.02))
            ema, stepped, batches = None, it, 0    # measure the new level afresh
    rss = psutil.Process().memory_info().rss / 1e9
    gpu = torch.mps.driver_allocated_memory() / 1e9 if a.device == "mps" else 0.0
    row = dict(it=it, t=round(time.time() - t0), difficulty=round(env.max_difficulty, 3), sps=round(a.envs * pcfg.horizon / (time.time() - t)),
               rss=round(rss, 1), gpu=round(gpu, 1), **{k: round(v, 5) for k, v in {**s, **m}.items()})
    log.write(json.dumps(row) + "\n")
    log.flush()
    if it % 10 == 0:
        print(f"it {it} t {row['t']}s D {row['difficulty']:.2f} succ {s['success']:.3f} hard {s['hard_success']:.3f} g1 {s['gate1']:.3f} crash {s['crash']:.3f} miss {s['miss']:.3f} " + (f"per-gate {s['per_gate']:.4f} gates {s['gates']:.1f} " if a.long else "") +
              f"to {s['timeout']:.3f} lap {s['lap']:.2f} vmax {s['top_speed']:.1f} ret {s['ret']:.1f} std {m['std']:.2f} lr {m['lr']:.1e} kl {m['kl']:.3f} "
              f"vl {m['v_loss']:.3f} sps {row['sps']} rss {rss:.1f} gpu {gpu:.1f}", flush=True)
    if not all(x == x for x in m.values()):
        sys.exit("NaN in update; last checkpoint kept")
    if rss + gpu > a.max_rss_gb:
        save(os.path.join(out, "last.pt"), it=it)
        sys.exit("memory limit reached")
    if it % a.eval_every == 0 or it == a.iters:
        save(os.path.join(out, "last.pt"), it=it)
        e = evaluate(lambda _, o: net.act_mean(o), 1024, 1.0, a.device, seed=777, env_cfg=ecfg, course_cfg=ccfg, params=qp)    # reported results use other seeds
        score = e["success_rate"] - a.lap_weight * ((e["s_per_gate"] or 5) * 2 if a.long else e["avg_lap_s"] or 10)    # 0.05: 1 s of lap time is worth 5 points
        if a.gap_eval:
            from dronerl.gaps import gap_eval
            act = lambda _, o: net.act_mean(o)
            act.env_overrides = {k: getattr(ecfg, k) for k in ("route_obs", "route_step")} if ecfg.route_obs else {}
            if not ecfg.obst_obs:
                act.env_overrides["obst_obs"] = False
            g, _ = gap_eval(act, 2.0, a.gap_eval, device=a.device, seed=777, params=qp)
            e["gap2"] = {k: g[k] for k in ("success_rate", "through", "avg_lap_s", "cylinder_crash")}
        print("EVAL d=1", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()}), "score", round(score, 3), flush=True)
        if score > best:
            best = score
            save(os.path.join(out, "best.pt"), it=it, eval=e)
