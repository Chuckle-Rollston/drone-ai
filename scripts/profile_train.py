"""Where does one PPO iteration spend its time?  python scripts/profile_train.py [--envs 4096] [--iters 3] [--ckpt PATH]

Builds the hard-course training env of runs/hard/train_arm.sh (mloop 0.3, hp 0.22, long 0.35), loads a checkpoint, and times
  * whole iterations without any extra syncs (the real training speed), then
  * the same iterations with a GPU sync around each part: QuadSim.step, Track.check, RaceEnv.reset_mask, RaceEnv.observe,
    the rest of RaceEnv.step (reward, stats), the policy forward during collection, the PPO update.
--kernels also counts Metal kernel launches per part with torch.profiler (slow; use --iters 1).
"""
import argparse, os, sys, time
from collections import defaultdict

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dronerl.env import EnvCfg, RaceEnv
from dronerl.physics import params_from
from dronerl.ppo import PPO, ActorCritic, PPOCfg
from dronerl.track import TrackCfg

TR = ("gen=1 old_share=0.45 max_gates=28 pl3_room=1 split_room=1 mloop_room=1 hp_room=1 gates_hi=12 old_max_gates=15 gap_share=0.15 "
      "leg_cyl=5 leg_box=2 ref_inflate=0.7 ref_inflate_min=0.35 tilt_share=0.2 tilt_gates=0.6 tilt_max_deg=30 loop_share=0.03 "
      "pl3_share=0.4 split_share=0.55 split_pl3=1 split_tries=8 dive_share=0.3 density_mix=0.05,0.1,0.3,0.55 mloop_share=0.3 "
      "hp_share=0.22 hp_tries=6 long_share=0.35").split()
SET = ("lr_max=2e-4 gamma=0.998 r_crash=30 k_view=0.15 k_xt=0.05 xt_free=0.75 mid_start=0.2 mid_frac=0.0,0.95 mid_lat=0.3 "
       "mid_speed=10,20 route_obs=6 route_step=2.5 bank_steps=7200 priv_obst_vel=1 pl3_shape=1 loop_shape=1 dive_shape=1 "
       "r_gate_fast=60 gate_tau=1.0 r_time=0.03 priv_leg_time=1 r_lap_fast=50 lap_ref=1.0 k_near=0.5 near_clear=0.3").split()
PHYS = ["latency_walk=0.004", "latency_jitter=0.002"]
SET += os.environ.get("EXTRA_SET", "").split()        # e.g. EXTRA_SET="bank_steps=96" to renew the bank every 2 iterations
TR += os.environ.get("EXTRA_TR", "").split()


def setv(c, kv):
    k, v = kv.split("=")
    old = getattr(c, k)
    setattr(c, k, tuple(float(x) for x in v.split(",")) if isinstance(old, tuple) else type(old)(float(v)))


def build(envs, device, ckpt, bank_size=None, seed=0):
    ecfg, pcfg, ccfg = EnvCfg(), PPOCfg(), TrackCfg()
    for kv in SET:
        setv(ecfg if hasattr(ecfg, kv.split("=")[0]) else pcfg, kv)
    for kv in TR:
        setv(ccfg, kv)
    if bank_size:
        ecfg.bank_size = bank_size
    env = RaceEnv(envs, device, ecfg, ccfg, params_from(PHYS), seed=seed)
    env.set_curriculum(1.0)
    env.retry_prob = 0.5
    net = ActorCritic(env.obs_dim, env.priv_dim, raw_from=env.raw_from, obst_enc=True).to(device)
    if ckpt:
        net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["net"])
    ppo = PPO(env, net, pcfg)
    env.reset_mask(torch.ones(envs, dtype=torch.bool, device=env.device))
    ppo.obs, ppo.priv = env.observe()
    return env, net, ppo


class Timers:
    """Wrap methods so each call is bracketed by GPU syncs and its wall time added to a bucket (nested calls are subtracted)."""

    def __init__(self, sync):
        self.sync, self.t, self.n, self.stack = sync, defaultdict(float), defaultdict(int), []

    def wrap(self, obj, name, label):
        f = getattr(obj, name)

        def g(*a, **k):
            self.sync()
            t0 = time.perf_counter()
            self.stack.append(0.0)
            r = f(*a, **k)
            self.sync()
            dt = time.perf_counter() - t0
            inner = self.stack.pop()
            self.t[label] += dt - inner
            self.n[label] += 1
            if self.stack:
                self.stack[-1] += dt
            return r
        setattr(obj, name, g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ckpt", default="runs/perf/fs3a_ckpt_01000.pt")
    ap.add_argument("--bank", type=int, default=4096, help="layout bank size (training uses 16384; only the build time changes)")
    ap.add_argument("--kernels", action="store_true")
    ap.add_argument("--no-parts", action="store_true")
    ap.add_argument("--ab", type=int, default=0, help="instead: this many rounds of one iteration in each mode (reference = PyTorch "
                    "physics, eager; fused = Metal physics, eager; compiled = Metal physics + torch.compile), interleaved in one "
                    "process so that a shared GPU slows every mode alike (needs DRONERL_COMPILE=1)")
    ap.add_argument("--torch-physics", action="store_true", help="time the PyTorch physics step (as DRONERL_FUSED=0) after building "
                    "the env with the fused route kernel (the old route code can run out of memory building 4096 courses on 16 GB)")
    ap.add_argument("--eval", type=int, default=0, help="instead: time evaluate() on this many hard-mix episodes (seed 777, as "
                    "train.py's selection eval), split into env construction (course sampling) and flying")
    a = ap.parse_args()
    sync = torch.mps.synchronize if a.device == "mps" else (torch.cuda.synchronize if a.device.startswith("cuda") else (lambda: None))
    if a.eval:
        if a.ab:                            # modes interleaved: the environment variables are read when each eval env is built
            for r in range(a.ab):
                for m, f, c in (("reference", "0", "0"), ("fused", "1", "0"), ("compiled", "1", "1"))[::1 if r % 2 == 0 else -1]:
                    os.environ["DRONERL_FUSED"], os.environ["DRONERL_COMPILE"] = f, c
                    print(f"round {r} {m}:", end=" ", flush=True)
                    time_eval(a, sync)
            return
        return time_eval(a, sync)
    if a.ab:
        return ab(a, sync)
    t0 = time.time()
    env, net, ppo = build(a.envs, a.device, a.ckpt, a.bank)
    if a.torch_physics:
        env.sim.backend = "torch"
    print(f"env+net built in {time.time() - t0:.1f}s; obs {env.obs_dim} priv {env.priv_dim}; physics backend {getattr(env.sim, 'backend', 'torch')}", flush=True)

    def iteration():
        D = ppo.collect()
        ppo.update(D)
        env.pop_stats()

    for _ in range(a.warm):
        iteration()
    sync()
    t0 = time.perf_counter()
    for i in range(a.iters):
        ti = time.perf_counter()
        iteration()
        if os.environ.get("ITER_LOG"):                  # per-iteration times, e.g. to see recompiles after bank renewals
            sync()
            print(f"iteration {i}: {time.perf_counter() - ti:.2f} s", flush=True)
    sync()
    per = (time.perf_counter() - t0) / a.iters
    steps = a.envs * ppo.cfg.horizon
    print(f"plain: {per:.3f} s/iteration, {steps / per / 1e3:.0f}k env steps/s ({a.envs} envs x {ppo.cfg.horizon})", flush=True)
    if a.no_parts:
        return
    T = Timers(sync)
    T.wrap(env.sim, "step", "QuadSim.step")
    T.wrap(env.course, "check", "Track.check")
    T.wrap(env, "reset_mask", "RaceEnv.reset_mask")
    T.wrap(env, "observe", "RaceEnv.observe")
    T.wrap(env, "step", "RaceEnv.step (rest: reward, stats)")
    T.wrap(net, "both", "policy forward (collect)")
    T.wrap(ppo, "update", "PPO update (rest)")
    T.wrap(ppo, "collect", "collect (rest: GAE, stacking, sampling)")
    sync()
    t0 = time.perf_counter()
    for _ in range(a.iters):
        iteration()
    sync()
    tot = (time.perf_counter() - t0) / a.iters
    print(f"synced: {tot:.3f} s/iteration", flush=True)
    for k, v in sorted(T.t.items(), key=lambda kv: -kv[1]):
        print(f"  {k:42s} {1e3 * v / a.iters:8.1f} ms/it  {100 * v / a.iters / tot:5.1f}%  ({T.n[k] // a.iters} calls/it)")
    if a.kernels:
        from torch.profiler import ProfilerActivity, profile
        for k in list(T.t):
            T.t[k] = 0.0
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            iteration()
        ev = prof.key_averages()
        print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=25))
        print("total aten ops:", sum(e.count for e in ev if e.key.startswith("aten::")))


def ab(a, sync):
    import statistics
    from dronerl.metal import use_compile
    assert use_compile(a.device), "run with DRONERL_COMPILE=1"
    env, net, ppo = build(a.envs, a.device, a.ckpt, a.bank)
    course = env.course
    names = [(env, "observe"), (env, "_outcome"), (env, "_reset_states_pure"), (course, "check"), (course, "_reset_from_bank")]
    comp = {n: getattr(o, n) for o, n in names}
    eager = {n: getattr(type(o), n).__get__(o) for o, n in names}
    comp_both, eager_both = ppo._both, net.both

    def mode(m):
        env.sim.backend = "torch" if m == "reference" else "metal"
        os.environ["DRONERL_FUSED"] = "0" if m == "reference" else "1"   # read at call time by the fused encoders and bank code
        for o, n in names:
            setattr(o, n, comp[n] if m == "compiled" else eager[n])
        ppo._both = comp_both if m == "compiled" else eager_both

    def iteration():
        D = ppo.collect()
        ppo.update(D)
        env.pop_stats()
    modes = ("reference", "fused", "compiled")
    for m in modes:                         # warm-up (compiles)
        mode(m)
        iteration()
        iteration()
    t = {m: [] for m in modes}
    for r in range(a.ab):
        for m in (modes if r % 2 == 0 else modes[::-1]):
            mode(m)
            sync()
            t0 = time.perf_counter()
            iteration()
            sync()
            t[m].append(time.perf_counter() - t0)
    ref = statistics.median(t["reference"])
    for m in modes:
        med = statistics.median(t[m])
        print(f"{m:10s} median {med:.3f} s/iteration ({a.envs * ppo.cfg.horizon / med / 1e3:.0f}k steps/s), x{ref / med:.2f} vs reference; "
              f"all {[round(x, 2) for x in t[m]]}", flush=True)


def time_eval(a, sync):
    import dronerl.env as envmod
    from dronerl.evaluate import evaluate
    ecfg, ccfg = EnvCfg(), TrackCfg()
    for kv in SET:
        if hasattr(ecfg, kv.split("=")[0]):
            setv(ecfg, kv)
    for kv in TR:
        setv(ccfg, kv)
    net = ActorCritic(149, 174, raw_from=62, obst_enc=True).to(a.device)
    net.load_state_dict(torch.load(a.ckpt, map_location=a.device, weights_only=False)["net"])
    built = []
    orig = getattr(envmod.RaceEnv.__init__, "orig", envmod.RaceEnv.__init__)

    def init(self, *args, **kw):            # time the construction (course sampling) apart from the flying
        t0 = time.perf_counter()
        orig(self, *args, **kw)
        sync()
        built.append(time.perf_counter() - t0)
    init.orig = orig
    envmod.RaceEnv.__init__ = init
    for rep in range(int(os.environ.get("EVAL_REPEAT", "1"))):     # repeats in one process: as train.py's evals after the first
        built.clear()
        t0 = time.perf_counter()
        e = evaluate(lambda _, o: net.act_mean(o), a.eval, 1.0, a.device, seed=777, env_cfg=ecfg, course_cfg=ccfg, params=params_from(PHYS))
        sync()
        tot = time.perf_counter() - t0
        print(f"eval {a.eval} episodes (repeat {rep}): {tot:.1f} s total = {built[0]:.1f} s env construction + {tot - built[0]:.1f} s flying; "
              f"{a.eval / tot:.1f} episodes/s; success {e['success_rate']:.3f} lap {e['avg_lap_s']}", flush=True)


if __name__ == "__main__":
    main()
