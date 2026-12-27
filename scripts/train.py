"""Stage 1: PPO on privileged state.  python scripts/train.py --name stage1"""
import argparse, json, math, os, shutil, subprocess, sys, time

import psutil
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dronerl.env import EnvCfg, RaceEnv
from dronerl.evaluate import evaluate
from dronerl.ppo import PPO, ActorCritic, PPOCfg
from dronerl.physics import params_from
from dronerl.track import PRESETS, TrackCfg

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--envs", type=int, default=8192)
p.add_argument("--iters", type=int, default=3000)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--resume", default=None)
p.add_argument("--start-difficulty", type=float, default=0.0)
p.add_argument("--up", type=float, default=0.70, help="success rate needed to raise the difficulty")
p.add_argument("--eval-every", type=int, default=100)
p.add_argument("--save-every", type=int, default=0, help="also keep runs/NAME/ckpt_<iter>.pt every this many iterations (0: off); "
               "for machines that may be taken back, so a run can resume elsewhere")
p.add_argument("--eval-episodes", type=int, default=1024, help="episodes of the selection eval")
p.add_argument("--lr-decay-from", type=int, default=0, help="iteration from which lr_max decays linearly to lr_min")
p.add_argument("--obst-enc", nargs="?", const="pool", default="", choices=["", "pool", "rel", "pool+rel"],
               help="obstacle encoder: pool (per-slot, pooled; the flag alone), rel (relational, shared by actor and critic), "
                    "pool+rel (graft rel onto a pool checkpoint)")
p.add_argument("--retry", type=float, default=0.0, help="probability of re-flying a failed layout")
p.add_argument("--final-std", type=float, default=0.0, help="anneal the action std cap to this during lr decay")
p.add_argument("--bc-coef", type=float, default=0.0, help="behaviour-cloning weight (ppo.py), shared by the expert sources: recorded "
               "flights (--demos, unless --bc-no-demos) and the route tracker (--bc-tracker)")
p.add_argument("--bc-dive-expert", action="store_true", help="26 Dec: online behaviour-cloning expert for diving horizontal gates "
               "(pilot.DiveExpert: replans from the policy's own state near each dive and labels it; weight 0 elsewhere)")
p.add_argument("--bc-knob", type=float, default=0.5, help="safety knob value at which recorded flights are imitated (EnvCfg.safety)")
p.add_argument("--bc-knob-info", action="store_true", help="imitate each flight at the knob value it was flown at (flight.info['knob'], else --bc-knob)")
p.add_argument("--bc-iters", "--bc-until", dest="bc_iters", type=int, default=500, help="the BC weight falls linearly to 0 at this iteration (0: constant)")
p.add_argument("--bc-tracker", action="store_true", help="online expert: the scripted route tracker (dronerl/tracker.py) on visited states")
p.add_argument("--bc-no-demos", action="store_true", help="use --demos for demo starts only, not as BC targets")
p.add_argument("--bc-speed", type=float, default=12.0, help="cruise speed of the route tracker")
p.add_argument("--bc-gate", type=float, default=3.0, help="no imitation within this distance of the next gate")
p.add_argument("--reset-std", type=float, default=0.0, help="set the policy's action std to this after loading")
p.add_argument("--critic-warmup", type=int, default=0, help="iterations that train only the critic (use after behaviour cloning)")
p.add_argument("--lap-weight", type=float, default=0.05, help="checkpoint score = success - this x lap time (long: 2 x s per gate)")
p.add_argument("--success-floor", type=float, default=0.0, help="checkpoint score: evals below this success rate score 1 lower "
               "(with a large --lap-weight: the fastest checkpoint that keeps this success)")
p.add_argument("--gap-eval", type=int, default=0, help="at each eval also fly this many episodes on the 2 m gap test courses")
p.add_argument("--max-rss-gb", type=float, default=44)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--long", action="store_true", help="long courses of 3 to 12 gates")
p.add_argument("--preset", default=None, help="TrackCfg preset from dronerl.track.PRESETS (implies --long), e.g. pl3_family")
p.add_argument("--track", nargs="*", default=[], help="override TrackCfg fields, e.g. max_gates=8")
p.add_argument("--phys", nargs="*", default=[], help="override QuadParams fields, e.g. latency_walk=0.004 latency_jitter=0.002 tw_range=3,10")
p.add_argument("--demos", default=None, help="folder of recorded flights (format v2, scripts/fly.py) for demo starts and/or --bc-coef")
p.add_argument("--demo-starts", type=float, default=0.0, help="share of training resets into recorded states (needs --long)")
p.add_argument("--demo-gap-weight", type=float, default=4.0, help="extra weight of states up to 1.5 s before a gap")
p.add_argument("--demo-gate-weight", type=float, default=0.0, help="extra weight of states up to 1.5 s before a gate (gates come every second or so, so this weighs little)")
p.add_argument("--demo-decision-weight", type=float, default=0.0, help="extra weight of the decision window: from 8 m before the gate "
               "that precedes a gap to 0.3 s after it (demostarts.start_weights)")
p.add_argument("--demo-base-weight", type=float, default=1.0, help="weight of every other usable recorded state (0: only the weighted ones)")
p.add_argument("--demo-dive-weight", type=float, default=0.0, help="extra weight of recorded states on a dive (from 15 m before its "
               "gate 1 to gate 5; demostarts.dive_samples); with --demo-base-weight 0 only those are used")
p.add_argument("--demo-doomed", type=float, default=0.3, help="crashed recorded flights: their last this many seconds are used neither "
               "as demo starts nor as BC samples (demostarts.start_weights doomed)")
p.add_argument("--bc-dive-only", action="store_true", help="behaviour cloning only on recorded samples on a dive (demostarts.dive_samples)")
p.add_argument("--demo-source", default="human", help="use flights of this source only (human, policy or any)")
p.add_argument("--move-from", type=int, default=0, help="moving-obstacle tier: from this iteration on, --move-share of the training courses have moving obstacles")
p.add_argument("--move-share", type=float, default=0.0, help="share of courses with moving obstacles once --move-from is reached")
p.add_argument("--move-ramp", type=int, default=0, help="iterations over which the moving share rises linearly from 0 to --move-share")
p.add_argument("--pair-next-ramp", type=int, default=0, help="gate pairs (TrackCfg.pair_p): share of pairs whose later gate is the very "
               "next one rises linearly from --pair-next-from to the --track pair_next value over this many iterations")
p.add_argument("--pair-next-from", type=float, default=0.05)
p.add_argument("--tilt-ramp", type=int, default=0, help="tilted gates (TrackCfg.tilt_share > 0): the training courses' tilt_max_deg "
               "rises linearly from --tilt-from-deg to the --track value over this many iterations (selection evals use the final value)")
p.add_argument("--tilt-from-deg", type=float, default=10.0)
p.add_argument("--loop-ramp", type=int, default=0, help="power loops (TrackCfg.loop_share > 0): the training courses' loop_share rises "
               "linearly from 0 to the --track value over this many iterations (selection evals use the final value)")
p.add_argument("--split-ramp", type=int, default=0, help="split-S (TrackCfg.split_share > 0): the training courses' split_share rises "
               "linearly from 0 to the --track value over this many iterations (selection evals use the final value)")
p.add_argument("--dive-ramp", type=int, default=0, help="dives (TrackCfg.dive_share > 0): the training courses' dive_share rises "
               "linearly from 0 to the --track value over this many iterations (selection evals use the final value)")
p.add_argument("--pl3-ramp", type=int, default=0, help="three-gate power loops (TrackCfg.pl3_share > 0): the training courses' "
               "pl3_share rises linearly from 0 to the --track value over this many iterations (selection evals use the final value)")
p.add_argument("--hard-ramp", type=int, default=0, help="hard courses (24 Dec 2026): the training courses' mloop_share, hp_share and "
               "long_share rise linearly from ~0 to their --track values over this many iterations (every 25, next bank)")
p.add_argument("--hg-start-end", type=float, default=None, help="horizontal-gate warm-up starts (25 Dec 2026): EnvCfg.hg_start "
               "(set with --set) decays linearly to this share over the run")
p.add_argument("--elem-ramp", type=int, default=0, help="new elements (24 Dec 2026): the training courses' ldl_share, hg_share, vmove_share, "
               "mg_share and move_share rise linearly from ~0 to their --track values over this many iterations (every 25, next bank)")
p.add_argument("--elem-ramp-keys", nargs="*", default=None, help="with --elem-ramp: ramp only these of ldl_share hg_share vmove_share "
               "mg_share move_share (the others stay at their --track values from the start). Default: all")
p.add_argument("--set", nargs="*", default=[], help="override EnvCfg/PPOCfg fields, e.g. r_time=0.02 gamma=0.997")
p.add_argument("--compile", action="store_true", help="MPS: torch.compile the environment's per-step code (observe, course check, "
               "reward; sets DRONERL_COMPILE=1). The fused Metal physics and route kernels are on by default on MPS; "
               "DRONERL_FUSED=0 turns every fused path off (the original PyTorch code)")
a = p.parse_args()
if a.compile:
    os.environ["DRONERL_COMPILE"] = "1"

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
a.long = a.long or bool(a.preset)
ccfg = (TrackCfg(**PRESETS[a.preset]) if a.preset else TrackCfg()) if a.long else None
for kv in a.track:
    k, v = kv.split("=")
    old = getattr(ccfg, k)
    setattr(ccfg, k, tuple(float(x) for x in v.split(",")) if isinstance(old, tuple) else type(old)(float(v)))
if a.pair_next_ramp:            # the first bank already starts low
    pn_final, ccfg.pair_next = ccfg.pair_next, a.pair_next_from
flights = []
if a.demos:
    from dronerl.flights import load_flights
    _, flights = load_flights(a.demos)
    flights = [f for f in flights if a.demo_source == "any" or f.source == a.demo_source]
    assert flights, f"no {a.demo_source} flights in {a.demos}"
    assert a.long or not a.demo_starts, "demo starts need --long (recorded flights are on long courses)"
    if a.long:
        ccfg.pad_gates = max(ccfg.pad_gates, max(f.n_gates for f in flights))
    print(f"{len(flights)} recorded flights, {sum(map(len, flights)) / 100:.0f} s, {sum(f.success for f in flights)} successful", flush=True)
qp = params_from(a.phys)
HARD = ("mloop_share", "hp_share", "long_share")
ELEM = ("ldl_share", "hg_share", "vmove_share", "mg_share", "move_share")
if a.elem_ramp_keys:
    assert set(a.elem_ramp_keys) <= set(ELEM), a.elem_ramp_keys
    ELEM = tuple(a.elem_ramp_keys)
if a.tilt_ramp or a.loop_ramp or a.pl3_ramp or a.split_ramp or a.dive_ramp or a.hard_ramp or a.elem_ramp:  # the training env starts low (its own copy of the config); ccfg keeps the final values
    import dataclasses
    tilt_final, loop_final, pl3_final, split_final, dive_final = ccfg.tilt_max_deg, ccfg.loop_share, ccfg.pl3_share, ccfg.split_share, ccfg.dive_share
    hard_final = {k: getattr(ccfg, k) for k in HARD}
    start = dict(tilt_max_deg=a.tilt_from_deg) if a.tilt_ramp else {}
    elem_final = {k: getattr(ccfg, k) for k in ELEM}
    if a.hard_ramp:
        start.update({k: 1e-6 for k in HARD if hard_final[k] > 0})
    if a.elem_ramp:     # > 0, so the elements' frames, checks, motion and costs are on from the start
        start.update({k: 1e-6 for k in ELEM if elem_final[k] > 0})     # > 0, so the elements' frames and costs are on from the start
    if a.loop_ramp:
        start["loop_share"] = 1e-6
    if a.split_ramp:
        start["split_share"] = 1e-6         # > 0, so the element's frames and costs are on from the start
    if a.dive_ramp:
        start["dive_share"] = 1e-6          # > 0, so the dive's frames, checks and costs are on from the start
    if a.pl3_ramp:
        start["pl3_share"] = 1e-6           # > 0, so the element's frames and costs are on from the start          # > 0, so the loop rules and frames are on from the start
    env = RaceEnv(a.envs, a.device, ecfg, dataclasses.replace(ccfg, **start), qp, seed=a.seed)
else:
    env = RaceEnv(a.envs, a.device, ecfg, ccfg, qp, seed=a.seed)
if a.demo_starts:
    from dronerl.demostarts import DemoStarts
    from dronerl.track import per_leg
    env.demo = DemoStarts(flights, env.device, env.course.cols, env.sim.get_state().shape[1], legs=per_leg(env.course.state),
                          gap_weight=a.demo_gap_weight, gate_weight=a.demo_gate_weight, dive_weight=a.demo_dive_weight, doomed=a.demo_doomed,
                          decision_weight=a.demo_decision_weight, base=a.demo_base_weight)
    env.demo_prob = a.demo_starts
    print(f"demo starts: {len(env.demo)} states, {100 * env.demo.share_gap:.0f}% of them up to 1.5 s before a gap (or gate, with --demo-gate-weight), used for {100 * a.demo_starts:.0f}% of resets", flush=True)
env.set_curriculum(a.start_difficulty)
env.retry_prob = a.retry
from dronerl.metal import use_compile
print(f"physics backend {env.sim.backend}, compiled env {use_compile(env.device)}, DRONERL_FUSED={os.environ.get('DRONERL_FUSED', '1')}", flush=True)
net = ActorCritic(env.obs_dim, env.priv_dim, thrust_bias=env.sim.hover_action().mean().item(), raw_from=env.raw_from, obst_enc=a.obst_enc).to(a.device)
best, it0 = -1e9, 0
ppo = PPO(env, net, pcfg)
if a.bc_coef and flights and not a.bc_no_demos:
    from dronerl.flights import observations
    tk = {k: getattr(ccfg, k) for k in ("ref_inflate", "ref_inflate_min", "ref_points")} if ccfg is not None else {}
    # samples up to the last gate only: what a pilot does after it (braking, or a crash after the course) is not imitated
    keep = [torch.as_tensor(f.next_gate) < f.n_gates for f in flights]
    from dronerl.demostarts import usable
    keep = [k & torch.as_tensor(usable(f, a.demo_doomed)) for k, f in zip(keep, flights)]   # not the doomed end of a crash
    if a.bc_dive_only:                  # only what the pilot does on dives (from 15 m before gate 1 to gate 5)
        from dronerl.demostarts import dive_samples
        keep = [k & torch.as_tensor(dive_samples(f)) for k, f in zip(keep, flights)]
    from dronerl.track import per_leg
    legs = per_leg(env.course.state) if a.long else None
    obs_act = [(o[k], torch.as_tensor(f.action)[k]) for (o, _), f, k in zip(observations(flights, "cpu", ecfg, track_kw=tk, legs=legs), flights, keep)]
    ppo.bc_obs = torch.cat([o for o, _ in obs_act]).to(a.device)
    ppo.bc_act = torch.cat([x for _, x in obs_act]).to(a.device)
    if ecfg.safety:                     # recorded flights are imitated at the neutral knob (s = 0.5, the reward without it), as the
        from dronerl.env import safety_feature        # network sees it (0 for a scaled column, safety_obs > 0)
        if ppo.bc_obs.shape[1] == env.obs_dim - 1:
            ppo.bc_obs = torch.cat([ppo.bc_obs, torch.zeros_like(ppo.bc_obs[:, :1])], 1)
        ppo.bc_obs[:, -1] = safety_feature(a.bc_knob, ecfg)
        if a.bc_knob_info:              # self-imitation (27 Dec 2026): each flight at its own knob value
            kv = torch.cat([torch.full((int(k.sum()),), float(f.info.get("knob", a.bc_knob))) for f, k in zip(flights, keep)]).to(a.device)
            ppo.bc_obs[:, -1] = safety_feature(kv, ecfg)
            print(f"imitation knob values from the flights: {sorted(set(round(float(f.info.get('knob', a.bc_knob)), 3) for f in flights))}", flush=True)
    print(f"behaviour cloning on {len(ppo.bc_obs)} recorded samples, weight {a.bc_coef} falling to 0 by iteration {a.bc_iters}", flush=True)
if a.resume:
    ck = torch.load(a.resume, map_location=a.device, weights_only=False)
    from dronerl.ppo import graft_wider_inputs
    # a checkpoint that already has the knob keeps it as the last column when it gains other inputs (e.g. actor_motion)
    grafted = graft_wider_inputs(ck["net"], net.state_dict(), keep_last=bool(ck.get("env_cfg", {}).get("safety")) and ecfg.safety)
    if grafted:
        print("zero-initialised new input columns:", grafted, flush=True)
    missing = net.load_state_dict(ck["net"], strict=False)
    assert all(k.startswith(("enc_", "rel.")) for k in missing.missing_keys) and not missing.unexpected_keys, missing
    if "opt" in ck and not missing.missing_keys and not grafted:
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
if a.bc_coef > 0 and a.bc_tracker:
    from dronerl.tracker import RouteTracker, TrackerCfg
    tracker = RouteTracker(TrackerCfg(speed=a.bc_speed))

    def expert(env, obs):
        tpos, _ = env._targets()
        g = torch.gather(tpos, 1, env.next_gate[:, None, None].expand(-1, 1, 3))[:, 0]
        w = ((g - env.sim.pos).norm(dim=1) > a.bc_gate) & (env.next_gate < env.goal)
        return tracker(env), w
    ppo.expert = expert
if a.bc_coef > 0 and a.bc_dive_expert:
    assert not a.bc_tracker, "one online expert at a time"
    from dronerl.pilot import DiveExpert
    ppo.expert = DiveExpert()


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
    if a.move_share and it >= a.move_from and (it - a.move_from) % 25 == 0:      # moving tier: share raised every 25 iterations
        x = min(1.0, (it - a.move_from + 25) / a.move_ramp) if a.move_ramp else 1.0
        env.course.cfg.move_share = ccfg.move_share = a.move_share * x      # taken up by the next bank (every bank_steps steps)
        print(f"moving-obstacle share {ccfg.move_share:.3f}", flush=True)
    if a.pair_next_ramp and it <= a.pair_next_ramp + 25 and (it - 1) % 25 == 0:   # hardest pairs ramped in (next bank)
        x = min(1.0, (it - 1) / a.pair_next_ramp)
        env.course.cfg.pair_next = ccfg.pair_next = (1 - x) * a.pair_next_from + x * pn_final
        print(f"pair_next {ccfg.pair_next:.3f}", flush=True)
    if a.tilt_ramp and it <= a.tilt_ramp + 25 and (it - 1) % 25 == 0:           # tilt raised every 25 iterations (next bank)
        x = min(1.0, (it - 1) / a.tilt_ramp)
        env.course.cfg.tilt_max_deg = (1 - x) * a.tilt_from_deg + x * tilt_final
        print(f"tilt_max_deg {env.course.cfg.tilt_max_deg:.2f}", flush=True)
    if a.loop_ramp and it <= a.loop_ramp + 25 and (it - 1) % 25 == 0:           # loop share raised every 25 iterations (next bank)
        x = min(1.0, (it - 1) / a.loop_ramp)
        env.course.cfg.loop_share = max(1e-6, x * loop_final)
        print(f"loop_share {env.course.cfg.loop_share:.3f}", flush=True)
    if a.split_ramp and it <= a.split_ramp + 25 and (it - 1) % 25 == 0:
        env.course.cfg.split_share = max(1e-6, min(1.0, (it - 1) / a.split_ramp) * split_final)
        print(f"split_share {env.course.cfg.split_share:.3f}", flush=True)
    if a.dive_ramp and it <= a.dive_ramp + 25 and (it - 1) % 25 == 0:
        env.course.cfg.dive_share = max(1e-6, min(1.0, (it - 1) / a.dive_ramp) * dive_final)
        print(f"dive_share {env.course.cfg.dive_share:.3f}", flush=True)
    if a.hard_ramp and it <= a.hard_ramp + 25 and (it - 1) % 25 == 0:
        x = min(1.0, (it - 1) / a.hard_ramp)
        for k in HARD:
            if hard_final[k] > 0:
                setattr(env.course.cfg, k, max(1e-6, x * hard_final[k]))
        print("hard shares", {k: round(getattr(env.course.cfg, k), 3) for k in HARD}, flush=True)
    if a.elem_ramp and it <= a.elem_ramp + 25 and (it - 1) % 25 == 0:
        x = min(1.0, (it - 1) / a.elem_ramp)
        for k in ELEM:
            if elem_final[k] > 0:
                setattr(env.course.cfg, k, max(1e-6, x * elem_final[k]))
        print("element shares", {k: round(getattr(env.course.cfg, k), 3) for k in ELEM}, flush=True)
    if a.hg_start_end is not None and (it - 1) % 25 == 0:
        if it == 1:
            hg_start0 = env.cfg.hg_start
        env.cfg.hg_start = hg_start0 + (a.hg_start_end - hg_start0) * min(1.0, (it - 1) / max(a.iters - 1, 1))
        print(f"hg_start {env.cfg.hg_start:.3f}", flush=True)
    if a.pl3_ramp and it <= a.pl3_ramp + 25 and (it - 1) % 25 == 0:
        env.course.cfg.pl3_share = max(1e-6, min(1.0, (it - 1) / a.pl3_ramp) * pl3_final)
        print(f"pl3_share {env.course.cfg.pl3_share:.3f}", flush=True)
    ppo.critic_only = it <= a.critic_warmup
    ppo.bc_coef = a.bc_coef * (max(0.0, 1.0 - (it - 1) / a.bc_iters) if a.bc_iters else 1.0)
    if ppo.bc_coef == 0:
        ppo.expert = None    # stop querying the tracker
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
              (f"demo {s['demo_success']:.3f}/{int(s['demo_episodes'])} " if env.demo is not None else "") + (f"bc_demo {m['bc_loss']:.3f} " if "bc_loss" in m else "") +
              f"to {s['timeout']:.3f} lap {s['lap']:.2f} vmax {s['top_speed']:.1f} ret {s['ret']:.1f} std {m['std']:.2f} lr {m['lr']:.1e} kl {m['kl']:.3f} "
              f"vl {m['v_loss']:.3f} " + (f"bc {m['bc']:.3f} " if ppo.expert is not None else "") + f"sps {row['sps']} rss {rss:.1f} gpu {gpu:.1f}", flush=True)
    if not all(x == x for x in m.values()):
        sys.exit("NaN in update; last checkpoint kept")
    if rss + gpu > a.max_rss_gb:
        save(os.path.join(out, "last.pt"), it=it)
        sys.exit("memory limit reached")
    if a.save_every and it % a.save_every == 0:
        save(os.path.join(out, f"ckpt_{it:05d}.pt"), it=it)
    if it % a.eval_every == 0 or it == a.iters:
        save(os.path.join(out, "last.pt"), it=it)
        e = evaluate(lambda _, o: net.act_mean(o), a.eval_episodes, 1.0, a.device, seed=777, env_cfg=ecfg, course_cfg=ccfg, params=qp)    # reported results use other seeds
        score = e["success_rate"] - a.lap_weight * ((e["s_per_gate"] or 5) * 2 if a.long else e["avg_lap_s"] or 10)    # 0.05: 1 s of lap time is worth 5 points
        if e["success_rate"] < a.success_floor:
            score -= 1.0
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
