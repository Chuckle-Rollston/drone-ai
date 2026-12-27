"""Safety-knob sweep (26 Dec 2026): fly checkpoints at fixed knob values and report, per (checkpoint, set, seed, s):
success, crash / miss / timeout, failure reasons, s per gate, gate pass rate, chatter (mean |a_t - a_{t-1}| per channel over live
steps, as scripts/action_smoothness.py), mean |action|, mean throttle command (action[0], -1 idle .. +1 full), share of live time
with throttle > 0.9, mean and top speed.

    python scripts/safety_sweep.py CKPT [CKPT ...] [--s 0 0.25 0.5 0.75 1] [--sets old_hard gen2 everything2 level] [--seeds 11 12]
                                   [--episodes N] [--graft] [--out results/safety/sweep.jsonl]

Sets: old_hard (original sampler, 3-12 gates, as gen_suite old_hard), gen2 (generator 2 mix, as gen_suite gen2), level (the 8 level
no-pole gap courses x episodes/8, the chatter set of action_smoothness.py), and every test set of scripts/elem_eval.py / hard_eval.py
(everything2, hard, mloop, hairpin, ldl, hgate2, mgate_hard, movers_hard, pl3, split, ...). old_hard / gen2 fly --episodes (default
2000) random courses; the file sets fly their courses (the first --episodes if given). Motion sets: live route (route_replan 20).

A checkpoint without the knob flies once per set and seed (s = null), unless --graft: then its net is grafted onto the knob-wide
input (ppo.graft_wider_inputs, one zero column) and flown at every s, which must give identical numbers at every s.
"""
import argparse, json, os, platform, sys, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
from dronerl.course import Reason
from dronerl.env import EnvCfg, RaceEnv
from dronerl.evaluate import evaluate
from dronerl.ppo import ActorCritic, graft_wider_inputs
from dronerl.policies import env_overrides, load_policy
from dronerl.track import TrackCfg, TrackState

G2 = dict(gen=1, leg_cyl=5, leg_box=2)


def knob_aware(ck):
    return bool((ck.get("env_cfg") or {}).get("safety", False)) or bool(ck.get("hp", {}).get("knob", False))


def grafted_policy(path, device):
    """A pre-knob teacher on the knob-wide input: same weights plus one zero input column (actor and critic)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    hp = dict(ck["hp"])
    old = ActorCritic(**hp)
    hp["obs_dim"], hp["priv_dim"] = hp["obs_dim"] + 1, hp["priv_dim"] + 1
    net = ActorCritic(**hp).to(device)
    sd = dict(ck["net"])
    assert graft_wider_inputs(sd, net.state_dict()), "nothing grafted"
    net.load_state_dict(sd)
    net.eval()
    del old
    f = lambda env, obs: net.act_mean(obs)
    f.env_overrides = dict(env_overrides(ck), safety=True)
    return f


def load_any(path, device):
    """-> (policy, numbers): camera students as scripts/elem_eval.py flies them where it can (student-el: window, LEDs, numbered
    gates), else load_policy."""
    import elem_eval
    if hasattr(elem_eval, "load_any"):
        return elem_eval.load_any(path, device)
    return load_policy(path, device), False


def make_policy(path, device, s, graft):
    """-> (policy, s used or None for a checkpoint without the knob, numbers)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    num = False
    if knob_aware(ck):
        pol, num = load_any(path, device)
    elif graft and ck.get("kind") != "student":
        pol = grafted_policy(path, device)
    else:
        pol, num = load_any(path, device)
        return pol, None, num
    ov = getattr(pol, "env_overrides", None)
    if ov is None:
        pol.env_overrides = ov = {}
    ov.update(safety=True, safety_fixed=float(s))
    return pol, s, num


def courses(kind, episodes):
    """-> (course_cfg, episodes, has_motion)."""
    import elem_eval
    if kind == "old_hard":
        return TrackCfg(), episodes or 2000, False
    if kind == "gen2":
        return TrackCfg(**G2), episodes or 2000, False
    if kind == "level":
        from dronerl.gaps import gap_course
        built = [gap_course(None, v) for v in range(8)]
        st = TrackState(**{k: torch.cat([getattr(s, k) for s, _ in built]) for k in vars(built[0][0])})
        E = episodes or 512
        idx = torch.arange(E) % len(st.n_gates)
        st = type(st)(**{k: v[idx] for k, v in vars(st).items()})
        return TrackCfg(layout=st), E, False
    st = elem_eval.load(kind)
    if episodes:
        st = type(st)(**{k: v[:episodes] for k, v in vars(st).items()})
    return TrackCfg(layout=st), len(st.n_gates), bool(elem_eval.tags(st)["any_motion"].any())


def run(pol, kind, seed, device, episodes, replan=20, numbers=False):
    ccfg, E, motion = courses(kind, episodes)
    if numbers:
        import dataclasses
        ccfg = dataclasses.replace(ccfg, numbers=True)
    ov = getattr(pol, "env_overrides", None)
    if motion and ov and any(k in ov for k in ("route_obs", "actor_motion")):
        ov["route_replan"] = replan
    r, tr, env, ok, lap = evaluate(pol, E, 1.0, device, seed, course_cfg=ccfg, record=True, params=getattr(pol, "params", None))
    act, live = tr["action"].float(), tr["live"].float()
    both = live[1:] * live[:-1]
    n_live = live.sum().clamp(min=1)
    dact = ((act[1:] - act[:-1]).abs() * both[..., None]).sum((0, 1)) / both.sum().clamp(min=1)
    thr = act[..., 0]
    speed = tr["vel"].float().norm(dim=-1)
    out = {k: r.get(k) for k in ("success_rate", "crash_rate", "miss_rate", "timeout_rate", "avg_lap_s", "s_per_gate", "gate_pass_rate",
                                 "avg_top_speed", "max_top_speed")}
    out["fail_reasons"] = {Reason(k).name: v for k, v in r["fail_reasons"].items()}
    out.update(episodes=E, chatter=[round(float(x), 4) for x in dact],
               act_abs=[round(float(x), 3) for x in (act.abs() * live[..., None]).sum((0, 1)) / n_live],
               throttle=round(float((thr * live).sum() / n_live), 4), throttle_gt09=round(float(((thr > 0.9).float() * live).sum() / n_live), 4),
               mean_speed=round(float((speed * live).sum() / n_live), 3))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--s", type=float, nargs="*", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    p.add_argument("--sets", nargs="*", default=["old_hard", "gen2", "everything2", "level"])
    p.add_argument("--seeds", type=int, nargs="*", default=[11, 12])
    p.add_argument("--episodes", type=int, default=0, help="old_hard / gen2: random courses (default 2000); file sets: the first N")
    p.add_argument("--graft", action="store_true", help="fly pre-knob teachers grafted onto the knob input at every s")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", default="results/safety/sweep.jsonl")
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for ck in a.checkpoints:
        done_plain = set()
        for kind in a.sets:
            for seed in a.seeds:
                for s in a.s:
                    t = time.time()
                    pol, used, num = make_policy(ck, a.device, s, a.graft)
                    if used is None:                       # no knob: once per set and seed
                        if (kind, seed) in done_plain:
                            continue
                        done_plain.add((kind, seed))
                    row = dict(checkpoint=ck, set=kind, seed=seed, s=used, grafted=bool(a.graft and used is not None and not
                               knob_aware(torch.load(ck, map_location="cpu", weights_only=False))),
                               machine=platform.node(), device=a.device, **run(pol, kind, seed, a.device, a.episodes, numbers=num))
                    row["seconds"] = round(time.time() - t)
                    print(json.dumps(row), flush=True)
                    with open(a.out, "a") as f:
                        f.write(json.dumps(row) + "\n")
