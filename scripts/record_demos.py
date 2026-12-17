"""Records demonstration files by flying a checkpoint, to test the imitation pipeline without a pilot.
Every file is tagged source="policy"; nothing here can produce a "human" file.
python scripts/record_demos.py checkpoints/teacher_fast.pt --out runs/bc_test/demos --flights 300
Run it again with another --difficulty and --seed to add to the folder: a clone of difficulty 1 alone cannot fly an empty course."""
import argparse, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.demos import Demo, course_from_env, save_demo
from dronerl.env import RaceEnv
from dronerl.policies import load_policy

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--out", required=True)
p.add_argument("--flights", type=int, default=300)
p.add_argument("--difficulty", type=float, default=1.0)
p.add_argument("--envs", type=int, default=128)
p.add_argument("--seed", type=int, default=50000, help="keep it away from the evaluation seeds")
p.add_argument("--keep-failures", action="store_true", help="also write flights that crashed or missed a gate")
p.add_argument("--device", default="cpu")
a = p.parse_args()



@torch.no_grad()
def fly(policy, n, seed):
    """One episode per env. Returns the env, states and commands (T,n,.), episode lengths and successes."""
    env = RaceEnv(n, a.device, seed=seed, auto_reset=False)
    env.fixed_difficulty = a.difficulty
    everyone = torch.ones(n, dtype=torch.bool, device=env.device)
    env.reset_mask(everyone)
    obs, _ = env.observe()
    if hasattr(policy, "reset"):
        policy.reset(env)
    live, ok, length = everyone, ~everyone, torch.zeros(n, dtype=torch.long, device=env.device)
    log = {k: [] for k in ("pos", "quat", "vel", "omega", "action")}
    while live.any():       # the env's own time limit ends every episode
        s = env.sim
        act = policy(env, obs).clamp(-1, 1)
        for k, v in zip(log, (s.pos, s.quat, s.vel, s.omega, act)):
            log[k].append(v)
        obs, _, _, done, _, info = env.step(act)
        length = length + live
        ok = ok | (live & info["success"])
        live = live & ~done
    return env, {k: torch.stack(v).cpu().numpy() for k, v in log.items()}, length.tolist(), ok.tolist()


policy = load_policy(a.checkpoint, a.device)
n = flown = samples = 0
while n < a.flights:
    seed = a.seed + flown
    if flown >= 20 * a.flights + a.envs:
        sys.exit(f"only {n} of {flown} flights succeeded, giving up (see --keep-failures)")
    env, log, length, ok = fly(policy, a.envs, seed)
    flown += a.envs
    for i in range(a.envs):
        T = length[i]
        if n == a.flights or T < 20 or not (ok[i] or a.keep_failures):
            continue
        save_demo(os.path.join(a.out, f"policy_{seed}_{i:04d}.npz"), Demo(
            **{k: v[:T, i] for k, v in log.items()}, **course_from_env(env, i), source="policy", level=a.difficulty,
            info=dict(checkpoint=os.path.basename(a.checkpoint), seed=seed, env=i, success=ok[i])))
        n, samples = n + 1, samples + T
print(f"{n} flights ({samples} samples, {samples / 100:.0f} s) in {a.out}, source=policy; flew {flown}")
