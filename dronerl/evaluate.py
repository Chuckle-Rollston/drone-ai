"""Unbiased evaluation: every env flies exactly one episode, all episodes are counted."""
import torch

from . import path
from .env import RaceEnv


@torch.no_grad()
def evaluate(policy, episodes=100, difficulty=1.0, device="mps", seed=12345, env_cfg=None, course_cfg=None, record=False, params=None, detail=False):
    """policy(env, obs) -> action (N,4). Returns a metrics dict (and per-step records if record=True, or per-episode results
    if detail=True). path_*: metres flown to the last gate and the shortest path through the openings, successful episodes only."""
    env = RaceEnv(episodes, device, env_cfg, course_cfg, params, seed=seed, auto_reset=False)
    env.fixed_difficulty = difficulty
    env.reset_mask(torch.ones(episodes, dtype=torch.bool, device=env.device))
    obs, _ = env.observe()
    if hasattr(policy, "reset"):
        policy.reset(env)
    live = torch.ones(episodes, dtype=torch.bool, device=env.device)
    res = {k: torch.zeros(episodes, dtype=torch.bool, device=env.device) for k in ("success", "crashed", "missed", "timeout")}
    g1 = torch.zeros_like(live)
    flown, ref = torch.zeros(episodes, device=env.device), path.course_line(env.course)[1]
    gates = torch.zeros(episodes, dtype=torch.long, device=env.device)
    lap, top, reason = torch.zeros(episodes, device=env.device), torch.zeros(episodes, device=env.device), torch.zeros(episodes, dtype=torch.long, device=env.device)
    log = []
    for t in range(int(env.goal.max()) * env.cfg.steps_per_gate + 500 if env.long else env.cfg.max_steps):
        if record:
            log.append([x.cpu() for x in (env.sim.pos, env.sim.quat, env.sim.vel, env.hist[:, 0], env.next_gate, live, env.sim.omega, env.sim.motor)])
        obs, _, _, done, _, info = env.step(policy(env, obs))
        end = done & live
        for k in res:
            res[k] |= info[k] & end
        lap = torch.where(end, info["lap"], lap)
        top = torch.where(end, info["top_speed"], top)
        reason = torch.where(end, info["reason"], reason)
        g1 |= end & (env.next_gate >= 1)
        flown = torch.where(end, info["flown"], flown)
        gates = torch.where(end, info["gates"], gates)
        live = live & ~done    # not in place: on CPU the recording holds this very tensor
        if t % 25 == 24 and not live.any():
            break
    ok = res["success"]
    n = episodes
    laps = lap[ok]
    out = dict(episodes=n, difficulty=difficulty, success_rate=ok.sum().item() / n, crash_rate=res["crashed"].sum().item() / n,
               miss_rate=res["missed"].sum().item() / n, timeout_rate=res["timeout"].sum().item() / n, gate1_rate=g1.sum().item() / n,
               avg_lap_s=laps.mean().item() if laps.numel() else None, best_lap_s=laps.min().item() if laps.numel() else None,
               avg_top_speed=top.mean().item(), max_top_speed=top.max().item(),
               fail_reasons={int(k): int(v) for k, v in zip(*torch.unique(reason[~ok].cpu(), return_counts=True))})
    ratio = flown / ref
    out.update(path_m=flown[ok].mean().item() if laps.numel() else None, path_ratio=ratio[ok].mean().item() if laps.numel() else None)
    if env.long:
        n_g, got, bad = env.goal.float(), gates.float(), (~ok).sum().item()
        out.update(gates_avg=n_g.mean().item(), gates_passed_avg=got.mean().item(), gate_pass_rate=got.sum().item() / max(got.sum().item() + bad, 1),
                   s_per_gate=(lap[ok] / n_g[ok]).mean().item() if laps.numel() else None,
                   success_by_gates={int(k): round(ok[env.goal == k].float().mean().item(), 4) for k in env.goal.unique()})
    if detail:
        return out, dict(success=ok.cpu(), lap=lap.cpu(), flown=flown.cpu(), shortest=ref.cpu(), reason=reason.cpu()), env
    if not record:
        return out
    keys = ("pos", "quat", "vel", "action", "gates_passed", "live", "omega", "motor")
    traj = {k: torch.stack([l[i] for l in log]) for i, k in enumerate(keys)}
    return out, traj, env, ok.cpu(), lap.cpu()
