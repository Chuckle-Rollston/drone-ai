"""Unbiased evaluation: every env flies exactly one episode, all episodes are counted. Also picks single flights for replays."""
import torch

from .env import RaceEnv


@torch.no_grad()
def evaluate(policy, episodes=100, difficulty=1.0, device="mps", seed=12345, env_cfg=None, course_cfg=None, record=False, params=None):
    """policy(env, obs) -> action (N,4). Returns a metrics dict (and per-step records if record=True). A policy may carry
    env_overrides (EnvCfg fields its observation needs, e.g. route_obs); they are applied to env_cfg."""
    if getattr(policy, "env_overrides", None):
        import dataclasses
        from .env import EnvCfg
        from .track import TrackCfg
        ov = dict(policy.env_overrides)
        assert isinstance(course_cfg, TrackCfg) or set(ov) <= {"safety", "safety_fixed", "safety_obs"}, \
            "this policy observes the reference route, which exists on long tracks only"
        tk = {k: ov.pop(k) for k in ("ref_inflate", "ref_inflate_min") if k in ov}   # TrackCfg fields
        if tk:
            course_cfg = dataclasses.replace(course_cfg, **tk)
        env_cfg = dataclasses.replace(env_cfg or EnvCfg(), **ov)
    env = RaceEnv(episodes, device, env_cfg, course_cfg, params, seed=seed, auto_reset=False)
    env.fixed_difficulty = difficulty
    env.reset_mask(torch.ones(episodes, dtype=torch.bool, device=env.device))
    obs, _ = env.observe()
    if hasattr(policy, "reset"):
        policy.reset(env)
    live = torch.ones(episodes, dtype=torch.bool, device=env.device)
    res = {k: torch.zeros(episodes, dtype=torch.bool, device=env.device) for k in ("success", "crashed", "missed", "timeout")}
    g1 = torch.zeros_like(live)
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
    if env.long:
        n_g, got, bad = env.goal.float(), gates.float(), (~ok).sum().item()
        out.update(gates_avg=n_g.mean().item(), gates_passed_avg=got.mean().item(), gate_pass_rate=got.sum().item() / max(got.sum().item() + bad, 1),
                   s_per_gate=(lap[ok] / n_g[ok]).mean().item() if laps.numel() else None,
                   success_by_gates={int(k): round(ok[env.goal == k].float().mean().item(), 4) for k in env.goal.unique()})
    if not record:
        return out
    keys = ("pos", "quat", "vel", "action", "gates_passed", "live", "omega", "motor")
    traj = {k: torch.stack([l[i] for l in log]) for i, k in enumerate(keys)}
    traj.update(crashed=res["crashed"].cpu(), reason=reason.cpu(), gates=gates.cpu())      # per episode, not per step
    return out, traj, env, ok.cpu(), lap.cpu()


def choose(order_by, among, pick="median"):
    """Index of the episode with the median or smallest order_by (N,) where among (N,) is true, or None if there is none."""
    idx = torch.where(among)[0]
    order = idx[order_by[idx].argsort()]
    return int(order[len(order) // 2 if pick == "median" else 0]) if len(order) else None


def flight(tr, env, i, title):
    """One recorded episode in the form dronerl.video wants."""
    T, st = int(tr["live"][:, i].sum()), env.course.state
    course = type(st)(**{k: v[i:i + 1].cpu() for k, v in vars(st).items()})
    return dict(course=course, cfg=env.course.cfg, cam_uptilt=env.cfg.cam_uptilt_deg, title=title,
                **{k: tr[k][:T, i] for k in ("pos", "quat", "vel", "action", "gates_passed")})
