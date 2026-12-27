"""Loading trained policies behind one interface: policy(env, obs) -> action."""
import torch

from .ppo import ActorCritic


def load_teacher(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = ActorCritic(**ck["hp"]).to(device)
    net.load_state_dict(ck["net"])
    net.eval()
    return net, ck


def load_policy(path, device):
    """Teacher or student, whichever the checkpoint holds."""
    if torch.load(path, map_location="cpu", weights_only=False).get("kind") == "student":
        from .student import student_policy
        return student_policy(path, device)
    return teacher_policy(path, device)


def teacher_policy(path, device, safety=None):
    """safety: None, or a value in [0, 1] at which a knob-aware checkpoint flies (EnvCfg.safety_fixed); a checkpoint without the knob
    ignores it."""
    net, ck = load_teacher(path, device)
    f = lambda env, obs: net.act_mean(obs)
    f.env_overrides = env_overrides(ck)
    if safety is not None and f.env_overrides.get("safety"):
        f.env_overrides["safety_fixed"] = float(safety)
    return f


def env_overrides(ck):
    """EnvCfg fields a checkpoint's observation depends on (the route points), for evaluate() to apply."""
    e = ck.get("env_cfg") or {}
    out = {k: e[k] for k in ("route_obs", "route_step")} if e.get("route_obs", 0) > 0 else {}
    if e.get("obst_obs", True) is False:
        out["obst_obs"] = False
    if out and e.get("route_replan", 0) > 0:                       # trained with the live route: evaluate with it too
        out["route_replan"] = e["route_replan"]
    if e.get("actor_motion", False):                              # the actor reads gate / obstacle velocities (25 Dec 2026)
        out["actor_motion"] = True
    if e.get("safety", False):                                    # the actor reads the safety knob (last column, 26 Dec 2026)
        out["safety"] = True
        if e.get("safety_obs", 0.0) > 0:                          # ... scaled and centred
            out["safety_obs"] = e["safety_obs"]
    tc = ck.get("track_cfg") or {}
    for k in ("ref_inflate", "ref_inflate_min"):                   # TrackCfg fields: evaluate() applies them to the course
        if out and k in tc:
            out[k] = tc[k]
    return out
