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


def teacher_policy(path, device):
    net, ck = load_teacher(path, device)
    f = lambda env, obs: net.act_mean(obs)
    f.env_overrides = env_overrides(ck)
    return f


def env_overrides(ck):
    """EnvCfg fields a checkpoint's observation depends on (the route points), for evaluate() to apply."""
    e = ck.get("env_cfg") or {}
    out = {k: e[k] for k in ("route_obs", "route_step")} if e.get("route_obs", 0) > 0 else {}
    if e.get("obst_obs", True) is False:
        out["obst_obs"] = False
    if out and "ref_inflate" in (ck.get("track_cfg") or {}):
        out["ref_inflate"] = ck["track_cfg"]["ref_inflate"]       # a TrackCfg field: evaluate() applies it to the course
    return out
