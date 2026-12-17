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
    net, _ = load_teacher(path, device)
    return lambda env, obs: net.act_mean(obs)
