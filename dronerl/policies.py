"""Loading trained policies behind one interface: policy(env, obs) -> action."""
import torch

from .ppo import ActorCritic


def load_teacher(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = ActorCritic(**ck["hp"]).to(device)
    net.load_state_dict(ck["net"])
    net.eval()
    return net, ck


def teacher_policy(path, device):
    net, _ = load_teacher(path, device)
    return lambda env, obs: net.act_mean(obs)
