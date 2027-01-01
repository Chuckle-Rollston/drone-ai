"""Give a trained teacher the route observation (EnvCfg.route_obs): widen the first layers of actor and critic for the new
input columns with zero weights, so the grafted network acts and values exactly as before until it trains.
The new columns come at the end of the observation (and so before the critic's extra privileged inputs, which move up).
python scripts/graft_route.py checkpoints/teacher_long.pt runs/l1g_graft.pt [--points 6] [--step 2.5]"""
import argparse, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.ppo import ActorCritic


def graft(ck, add):
    hp = dict(ck["hp"])
    old = ActorCritic(**hp)
    old.load_state_dict(ck["net"])
    o, p = hp["obs_dim"], hp["priv_dim"]
    hp.update(obs_dim=o + add, priv_dim=p + add)
    new = ActorCritic(**hp)
    sd, nsd = old.state_dict(), new.state_dict()
    for k in nsd:
        v = sd[k]
        if k == "actor.0.weight":
            nsd[k] = torch.cat([v, torch.zeros(v.shape[0], add)], 1)
        elif k == "critic.0.weight":
            nsd[k] = torch.cat([v[:, :o], torch.zeros(v.shape[0], add), v[:, o:]], 1)
        elif k in ("obs_norm.mean", "obs_norm.var"):
            nsd[k] = torch.cat([v, torch.zeros(add) if k.endswith("mean") else torch.ones(add)])
        elif k in ("priv_norm.mean", "priv_norm.var"):
            fill = torch.zeros(add) if k.endswith("mean") else torch.ones(add)
            nsd[k] = torch.cat([v[:o], fill, v[o:]])
        else:
            assert nsd[k].shape == v.shape, k
            nsd[k] = v
    new.load_state_dict(nsd)
    return new, hp


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--points", type=int, default=6)
    p.add_argument("--step", type=float, default=2.5)
    a = p.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    net, hp = graft(ck, 3 * a.points)
    env_cfg = dict(ck.get("env_cfg") or {}, route_obs=a.points, route_step=a.step)
    out = {k: v for k, v in ck.items() if k not in ("opt", "lr")}
    out.update(net=net.state_dict(), hp=hp, env_cfg=env_cfg, grafted_from=a.checkpoint)
    torch.save(out, a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)
    print("wrote", a.out, "obs", hp["obs_dim"], "priv", hp["priv_dim"])
