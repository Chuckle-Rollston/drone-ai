"""Swap a checkpoint's pooled obstacle encoders for the relational one without retraining the policy.

The pooled encoders (one for the actor, one for the critic) add a vector to the first hidden layer. This fits the shared
RelationalEncoder's two outputs to those vectors on states the checkpoint itself visits, then keeps everything else (MLPs,
normalisers, std) unchanged. The result runs at the relational encoder's cost and behaves almost like the original; check
with scripts/evaluate.py before fine-tuning it with scripts/train.py --resume ... --obst-enc rel.
python scripts/fold_encoder.py checkpoints/teacher_long.pt runs/l1b_fold/folded.pt --long --track gap_share=0.15 --phys ...
"""
import argparse, os, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.env import EnvCfg, RaceEnv
from dronerl.physics import params_from
from dronerl.policies import load_teacher
from dronerl.ppo import ActorCritic
from dronerl.track import TrackCfg

p = argparse.ArgumentParser()
p.add_argument("src")
p.add_argument("out")
p.add_argument("--envs", type=int, default=4096)
p.add_argument("--steps", type=int, default=300, help="rollout steps per collection round")
p.add_argument("--rounds", type=int, default=3, help="collection rounds, each followed by fitting")
p.add_argument("--fit-steps", type=int, default=1500)
p.add_argument("--batch", type=int, default=16384)
p.add_argument("--noise", type=float, default=0.1, help="action noise while collecting states")
p.add_argument("--long", action="store_true")
p.add_argument("--track", nargs="*", default=[])
p.add_argument("--phys", nargs="*", default=[])
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
torch.manual_seed(a.seed)
dev = a.device

old, ck = load_teacher(a.src, dev)
assert old.enc_a is not None and old.rel is None, "needs a checkpoint with the pooled encoders"
new = ActorCritic(**{**ck["hp"], "obst_enc": "rel"}).to(dev)
res = new.load_state_dict({k: v for k, v in ck["net"].items() if not k.startswith("enc_")}, strict=False)
assert all(k.startswith("rel.") for k in res.missing_keys) and not res.unexpected_keys, res
ecfg = EnvCfg(**{k: v for k, v in ck.get("env_cfg", {}).items() if hasattr(EnvCfg, k)})
ccfg = TrackCfg() if a.long else None
for kv in a.track:
    k, v = kv.split("=")
    setattr(ccfg, k, type(getattr(ccfg, k))(float(v)))
env = RaceEnv(a.envs, dev, ecfg, ccfg, params_from(a.phys), seed=a.seed + 100)
env.set_curriculum(1.0)
env.reset_mask(torch.ones(a.envs, dtype=torch.bool, device=dev))
opt = torch.optim.Adam(new.rel.parameters(), lr=1e-3)


@torch.no_grad()
def collect(driver):
    obs, priv = env.observe()
    O, P = [], []
    for _ in range(a.steps):
        mu = driver.act_mean(obs)
        obs, priv, *_ = env.step(mu + a.noise * torch.randn_like(mu))
        O.append(obs)
        P.append(priv)
    return torch.cat(O), torch.cat(P)


def contributions(net, obs, priv):
    t = net.rel.trunk(obs)
    return [net.rel.add_to(torch.zeros(len(obs), net.rel.up[i].shape[0], device=dev), t, i) for i in (0, 1)]


t0 = time.time()
for rnd in range(a.rounds):
    O, P = collect(old if rnd == 0 else new)      # later rounds: states the folded network itself visits
    with torch.no_grad():
        j = torch.randperm(len(O), device=dev)[:65536]
        scale = old.enc_a(O[j]).square().mean(), old.enc_c(P[j]).square().mean()
    for it in range(a.fit_steps):
        if rnd == a.rounds - 1 and it == a.fit_steps // 2:
            for g in opt.param_groups:
                g["lr"] = 3e-4
        j = torch.randint(len(O), (a.batch,), device=dev)
        with torch.no_grad():
            ta, tc = old.enc_a(O[j]), old.enc_c(P[j])
        ya, yc = contributions(new, O[j], P[j])
        loss = (ya - ta).square().mean() / scale[0] + (yc - tc).square().mean() / scale[1]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it % 500 == 0 or it == a.fit_steps - 1:
            print(f"round {rnd} fit {it} relative error {loss.item() / 2:.4f} t {time.time() - t0:.0f}s", flush=True)
    with torch.no_grad():
        j = torch.randperm(len(O), device=dev)[:65536]
        da = (new.act_mean(O[j]).clamp(-1, 1) - old.act_mean(O[j]).clamp(-1, 1)).abs()
        dv = (new.value(P[j]) - old.value(P[j])).abs()
        print(f"round {rnd}: action difference mean {da.mean():.4f} p99 {da.flatten().quantile(0.99):.4f}, value difference mean {dv.mean():.4f} "
              f"(values {old.value(P[j]).abs().mean():.2f})", flush=True)

os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
torch.save(dict(net=new.state_dict(), hp=new.hp, difficulty=ck.get("difficulty", 1.0), env_cfg=ck.get("env_cfg"), ppo_cfg=ck.get("ppo_cfg"),
                folded_from=a.src, fold_args=vars(a)), a.out + ".tmp")
os.replace(a.out + ".tmp", a.out)
print("saved", a.out)
