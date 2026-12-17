"""Behaviour cloning of the teacher network from a folder of demonstrations (format: dronerl/demos.py).
python scripts/bc.py runs/bc_test/demos --name bc_test
python scripts/evaluate.py runs/bc_test/bc.pt --device cpu
python scripts/train.py --name bc_ft --resume runs/bc_test/bc.pt        (add --obst-enc if bc.py was given it)

Cloning says nothing about the critic, and PPO driven by a random critic can wreck a cloned policy in its first updates.
--critic-iters therefore fits the critic alone, on returns of the cloned policy flown in the simulator.
Status: fine-tuning loads and runs, but in short CPU trials (512-1024 envs, up to 80 iterations) PPO lowered the success rate of the clone,
less so with a larger batch (--set horizon=256). Not tried at the usual 8192 envs. Compare with the clone before trusting a fine-tuned net."""
import argparse, collections, copy, json, math, os, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dronerl.demos import DemoError, load_folder, to_observations
from dronerl.env import HIST, RaceEnv
from dronerl.ppo import PPO, ActorCritic, PPOCfg

p = argparse.ArgumentParser()
p.add_argument("demos", help="folder of .npz flights")
p.add_argument("--name", required=True, help="output goes to runs/<name>/bc.pt")
p.add_argument("--source", choices=["any", "human", "policy"], default="any", help="use only flights with this tag")
p.add_argument("--keep-incomplete", action="store_true", help="also learn from flights that crash, miss or stop early (up to that point)")
p.add_argument("--val", type=float, default=0.15, help="fraction of flights held out")
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--patience", type=int, default=20, help="epochs without a better validation loss before stopping")
p.add_argument("--batch", type=int, default=1024)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--weight-decay", type=float, default=1e-4)
p.add_argument("--hist-noise", type=float, default=0.3, help="std of training noise on the motor and action-history inputs. "
               "Without it the clone mostly copies its previous command: lower validation loss, but unstable in flight")
p.add_argument("--obst-enc", action="store_true", help="add the shared obstacle encoder, as in train.py")
p.add_argument("--init-std", type=float, default=0.15, help="action std stored for fine-tuning")
p.add_argument("--critic-iters", type=int, default=30, help="critic warm-up iterations; 0 = leave the critic untrained")
p.add_argument("--critic-envs", type=int, default=512)
p.add_argument("--difficulty", type=float, default=None, help="curriculum level stored for fine-tuning; default: mean level of the demos, 0 if unknown")
p.add_argument("--device", default="cpu")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

torch.manual_seed(a.seed)
try:
    names, demos = load_folder(a.demos)
except (DemoError, FileNotFoundError) as e:
    sys.exit(f"error: {e}")
keep = [i for i, d in enumerate(demos) if a.source in ("any", d.source)]
names, demos = [names[i] for i in keep], [demos[i] for i in keep]
if not demos:
    sys.exit(f"error: no flight in {a.demos} has source={a.source}")
flights = to_observations(demos, a.device)
print("outcomes", dict(collections.Counter(f"{f.gates} gates, {f.outcome}" for f in flights)))
use = [i for i, f in enumerate(flights) if a.keep_incomplete or f.complete]
for i in set(range(len(flights))) - set(use):
    print(f"skipped {names[i]}: {flights[i].gates} gates, {flights[i].outcome}")
if len(use) < 2:
    sys.exit(f"error: {len(use)} usable flights, need at least 2 (one for validation)")
sources = dict(collections.Counter(demos[i].source for i in use))
perm = [use[j] for j in torch.randperm(len(use)).tolist()]
nval = min(max(1, round(a.val * len(use))), len(use) - 1)
val, train = perm[:nval], perm[nval:]
cat = lambda idx, k: torch.cat([getattr(flights[i], k) for i in idx])
X, Y, P, Xv, Yv = cat(train, "obs"), cat(train, "action"), cat(train, "priv"), cat(val, "obs"), cat(val, "action")
print(f"flights by source {sources}; train {len(train)} flights, {len(X)} samples; validation {len(val)} flights, {len(Xv)} samples")

env = RaceEnv(a.critic_envs if a.critic_iters else 1, a.device, seed=a.seed + 300)
net = ActorCritic(env.obs_dim, env.priv_dim, thrust_bias=env.sim.hover_action().mean().item(), init_std=a.init_std,
                  raw_from=env.raw_from, obst_enc=a.obst_enc).to(a.device)
net.obs_norm.update(X)
net.priv_norm.update(P)
for nm in (net.obs_norm, net.priv_norm):
    nm.count.fill_(5e7)     # the cap in RunningNorm: PPO's first batches must not shift the inputs of the cloned policy
MOTOR_HIST = slice(18, 22 + 4 * HIST)     # columns of RaceEnv.observe: motor speeds, then the last HIST actions


def loss_fn(mu, y):
    """Squared error, except that overshooting a saturated command is free: the simulator clips actions to [-1,1]."""
    e = mu - y
    free = ((y >= 1) & (e > 0)) | ((y <= -1) & (e < 0))
    return torch.where(free, torch.zeros_like(e), e).square().mean(0)


@torch.no_grad()
def val_loss():
    return torch.cat([(net.act_mean(x).clamp(-1, 1) - y).square() for x, y in zip(Xv.split(8192), Yv.split(8192))]).mean(0)


params = [*net.actor.parameters(), *(net.enc_a.parameters() if a.obst_enc else [])]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
base = (Yv - Y.mean(0)).square().mean().item()      # predicting the mean command
best, best_ep, best_state, t0 = math.inf, 0, None, time.time()
for ep in range(1, a.epochs + 1):
    tot = 0.0
    for j in torch.randperm(len(X), device=X.device).split(a.batch):
        x = X[j]
        if a.hist_noise:
            x[:, MOTOR_HIST] += a.hist_noise * torch.randn_like(x[:, MOTOR_HIST])
        loss = loss_fn(net.act_mean(x), Y[j]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        tot += loss.item() * len(j)
    v = val_loss()
    if v.mean().item() < best:
        best, best_ep, best_axes, best_state = v.mean().item(), ep, v.tolist(), copy.deepcopy(net.state_dict())
    if ep % 10 == 0 or ep == 1:
        print(f"epoch {ep} train {tot / len(X):.5f} val {v.mean().item():.5f} best {best:.5f} ({best_ep}) {time.time() - t0:.0f}s", flush=True)
    if ep - best_ep >= a.patience:
        break
if best_state is None:
    sys.exit("error: the validation loss was never finite")
net.load_state_dict(best_state)
print(f"best epoch {best_ep}: validation mse {best:.5f} (mean-command baseline {base:.5f}); thrust, roll, pitch, yaw: " + ", ".join(f"{x:.5f}" for x in best_axes))

levels = [0.0 if math.isnan(demos[i].level) else demos[i].level for i in use]
difficulty = a.difficulty if a.difficulty is not None else sum(levels) / len(levels)
if a.critic_iters:
    cfg = PPOCfg()
    env.set_curriculum(difficulty)
    env.reset_mask(torch.ones(env.n, dtype=torch.bool, device=env.device))
    ppo = PPO(env, net, cfg)
    cp = [*net.critic.parameters(), *(net.enc_c.parameters() if a.obst_enc else [])]
    copt = torch.optim.Adam(cp, lr=1e-3)
    for it in range(a.critic_iters):
        D = ppo.collect()
        ev = 1 - (D["ret"] - D["val"]).var() / D["ret"].var()
        for _ in range(cfg.epochs):
            for j in torch.randperm(len(D["ret"]), device=env.device).chunk(cfg.minibatches):
                vl = (net.value(D["priv"][j]) - D["ret"][j]).square().mean()
                copt.zero_grad(set_to_none=True)
                vl.backward()
                torch.nn.utils.clip_grad_norm_(cp, 1.0)
                copt.step()
        if it % 10 == 9 or it == a.critic_iters - 1:
            print(f"critic {it + 1} explained variance {ev.item():.3f} success with noise {env.pop_stats()['success']:.3f}", flush=True)

out = os.path.join("runs", a.name)
os.makedirs(out, exist_ok=True)
path = os.path.join(out, "bc.pt")
meta = dict(demo_sources=sources, demos=os.path.abspath(a.demos), val_mse=best, baseline_mse=base, epoch=best_ep, args=vars(a))
# no "opt" key: train.py then starts PPO with a fresh optimiser
torch.save(dict(net=net.state_dict(), hp=net.hp, difficulty=difficulty, bc=meta), path + ".tmp")
os.replace(path + ".tmp", path)
json.dump(dict(meta, difficulty=difficulty, train=[names[i] for i in train], val=[names[i] for i in val]), open(os.path.join(out, "bc.json"), "w"), indent=1)
print("saved", path)
