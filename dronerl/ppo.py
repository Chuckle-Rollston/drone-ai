"""Compact PPO with an asymmetric critic, adaptive learning rate and on-device rollouts."""
from dataclasses import dataclass

import torch
import torch.nn as nn


class RunningNorm(nn.Module):
    """Normalises features [0, raw_from); the rest pass through. Obstacle features are constant until the curriculum
    adds obstacles, so normalising them would turn the first real obstacle into a block of saturated inputs."""

    def __init__(self, dim, raw_from=None):
        super().__init__()
        self.raw_from = dim if raw_from is None else raw_from
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1])
        m, v, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        tot = self.count + n
        d = m - self.mean
        self.var.copy_((self.var * self.count + v * n + d.square() * self.count * n / tot) / tot)
        self.mean.add_(d * n / tot)
        self.count.copy_(tot.clamp(max=5e7))   # keeps adapting as the curriculum shifts the distribution

    def forward(self, x):
        k = self.raw_from
        z = ((x[..., :k] - self.mean[:k]) / (self.var[:k] + 1e-4).sqrt()).clamp(-8, 8)
        return torch.cat([z, x[..., k:]], -1)


def mlp(i, hidden, o):
    layers = []
    for h in hidden:
        layers += [nn.Linear(i, h), nn.ELU()]
        i = h
    return nn.Sequential(*layers, nn.Linear(i, o))


class ObstacleEncoder(nn.Module):
    """One network shared by all obstacle slots, pooled over active ones. Its output is added to the first hidden layer
    through a zero-initialised map, so it can be attached to an already trained network without changing it."""
    M, F = 6, 10    # slots and features per slot, see RaceEnv.observe

    def __init__(self, start, out, width=96):
        super().__init__()
        self.start = start
        self.net = nn.Sequential(nn.Linear(self.F + 6, width), nn.ELU(), nn.Linear(width, width), nn.ELU())
        self.out = nn.Linear(2 * width, out)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, obs):
        s, m, f = self.start, self.M, self.F
        ob, on = obs[:, s:s + m * f].reshape(-1, m, f), obs[:, s + m * f:s + m * f + m, None]
        gate = obs[:, 38:50].reshape(-1, 4, 3).mean(1)                  # next gate centre, body frame
        ctx = torch.cat([obs[:, 3:6], gate], 1)[:, None].expand(-1, m, -1)   # body velocity and target
        e = self.net(torch.cat([ob, ctx], -1)) * on
        return self.out(torch.cat([e.amax(1), e.mean(1)], -1))


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, priv_dim, act_dim=4, hidden=(512, 256, 128), init_std=0.4, thrust_bias=0.0, raw_from=None, obst_enc=False):
        super().__init__()
        self.hp = dict(obs_dim=obs_dim, priv_dim=priv_dim, act_dim=act_dim, hidden=tuple(hidden), raw_from=raw_from, obst_enc=obst_enc)
        self.obs_norm, self.priv_norm = RunningNorm(obs_dim, raw_from), RunningNorm(priv_dim, raw_from)
        self.actor, self.critic = mlp(obs_dim, hidden, act_dim), mlp(priv_dim, hidden, 1)
        self.enc_a = ObstacleEncoder(raw_from + 3, hidden[0]) if obst_enc else None
        self.enc_c = ObstacleEncoder(raw_from + 3, hidden[0]) if obst_enc else None
        self.log_std = nn.Parameter(torch.full((act_dim,), float(torch.tensor(init_std).log())))
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()
            self.actor[-1].bias[0] = thrust_bias

    def act_mean(self, obs):
        return self._run(self.actor, self.enc_a, self.obs_norm(obs), obs)

    @staticmethod
    def _run(net, enc, z, raw):
        return net(z) if enc is None else net[1:](net[0](z) + enc(raw))

    def value(self, priv):
        return self._run(self.critic, self.enc_c, self.priv_norm(priv), priv).squeeze(-1)


def log_prob(a, mu, log_std):
    return (-0.5 * ((a - mu) / log_std.exp()).square() - log_std - 0.9189385).sum(-1)


@dataclass
class PPOCfg:
    horizon: int = 48
    epochs: int = 4
    minibatches: int = 8
    gamma: float = 0.995
    lam: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    lr_min: float = 1e-5
    lr_max: float = 1e-3
    target_kl: float = 0.01
    ent_coef: float = 0.002
    vf_coef: float = 1.0
    bound_coef: float = 0.01
    max_grad: float = 1.0
    rew_scale: float = 0.1
    min_log_std: float = -1.9
    max_log_std: float = -0.9      # std 0.4; clipping hides larger noise from the reward, so entropy would run away


class PPO:
    def __init__(self, env, net, cfg):
        self.env, self.net, self.cfg, self.lr = env, net, cfg, cfg.lr
        self.critic_only = False    # True while the critic catches up with a cloned policy
        # Behaviour-cloning regulariser (DAPG-like, Rajeswaran et al. 2018): bc_coef * |mean action - recorded action|^2 on recorded
        # observations bc_obs (M,obs_dim), bc_act (M,4), bc_batch of them per minibatch. The trainer anneals bc_coef to 0.
        self.bc_obs = self.bc_act = None
        self.bc_coef, self.bc_batch = 0.0, 4096
        self.opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
        self.obs, self.priv = env.observe()

    @torch.no_grad()
    def collect(self):
        env, net, c = self.env, self.net, self.cfg
        B = {k: [] for k in ("obs", "priv", "act", "logp", "mu", "val", "rew", "done")}
        obs, priv = self.obs, self.priv
        for _ in range(c.horizon):
            mu = net.act_mean(obs)
            act = mu + net.log_std.exp() * torch.randn_like(mu)
            val = net.value(priv)
            nobs, npriv, rew, done, timeout, _ = env.step(act)
            rew = rew * c.rew_scale + c.gamma * val * timeout.float()   # bootstrap truncated episodes
            for k, v in zip(B, (obs, priv, act, log_prob(act, mu, net.log_std), mu, val, rew, done.float())):
                B[k].append(v)
            obs, priv = nobs, npriv
        self.obs, self.priv = obs, priv
        last = net.value(priv)
        adv, gae = [], torch.zeros_like(last)
        for t in reversed(range(c.horizon)):
            nt = 1 - B["done"][t]
            nv = last if t == c.horizon - 1 else B["val"][t + 1]
            gae = B["rew"][t] + c.gamma * nv * nt - B["val"][t] + c.gamma * c.lam * nt * gae
            adv.append(gae)
        D = {k: torch.stack(v).flatten(0, 1) for k, v in B.items()}
        D["adv"] = torch.stack(adv[::-1]).flatten()
        D["ret"] = D["adv"] + D["val"]
        return D

    def update(self, D):
        c, net = self.cfg, self.net
        adv = (D["adv"] - D["adv"].mean()) / (D["adv"].std() + 1e-8)
        N = adv.shape[0]
        mb = N // c.minibatches
        old_std = net.log_std.detach().clone()
        agg = torch.zeros(4, device=adv.device)
        bcs = torch.zeros((), device=adv.device)
        for _ in range(c.epochs):
            perm = torch.randperm(N, device=adv.device)
            kls = torch.zeros((), device=adv.device)
            for i in range(c.minibatches):
                j = perm[i * mb:(i + 1) * mb]
                mu = net.act_mean(D["obs"][j])
                ls = net.log_std
                ratio = (log_prob(D["act"][j], mu, ls) - D["logp"][j]).exp()
                a = adv[j]
                pl = -torch.min(ratio * a, ratio.clamp(1 - c.clip, 1 + c.clip) * a).mean()
                v, ov, rt = net.value(D["priv"][j]), D["val"][j], D["ret"][j]
                vc = ov + (v - ov).clamp(-c.clip, c.clip)
                vl = 0.5 * torch.max((v - rt).square(), (vc - rt).square()).mean()
                ent = ls.sum()
                bound = (mu.abs() - 1.0).clamp(min=0).square().sum(-1).mean()
                loss = c.vf_coef * vl if self.critic_only else pl + c.vf_coef * vl - c.ent_coef * ent + c.bound_coef * bound
                if self.bc_coef > 0 and self.bc_obs is not None and not self.critic_only:
                    k = torch.randint(len(self.bc_obs), (self.bc_batch,), device=self.bc_obs.device)
                    bc = (net.act_mean(self.bc_obs[k]) - self.bc_act[k]).square().sum(-1).mean()
                    loss = loss + self.bc_coef * bc
                    bcs += bc.detach() / (c.epochs * c.minibatches)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), c.max_grad)
                self.opt.step()
                with torch.no_grad():
                    net.log_std.clamp_(min=c.min_log_std, max=c.max_log_std)
                    kl = (ls - old_std + ((2 * old_std).exp() + (D["mu"][j] - mu).square()) / (2 * (2 * ls).exp()) - 0.5).sum(-1).mean()
                    kls += kl / c.minibatches
                    agg += torch.stack([pl, vl, kl, bound]) / (c.epochs * c.minibatches)
            k = kls.item()
            if self.critic_only:
                continue
            if k > 2 * c.target_kl:
                self.lr = max(self.lr / 1.5, c.lr_min)
            elif k < 0.5 * c.target_kl:
                self.lr = min(self.lr * 1.5, c.lr_max)
            for g in self.opt.param_groups:
                g["lr"] = self.lr
        net.obs_norm.update(D["obs"])
        net.priv_norm.update(D["priv"])
        p, v, k, b = agg.tolist()
        out = dict(pi_loss=p, v_loss=v, kl=k, bound=b, lr=self.lr, std=net.log_std.exp().mean().item())
        if self.bc_coef > 0 and self.bc_obs is not None:
            out.update(bc_loss=bcs.item(), bc_coef=self.bc_coef)
        return out
