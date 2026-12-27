"""Compact PPO with an asymmetric critic, adaptive learning rate and on-device rollouts."""
from dataclasses import dataclass

import torch
import torch.nn as nn

from . import fastenc
from .metal import use_fused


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


def graft_wider_inputs(old, new, keep_last=False):
    """Fit a state dict `old` to a network whose actor or critic input is wider (new input columns appended at the end, e.g.
    EnvCfg.priv_obst_vel): first-layer weights get zero columns and RunningNorm buffers mean 0 / var 1 for them, so the
    outputs are unchanged. keep_last: the old input's last column stays last (the new columns go in front of it), for a checkpoint
    that already has the safety knob (EnvCfg.safety, always the last column) gaining other inputs such as actor_motion.
    Edits `old` in place; returns the names of the grafted entries."""
    done = []
    for k, v in new.items():
        if k not in old or old[k].shape == v.shape:
            continue
        o = old[k]
        if k.endswith("0.weight") and k.split(".")[0] in ("actor", "critic") and o.shape[0] == v.shape[0] and o.shape[1] < v.shape[1]:
            z = torch.zeros(o.shape[0], v.shape[1] - o.shape[1], dtype=o.dtype, device=o.device)
            old[k] = torch.cat([o[:, :-1], z, o[:, -1:]], 1) if keep_last else torch.cat([o, z], 1)
        elif k.split(".")[0] in ("obs_norm", "priv_norm") and k.endswith(("mean", "var")) and o.shape[0] < v.shape[0]:
            fill = 0.0 if k.endswith("mean") else 1.0
            z = torch.full((v.shape[0] - o.shape[0],), fill, dtype=o.dtype, device=o.device)
            old[k] = torch.cat([o[:-1], z, o[-1:]]) if keep_last else torch.cat([o, z])
        else:
            continue
        done.append(k)
    return done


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


class RelationalEncoder(nn.Module):
    """Attention over the obstacle slots driven by pairwise geometry, one trunk shared by actor and critic.

    A gap is a relation between two obstacles, which per-slot encoding followed by pooling can blur. Here every active slot
    attends to the others. Geometry is measured in plan view against the line from the drone to the next gate: each slot's
    lateral offset and distance along that line, and for each pair the horizontal centre distance, the surface gap, both
    lateral offsets and how far the line passes between them. A learned weighting of these pair scalars (one of them a hinge on
    the gap width), plus a learned score of the other slot, gives the attention logits; the attention-weighted pair scalars are passed on with the attended
    slot features. Switched-off slots are masked out. Max and mean pooled features go through a small map per head (actor,
    critic) that is added to the first hidden layer's pre-activation; its last weights start at zero, so attaching the
    encoder to a trained network changes nothing.
    Inputs are raw observations: slot features at `start` (see RaceEnv.observe), body velocity obs[3:6], next gate corners
    obs[38:50], and world up in the body frame, the third row of the rotation matrix, obs[12:15].
    Speed on MPS: per-slot layers run as 2-D matmuls, pair tensors hold a few scalars only, no per-pair matmul with a tiny
    inner size, and the output is added with one addmm. Wide (B, 6, 6, k) activations and 3-D Linear layers were the slow parts."""
    M, F, P = 6, 10, 6

    def __init__(self, start, out, width=32, rank=64):
        super().__init__()
        self.start, self.width = start, width
        self.tok = nn.Sequential(nn.Linear(self.F + 11, width), nn.ELU(), nn.Linear(width, width), nn.ELU())
        self.score = nn.Parameter(torch.randn(width) * 0.1)
        self.pair_w = nn.Parameter(torch.randn(self.P) * 0.3)
        self.mix = nn.Sequential(nn.Linear(width + self.P, width), nn.ELU())
        self.down = nn.ModuleList([nn.Linear(2 * width, rank) for _ in range(2)])     # actor, critic
        self.up = nn.ParameterList([nn.Parameter(torch.zeros(out, rank)) for _ in range(2)])   # zero: no effect at first

    @torch.no_grad()
    def geometry(self, obs):
        """Everything that depends on the observation only (no gradient): slot inputs (B,m,F+11), pair scalars (B,m,m,P),
        additive attention mask (B,1,m), slot mask (B,m,1) and 1 / active slots (B,1)."""
        s, m, f = self.start, self.M, self.F
        B = obs.shape[0]
        ob, on = obs[:, s:s + m * f].reshape(B, m, f), obs[:, s + m * f:s + m * f + m]
        gate = obs[:, 38:50].reshape(B, 4, 3).mean(1)                 # next gate centre, body frame, /10
        up = obs[:, 12:15]
        gh = gate - (gate * up).sum(-1, keepdim=True) * up             # plan-view direction to the gate
        fwd = gh / gh.norm(dim=-1, keepdim=True).clamp(min=1e-3)
        lat = torch.linalg.cross(up, fwd)                              # left of the line to the gate
        cen = ob[..., 4:7] * 10
        x, y = (cen * fwd[:, None]).sum(-1), (cen * lat[:, None]).sum(-1)                  # (B,m) metres
        rad = ob[..., 7:9].amax(-1)                                    # plan-view radius (box yaw unknown: upper bound)
        ctx = torch.cat([obs[:, 3:6], gate, up], 1)
        tok_in = torch.cat([ob, (x / 10)[..., None], (y / 5)[..., None], ctx[:, None].expand(B, m, 9)], -1)
        dx, dy = x[:, None] - x[:, :, None], y[:, None] - y[:, :, None]       # (B,m,m): j - i
        dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
        gap = dist - rad[:, None] - rad[:, :, None]
        yi, yj = y[:, :, None].expand(B, m, m), y[:, None].expand(B, m, m)
        between = torch.relu(-yi * yj).sqrt()                          # > 0 when the line to the gate runs between i and j
        pf = torch.stack([dist / 5, gap / 2, yi / 5, yj / 5, between / 2, torch.relu(1.5 - gap)], -1)   # (B,m,m,P)
        return tok_in, pf, ((on - 1) * 1e4)[:, None], on[..., None], 1 / on.sum(1, keepdim=True).clamp(min=1)

    def trunk(self, obs, geo=None):
        """geo: geometry(obs) if already computed (PPO computes it once per batch instead of once per minibatch and epoch)."""
        m, w = self.M, self.width
        B = obs.shape[0]
        tok_in, pf, neg, on, inv = self.geometry(obs) if geo is None else geo
        h = self.tok(tok_in.reshape(B * m, -1))                        # (B*m, w)
        # broadcast products and sums: matmuls with an inner or outer size this small are slow on MPS
        logit = (pf * self.pair_w).sum(-1) + ((h * self.score).sum(-1).view(B, 1, m) + neg)
        att = torch.softmax(logit, -1)                                 # (B,m,m); switched-off slots get no weight
        msg = torch.cat([torch.bmm(att, h.view(B, m, w)), (att[..., None] * pf).sum(2)], -1)
        e = (h + self.mix(msg.view(B * m, -1))).view(B, m, w) * on
        return torch.cat([e.amax(1), e.sum(1) * inv], -1)

    def add_to(self, pre, t, i):
        """pre-activation of the first hidden layer (B,out) plus this encoder's contribution for head i (0 actor, 1 critic)."""
        return torch.addmm(pre, self.down[i](t), self.up[i].t())


class ActorCritic(nn.Module):
    """obst_enc: False (plain MLPs), True or "pool" (a pooled ObstacleEncoder each for actor and critic), "rel" (one shared
    RelationalEncoder), or "pool+rel" (both: how a "pool" checkpoint is grafted; identical outputs until the new part trains)."""

    def __init__(self, obs_dim, priv_dim, act_dim=4, hidden=(512, 256, 128), init_std=0.4, thrust_bias=0.0, raw_from=None, obst_enc=False):
        super().__init__()
        obst_enc = "pool" if obst_enc is True else obst_enc or ""
        assert obst_enc in ("", "pool", "rel", "pool+rel"), obst_enc
        self.hp = dict(obs_dim=obs_dim, priv_dim=priv_dim, act_dim=act_dim, hidden=tuple(hidden), raw_from=raw_from,
                       obst_enc=True if obst_enc == "pool" else obst_enc or False)
        self.obs_norm, self.priv_norm = RunningNorm(obs_dim, raw_from), RunningNorm(priv_dim, raw_from)
        self.actor, self.critic = mlp(obs_dim, hidden, act_dim), mlp(priv_dim, hidden, 1)
        pool = "pool" in obst_enc
        self.enc_a = ObstacleEncoder(raw_from + 3, hidden[0]) if pool else None
        self.enc_c = ObstacleEncoder(raw_from + 3, hidden[0]) if pool else None
        self.rel = RelationalEncoder(raw_from + 3, hidden[0]) if "rel" in obst_enc else None
        self.log_std = nn.Parameter(torch.full((act_dim,), float(torch.tensor(init_std).log())))
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()
            self.actor[-1].bias[0] = thrust_bias

    def _run(self, i, z, raw, t=None, y=None):
        """Actor (i=0) or critic (i=1) on normalised input z; encoders read the raw input. t: shared trunk output, if known;
        y: this head's pooled-encoder output, if already computed (fastenc)."""
        net, enc = (self.actor, self.enc_a) if i == 0 else (self.critic, self.enc_c)
        if enc is None and self.rel is None:
            return net(z)
        pre = net[0](z)
        if enc is not None:
            pre = pre + (enc(raw) if y is None else y)
        if self.rel is not None:
            pre = self.rel.add_to(pre, self.rel.trunk(raw) if t is None else t, i)
        return net[1:](pre)

    def act_mean(self, obs):
        return self._run(0, self.obs_norm(obs), obs)

    def value(self, priv):
        return self._run(1, self.priv_norm(priv), priv).squeeze(-1)

    def both(self, obs, priv, geo=None):
        """act_mean(obs) and value(priv) with the shared trunk computed once (priv begins with obs)."""
        t = self.rel.trunk(obs, geo) if self.rel is not None else None
        ya = yc = None
        if self.enc_a is not None and self.enc_c is not None and use_fused(obs.device) and fastenc.supported(self.enc_a, self.enc_c):
            ya, yc = fastenc.pair(self.enc_a, self.enc_c, obs)    # both pooled encoders in one fused pass (same input columns)
        return self._run(0, self.obs_norm(obs), obs, t, ya), self._run(1, self.priv_norm(priv), priv, t, yc).squeeze(-1)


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
        # Behaviour-cloning regulariser: bc_coef * (online + offline), the trainer anneals bc_coef to 0. Two expert sources:
        #  * online (DAgger-style): expert(env, obs) -> (N,4) actions and (N,) weights, queried on the states the policy visits;
        #    term mean(weight * |mu - expert|^2). E.g. the scripted RouteTracker (tracker.py).
        #  * offline (DAPG-like, Rajeswaran et al. 2018): recorded observations bc_obs (M,obs_dim) and actions bc_act (M,4), e.g.
        #    human flights (flights.py); term |mean action - recorded action|^2 over bc_batch random samples per minibatch.
        # Either source is off while it is None; both are off with bc_coef 0 (the default).
        self.expert, self.bc_obs, self.bc_act = None, None, None
        self.bc_coef, self.bc_batch = 0.0, 4096
        self.opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
        self.obs, self.priv = env.observe()
        from .metal import compiled
        self._both = compiled(net.both, env.device)      # rollout forward: torch.compile'd with DRONERL_COMPILE=1 (MPS)

    @torch.no_grad()
    def collect(self):
        env, net, c = self.env, self.net, self.cfg
        bc = self.expert is not None and self.bc_coef > 0
        B = {k: [] for k in ("obs", "priv", "act", "logp", "mu", "val", "rew", "done") + (("exp", "exp_w") if bc else ())}
        obs, priv = self.obs, self.priv
        for _ in range(c.horizon):
            if bc:
                ea, ew = self.expert(env, obs)
                B["exp"].append(ea)
                B["exp_w"].append(ew.float())
            mu, val = self._both(obs, priv)
            act = mu + net.log_std.exp() * torch.randn_like(mu)
            nobs, npriv, rew, done, timeout, _ = env.step(act)
            rew = rew * c.rew_scale + c.gamma * val * timeout.float()   # bootstrap truncated episodes
            for k, v in zip(("obs", "priv", "act", "logp", "mu", "val", "rew", "done"),
                            (obs, priv, act, log_prob(act, mu, net.log_std), mu, val, rew, done.float())):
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
        geo = None
        if net.rel is not None:   # observation-only part of the relational encoder: once, not per minibatch and epoch
            geo = [torch.cat(x) for x in zip(*(net.rel.geometry(o) for o in D["obs"].split(65536)))]
        agg = torch.zeros(6, device=adv.device)
        offline = self.bc_coef > 0 and self.bc_obs is not None
        for _ in range(c.epochs):
            perm = torch.randperm(N, device=adv.device)
            kls = torch.zeros((), device=adv.device)
            for i in range(c.minibatches):
                j = perm[i * mb:(i + 1) * mb]
                mu, v = net.both(D["obs"][j], D["priv"][j], None if geo is None else [x[j] for x in geo])
                ls = net.log_std
                ratio = (log_prob(D["act"][j], mu, ls) - D["logp"][j]).exp()
                a = adv[j]
                pl = -torch.min(ratio * a, ratio.clamp(1 - c.clip, 1 + c.clip) * a).mean()
                ov, rt = D["val"][j], D["ret"][j]
                vc = ov + (v - ov).clamp(-c.clip, c.clip)
                vl = 0.5 * torch.max((v - rt).square(), (vc - rt).square()).mean()
                ent = ls.sum()
                bound = (mu.abs() - 1.0).clamp(min=0).square().sum(-1).mean()
                loss = c.vf_coef * vl if self.critic_only else pl + c.vf_coef * vl - c.ent_coef * ent + c.bound_coef * bound
                bcl, bco = torch.zeros((), device=adv.device), torch.zeros((), device=adv.device)
                if "exp" in D:
                    bcl = (D["exp_w"][j] * (mu - D["exp"][j]).square().sum(-1)).mean()
                if offline and not self.critic_only:
                    k = torch.randint(len(self.bc_obs), (self.bc_batch,), device=self.bc_obs.device)
                    bco = (net.act_mean(self.bc_obs[k]) - self.bc_act[k]).square().sum(-1).mean()
                if not self.critic_only and self.bc_coef > 0:
                    loss = loss + self.bc_coef * (bcl + bco)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), c.max_grad)
                self.opt.step()
                with torch.no_grad():
                    net.log_std.clamp_(min=c.min_log_std, max=c.max_log_std)
                    kl = (ls - old_std + ((2 * old_std).exp() + (D["mu"][j] - mu).square()) / (2 * (2 * ls).exp()) - 0.5).sum(-1).mean()
                    kls += kl / c.minibatches
                    agg += torch.stack([pl, vl, kl, bound, bcl.detach(), bco.detach()]) / (c.epochs * c.minibatches)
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
        p, v, k, b, e, o = agg.tolist()
        out = dict(pi_loss=p, v_loss=v, kl=k, bound=b, bc=e, lr=self.lr, std=net.log_std.exp().mean().item())
        if offline:
            out.update(bc_loss=o, bc_coef=self.bc_coef)
        return out
