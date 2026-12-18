"""Long courses: any number of gates with turns, height changes and obstacles on every leg.

Leg k runs from gate k-1 (or the start) to gate k and owns cylinders 2k, 2k+1 and box k. Policies see a sliding window in
the two-gate observation format: the next two gates and the obstacles of the current and next leg. Collisions are checked
against the whole course, not only the window. All gate rules are those of course.py.

Tilted gates (course.to_gate): with tilt_share > 0 a share of the gates between the first and the finish is pitched by 30 to
90 deg, up or down; half of them are exactly horizontal. A tilted gate stands higher (gate_z_range), so there is room to pull up
under it or to dive into it and out again below the 8 m ceiling, and obstacles keep tilt_clear metres more of its corridor free.
The first gate and the finish stay upright: the run-up is short, and the targets beyond the finish continue along its pass
direction (env._targets), which must stay in the arena.

Power loops and tight spirals (loop_share, spiral_share, both times the difficulty). A power loop lists one upright inner
gate twice in a row: the drone passes it, pulls up and over the top and passes it again in the same direction (course.py
relaxes "behind" for that; the renderer and map draw the gate once). A tight spiral is one run of 4 to 7 legs of 6.4 m round a
5 m circle, 80 deg a gate, climbing or descending 0.49 m a gate (2.2 m a turn, so a turn passes 2.2 m above or below the last);
its gates lean along the climb and may stand up to spiral_z_hi. The 8 m clearance between legs does not apply inside a spiral.

Courses never cross or come back within `leg_clear` metres of themselves, so very long ones are a little straighter than the
turn limit alone suggests. Sampling is slow compared with a simulation step, so training
draws from a bank of ready-made layouts (`build_bank`) that the environment renews regularly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .course import Course, CourseCfg, CourseState


@dataclass
class TrackCfg(CourseCfg):
    bounds_lo: tuple = (-90.0, -90.0, 0.0)
    bounds_hi: tuple = (90.0, 90.0, 8.0)
    min_gates: int = 3
    max_gates: int = 12          # difficulty d draws from min_gates .. min_gates + d (max_gates - min_gates)
    fixed_gates: int = 0         # > 0: every course has exactly this many
    turn_deg: tuple = (10.0, 70.0)      # largest change of direction at a gate, at difficulty 0 and 1
    yaw_jitter_deg: tuple = (3.0, 10.0)  # gate yaw about the bisector of the two legs
    leg_min: tuple = (13.0, 10.0)
    leg_max: tuple = (15.0, 18.0)
    gate_z: tuple = (1.2, 4.0)   # full range of gate heights at difficulty 1
    leg_clear: float = 8.0       # between legs that do not share a gate
    window_cyl: int = 4          # observation slots, as in the two-gate course
    window_box: int = 2
    tilt_share: float = 0.0      # share of the inner gates that are tilted, times the difficulty; 0 draws no random numbers
    tilt_z: tuple = (2.8, 5.0)   # height range of a horizontal gate; in between for smaller tilts (gate_z_range)
    tilt_clear: float = 3.0      # extra corridor length before and after a horizontal gate, for the pull-up and the exit
    loop_share: float = 0.0      # chance per eligible inner gate of a power loop through it, times the difficulty
    spiral_share: float = 0.0    # chance per course of one tight spiral, times the difficulty
    spiral_radius: float = 5.0
    spiral_step_deg: float = 80.0
    spiral_pitch: float = 2.2    # m per turn
    spiral_z_hi: float = 5.0     # spiral gates may stand this high (gate_z otherwise)
    marks: bool = False         # the renderer colours gates in rainbow order and adds symbols (render.gate_style)
    layout: object = None        # TrackState of ready-made courses (courses.load): flown in turn instead of random ones


@dataclass
class TrackState(CourseState):   # gate_* (N,G), cyl_* (N,2G), box_* (N,G); gates from n_gates on are copies far below ground
    n_gates: torch.Tensor = None     # (N,)
    gate_last: torch.Tensor = None   # (N,G) 1 for the finish gate; the renderer paints it blue and all others orange, unless cfg.marks


def gate_z_range(cfg, tilt):
    """Allowed heights (lo, hi) of gates with this tilt: cfg.gate_z for upright ones, cfg.tilt_z for horizontal ones."""
    a = tilt.sin().abs()
    return cfg.gate_z[0] + (cfg.tilt_z[0] - cfg.gate_z[0]) * a, cfg.gate_z[1] + (cfg.tilt_z[1] - cfg.gate_z[1]) * a


def _gather(x, idx):
    return x.gather(1, idx.view(*idx.shape, *[1] * (x.dim() - 2)).expand(*idx.shape, *x.shape[2:]))


class Track(Course):
    LEG_POINTS = 8

    def __init__(self, num_envs, device, cfg: TrackCfg | None = None, seed: int = 0):
        self.num_envs, self.device = num_envs, torch.device(device)
        self.cfg = cfg = cfg or TrackCfg()
        self.G = cfg.layout.gate_yaw.shape[1] if cfg.layout else cfg.fixed_gates or cfg.max_gates
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)
        self._lo = torch.tensor(cfg.bounds_lo, dtype=torch.float32, device=self.device)
        self._hi = torch.tensor(cfg.bounds_hi, dtype=torch.float32, device=self.device)
        self._far = torch.tensor((cfg.far, 0.0, 0.0, cfg.far), device=self.device)
        self._sub_t = {}
        self.bank = self.bank_level = self.pick_idx = None
        self.state: TrackState = self.sample(torch.zeros(num_envs, device=self.device))

    # ------------------------------------------------------------------ layout
    def build_bank(self, levels: torch.Tensor):
        self.bank, self.bank_level = self.sample(levels), levels

    def pick(self) -> torch.Tensor:
        """Choose a bank layout per env for the next reset; returns their difficulties."""
        self.pick_idx = torch.randint(len(self.bank_level), (self.num_envs,), generator=self.gen, device=self.device)
        return self.bank_level[self.pick_idx]

    def reset(self, mask, difficulty):
        if self.pick_idx is not None:
            new = TrackState(**{k: v[self.pick_idx] for k, v in vars(self.bank).items()})
            self.pick_idx = None
        else:
            new = self.sample(difficulty)
        for k, v in vars(new).items():
            o = getattr(self.state, k)
            setattr(self.state, k, torch.where(mask.view(-1, *([1] * (v.dim() - 1))), v, o))

    def sample(self, difficulty, chunk=1024) -> TrackState:
        if self.cfg.layout:
            i = torch.arange(len(difficulty), device=self.device) % len(self.cfg.layout.n_gates)
            return TrackState(**{k: v.to(self.device)[i] for k, v in vars(self.cfg.layout).items()})
        parts = [vars(self._sample_chunk(d)) for d in difficulty.to(torch.float32).clamp(0, 1).split(chunk)]
        return TrackState(**{k: torch.cat([p[k] for p in parts]) for k in parts[0]})

    def _route(self, d, n_gates, tilt=None, kind=None, sdir=None, tries=12):
        """One attempt per env at a route, grown leg by leg: each leg takes the first of `tries` random turns and lengths
        that stays clear of the earlier legs and fits the arena. Returns validity and start, gates, headings, leg points.
        kind (N,G): 1 = loop leg (no length, no turn), 2 = spiral leg (fixed turn sdir * step and chord length)."""
        cfg, N, G, P, dev = self.cfg, d.shape[0], self.G, self.LEG_POINTS, self.device
        rand = lambda *s: torch.rand(N, *s, generator=self.gen, device=dev)
        lerp = lambda ab: (ab[0] + (ab[1] - ab[0]) * d)[:, None]
        t = (torch.arange(P, device=dev) / (P - 1)).view(-1, 1)
        room = (self._hi - self._lo)[:2] - 24                                      # 12 m run-off on every side
        # easy but long courses must turn more than the difficulty asks for, or they would not fit the arena
        turn = torch.deg2rad(torch.maximum(lerp(cfg.turn_deg), (6.0 * (n_gates[:, None] - 10)).clamp(0, 70)))
        w = torch.arange(tries, 0, -1, device=dev, dtype=torch.float32)
        p, head = [torch.zeros(N, 2, device=dev)], []
        pts = torch.zeros(N, G, P, 2, device=dev)
        lo = hi = p[0]
        ok = torch.ones(N, dtype=torch.bool, device=dev)
        if kind is not None:
            spiral = kind == 2
            zone = spiral | torch.cat((spiral[:, 1:], spiral[:, -1:] & False), 1) | torch.cat((spiral[:, :1] & False, spiral[:, :-1]), 1)
            ang = math.radians(cfg.spiral_step_deg)
            chord = 2 * cfg.spiral_radius * math.sin(ang / 2)
        for k in range(G):
            u = rand(tries, 2)
            if k == 0:
                h, L = 2 * math.pi * u[..., 0], 6.5 + 3 * u[..., 1]                # short run-up, as in the two-gate course
            else:
                h = head[-1][:, None] + turn * (2 * u[..., 0] - 1)
                L = lerp(cfg.leg_min) + (lerp(cfg.leg_max) - lerp(cfg.leg_min)) * u[..., 1]
                if kind is not None:
                    turn_s = sdir * ang * torch.where(kind[:, k - 1] == 2, 1.0, 0.5)    # half a step into the spiral
                    h = torch.where(kind[:, k, None] == 1, head[-1][:, None], torch.where(kind[:, k, None] == 2, (head[-1] + turn_s)[:, None], h))
                    L = torch.where(kind[:, k, None] == 1, 0.0, torch.where(kind[:, k, None] == 2, chord, L))
            step = L[..., None] * torch.stack((h.cos(), h.sin()), -1)              # (N,T,2)
            new = p[-1][:, None, None] + t * step[:, :, None]                      # (N,T,P,2)
            nlo, nhi = torch.minimum(lo[:, None], new[:, :, -1]), torch.maximum(hi[:, None], new[:, :, -1])
            legal = (nhi - nlo <= room).all(-1)
            if k >= 2 and kind is None:
                gap = torch.cdist(new.flatten(1, 2), pts[:, :k - 1].flatten(1, 2)).view(N, tries, -1).amin(-1)
                legal &= gap >= cfg.leg_clear
            elif k >= 2:                    # per earlier leg, skipping pairs inside a spiral and the leg before a loop leg
                gap = torch.cdist(new.flatten(1, 2), pts[:, :k - 1].flatten(1, 2)).view(N, tries, P, k - 1, P).amin((2, 4))
                skip = (zone[:, :k - 1] & zone[:, k, None]) | ((torch.arange(k - 1, device=dev) == k - 2) & (kind[:, k - 1, None] == 1))
                legal &= ((gap >= cfg.leg_clear) | skip[:, None]).all(-1)
            j = (legal * w).argmax(1)
            take = lambda x: x[torch.arange(N, device=dev), j]
            used = k < n_gates
            ok &= take(legal) | ~used
            pts[:, k] = take(new)
            lo, hi = torch.where(used[:, None], take(nlo), lo), torch.where(used[:, None], take(nhi), hi)
            head.append(take(h))
            p.append(pts[:, k, -1])
        p, head = torch.stack(p, 1), torch.stack(head, 1)
        off = ((self._lo + self._hi)[:2] / 2 - (lo + hi) / 2)[:, None]
        zmid, zhalf = (cfg.gate_z[0] + cfg.gate_z[1]) / 2, (cfg.gate_z[1] - cfg.gate_z[0]) / 2
        u = 2 * rand(G) - 1
        z = 1.7 + (zmid - 1.7) * d[:, None] + (0.2 + (zhalf - 0.2) * d[:, None]) * u
        if tilt is not None:                                                       # tilted gates: anywhere in their own range
            lo, hi = gate_z_range(cfg, tilt)
            z = torch.where(tilt != 0, lo + (hi - lo) * (u + 1) / 2, z)
        if kind is not None:
            # loop gates repeat the height before; spirals climb or descend dz a gate from the gate where they start
            dz = cfg.spiral_pitch * cfg.spiral_step_deg / 360
            sp = (kind == 2).long()
            m = sp.sum(1, keepdim=True).float()
            first = torch.where(sp.any(1), sp.argmax(1) - 1, 0)[:, None]
            v = rand(1)
            up = sdir[:, None] * 0 + (rand(1) < 0.5).float() * 2 - 1                # climbing (+1) or descending
            z0 = torch.where(up > 0, 1.3 + (cfg.spiral_z_hi - m * dz - 1.3).clamp(min=0).clamp(max=4.0 - 1.3) * v,
                             1.4 + m * dz + (4.0 - 1.4 - m * dz).clamp(min=0) * v)
            i = (torch.arange(G, device=dev)[None] - first).float()
            z = torch.where(sp.bool() | (i == 0) & sp.any(1, keepdim=True), z0 + up * dz * i, z)
            last = sp.bool() & ~torch.cat((sp[:, 1:], sp[:, :1] * 0), 1).bool()      # the exit gate holds the height reached
            z_end = (z * last).sum(1, keepdim=True).clamp(cfg.gate_z[0] + 0.1, cfg.gate_z[1])
            z = torch.where(torch.cat((last[:, :1] & False, last[:, :-1]), 1), z_end, z)
            for k in range(1, G):
                z[:, k] = torch.where(kind[:, k] == 1, z[:, k - 1], z[:, k])
            tilt = torch.where(sp.bool(), torch.atan2(up * dz, torch.full_like(z, 2 * cfg.spiral_radius * math.sin(math.radians(cfg.spiral_step_deg) / 2))),
                               torch.zeros_like(z) if tilt is None else tilt)
            # pairs of legs near a spiral were let through in plan above; in 3D they must clear 1.6 m (2.5 m if neither is in it)
            zs = torch.cat((z[:, :1], z[:, :-1]), 1)                                # leg k climbs from gate k-1 to gate k (leg 0 is not in a zone)
            p3 = torch.cat((pts, (zs[..., None] + t[:, 0] * (z - zs)[..., None])[..., None]), -1).flatten(1, 2)
            gap = torch.cdist(p3, p3).view(N, G, P, G, P).amin((2, 4))
            kk = torch.arange(G, device=dev)
            pair = zone[:, :, None] & zone[:, None] & ((kk[:, None] - kk[None]).abs() >= 2)
            need = torch.where(spiral[:, :, None] | spiral[:, None], 1.6, 2.5)
            used = (kk[None] < n_gates[:, None])
            ok &= ~(pair & used[:, :, None] & used[:, None] & (gap < need)).any((1, 2))
            return ok, dict(p=p + off, head=head, z=z, pts=pts + off[:, None], tilt=tilt)
        return ok, dict(p=p + off, head=head, z=z, pts=pts + off[:, None])

    def _sample_chunk(self, d) -> TrackState:
        cfg, N, G, dev = self.cfg, d.shape[0], self.G, self.device
        rand = lambda *s: torch.rand(N, *s, generator=self.gen, device=dev)
        lerp = lambda ab: (ab[0] + (ab[1] - ab[0]) * d)[:, None]
        if cfg.fixed_gates:
            n = torch.full((N,), G, device=dev)
        else:
            n = cfg.min_gates + (rand() * (1 + d * (cfg.max_gates - cfg.min_gates))).long().clamp(max=cfg.max_gates - cfg.min_gates)
        k = torch.arange(G, device=dev)[None]
        tilt = None
        if cfg.tilt_share > 0:
            a = rand(G, 3)
            mag = torch.where(a[..., 1] < 0.5, math.pi / 2, math.radians(30) + math.radians(60) * (2 * a[..., 1] - 1))
            inner = (k > 0) & (k < n[:, None] - 1)
            tilt = torch.where(inner & (a[..., 0] < cfg.tilt_share * d[:, None]), torch.where(a[..., 2] < 0.5, mag, -mag), 0.0)
        kind = sdir = None
        if cfg.loop_share > 0 or cfg.spiral_share > 0:
            a = rand(G + 4)
            kind = torch.zeros(N, G, dtype=torch.long, device=dev)
            # one spiral of m legs starting with leg s >= 1, its last gate before the finish
            m = torch.minimum(4 + (a[:, G] * 4).long(), n - 3)                       # 4 to 7 legs, as many as fit
            s0 = 2 + (a[:, G + 1] * (n - 2 - m).clamp(min=1)).long()
            spiral = (a[:, G + 2] < cfg.spiral_share * d) & (m >= 4)
            kind = torch.where(spiral[:, None] & (k >= s0[:, None]) & (k < (s0 + m)[:, None]), 2, kind)
            sdir = torch.where(a[:, G + 3] < 0.5, 1.0, -1.0)
            # loops: leg k repeats gate k-1; both upright inner gates, away from spirals and other loops
            free = (kind == 0) & torch.cat((kind[:, 1:] == 0, torch.ones_like(kind[:, :1], dtype=torch.bool)), 1)
            loop = (a[:, :G] < cfg.loop_share * d[:, None]) & (k >= 2) & (k <= n[:, None] - 2) & free & torch.cat((free[:, :1], free[:, :-1]), 1)
            for j in range(1, G):
                loop[:, j] &= ~loop[:, j - 1]
            kind = torch.where(loop, 1, kind)
            if tilt is not None:
                tilt = torch.where((kind > 0) | torch.cat((kind[:, 1:] > 0, kind[:, :1] < 0), 1) | torch.cat((kind[:, :1] < 0, kind[:, :-1] == 2), 1), 0.0, tilt)
        ok, r = self._route(d, n, tilt, kind, sdir)
        for it in range(200):
            if bool(ok.all()):
                break
            if kind is not None:                                # retry only the failures (fewer draws: not on the default path)
                if it == 3:                                     # a spiral or loop that does not fit: that course goes without
                    kind = torch.where(ok[:, None], kind, 0)
                i = torch.where(~ok)[0]
                sub = lambda x: None if x is None else x[i]
                ok2, r2 = self._route(d[i], n[i], sub(tilt), kind[i], sdir[i])
                for key, v in r.items():
                    v[i] = torch.where(ok2.view(-1, *[1] * (v.dim() - 1)), r2[key], v[i])
                ok[i] = ok2
                continue
            ok2, r2 = self._route(d, n, tilt, kind, sdir)
            take = ok2 & ~ok
            r = {k: torch.where(take.view(-1, *[1] * (v.dim() - 1)), r2[k], v) for k, v in r.items()}
            ok = ok | ok2
        else:
            raise RuntimeError(f"no legal layout for {int((~ok).sum())} courses; enlarge the arena or soften the turns")
        p, head = r["p"], r["head"]
        tilt = r.get("tilt", torch.zeros(N, G, device=dev) if tilt is None else tilt)          # ready-made routes bring their own
        kind = r.get("kind", kind)
        on = k < n[:, None]
        last = k == n[:, None] - 1
        nxt = torch.cat((head[:, 1:], head[:, -1:]), 1)
        gate_yaw = torch.where(last, head, (head + nxt) / 2) + torch.deg2rad(lerp(cfg.yaw_jitter_deg)) * (2 * rand(G) - 1)
        if kind is not None:                    # a looped gate faces between the leg before and the leg after the loop
            for j in range(1, G - 1):
                lp = kind[:, j] == 1
                both = (head[:, j - 1] + head[:, j + 1]) / 2 + (gate_yaw[:, j - 1] - (head[:, j - 1] + nxt[:, j - 1]) / 2)
                gate_yaw[:, j - 1] = torch.where(lp, both, gate_yaw[:, j - 1])
                gate_yaw[:, j] = torch.where(lp, both, gate_yaw[:, j])
        gate_pos = torch.cat((p[:, 1:], r["z"][..., None]), -1)

        # obstacles: slots of leg j are box j, cylinder 2j, cylinder 2j+1
        S = 3 * G
        leg = torch.arange(S, device=dev) // 3
        is_box = torch.arange(S, device=dev) % 3 == 0
        a = rand(S, 5)
        cyl_r, cyl_h = 0.15 + 0.25 * a[..., 0], 2.5 + 5.0 * a[..., 1]
        ground = a[..., 3] < 0.5
        hz = torch.where(ground, 0.6 + 1.4 * a[..., 2], 0.25 + 0.5 * a[..., 2])
        bz = torch.where(ground, hz, hz + cfg.min_gap + 0.1 + 2.2 * a[..., 4])
        half = torch.stack((0.15 + 0.35 * a[..., 0], 0.25 + 0.45 * a[..., 1], hz), -1)
        R = torch.where(is_box, half[..., :2].norm(dim=-1), cyl_r)
        T = cfg.num_candidates
        c = rand(S, T, 3)
        A, D = p[:, leg], p[:, leg + 1] - p[:, leg]
        nrm = torch.stack((-D[..., 1], D[..., 0]), -1) / D.norm(dim=-1, keepdim=True).clamp(min=1e-6)   # loop legs have no length
        P = A[:, :, None] + (0.22 + 0.56 * c[..., :1]) * D[:, :, None] + 3.4 * (c[..., 1:2] + c[..., 2:] - 1) * nrm[:, :, None]
        Re = R[..., None]
        legal = (P - p[:, None, None, 0]).norm(dim=-1) >= Re + cfg.start_clear
        frame = cfg.gate_half + cfg.gate_border + cfg.min_gap
        cg, sg = gate_yaw.cos(), gate_yaw.sin()
        Q = P.flatten(1, 2)                                                            # (N,S*T,2)
        rq = Re.expand(-1, -1, T).flatten(1)
        rel = Q[:, :, None] - gate_pos[:, None, :, :2]
        gx, gy = rel[..., 0] * cg[:, None] + rel[..., 1] * sg[:, None], rel[..., 1] * cg[:, None] - rel[..., 0] * sg[:, None]
        over = torch.relu(gx.abs() - (cfg.gate_clear + cfg.tilt_clear * tilt.sin().abs()[:, None]))
        good = (over * over + gy * gy >= (rq[..., None] + cfg.corridor_half) ** 2) & (gx * gx + gy * gy >= (rq[..., None] + frame) ** 2)
        legal &= (good | ~on[:, None]).all(-1).view(N, S, T)
        # out of the way of every other leg, so an obstacle that has left the window is not on the racing line
        dleg = torch.cdist(Q, r["pts"].flatten(1, 2)).view(N, S, T, G, -1).amin(-1)
        other = (leg[:, None] != k) & on[:, None]
        legal &= ((dleg >= Re[..., None] + 1.7) | ~other[:, :, None]).all(-1)
        want = (rand(S) < d[:, None]) & on[:, leg] & ((leg > 0) | (torch.arange(S, device=dev) % 3 == 1))   # one slot on leg 0
        if kind is not None:
            want &= kind[:, leg] != 1                                                  # nothing on a power loop
        w = torch.arange(T, 0, -1, device=dev, dtype=torch.float32)
        xy, son = torch.zeros(N, S, 2, device=dev), torch.zeros(N, S, dtype=torch.bool, device=dev)
        spirals = kind is not None and bool((kind == 2).any())
        for i in range(S):
            j0 = 0 if spirals else max(0, i - 9)          # three legs back; leg_clear separates the rest, but not in spirals
            l = legal[:, i]
            if i:
                q = ((P[:, i, :, None] - xy[:, None, j0:i]) ** 2).sum(-1)
                l = l & ((q >= (R[:, i, None] + R[:, j0:i] + cfg.min_gap)[:, None] ** 2) | ~son[:, None, j0:i]).all(-1)
            best = (l * w).argmax(1)
            xy[:, i] = P[:, i].gather(1, best[:, None, None].expand(-1, 1, 2)).squeeze(1)
            son[:, i] = l.any(1) & want[:, i]
        b = torch.arange(0, S, 3, device=dev)
        cy = torch.stack((b + 1, b + 2), 1).flatten()
        gate_pos = torch.where(on[..., None], gate_pos, torch.tensor([0.0, 0.0, -500.0], device=dev))
        return TrackState(
            gate_pos=gate_pos, gate_yaw=gate_yaw, cyl_xy=xy[:, cy], cyl_r=cyl_r[:, cy], cyl_h=cyl_h[:, cy], cyl_on=son[:, cy],
            box_pos=torch.cat((xy[:, b], bz[:, b, None]), -1), box_half=half[:, b], box_yaw=(rand(G) * 2 - 1) * math.pi, box_on=son[:, b],
            start_pos=torch.cat((p[:, 0] + 0.3 * (2 * rand(2) - 1), 1.25 + 0.25 * (2 * rand(1) - 1)), 1),
            start_yaw=head[:, 0] + 0.15 * (2 * rand() - 1), gate_tilt=tilt, n_gates=n, gate_last=last.float())

    # ------------------------------------------------------------------ checks
    def goal(self):
        return self.state.n_gates

    def check(self, path, next_gate):
        """Same rules and result as Course.check. The frame, cylinders and box near enough to touch are picked first."""
        st = self.state
        g, h = torch.minimum(next_gate, st.n_gates - 1), (next_gate - 1).clamp(min=0)
        here = path[:, 0]
        near = (st.gate_pos - here[:, None]).square().sum(-1).argmin(1)               # gates stand metres apart: one can be touched
        gi = torch.stack((g, h, near), 1)
        far = lambda on, x: torch.where(on, x, 1e9)
        dc = far(st.cyl_on, (st.cyl_xy - here[:, None, :2]).norm(dim=-1) - st.cyl_r)
        db = far(st.box_on, (st.box_pos[..., :2] - here[:, None, :2]).norm(dim=-1) - st.box_half[..., :2].norm(dim=-1))
        sub = self._select(gi, dc.topk(2, largest=False).indices, db.topk(1, largest=False).indices)
        zero = torch.zeros_like(g)
        return self._check(path, sub, zero, zero + 1, next_gate < st.n_gates, next_gate >= 1)

    def _select(self, gi, ci, bi):
        s = self.state
        return CourseState(
            gate_pos=_gather(s.gate_pos, gi), gate_yaw=_gather(s.gate_yaw, gi), gate_tilt=_gather(s.gate_tilt, gi),
            cyl_xy=_gather(s.cyl_xy, ci), cyl_r=_gather(s.cyl_r, ci), cyl_h=_gather(s.cyl_h, ci), cyl_on=_gather(s.cyl_on, ci),
            box_pos=_gather(s.box_pos, bi), box_half=_gather(s.box_half, bi), box_yaw=_gather(s.box_yaw, bi), box_on=_gather(s.box_on, bi),
            start_pos=s.start_pos, start_yaw=s.start_yaw)

    # ------------------------------------------------------------------ observation
    def window(self, next_gate) -> CourseState:
        """Obstacles of the current and next leg in the slots the two-gate networks know: cylinders 0, 1 and box 0 lie beyond
        the next gate, cylinders 2, 3 and box 1 before it. On the last leg its own obstacles take the first slots."""
        n = self.state.n_gates
        cur = torch.minimum(next_gate, n - 1)
        last = cur == n - 1
        x = torch.where(last, cur, cur + 1)
        w = self._select(torch.stack((cur, torch.minimum(cur + 1, n - 1)), 1),
                         torch.stack((2 * x, 2 * x + 1, 2 * cur, 2 * cur + 1), 1), torch.stack((x, cur), 1))
        keep = ~last[:, None]
        w.cyl_on = torch.cat((w.cyl_on[:, :2], w.cyl_on[:, 2:] & keep), 1)
        w.box_on = torch.cat((w.box_on[:, :1], w.box_on[:, 1:] & keep), 1)
        return w

    def frame(self, next_gate):
        """(origin (N,2), heading (N,)) of the local frame used in observations. Its x axis runs along the current leg and the
        next gate sits at x = 8, or 22 for the finish gate, where the two-gate course has gates 1 and 2."""
        s = self.state
        cur = torch.minimum(next_gate, s.n_gates - 1)
        b = _gather(s.gate_pos, cur[:, None])[:, 0, :2]
        a = torch.where((cur > 0)[:, None], _gather(s.gate_pos, (cur - 1).clamp(min=0)[:, None])[:, 0, :2], s.start_pos[:, :2])
        d = b - a
        th = torch.atan2(d[:, 1], d[:, 0])
        loop = d.square().sum(1) < self.cfg.loop_dist ** 2                    # a loop back to the same (or the next) gate: its own heading
        th = torch.where(loop, _gather(s.gate_yaw, cur[:, None])[:, 0], th)
        x = torch.where(cur == s.n_gates - 1, 22.0, 8.0)[:, None]
        return b - x * torch.stack((th.cos(), th.sin()), 1), th
