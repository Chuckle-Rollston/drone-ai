"""Stage 2: camera + IMU student, distilled from the state-based teacher with DAgger.

Two networks share the sensors:
- `Student` (checkpoints/student.pt): CNN on the newest frame + GRU. Kept unchanged so old checkpoints load and fly the same.
- `MemStudent`: the same idea plus still frames from MEM_AGES seconds ago. Sensors keeps one frame per second of the episode in a
  per-env ring buffer (MEM_SLOTS, uint8), cleared only when the episode resets. The CNN feature of a frame is computed when it is
  delivered (the newest frame is encoded anyway), so remembering costs no extra CNN pass; the policy caches that feature per slot.
  Old features are tagged with their age and pooled by one attention step that always has a learned "nothing" option, so a missing
  frame (the flight is younger than its age) is ignored instead of guessed. Missing frames are also passed on as explicit flags.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import fastgru
from .metal import use_fused
from .render import Renderer, fpv_camera_pose

IMG, HFOV, FRAME_EVERY = 96, 100.0, 2    # camera tilt comes from EnvCfg.cam_uptilt_deg. 96 px makes gate 1 ~10 px wide at the start; 50 Hz camera, 100 Hz policy
VEC_DIM = 10                                           # gyro 3, accel 3, previous action 4
AUX_DIM = 11                                           # gate centre (body) 3, gate normal (body) 3, velocity (body) 3, gravity z, passed gate 1
MARK_DIM = 7 + 5                                       # optional extra targets: colour, then symbol or finish, of the next gate
MEM_EVERY = 100                                        # steps (1 s) between still frames kept in memory
MEM_AGES = (2, 3, 4, 5, 10)                            # s; the frame captured closest to each age is fed to MemStudent
MEM_SLOTS = max(MEM_AGES) + 1                          # ring buffer: the "10 s" frame is 9.5-10.5 s old, so 11 seconds are kept
GROW_DETAIL = 12                                       # detail channels of a grown (192 px) MemStudent
CAM_DIM = 2                                            # MemStudent input: lens FOV and camera tilt as believed (calibration noise)
KNOB_DIM = 1                                           # MemStudent input (knob=True): the safety knob (EnvCfg.safety), last column
KNOB_SCALE = 4.0                                       # ... fed as KNOB_SCALE (2s - 1): centred and larger than s itself, so the zero-
                                                       # initialised weights reach a useful size in fewer Adam steps (~lr each)
EXTRA_DIM = 7                                          # MemStudent aux targets: centre of the gate after next, nearest obstacle vector + clearance


@dataclass
class GateLights:
    """LED strips on the gate frames as the student camera sees them (render gate_glow), drawn per episode.
    Real tracks have numbered, lit gates, but a "next gate flashes" cue exists only on some tracks, so it is a per-episode toggle
    (p_flash of the lit episodes) and some episodes have no LEDs at all (1 - p_on): the student must never depend on it."""
    p_on: float = 0.8            # share of episodes with lit LEDs
    p_flash: float = 0.5         # share of lit episodes in which the next gate (by visit, see gate_ids) flashes
    level: tuple = (0.35, 0.85)  # steady brightness of the strips, per episode
    flash_hz: tuple = (2.5, 3.5) # flash frequency per episode; phase random. Lit while sin(.) > -0.3 (about 60% duty)
    low: float = 0.08            # brightness of the flashing strip in its dark phase
    white: tuple = (0.0, 1.0)    # LED colour: warm orange (render.LED_WARM) mixed this far towards white, per episode
    tint: float = 0.06           # +- per-channel colour jitter per episode


def gate_ids(st, tol=0.05):
    """Physical gate of every slot: the first slot whose gate stands at the same place (within tol m), so a gate listed twice
    on a course (flown twice) shows one number and flashes whenever either visit is next. (N,G) long."""
    p = st.gate_pos
    G = p.shape[1]
    same = (p[:, :, None] - p[:, None]).abs().amax(-1) < tol                       # (N,G,G) [i, j]
    i = torch.arange(G, device=p.device)
    return torch.where(same, i[None, :, None], G).amin(1)


def gate_numbers(st, ids, next_gate=None):
    """(N,G) float: the number each gate column shows. Real gates show their visit number: a gate listed more than once (a power
    loop) shows the number of its next visit still to fly (next_gate (N,), counting from 1), or of its last visit once all are
    flown, so the sign follows the visit index, not the slot. Without next_gate, or on courses without repeats, this is ids + 1
    (gate_ids). Decoys show their wrong number (TrackState.decoy_num, dronerl/companions.py)."""
    dn = getattr(st, "decoy_num", None)
    num = (ids + 1).float()
    if next_gate is not None:
        G = ids.shape[1]
        v = torch.arange(G, device=ids.device)
        n = getattr(st, "n_gates", None)
        real = v[None] < (n[:, None] if n is not None else G)
        same = (ids[:, None, :] == ids[:, :, None]) & real[:, None, :]                     # [i, j, v]: visit v is gate j's
        pend = same & (v[None, None] >= next_gate[:, None, None])
        first = torch.where(pend, v, G).amin(-1)
        last = torch.where(same, v, -1).amax(-1)
        num = (torch.where(first < G, first, last) + 1).float()
        num = torch.where(real, num, (ids + 1).float())
    return num if dn is None else torch.where(dn > 0, dn, num)


class Sensors:
    """What the student may see: a one-frame-old camera image and IMU + previous action. Nothing privileged."""

    def __init__(self, env, seed=0, appearance=0.3, supersample=None, fov=None, tilt=None, cam_noise=(0.0, 0.0), memory=False,
                 window=False, leds=None, near=None, img=IMG):
        """fov=(lo, hi) degrees: horizontal FOV drawn uniformly per episode (default: always HFOV). tilt=(lo, hi): camera uptilt
        per episode (default: EnvCfg.cam_uptilt_deg). cam_noise=(fov, tilt) std in degrees of the believed values in cam().
        memory=True keeps the ring buffer of still frames. window=True (long courses only) draws just the gates and obstacles
        near the drone (see _window), which makes long-course frames ~3x cheaper. near=(cylinders, boxes): with window, draw only
        this many switched-on obstacles of the window, the nearest to the drone (exact when fewer are on; for dense courses).
        leds=GateLights(): LED strips on the gates (own
        random stream). img: image side in px (192 for a grown MemStudent, grow=2). supersample default: 2 * IMG / img (at least 1),
        so a 192 px image is traced on exactly the rays of the 96 px image's 2x2 supersampling (the same cost per frame).
        With the defaults everything is exactly as before."""
        self.env, self.appearance = env, appearance
        self.window = window and env.long
        self.near = near
        if self.window and getattr(env.course.cfg, "marks", False):
            raise ValueError("window=True would recolour rainbow gates (their colour follows the slot)")
        self.fov, self.tilt_range, self.cam_noise, self.memory = fov, tilt, cam_noise, memory
        self.size = img
        if supersample is None:
            supersample = max(1, round(2 * IMG / img))
        self.r = Renderer(env.course.cfg, img, img, HFOV, env.device, seed=seed, supersample=supersample)
        n, d = env.n, env.device
        self.gen = torch.Generator(device=d).manual_seed(seed + 7919)     # own stream: the appearance draws stay as they were
        self.hfov = torch.full((n,), HFOV, device=d)
        self.tilt = torch.full((n,), float(env.cfg.cam_uptilt_deg), device=d)
        self.belief = torch.zeros(n, CAM_DIM, device=d)
        self.leds = leds
        if leds is not None:
            self.led_gen = torch.Generator(device=d).manual_seed(seed + 104729)
            z = torch.zeros(n, device=d)
            self.led_on, self.flash = z.bool(), z.bool()
            self.led_level, self.flash_hz, self.flash_phase = z, z, z
            self.led_rgb = torch.zeros(n, 3, device=d)
        if memory:
            self.mem_img = torch.zeros(n, MEM_SLOTS, img, img, 3, dtype=torch.uint8, device=d)
            self.mem_idx = torch.full((n, MEM_SLOTS), -1, dtype=torch.long, device=d)   # which second of the episode, -1 = empty
            self.mem_step = torch.zeros(n, MEM_SLOTS, dtype=torch.long, device=d)       # exposure step of the frame
            self.captured = torch.zeros(n, dtype=torch.bool, device=d)
            self.cap_slot = torch.zeros(n, dtype=torch.long, device=d)
        self.reset_all()

    def _draw_camera(self, mask):
        n, d = self.env.n, self.env.device
        u = torch.rand(n, 4, device=d, generator=self.gen)
        if self.fov is not None:
            self.hfov = torch.where(mask, self.fov[0] + (self.fov[1] - self.fov[0]) * u[:, 0], self.hfov)
            self.r.set_fov(self.hfov, mask)
        if self.tilt_range is not None:
            self.tilt = torch.where(mask, self.tilt_range[0] + (self.tilt_range[1] - self.tilt_range[0]) * u[:, 1], self.tilt)
        z = torch.randn(n, 2, device=d, generator=self.gen) * torch.tensor(self.cam_noise, device=d)
        b = torch.stack([(self.hfov + z[:, 0] - HFOV) / 10, (self.tilt + z[:, 1] - self.env.cfg.cam_uptilt_deg) / 10], 1)
        self.belief = torch.where(mask[:, None], b, self.belief)

    def _draw_leds(self, mask):
        from .render import LED_WARM
        c, n, d = self.leds, self.env.n, self.env.device
        u = torch.rand(n, 6, device=d, generator=self.led_gen)
        lerp = lambda r, x: r[0] + (r[1] - r[0]) * x
        on = u[:, 0] < c.p_on
        self.led_on = torch.where(mask, on, self.led_on)
        self.flash = torch.where(mask, on & (u[:, 1] < c.p_flash), self.flash)
        self.led_level = torch.where(mask, lerp(c.level, u[:, 2]), self.led_level)
        self.flash_hz = torch.where(mask, lerp(c.flash_hz, u[:, 3]), self.flash_hz)
        self.flash_phase = torch.where(mask, 2 * math.pi * u[:, 4], self.flash_phase)
        w = lerp(c.white, u[:, 5])[:, None]
        warm = torch.tensor(LED_WARM, device=d)
        jit = (torch.rand(n, 3, device=d, generator=self.led_gen) * 2 - 1) * c.tint
        self.led_rgb = torch.where(mask[:, None], (warm + (1 - warm) * w + jit).clamp(0.0, 1.0), self.led_rgb)

    def flash_lit(self):
        """(N,) whether a flashing strip is in its bright phase at the current step (time since the episode began)."""
        t = self.env.steps.float() * self.env.cfg.dt
        return torch.sin(2 * math.pi * self.flash_hz * t + self.flash_phase) > -0.3

    def gate_glow(self, ids):
        """(N,G) LED brightness per gate slot for render's gate_glow: -1 = no LEDs (episode without them), steady level, or for
        the gate to fly next (by physical gate, so a repeated gate flashes on its second visit) 1 / low while flashing."""
        env, G = self.env, ids.shape[1]
        ng = env.next_gate
        nid = ids.gather(1, ng.clamp(max=G - 1)[:, None])
        nxt = (ids == nid) & (ng < env.goal)[:, None]
        dn = getattr(env.course.state, "decoy_num", None)
        if dn is not None:                                  # a decoy never flashes (it never is the next gate anyway)
            nxt = nxt & (dn <= 0)
        lit = torch.where(self.flash_lit(), 1.0, self.leds.low)[:, None]
        g = torch.where(self.flash[:, None] & nxt, lit, self.led_level[:, None])
        return torch.where(self.led_on[:, None], g, -1.0)

    def _shoot(self):
        s = self.env.sim
        tilt = self.tilt if self.tilt_range is not None else self.env.cfg.cam_uptilt_deg
        p, q = fpv_camera_pose(s.pos, s.quat, tilt, offset=(0.05, 0.0, 0.03))
        st = self.env.course.state
        numbered = getattr(self.env.course.cfg, "numbers", False)
        ids = gate_ids(st) if numbered or self.leds is not None else None
        glow = self.gate_glow(ids) if self.leds is not None else None
        led = self.led_rgb if self.leds is not None else None
        if not self.window:
            num = gate_numbers(st, ids, self.env.next_gate) if numbered else None
            return self.r.render(st, p, q, gate_num=num, gate_glow=glow, led_rgb=led)[0]
        full_st = st
        st, ci, bi, gi = self._window()
        num = gate_numbers(full_st, ids, self.env.next_gate).gather(1, gi) if ids is not None else (gi + 1).float()
        glow = glow.gather(1, gi) if glow is not None else None
        full = self.r.appearance
        app = dict(full)                                  # each obstacle keeps the colour it has in the full picture
        for key, idx in (("cyl", ci), ("box", bi)):
            c = full[key].expand(self.env.n, *full[key].shape[1:])
            app[key] = c.gather(1, (idx % c.shape[1])[..., None].expand(-1, -1, 3))
        self.r.appearance = app
        try:
            return self.r.render(st, p, q, gate_num=num, gate_glow=glow, led_rgb=led)[0]    # numbered gates keep their own numbers
        finally:
            self.r.appearance = full

    def _window(self, back=1, ahead=2):
        """Long courses: gates next-back .. next+ahead and the obstacles of the legs leading to them (leg k owns cylinders
        C k .. C k + C - 1 and boxes B k .. B k + B - 1, track.per_leg). Everything else is at least one gate behind or two legs beyond the next gate, so 30+ m away or behind
        the camera. Indices are clamped; a repeated index just draws the same object twice."""
        from .track import TrackState, _gather, per_leg
        full, ng = self.env.course.state, self.env.next_gate
        G = full.gate_yaw.shape[1]
        C, B = per_leg(full)
        cur = torch.minimum(ng, full.n_gates - 1)
        k = torch.arange(-back, ahead + 1, device=ng.device)
        gi = (cur[:, None] + k[None]).clamp(0, G - 1)
        if getattr(self.env.course, "companions", False):     # gate pairs / decoys: also the gate standing beside each of them
            m = full.mate.gather(1, gi)
            gi = torch.cat((gi, torch.where(m >= 0, m, gi)), 1)
        L = back + ahead + 1
        ci = (C * (cur[:, None] - back) + torch.arange(C * L, device=ng.device)[None]).clamp(0, C * G - 1)
        bi = (B * (cur[:, None] - back) + torch.arange(B * L, device=ng.device)[None]).clamp(0, B * G - 1)
        if self.near is not None:                         # keep the nearest switched-on ones (static shapes, no sync)
            xy = self.env.sim.pos[:, None, :2]
            def nearest(idx, centre, on, k):
                d = (_gather(centre, idx)[..., :2] - xy).norm(dim=-1)
                d = torch.where(_gather(on, idx), d, d + 1e6)
                return idx.gather(1, d.topk(min(k, idx.shape[1]), dim=1, largest=False).indices)
            ci = nearest(ci, full.cyl_xy, full.cyl_on, self.near[0])
            bi = nearest(bi, full.box_pos, full.box_on, self.near[1])
        st = TrackState(gate_pos=_gather(full.gate_pos, gi), gate_yaw=_gather(full.gate_yaw, gi), gate_last=_gather(full.gate_last, gi),
                        cyl_xy=_gather(full.cyl_xy, ci), cyl_r=_gather(full.cyl_r, ci), cyl_h=_gather(full.cyl_h, ci),
                        cyl_on=_gather(full.cyl_on, ci), box_pos=_gather(full.box_pos, bi), box_half=_gather(full.box_half, bi),
                        box_yaw=_gather(full.box_yaw, bi), box_on=_gather(full.box_on, bi), start_pos=full.start_pos,
                        start_yaw=full.start_yaw, n_gates=full.n_gates,
                        gate_pitch=_gather(full.gate_pitch, gi), gate_roll=_gather(full.gate_roll, gi))
        return st, ci, bi, gi

    def reset_all(self):
        every = torch.ones(self.env.n, dtype=torch.bool, device=self.env.device)
        self.r.randomize_appearance(every, self.appearance)
        if self.fov is not None or self.tilt_range is not None or any(self.cam_noise):
            self._draw_camera(every)
        if self.leds is not None:
            self._draw_leds(every)
        self.next = self.img = self._shoot()
        self.k = 0
        if self.memory:
            self.mem_idx = torch.full_like(self.mem_idx, -1)
            self._remember(every)

    def tick(self, done):
        """Call after env.step. Returns True when a new image is delivered (exposed FRAME_EVERY steps = 20 ms earlier)."""
        self.r.randomize_appearance(done, self.appearance)
        if self.fov is not None or self.tilt_range is not None or any(self.cam_noise):
            self._draw_camera(done)
        if self.leds is not None:
            self._draw_leds(done)
        if self.memory:                                   # a new episode forgets everything; window boundaries do not
            self.mem_idx = torch.where(done[:, None], -1, self.mem_idx)
            self.captured = torch.zeros_like(self.captured)
        self.k += 1
        if self.k % FRAME_EVERY:
            return False
        shot = self._shoot()
        first = (self.env.steps < FRAME_EVERY)[:, None, None, None]       # a new episode has no older frame
        self.img = torch.where(first, shot, self.next)
        self.next = shot
        if self.memory:
            self._remember(torch.ones_like(done))
        return True

    def _remember(self, delivered):
        """Keep the frame just delivered if it is the first of a new second of the episode."""
        steps = self.env.steps
        c = steps // MEM_EVERY
        slot = c % MEM_SLOTS
        have = (self.mem_idx.gather(1, slot[:, None])[:, 0] == c)
        cap = delivered & ~have
        put = cap[:, None] & (torch.arange(MEM_SLOTS, device=steps.device)[None] == slot[:, None])     # (N,S)
        self.mem_img = torch.where(put[..., None, None, None], self.img[:, None], self.mem_img)
        self.mem_idx = torch.where(put, c[:, None], self.mem_idx)
        self.mem_step = torch.where(put, (steps - FRAME_EVERY).clamp(min=0)[:, None], self.mem_step)
        self.captured, self.cap_slot = cap, slot

    def memory_index(self, ages=MEM_AGES):
        """For each age A: the slot holding the frame captured closest to A seconds ago, whether it exists, and its exact age (s).
        -> slot (N,K) long, valid (N,K) bool, age (N,K) float."""
        steps = self.env.steps
        a = torch.tensor(ages, device=steps.device)
        c = (steps[:, None] + MEM_EVERY // 2) // MEM_EVERY - a[None]          # wanted second of the episode
        slot = c % MEM_SLOTS
        valid = (c >= 0) & (self.mem_idx.gather(1, slot) == c)
        age = (steps[:, None] - self.mem_step.gather(1, slot)).float() * self.env.cfg.dt
        return slot, valid, age

    def cam(self):
        """Lens and tilt as the drone believes them (true value + per-episode calibration error), scaled. (N, CAM_DIM)"""
        return self.belief

    def vec(self):
        gyro, acc = self.env.sim.imu()
        return torch.cat([gyro / 10, acc / 40, self.env.hist[:, 0]], 1)


def aux_targets(env):
    from .mathutils import quat_to_mat
    s = env.sim
    R = quat_to_mat(s.quat)
    pos, yaw = env._targets()
    i = env.next_gate
    c = torch.gather(pos, 1, i[:, None, None].expand(-1, 1, 3))[:, 0]
    y = torch.gather(yaw, 1, i[:, None])[:, 0]
    n = torch.stack([torch.cos(y), torch.sin(y), torch.zeros_like(y)], -1)
    b = lambda v: torch.matmul(v[:, None], R)[:, 0]
    return torch.cat([b(c - s.pos) / 10, b(n), b(s.vel) / 10, R[:, 2, 2:3], (i >= 1).float()[:, None]], 1)



def mark_targets(env):
    """One-hot colour and symbol (4 = finish) of the gate to fly next, to be predicted from memory and image. (N, MARK_DIM)"""
    i = torch.minimum(env.next_gate, env.goal - 1)
    return torch.cat([F.one_hot(i % 7, 7), F.one_hot(torch.where(i == env.goal - 1, 4, i % 4), 5)], 1).float()


class Student(nn.Module):
    def __init__(self, hidden=256, aux=AUX_DIM):
        super().__init__()
        self.hp = dict(hidden=hidden, aux=aux)
        c = lambda i, o, k=3: [nn.Conv2d(i, o, k, 2, k // 2), nn.ELU()]
        self.cnn = nn.Sequential(*c(3, 32, 5), *c(32, 64), *c(64, 96), *c(96, 128), nn.Flatten(), nn.Linear(128 * (IMG // 16) ** 2, 256), nn.ELU())
        self.vec = nn.Sequential(nn.Linear(VEC_DIM, 64), nn.ELU())
        self.gru = nn.GRUCell(256 + 64, hidden)
        self.head = nn.Sequential(nn.Linear(hidden + 64, 256), nn.ELU(), nn.Linear(256, 4))
        self.aux = nn.Sequential(nn.Linear(hidden, 128), nn.ELU(), nn.Linear(128, aux))

    def encode(self, img):
        return self.cnn(img.permute(0, 3, 1, 2).float() / 127.5 - 1)

    def core(self, feat, vec, h):
        v = self.vec(vec)
        h = self.gru(torch.cat([feat, v], 1), h)
        return self.head(torch.cat([h, v], 1)), h


def extra_targets(obs):
    """Extra aux targets for MemStudent, read from the teacher's observation (RaceEnv.observe layout): centre of the gate after
    next (body frame, /10), and the vector to the nearest obstacle surface (body, /5) with its clearance (/5; 2 = none). (N, EXTRA_DIM)"""
    g2 = obs[:, 50:62].reshape(-1, 4, 3).mean(1)
    ob, on = obs[:, 65:125].reshape(-1, 6, 10), obs[:, 125:131] > 0.5
    clear = torch.where(on, ob[..., 3], torch.full_like(ob[..., 3], 2.0))
    i = clear.argmin(1)
    near = ob[..., 0:3].gather(1, i[:, None, None].expand(-1, 1, 3))[:, 0]
    return torch.cat([g2, near, clear.min(1).values[:, None]], 1)


def encoder(kind, feat=256):
    """CNN for a (B,3,96,96) image in [-1,1] -> (B,feat). 'base' is the layer stack of Student; the others are cheaper candidates."""
    c = lambda i, o, k=3: [nn.Conv2d(i, o, k, 2, k // 2), nn.ELU()]
    dw = lambda i, o: [nn.Conv2d(i, i, 3, 2, 1, groups=i), nn.Conv2d(i, o, 1), nn.ELU()]      # depthwise-separable, stride 2
    s = IMG // 16
    if kind == "base":
        layers, last = [*c(3, 32, 5), *c(32, 64), *c(64, 96), *c(96, 128)], 128
    elif kind == "slim":
        layers, last = [*c(3, 16, 5), *c(16, 32), *c(32, 48), *c(48, 64)], 64
    elif kind == "dw":
        layers, last = [*c(3, 24, 5), *dw(24, 48), *dw(48, 96), *dw(96, 128)], 128
    else:
        raise ValueError(kind)
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(last * s * s, feat), nn.ELU())


class ActionRefinement(nn.Module):
    """Trainable nonlinear adjustment of four stick commands, initially identity."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(4, 16)
        self.output = nn.Linear(16, 4)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, action):
        return action + self.output(F.elu(self.hidden(action)))


class MemStudent(nn.Module):
    """Student with memory: CNN on the newest frame, plus cached CNN features of still frames from `ages` seconds ago,
    combined by one attention step (with a learned 'nothing' token) before the GRU. Trained through 1 s windows."""

    def __init__(self, hidden=256, aux=AUX_DIM + EXTRA_DIM, enc="base", feat=256, d=64, ages=MEM_AGES, cam=True, ctr_dim=0, grow=1, img=None, action_refinement=False,
                 knob=False):
        """ctr_dim > 0: extra GRU inputs (used by CountStudent for the gate counter).
        grow=2: the net takes a (2 IMG)-px image (function-preserving growth). Two paths at IMG px feed the old first conv:
          - averaging: per-channel 2x2 stride-2 conv initialised to exact 2x2 averaging -> the old first conv, weights kept;
          - detail: GROW_DETAIL channels from a 3x3 stride-2 conv with small random weights (it sees the full-resolution pixels),
            into the old first conv through new input weights (det_in) initialised to zero, i.e. the first conv widened 3 -> 3+K.
        At initialisation the grown net is exactly the original net on the 2x2-averaged image; det_in still gets gradients
        (the detail features are non-zero), so it can learn to use the extra pixels.
        img: ignored (stored in hp as IMG * grow, so checkpoints rebuild with **hp).
        knob=True: the safety knob s in [0, 1] (env.safety), as knob_feature(s) = 4 (2s - 1), is the last column of the vector input,
        after gyro, accelerometer, previous action and camera (26 Dec 2026). graft_knob() widens a checkpoint without it by one zero weight column: it then flies exactly
        as before at every s until training changes that column."""
        super().__init__()
        self.hp = dict(hidden=hidden, aux=aux, enc=enc, feat=feat, d=d, ages=tuple(ages), cam=cam, arch="mem")
        if action_refinement:
            self.hp["action_refinement"] = True
        if knob:
            self.hp["knob"] = True
        k, self.ages = len(ages), tuple(ages)
        self.cnn = encoder(enc, feat)
        if grow != 1:
            assert grow == 2, "only 2x growth is implemented"
            self.hp.update(grow=grow, img=IMG * grow)
            first = self.cnn[0]
            self.pre_avg = nn.Conv2d(3, 3, 2, 2, groups=3)
            self.pre_det = nn.Conv2d(3, GROW_DETAIL, 3, 2, 1)
            self.det_in = nn.Conv2d(GROW_DETAIL, first.out_channels, first.kernel_size, first.stride, first.padding, bias=False)
            with torch.no_grad():
                self.pre_avg.weight.fill_(0.25)
                self.pre_avg.bias.zero_()
                self.pre_det.weight.normal_(0.0, 0.1)
                self.pre_det.bias.zero_()
                self.det_in.weight.zero_()
        self.vec = nn.Sequential(nn.Linear(VEC_DIM + CAM_DIM * cam + KNOB_DIM * knob, 64), nn.ELU())
        self.tok = nn.Linear(feat, d)
        self.age_slot = nn.Parameter(0.1 * torch.randn(k, d))
        self.age_lin = nn.Linear(1, d)
        self.null = nn.Parameter(0.1 * torch.randn(d))
        self.q = nn.Linear(feat + 64 + hidden, d)
        self.kv = nn.Linear(d, 2 * d)
        self.gru = nn.GRUCell(feat + 64 + d + k + ctr_dim, hidden)
        self.head = nn.Sequential(nn.Linear(hidden + 64, 256), nn.ELU(), nn.Linear(256, 4))
        if action_refinement:
            self.head.add_module("refine", ActionRefinement())
        self.aux = nn.Sequential(nn.Linear(hidden, 128), nn.ELU(), nn.Linear(128, aux))
        self.register_buffer("age_ref", torch.tensor(ages, dtype=torch.float32))

    def encode(self, img):
        x = img.permute(0, 3, 1, 2).float() / 127.5 - 1
        if self.hp.get("grow", 1) == 1:
            return self.cnn(x)
        y = self.cnn[0](self.pre_avg(x)) + self.det_in(self.pre_det(x))     # = the first conv widened to 3 + K input channels
        return self.cnn[1:](y)

    def grow_params(self):
        """The parameters added by growth (for their own learning rate and for logging)."""
        return [p for n, p in self.named_parameters() if n.startswith(("pre_", "det_in"))]

    def tokens(self, mem, valid, age):
        """Keys and values of the remembered frames plus the null token. mem (...,K,feat) -> two (...,K+1,d); h is not needed."""
        mem = torch.where(valid[..., None], mem, torch.zeros_like(mem))                  # a missing frame is blank, never a copy
        off = torch.where(valid, age - self.age_ref, torch.zeros_like(age))
        t = F.elu(self.tok(mem) + self.age_slot + self.age_lin(off[..., None]))
        t = torch.cat([self.null.expand(*t.shape[:-2], 1, -1), t], -2)
        return self.kv(t).chunk(2, -1)

    def attend(self, q, key, val, valid):
        logit = (key * q[..., None, :]).sum(-1) / math.sqrt(q.shape[-1])
        ok = torch.cat([torch.ones_like(valid[..., :1]), valid], -1)
        w = torch.softmax(torch.where(ok, logit, torch.full_like(logit, -1e4)), -1)
        return (w[..., None] * val).sum(-2)

    def recall(self, feat, v, h, mem, valid, age):
        """mem (N,K,feat) cached features, valid (N,K) bool, age (N,K) seconds -> (N,d)."""
        key, val = self.tokens(mem, valid, age)
        return self.attend(self.q(torch.cat([feat, v, h], 1)), key, val, valid)

    def core(self, feat, vec, h, mem, valid, age, ctr=None):
        v = self.vec(vec)
        m = self.recall(feat, v, h, mem, valid, age)
        x = [feat, v, m, valid.float()] + ([] if ctr is None else [ctr])
        h = self.gru(torch.cat(x, 1), h)
        return self.head(torch.cat([h, v], 1)), h

    def unroll(self, feat, vec, h, mem, valid, age, reset, ctr=None):
        """Training: core() over a window, with everything that does not depend on h computed for all steps at once.
        feat (T,B,feat), vec (T,B,.), mem (T,B,K,feat), valid/age (T,B,K), reset (T,B) bool. -> actions (T,B,4), h (T,B,H)."""
        if use_fused(feat.device) and fastgru.supported(h.shape[1], self.kv.out_features // 2, valid.shape[-1] + 1):
            return self._unroll_metal(feat, vec, h, mem, valid, age, reset, ctr)
        v = self.vec(vec)
        key, val = self.tokens(mem, valid, age)
        hd = h.shape[1]
        fv = torch.cat([feat, v], -1)
        q0 = F.linear(fv, self.q.weight[:, :-hd], self.q.bias)
        Wh = self.q.weight[:, -hd:]
        flag = valid.float()
        hs = []
        for t in range(feat.shape[0]):
            h = h * (~reset[t])[:, None]
            m = self.attend(q0[t] + F.linear(h, Wh), key[t], val[t], valid[t])
            h = self.gru(torch.cat([fv[t], m, flag[t]] + ([] if ctr is None else [ctr[t]]), 1), h)
            hs.append(h)
        hs = torch.stack(hs)
        return self.head(torch.cat([hs, v], -1)), hs

    def _unroll_metal(self, feat, vec, h, mem, valid, age, reset, ctr=None):
        """unroll() on MPS with the recurrence as one Metal kernel forward and one backward (dronerl/fastgru.py). The parts that
        do not depend on h (vector branch, memory tokens, the query's and the GRU input's projections of features, flags and
        counter) run as batched PyTorch ops over all steps. Same function as unroll(), float rounding aside."""
        v = self.vec(vec)
        key, val = self.tokens(mem, valid, age)                                       # (T,B,K+1,d)
        hd, d = h.shape[1], key.shape[-1]
        fv = torch.cat([feat, v], -1)
        q0 = F.linear(fv, self.q.weight[:, :-hd], self.q.bias)
        nf = fv.shape[-1]
        Wi = self.gru.weight_ih
        static = [fv, valid.float()] + ([] if ctr is None else [ctr])
        gis = F.linear(torch.cat(static, -1), torch.cat([Wi[:, :nf], Wi[:, nf + d:]], 1), self.gru.bias_ih)
        ok = torch.cat([torch.ones_like(valid[..., :1]), valid], -1)
        hs = fastgru.run(h, (~reset).float(), q0, self.q.weight[:, -hd:], key, val, ok, gis, Wi[:, nf:nf + d],
                         self.gru.weight_hh, self.gru.bias_hh)
        return self.head(torch.cat([hs, v], -1)), hs

    @torch.no_grad()
    def graft(self, old):
        """Start from a trained Student: copy its CNN, GRU and heads, with zero weights on the new inputs (memory, flags, camera),
        so the new net flies exactly like the old one until training changes it. Needs enc='base' and the same sizes."""
        self.cnn.load_state_dict(old.cnn.state_dict())
        self.vec[0].weight.zero_()
        self.vec[0].weight[:, :VEC_DIM] = old.vec[0].weight
        self.vec[0].bias.copy_(old.vec[0].bias)
        f = self.hp["feat"]
        self.gru.weight_ih.zero_()
        self.gru.weight_ih[:, :f + 64] = old.gru.weight_ih
        for k in ("weight_hh", "bias_ih", "bias_hh"):
            getattr(self.gru, k).copy_(getattr(old.gru, k))
        self.head.load_state_dict(old.head.state_dict())
        self.aux[0].load_state_dict(old.aux[0].state_dict())
        n = old.aux[2].out_features
        self.aux[2].weight[:n], self.aux[2].bias[:n] = old.aux[2].weight, old.aux[2].bias


def replay_memory(m0, f, put, slot):
    """Memory features of a training window rebuilt from encodings that carry gradients (27 Dec 2026, distill --mem-grad).
    m0 (B,S,F): features of the ring buffer at the window start; f (nF,B,F): features of the frames delivered in the window;
    put (nF,B,S) bool: frame i was stored in slot s (Sensors.captured / cap_slot, after delivery); slot (T,B,K): slot read at step t
    (Sensors.memory_index), with T = nF * FRAME_EVERY. Step t reads the buffer as it stands after frame t // FRAME_EVERY.
    -> (T,B,K,F), equal to the rollout's detached cache when f and m0 are the same encodings, but differentiable in them."""
    c, out = m0, []
    for i in range(f.shape[0]):
        c = torch.where(put[i][..., None], f[i][:, None], c)
        out.append(c)
    caches = torch.stack(out).repeat_interleave(FRAME_EVERY, 0)                                   # (T,B,S,F)
    return caches.gather(2, slot[..., None].expand(-1, -1, -1, caches.shape[-1]))


def knob_feature(s):
    """(N,) knob s in [0, 1] -> (N, 1) student input column: KNOB_SCALE (2s - 1), 0 at s = 0.5."""
    return KNOB_SCALE * (2 * s[:, None] - 1)


def graft_knob(sd):
    """State dict of a MemStudent / CountStudent without the safety knob -> the same for knob=True: one zero column appended to the
    vector input's first layer (vec.0.weight), everything else unchanged. Returns a new dict; sd is not modified."""
    sd = dict(sd)
    w = sd["vec.0.weight"]
    sd["vec.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], KNOB_DIM, dtype=w.dtype, device=w.device)], 1)
    return sd


def widen_hidden(sd, new, gen=None, scale=1.0):
    """State dict of a MemStudent / CountStudent with GRU width H -> the same for width `new` > H (27 Dec 2026), function-preserving:
    the old units keep their weights and never read the new ones (zero columns in gru.weight_hh), and every layer that reads h
    (q, head, aux, pass_head, read_head) gets zero weight columns for the new units, so the widened net flies exactly as before.
    The new units' own GRU rows (input, recurrent, biases) get PyTorch's default GRUCell init U(-1/sqrt(new), 1/sqrt(new)) * scale,
    so they carry non-zero state and the zero read-out columns receive gradients. Returns a new dict; sd is not modified."""
    sd = dict(sd)
    H = sd["gru.weight_hh"].shape[1]
    assert new > H, (H, new)
    g = gen if gen is not None else torch.Generator().manual_seed(0)
    k = scale / math.sqrt(new)
    rnd = lambda *shape, like: ((torch.rand(*shape, generator=g) * 2 - 1) * k).to(like.dtype).to(like.device)

    def rows(w):                                   # (3H, ...) -> (3 new, ...): per gate block [r, z, n], old rows first
        blocks = []
        for b in w.chunk(3, 0):
            blocks += [b, rnd(new - H, *b.shape[1:], like=b)]
        return torch.cat(blocks, 0)

    def cols(w, at):                               # zero columns for the new units inserted after the old h columns at `at`
        z = torch.zeros(w.shape[0], new - H, dtype=w.dtype, device=w.device)
        return torch.cat([w[:, :at + H], z, w[:, at + H:]], 1)
    sd["gru.weight_ih"] = rows(sd["gru.weight_ih"])
    sd["gru.bias_ih"], sd["gru.bias_hh"] = rows(sd["gru.bias_ih"]), rows(sd["gru.bias_hh"])
    whh = rows(sd["gru.weight_hh"])                # (3 new, H): old rows read old units; new rows random
    newcols = torch.cat([b if i % 2 else torch.zeros_like(b) for i, b in
                         enumerate(rnd(3 * new, new - H, like=whh).split([H, new - H] * 3, 0))], 0)
    sd["gru.weight_hh"] = torch.cat([whh, newcols], 1)
    q = sd["q.weight"]
    sd["q.weight"] = cols(q, q.shape[1] - H)       # q reads [feat, v, h]: h last
    for name in ("head.0.weight", "aux.0.weight", "pass_head.0.weight", "read_head.0.weight"):
        if name in sd:
            sd[name] = cols(sd[name], 0)           # these read [h, ...]: h first
    return sd


K_MAX = 24                 # counter values 0..K_MAX (gates passed); longer courses saturate at K_MAX
KEMB = 16
CTR_DIM = KEMB + 2         # embedding of k, "k is the last gate", "all gates passed"
PASS_WINDOW = 10           # steps: the pass detector is trained to fire within 0.1 s after the simulator's pass event
REFRACTORY = 25            # steps: after a count, the detector cannot count again for 0.25 s


class CountStudent(MemStudent):
    """MemStudent plus an explicit gate counter k (how many gates have been passed, so the target is gate k+1), given to the GRU
    as a rule, not learned: an embedding of k and flags for "last gate" and "finished". Two supervised heads:
    - pass: probability that a gate was passed within the last PASS_WINDOW steps (BCE on the simulator's pass events);
      at run time GateCounter adds one when it fires, with a refractory period.
    - read: which gate the drone is heading for (k_true, classes 0..K_MAX), from the image (numbers and colours) and memory;
      GateCounter can use it to correct a counter that is off by one."""

    def __init__(self, **kw):
        kw.pop("ctr_dim", None)
        super().__init__(ctr_dim=CTR_DIM, **kw)
        self.hp["arch"] = "count"
        hidden, feat = self.hp["hidden"], self.hp["feat"]
        self.kemb = nn.Embedding(K_MAX + 1, KEMB)
        self.pass_head = nn.Sequential(nn.Linear(hidden + 64, 64), nn.ELU(), nn.Linear(64, 1))
        self.read_head = nn.Sequential(nn.Linear(hidden + feat, 128), nn.ELU(), nn.Linear(128, K_MAX + 1))

    def ctr(self, k, goal):
        """Counter input (..., CTR_DIM) from k (gates counted) and goal (gates on the course)."""
        return torch.cat([self.kemb(k.clamp(0, K_MAX)), (k == goal - 1).float()[..., None], (k >= goal).float()[..., None]], -1)

    def heads(self, h, vec, feat):
        """-> pass logit (...), read logits (..., K_MAX+1)."""
        return self.pass_head(torch.cat([h, self.vec(vec)], -1))[..., 0], self.read_head(torch.cat([h, feat], -1))

    @torch.no_grad()
    def graft_mem(self, old):
        """Start from a trained MemStudent: copy everything, zero weights on the counter inputs."""
        sd = {k: v for k, v in old.state_dict().items() if k != "gru.weight_ih"}
        missing = self.load_state_dict(sd, strict=False).missing_keys
        assert all(k.split(".")[0] in ("kemb", "pass_head", "read_head", "gru") for k in missing), missing
        self.gru.weight_ih.zero_()
        self.gru.weight_ih[:, :old.gru.weight_ih.shape[1]] = old.gru.weight_ih


class GateCounter:
    """The gate counter as it runs on the drone: k += 1 when the pass detector fires (probability > thr) and the refractory
    period is over. With correct=True, a counter that is off by one is set to the gate the read head names, once the head
    has named the same neighbour of k with probability > read_thr for `streak` steps in a row. Batched, no GPU syncs."""

    def __init__(self, n, device, thr=0.5, read_thr=0.9, streak=10, correct=True):
        self.thr, self.read_thr, self.streak_len, self.correct = thr, read_thr, streak, correct
        z = torch.zeros(n, dtype=torch.long, device=device)
        self.k, self.cool, self.streak, self.cand = z, z.clone(), z.clone(), z.clone()
        self.fired = torch.zeros(n, dtype=torch.bool, device=device)
        self.fixed = torch.zeros(n, dtype=torch.bool, device=device)

    def reset(self, mask):
        z = torch.zeros_like(self.k)
        self.k, self.cool, self.streak = (torch.where(mask, z, x) for x in (self.k, self.cool, self.streak))

    def update(self, pass_logit, read_logits, goal):
        fire = (torch.sigmoid(pass_logit) > self.thr) & (self.cool == 0) & (self.k < goal)
        k = self.k + fire.long()
        cool = torch.where(fire, torch.full_like(self.cool, REFRACTORY), (self.cool - 1).clamp(min=0))
        self.fixed = torch.zeros_like(fire)
        if self.correct:
            p, c = torch.softmax(read_logits, -1).max(-1)
            cand = (p > self.read_thr) & ((c - k).abs() == 1) & (c <= goal)
            self.streak = torch.where(cand & (c == self.cand), self.streak + 1, cand.long())
            self.cand = c
            self.fixed = self.streak >= self.streak_len
            k = torch.where(self.fixed, c, k)
            cool = torch.where(self.fixed, torch.full_like(cool, REFRACTORY), cool)
            self.streak = torch.where(self.fixed, torch.zeros_like(self.streak), self.streak)
        self.k, self.cool, self.fired = k, cool, fire


class StudentPolicy:
    """Same interface as the teacher: policy(env, obs) -> action. Ignores obs."""

    def __init__(self, net, seed=99, appearance=0.3):
        self.net, self.seed, self.app = net, seed, appearance

    def reset(self, env):
        self.s = Sensors(env, self.seed, self.app)
        self.h = torch.zeros(env.n, self.net.hp["hidden"], device=env.device)
        self.feat, self.first = self.net.encode(self.s.img), True

    @torch.no_grad()
    def __call__(self, env, obs):
        if not self.first and self.s.tick(torch.zeros(env.n, dtype=torch.bool, device=env.device)):
            self.feat = self.net.encode(self.s.img)
        self.first = False
        a, self.h = self.net.core(self.feat, self.s.vec(), self.h)
        return a


class MemStudentPolicy:
    """MemStudent behind the teacher's interface. The feature of each remembered frame is taken from the CNN pass that the
    newest frame gets anyway, so memory costs no extra CNN work. blank=True hides all old frames (an ablation)."""

    def __init__(self, net, seed=99, appearance=0.3, fov=None, tilt=None, cam_noise=(0.0, 0.0), blank=False, window=False, leds=None,
                 near=None):
        self.net, self.seed, self.app, self.blank = net, seed, appearance, blank
        self.cam_kw = dict(fov=fov, tilt=tilt, cam_noise=cam_noise, window=window, leds=leds, near=near)

    def reset(self, env):
        self.s = Sensors(env, self.seed, self.app, memory=True, img=self.net.hp.get("img", IMG), **self.cam_kw)
        self.h = torch.zeros(env.n, self.net.hp["hidden"], device=env.device)
        self.feat, self.first = self.net.encode(self.s.img), True
        self.cache = torch.zeros(env.n, MEM_SLOTS, self.feat.shape[1], device=env.device)
        self._store()

    def _store(self):
        put = self.s.captured[:, None] & (torch.arange(MEM_SLOTS, device=self.cache.device)[None] == self.s.cap_slot[:, None])
        self.cache = torch.where(put[..., None], self.feat[:, None], self.cache)

    def inputs(self):
        v = self.s.vec()
        v = torch.cat([v, self.s.cam()], 1) if self.net.hp["cam"] else v
        return torch.cat([v, knob_feature(self.s.env.safety)], 1) if self.net.hp.get("knob") else v

    def memory(self):
        slot, valid, age = self.s.memory_index(self.net.ages)
        if self.blank:
            valid = torch.zeros_like(valid)
        return self.cache.gather(1, slot[..., None].expand(-1, -1, self.cache.shape[2])), valid, age

    @torch.no_grad()
    def __call__(self, env, obs):
        if not self.first and self.s.tick(torch.zeros(env.n, dtype=torch.bool, device=env.device)):
            self.feat = self.net.encode(self.s.img)
            self._store()
        self.first = False
        a, self.h = self.net.core(self.feat, self.inputs(), self.h, *self.memory())
        return a


class CountStudentPolicy(MemStudentPolicy):
    """CountStudent with its own gate counter. counter: 'own' (detector + optional correction) or 'true' (the simulator's count,
    an upper bound). inject=p: in a share p of flights the counter is pushed one gate wrong (ahead or behind, at random) at a
    random moment between 0.5 and 4 s, to measure recovery. counter_kw go to GateCounter (thr, read_thr, streak, correct)."""

    def __init__(self, net, counter="own", inject=0.0, counter_kw=None, inject_seed=5, **kw):
        super().__init__(net, **kw)
        self.counter, self.inject, self.counter_kw, self.inject_seed = counter, inject, counter_kw or {}, inject_seed

    def reset(self, env):
        super().reset(env)
        n, d = env.n, env.device
        self.gc = GateCounter(n, d, **self.counter_kw)
        g = torch.Generator(device=d).manual_seed(self.inject_seed)
        self.inj = torch.rand(n, device=d, generator=g) < self.inject
        self.inj_at = 50 + (torch.rand(n, device=d, generator=g) * 350).long()
        self.inj_sign = torch.where(torch.rand(n, device=d, generator=g) < 0.5, -1, 1)

    @torch.no_grad()
    def __call__(self, env, obs):
        if not self.first and self.s.tick(torch.zeros(env.n, dtype=torch.bool, device=env.device)):
            self.feat = self.net.encode(self.s.img)
            self._store()
        self.first = False
        if self.inject > 0:
            hit = self.inj & (env.steps == self.inj_at)
            self.gc.k = torch.where(hit, (self.gc.k + self.inj_sign).clamp(min=0), self.gc.k)
            self.gc.k = torch.minimum(self.gc.k, env.goal)
        k = env.next_gate if self.counter == "true" else self.gc.k
        self.k_used = k
        vec = self.inputs()
        a, self.h = self.net.core(self.feat, vec, self.h, *self.memory(), ctr=self.net.ctr(k, env.goal))
        pl, rl = self.net.heads(self.h, vec, self.feat)
        self.read_logits = rl
        self.gc.update(pl, rl, env.goal)
        return a


def knob_overrides(net, safety=None):
    """EnvCfg overrides a knob student needs (env.safety exists and is drawn per episode, or fixed at `safety`); {} without the knob."""
    if not net.hp.get("knob"):
        return {}
    return dict(safety=True) if safety is None else dict(safety=True, safety_fixed=float(safety))


def student_policy(path, device, safety=None, **kw):
    """kw (MemStudent only): fov, tilt, cam_noise, blank, window, leds, near -- see MemStudentPolicy and Sensors.
    safety: knob students fly at this value (EnvCfg.safety_fixed); None: drawn per episode. Ignored by students without the knob."""
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck["hp"].get("arch") in ("count", "mem"):
        hp = {k: v for k, v in ck["hp"].items() if k != "arch"}
        net = (CountStudent if ck["hp"]["arch"] == "count" else MemStudent)(**hp).to(device)
        net.load_state_dict(ck["net"])
        pol = (CountStudentPolicy if ck["hp"]["arch"] == "count" else MemStudentPolicy)(net.eval(), **kw)
        ov = knob_overrides(net, safety)
        if ov:
            pol.env_overrides = ov
        return pol
    net = Student(**ck["hp"]).to(device)
    net.load_state_dict(ck["net"])
    return StudentPolicy(net.eval())


def loop_step_weight(st, next_gate, w):
    """(N,) imitation-loss weight per env for the current step: w while the env is heading for the second visit of a same-gate power
    loop (track.loop_legs: the leg from the first visit back round to the same gate), 1 everywhere else (21 Dec: the loop is a
    rare ~1.6 s blind manoeuvre that students start and abandon). No GPU sync."""
    from .track import loop_legs
    ll = loop_legs(st)
    on = ll.gather(1, next_gate.clamp(0, ll.shape[1] - 1)[:, None])[:, 0]
    return torch.where(on, float(w), 1.0).to(torch.float32)


def weighted_mse(pred, target, w):
    """Squared error averaged over the last dim, then a w-weighted mean over the rest (w has pred's shape without the last dim).
    With w all equal it is the plain mean squared error."""
    e = (pred - target).square().mean(-1)
    return (e * w).sum() / w.sum()
