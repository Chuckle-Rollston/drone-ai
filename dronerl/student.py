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

import torch
import torch.nn as nn
import torch.nn.functional as F

from .render import Renderer, fpv_camera_pose

IMG, HFOV, FRAME_EVERY = 96, 100.0, 2    # camera tilt comes from EnvCfg.cam_uptilt_deg. 96 px makes gate 1 ~10 px wide at the start; 50 Hz camera, 100 Hz policy
VEC_DIM = 10                                           # gyro 3, accel 3, previous action 4
AUX_DIM = 11                                           # gate centre (body) 3, gate normal (body) 3, velocity (body) 3, gravity z, passed gate 1
MARK_DIM = 7 + 5                                       # optional extra targets: colour, then symbol or finish, of the next gate
MEM_EVERY = 100                                        # steps (1 s) between still frames kept in memory
MEM_AGES = (2, 3, 4, 5, 10)                            # s; the frame captured closest to each age is fed to MemStudent
MEM_SLOTS = max(MEM_AGES) + 1                          # ring buffer: the "10 s" frame is 9.5-10.5 s old, so 11 seconds are kept
CAM_DIM = 2                                            # MemStudent input: lens FOV and camera tilt as believed (calibration noise)
EXTRA_DIM = 7                                          # MemStudent aux targets: centre of the gate after next, nearest obstacle vector + clearance


class Sensors:
    """What the student may see: a one-frame-old camera image and IMU + previous action. Nothing privileged."""

    def __init__(self, env, seed=0, appearance=0.3, supersample=2, fov=None, tilt=None, cam_noise=(0.0, 0.0), memory=False,
                 window=False):
        """fov=(lo, hi) degrees: horizontal FOV drawn uniformly per episode (default: always HFOV). tilt=(lo, hi): camera uptilt
        per episode (default: EnvCfg.cam_uptilt_deg). cam_noise=(fov, tilt) std in degrees of the believed values in cam().
        memory=True keeps the ring buffer of still frames. window=True (long courses only) draws just the gates and obstacles
        near the drone (see _window), which makes long-course frames ~3x cheaper. With the defaults everything is exactly as before."""
        self.env, self.appearance = env, appearance
        self.window = window and env.long
        if self.window and getattr(env.course.cfg, "marks", False):
            raise ValueError("window=True would recolour rainbow gates (their colour follows the slot)")
        self.fov, self.tilt_range, self.cam_noise, self.memory = fov, tilt, cam_noise, memory
        self.r = Renderer(env.course.cfg, IMG, IMG, HFOV, env.device, seed=seed, supersample=supersample)
        n, d = env.n, env.device
        self.gen = torch.Generator(device=d).manual_seed(seed + 7919)     # own stream: the appearance draws stay as they were
        self.hfov = torch.full((n,), HFOV, device=d)
        self.tilt = torch.full((n,), float(env.cfg.cam_uptilt_deg), device=d)
        self.belief = torch.zeros(n, CAM_DIM, device=d)
        if memory:
            self.mem_img = torch.zeros(n, MEM_SLOTS, IMG, IMG, 3, dtype=torch.uint8, device=d)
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

    def _shoot(self):
        s = self.env.sim
        tilt = self.tilt if self.tilt_range is not None else self.env.cfg.cam_uptilt_deg
        p, q = fpv_camera_pose(s.pos, s.quat, tilt, offset=(0.05, 0.0, 0.03))
        if not self.window:
            return self.r.render(self.env.course.state, p, q)[0]
        st, ci, bi = self._window()
        full = self.r.appearance
        app = dict(full)                                  # each obstacle keeps the colour it has in the full picture
        for key, idx in (("cyl", ci), ("box", bi)):
            c = full[key].expand(self.env.n, *full[key].shape[1:])
            app[key] = c.gather(1, (idx % c.shape[1])[..., None].expand(-1, -1, 3))
        self.r.appearance = app
        try:
            return self.r.render(st, p, q)[0]
        finally:
            self.r.appearance = full

    def _window(self, back=1, ahead=2):
        """Long courses: gates next-back .. next+ahead and the obstacles of the legs leading to them (leg k owns cylinders 2k,
        2k+1 and box k). Everything else is at least one gate behind or two legs beyond the next gate, so 30+ m away or behind
        the camera. Indices are clamped; a repeated index just draws the same object twice."""
        from .track import TrackState, _gather
        full, ng = self.env.course.state, self.env.next_gate
        G = full.gate_yaw.shape[1]
        cur = torch.minimum(ng, full.n_gates - 1)
        k = torch.arange(-back, ahead + 1, device=ng.device)
        gi = (cur[:, None] + k[None]).clamp(0, G - 1)
        ci = (2 * (cur[:, None] - back) + torch.arange(2 * (back + ahead + 1), device=ng.device)[None]).clamp(0, 2 * G - 1)
        bi = gi
        st = TrackState(gate_pos=_gather(full.gate_pos, gi), gate_yaw=_gather(full.gate_yaw, gi), gate_last=_gather(full.gate_last, gi),
                        cyl_xy=_gather(full.cyl_xy, ci), cyl_r=_gather(full.cyl_r, ci), cyl_h=_gather(full.cyl_h, ci),
                        cyl_on=_gather(full.cyl_on, ci), box_pos=_gather(full.box_pos, bi), box_half=_gather(full.box_half, bi),
                        box_yaw=_gather(full.box_yaw, bi), box_on=_gather(full.box_on, bi), start_pos=full.start_pos,
                        start_yaw=full.start_yaw, n_gates=full.n_gates)
        return st, ci, bi

    def reset_all(self):
        every = torch.ones(self.env.n, dtype=torch.bool, device=self.env.device)
        self.r.randomize_appearance(every, self.appearance)
        if self.fov is not None or self.tilt_range is not None or any(self.cam_noise):
            self._draw_camera(every)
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


class MemStudent(nn.Module):
    """Student with memory: CNN on the newest frame, plus cached CNN features of still frames from `ages` seconds ago,
    combined by one attention step (with a learned 'nothing' token) before the GRU. Trained through 1 s windows."""

    def __init__(self, hidden=256, aux=AUX_DIM + EXTRA_DIM, enc="base", feat=256, d=64, ages=MEM_AGES, cam=True):
        super().__init__()
        self.hp = dict(hidden=hidden, aux=aux, enc=enc, feat=feat, d=d, ages=tuple(ages), cam=cam, arch="mem")
        k, self.ages = len(ages), tuple(ages)
        self.cnn = encoder(enc, feat)
        self.vec = nn.Sequential(nn.Linear(VEC_DIM + CAM_DIM * cam, 64), nn.ELU())
        self.tok = nn.Linear(feat, d)
        self.age_slot = nn.Parameter(0.1 * torch.randn(k, d))
        self.age_lin = nn.Linear(1, d)
        self.null = nn.Parameter(0.1 * torch.randn(d))
        self.q = nn.Linear(feat + 64 + hidden, d)
        self.kv = nn.Linear(d, 2 * d)
        self.gru = nn.GRUCell(feat + 64 + d + k, hidden)
        self.head = nn.Sequential(nn.Linear(hidden + 64, 256), nn.ELU(), nn.Linear(256, 4))
        self.aux = nn.Sequential(nn.Linear(hidden, 128), nn.ELU(), nn.Linear(128, aux))
        self.register_buffer("age_ref", torch.tensor(ages, dtype=torch.float32))

    def encode(self, img):
        return self.cnn(img.permute(0, 3, 1, 2).float() / 127.5 - 1)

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

    def core(self, feat, vec, h, mem, valid, age):
        v = self.vec(vec)
        m = self.recall(feat, v, h, mem, valid, age)
        h = self.gru(torch.cat([feat, v, m, valid.float()], 1), h)
        return self.head(torch.cat([h, v], 1)), h

    def unroll(self, feat, vec, h, mem, valid, age, reset):
        """Training: core() over a window, with everything that does not depend on h computed for all steps at once.
        feat (T,B,feat), vec (T,B,.), mem (T,B,K,feat), valid/age (T,B,K), reset (T,B) bool. -> actions (T,B,4), h (T,B,H)."""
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
            h = self.gru(torch.cat([fv[t], m, flag[t]], 1), h)
            hs.append(h)
        hs = torch.stack(hs)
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

    def __init__(self, net, seed=99, appearance=0.3, fov=None, tilt=None, cam_noise=(0.0, 0.0), blank=False, window=False):
        self.net, self.seed, self.app, self.blank = net, seed, appearance, blank
        self.cam_kw = dict(fov=fov, tilt=tilt, cam_noise=cam_noise, window=window)

    def reset(self, env):
        self.s = Sensors(env, self.seed, self.app, memory=True, **self.cam_kw)
        self.h = torch.zeros(env.n, self.net.hp["hidden"], device=env.device)
        self.feat, self.first = self.net.encode(self.s.img), True
        self.cache = torch.zeros(env.n, MEM_SLOTS, self.feat.shape[1], device=env.device)
        self._store()

    def _store(self):
        put = self.s.captured[:, None] & (torch.arange(MEM_SLOTS, device=self.cache.device)[None] == self.s.cap_slot[:, None])
        self.cache = torch.where(put[..., None], self.feat[:, None], self.cache)

    def inputs(self):
        v = self.s.vec()
        return torch.cat([v, self.s.cam()], 1) if self.net.hp["cam"] else v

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


def student_policy(path, device, **kw):
    """kw (MemStudent only): fov, tilt, cam_noise, blank, window -- see MemStudentPolicy."""
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck["hp"].get("arch") == "mem":
        hp = {k: v for k, v in ck["hp"].items() if k != "arch"}
        net = MemStudent(**hp).to(device)
        net.load_state_dict(ck["net"])
        return MemStudentPolicy(net.eval(), **kw)
    net = Student(**ck["hp"]).to(device)
    net.load_state_dict(ck["net"])
    return StudentPolicy(net.eval())
