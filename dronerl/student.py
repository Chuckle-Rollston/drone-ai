"""Stage 2: camera + IMU student (CNN + GRU), distilled from the state-based teacher with DAgger."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .render import Renderer, fpv_camera_pose

IMG, HFOV, FRAME_EVERY = 96, 100.0, 2    # camera tilt comes from EnvCfg.cam_uptilt_deg. 96 px makes gate 1 ~10 px wide at the start; 50 Hz camera, 100 Hz policy
VEC_DIM = 10                                           # gyro 3, accel 3, previous action 4
AUX_DIM = 11                                           # gate centre (body) 3, gate normal (body) 3, velocity (body) 3, gravity z, passed gate 1
MARK_DIM = 7 + 5                                       # optional extra targets: colour, then symbol or finish, of the next gate


class Sensors:
    """What the student may see: a one-frame-old camera image and IMU + previous action. Nothing privileged."""

    def __init__(self, env, seed=0, appearance=0.3, supersample=2):
        self.env, self.appearance = env, appearance
        self.r = Renderer(env.course.cfg, IMG, IMG, HFOV, env.device, seed=seed, supersample=supersample)
        self.reset_all()

    def _shoot(self):
        s = self.env.sim
        p, q = fpv_camera_pose(s.pos, s.quat, self.env.cfg.cam_uptilt_deg, offset=(0.05, 0.0, 0.03))
        return self.r.render(self.env.course.state, p, q)[0]

    def reset_all(self):
        self.r.randomize_appearance(torch.ones(self.env.n, dtype=torch.bool, device=self.env.device), self.appearance)
        self.next = self.img = self._shoot()
        self.k = 0

    def tick(self, done):
        """Call after env.step. Returns True when a new image is delivered (exposed FRAME_EVERY steps = 20 ms earlier)."""
        self.r.randomize_appearance(done, self.appearance)
        self.k += 1
        if self.k % FRAME_EVERY:
            return False
        shot = self._shoot()
        first = (self.env.steps < FRAME_EVERY)[:, None, None, None]       # a new episode has no older frame
        self.img = torch.where(first, shot, self.next)
        self.next = shot
        return True

    def vec(self):
        gyro, acc = self.env.sim.imu()
        return torch.cat([gyro / 10, acc / 40, self.env.hist[:, 0]], 1)


def aux_targets(env):
    from .mathutils import quat_to_mat
    s = env.sim
    R = quat_to_mat(s.quat)
    pos, yaw, tilt = env._targets()
    i = env.next_gate
    c = torch.gather(pos, 1, i[:, None, None].expand(-1, 1, 3))[:, 0]
    y, t = torch.gather(yaw, 1, i[:, None])[:, 0], torch.gather(tilt, 1, i[:, None])[:, 0]
    n = torch.stack([t.cos() * torch.cos(y), t.cos() * torch.sin(y), t.sin()], -1)     # pass direction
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


def student_policy(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = Student(**ck["hp"]).to(device)
    net.load_state_dict(ck["net"])
    return StudentPolicy(net.eval())
