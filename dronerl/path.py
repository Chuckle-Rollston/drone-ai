"""Shortest path from a point through gate openings in order: the reference that flown paths are measured against, and the
potential behind the path-length reward (EnvCfg.k_path).

The path is a chain of straight lines with one corner per gate, anywhere the drone's centre may legally cross: the opening less
the drone radius on every side. Minimising its length is a convex problem. Each corner moves in turn to the clamped average of
its neighbours, weighted by 1 / distance, which never lengthens the path.
**Obstacles, frame depth and flight dynamics are ignored**, so the result is a lower bound: a ratio of 1 can be out of reach.
"""
import torch


def corners(line, gate_pos, gate_yaw):
    """Line coordinates (N,G,2), sideways and up in each opening, to world points (N,G,3)."""
    a, b = line.unbind(-1)
    return gate_pos + torch.stack((-gate_yaw.sin() * a, gate_yaw.cos() * a, b), -1)


def _before(q, s, nxt):
    """The point before each corner: the previous corner, or s for gate nxt."""
    k = torch.arange(q.shape[1], device=q.device)
    return torch.where((k == nxt[:, None])[..., None], s[:, None], torch.cat((q[:, :1], q[:, :-1]), 1))


def relax(line, s, gate_pos, gate_yaw, nxt, n, half, sweeps=1):
    """Improve the corners of gates nxt .. n-1 for a drone at s (N,3). Odd and even gates take turns."""
    k = torch.arange(line.shape[1], device=line.device)
    c, sn = gate_yaw.cos(), gate_yaw.sin()
    inv = lambda v: 1 / v.norm(dim=-1, keepdim=True).clamp(min=1e-2)
    for i in range(2 * sweeps):
        q = corners(line, gate_pos, gate_yaw)
        p, f = _before(q, s, nxt), torch.cat((q[:, 1:], q[:, -1:]), 1)
        wp, wf = inv(q - p), inv(q - f) * (k < n[:, None] - 1)[..., None]
        d = (wp * p + wf * f) / (wp + wf) - gate_pos
        new = torch.stack((d[..., 1] * c - d[..., 0] * sn, d[..., 2]), -1).clamp(-half, half)
        line = torch.where((k % 2 == i % 2)[:, None], new, line)
    return line


def length(line, s, gate_pos, gate_yaw, nxt, n):
    """Length (N,) from s through the corners of gates nxt .. n-1; 0 when none are left."""
    q = corners(line, gate_pos, gate_yaw)
    k = torch.arange(q.shape[1], device=q.device)
    return ((q - _before(q, s, nxt)).norm(dim=-1) * ((k >= nxt[:, None]) & (k < n[:, None]))).sum(1)


def solve(s, gate_pos, gate_yaw, n, half, nxt=None):
    """Converged (line, length) from s through gates nxt (default 0) .. n-1."""
    G = gate_yaw.shape[1]
    nxt = torch.zeros_like(n) if nxt is None else nxt
    line = relax(torch.zeros(*gate_yaw.shape, 2, device=s.device), s, gate_pos, gate_yaw, nxt, n, half, 2 * G * G + 10)
    return line, length(line, s, gate_pos, gate_yaw, nxt, n)


def course_line(course, state=None):
    """(line, length) from the start of every course to its last gate."""
    st = state or course.state
    n = st.n_gates if hasattr(st, "n_gates") else course.goal()
    return solve(st.start_pos, st.gate_pos, st.gate_yaw, n, course.cfg.gate_half - course.cfg.drone_radius)


def short_sighted(course, see=2):
    """Length of the path of a planner that at every gate knows only the next `see` gates, as the policy does."""
    st, n, s, total = course.state, course.goal(), course.state.start_pos, 0.0
    for k in range(int(n.max())):
        nxt = torch.full_like(n, k)
        line, _ = solve(s, st.gate_pos, st.gate_yaw, torch.minimum(nxt + see, n), course.cfg.gate_half - course.cfg.drone_radius, nxt)
        q = corners(line, st.gate_pos, st.gate_yaw)[:, k]
        on = k < n
        total = total + (q - s).norm(dim=1) * on
        s = torch.where(on[:, None], q, s)
    return total


def blocked(course, line, per_leg=150):
    """True (N,) where the path through `line` touches an obstacle, so that the reference cannot be flown exactly."""
    st, n = course.state, course.goal()
    q = corners(line, st.gate_pos, st.gate_yaw)
    p, hit = _before(q, st.start_pos, torch.zeros_like(n)), torch.zeros_like(n, dtype=torch.bool)
    for k in range(int(n.max())):
        for t in torch.linspace(0, 1, per_leg).tolist():
            near = course.obstacle_obs(p[:, k] + t * (q[:, k] - p[:, k]))[..., 3].amin(1) <= course.cfg.drone_radius
            hit |= near & (k < n)
    return hit
