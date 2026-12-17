"""Physics tests. Expected values come from closed-form physics or from the independent RK4 reference
below, not from the simulator's own helpers. Run on CPU, in float64 where accuracy is being measured."""
import math

import pytest
import torch

from dronerl.mathutils import (quat_from_euler, quat_mul, quat_normalize, quat_rotate, quat_rotate_inv,
                               quat_to_mat)  # fmt: skip
from dronerl.physics import MOTOR_SIGN_X, MOTOR_SIGN_Y, MOTOR_SPIN, QuadParams, QuadSim

G = 9.81
F64 = torch.float64
NO_DRAG = dict(drag_linear=(0.0, 0.0, 0.0), drag_quad=(0.0, 0.0, 0.0))
NO_ROTORS = dict(w_min=0.0, w_max=0.0)
NO_SAG = dict(battery_r=0.0, battery_c=1e15)
NO_LATENCY = dict(latency=0.0)
CALM = dict(wind_max=0.0, gust_std=(0.0, 0.0, 0.0), gyro_noise=0.0, accel_noise=0.0, gyro_bias=0.0,
            accel_bias=0.0, gyro_bias_rw=0.0, accel_bias_rw=0.0)  # fmt: skip


def make(n=1, z=100.0, randomize=0.0, quat=None, vel=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0), dt=0.01,
         substeps=5, dtype=F64, device="cpu", seed=0, **params):  # fmt: skip
    sim = QuadSim(n, device, QuadParams(**params), dt=dt, substeps=substeps, seed=seed, dtype=dtype)

    def full(x):
        return torch.tensor([x], dtype=dtype, device=device).expand(n, len(x))

    quat = full((1.0, 0.0, 0.0, 0.0)) if quat is None else quat
    sim.reset(all_true(sim), full((0.0, 0.0, z)), full(vel), quat, full(omega), randomize)
    return sim


def all_true(sim):
    return torch.ones(sim.num_envs, dtype=torch.bool, device=sim.device)


def act(sim, thrust, roll=0.0, pitch=0.0, yaw=0.0):
    a = torch.zeros(sim.num_envs, 4, dtype=sim.dtype, device=sim.device)
    a[:, 0] = thrust
    a[:, 1], a[:, 2], a[:, 3] = roll, pitch, yaw
    return a


def snapshot(sim):
    return {k: v.clone() for k, v in vars(sim).items() if torch.is_tensor(v) and v.shape[:1] == (sim.num_envs,)}


# ------------------------------------------------------------------------------- maths


def test_quaternion_helpers():
    g = torch.Generator().manual_seed(0)
    a, b = (quat_normalize(torch.randn(64, 4, generator=g, dtype=F64)) for _ in range(2))
    v = torch.randn(64, 3, generator=g, dtype=F64)
    ra, rb = quat_to_mat(a), quat_to_mat(b)
    torch.testing.assert_close(ra @ ra.mT, torch.eye(3, dtype=F64).expand(64, 3, 3))
    torch.testing.assert_close(torch.linalg.det(ra), torch.ones(64, dtype=F64))
    torch.testing.assert_close(quat_to_mat(quat_mul(a, b)), ra @ rb)
    torch.testing.assert_close(quat_rotate(a, v), (ra @ v[..., None])[..., 0])
    torch.testing.assert_close(quat_rotate_inv(a, quat_rotate(a, v)), v)
    # broadcasting of one quaternion over many vectors
    torch.testing.assert_close(quat_rotate(a[:1], v), (ra[:1] @ v[..., None])[..., 0])


def test_euler_is_zyx_with_right_handed_signs():
    r, p, y = (torch.tensor([x], dtype=F64) for x in (0.3, -0.7, 2.1))

    def axis(i, t):  # elementary rotation through the matrix exponential of the generator
        k = torch.zeros(3, 3, dtype=F64)
        k[(i + 2) % 3, (i + 1) % 3], k[(i + 1) % 3, (i + 2) % 3] = 1.0, -1.0
        return torch.linalg.matrix_exp(k * t)

    torch.testing.assert_close(quat_to_mat(quat_from_euler(r, p, y))[0], axis(2, y) @ axis(1, p) @ axis(0, r))
    ninety = torch.tensor([math.pi / 2], dtype=F64)
    x = torch.tensor([[1.0, 0.0, 0.0]], dtype=F64)
    # yaw +90: nose points left (+y); pitch +90: nose points down
    torch.testing.assert_close(quat_rotate(quat_from_euler(0 * ninety, 0 * ninety, ninety), x),
                               torch.tensor([[0.0, 1.0, 0.0]], dtype=F64))  # fmt: skip
    torch.testing.assert_close(quat_rotate(quat_from_euler(0 * ninety, ninety, 0 * ninety), x),
                               torch.tensor([[0.0, 0.0, -1.0]], dtype=F64))  # fmt: skip


# ---------------------------------------------------------- independent reference model


def reference_rk4(p, pos, vel, quat, omega, motor, w_cmd, duration, n_steps):
    """RK4 of the continuous equations for constant motor commands, no wind.

    Written from the physics: r x F summed per rotor, total angular momentum including the rotors.
    """
    arm = torch.tensor([[p.arm_x * sx, p.arm_y * sy, 0.0] for sx, sy in zip(MOTOR_SIGN_X, MOTOR_SIGN_Y)], dtype=F64)
    spin = torch.tensor(MOTOR_SPIN, dtype=F64)
    inertia, up = torch.tensor(p.inertia, dtype=F64), torch.tensor([0.0, 0.0, 1.0], dtype=F64)
    lin, quad = torch.tensor(p.drag_linear, dtype=F64), torch.tensor(p.drag_quad, dtype=F64)
    hover_sum = 4 * math.sqrt(p.mass * G / (4 * p.kf))

    def deriv(s):
        x, v, q, om, w = s[:3], s[3:6], s[6:10], s[10:13], s[13:17]
        rot = quat_to_mat(q / q.norm())
        wdot = (w_cmd - w) / p.motor_tau
        thrust = p.kf * w**2
        torque = sum(torch.linalg.cross(arm[i], thrust[i] * up) for i in range(4))
        torque = torque - (spin * p.kappa * thrust).sum() * up  # aerodynamic reaction
        momentum = inertia * om + p.rotor_inertia * (spin * w).sum() * up
        omdot = (torque - p.rotor_inertia * (spin * wdot).sum() * up - torch.linalg.cross(om, momentum)) / inertia
        z_rotor = x[2] + p.rotor_height
        ige = 1 / (1 - (p.rotor_radius / (4 * max(z_rotor, p.rotor_radius / 2))) ** 2)
        ige = 1 + (ige - 1) * max(rot[2, 2], 0.0)
        vb = rot.T @ v
        force = thrust.sum() * ige * up - lin * (w.sum() / hover_sum) * vb - quad * vb.norm() * vb
        qdot = 0.5 * quat_mul(q, torch.cat((torch.zeros(1, dtype=F64), om)))
        return torch.cat((v, rot @ force / p.mass - G * up, qdot, omdot, wdot))

    s, h = torch.cat((pos, vel, quat, omega, motor)), duration / n_steps
    for _ in range(n_steps):
        k1 = deriv(s)
        k2 = deriv(s + h / 2 * k1)
        k3 = deriv(s + h / 2 * k2)
        k4 = deriv(s + h * k3)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s[:3], s[3:6], s[6:10] / s[6:10].norm(), s[10:13], s[13:17]


def tumbling_case(substeps, dtype=F64, z=0.5):
    """Open loop (PID off): a fast tumble with unequal rotor speeds decaying to a common command,
    starting close enough to the ground for ground effect. Returns (sim, reference) after 0.3 s."""
    quat = quat_from_euler(*(torch.tensor([x], dtype=dtype) for x in (0.4, -0.3, 1.0)))
    off = (0.0, 0.0, 0.0)
    sim = make(z=z, quat=quat, vel=(8.0, -3.0, 2.0), omega=(5.0, -4.0, 3.0), substeps=substeps, dtype=dtype,
               kp=off, ki=off, kd=off, **NO_SAG, **NO_LATENCY)  # fmt: skip
    sim.motor = torch.tensor([[1500.0, 1250.0, 1400.0, 1350.0]], dtype=dtype)
    p = sim.params
    start = [x[0].to(F64) for x in (sim.pos, sim.vel, sim.quat, sim.omega, sim.motor)]
    c = 0.4  # collective, thrust linear between idle and maximum
    for _ in range(30):
        sim.step(act(sim, 2 * c - 1))
    w_cmd = math.sqrt(p.w_min**2 + c * (p.w_max**2 - p.w_min**2))
    return sim, reference_rk4(p, *start, w_cmd, 0.3, 1500)


def state_error(sim, ref):
    return [(a[0].to(F64) - b).norm().item() for a, b in zip((sim.pos, sim.vel, sim.quat, sim.omega, sim.motor), ref)]


def test_full_dynamics_match_independent_rk4():
    pos, vel, quat, omega, motor = state_error(*tumbling_case(5))
    # 0.3 s at ~9 m/s and several rad/s; 2 ms substeps should leave well under 1 mm and 0.1 deg
    assert pos < 1e-3 and vel < 5e-3 and quat < 1e-3 and omega < 5e-3
    assert motor < 1e-6  # exponential update is exact


def test_timestep_refinement_is_second_order():
    errors = [state_error(*tumbling_case(n, z=100.0)) for n in (5, 10, 20)]
    for i in range(4):
        e1, e2, e3 = (e[i] for e in errors)
        assert 3.3 < e1 / e2 < 4.9 and 3.3 < e2 / e3 < 4.9, (i, e1, e2, e3)


def test_closed_loop_converges_with_substeps():
    """Including the discrete rate controller, halving the substep must approach a common limit."""
    finals = []
    for n in (5, 10, 20, 40):
        sim = make(substeps=n, gyro_lpf_hz=100.0)
        for i in range(60):
            sim.step(act(sim, -0.2, 0.5 if i < 20 else -0.3, 0.3, 0.2))
        finals.append(sim.pos[0])
    d = [(finals[i] - finals[i + 1]).norm().item() for i in range(3)]
    assert d[0] < 0.06 and d[1] < 0.65 * d[0] and d[2] < 0.65 * d[1], d


# ------------------------------------------------------------------- translation


def test_free_fall():
    sim = make(vel=(1.0, 2.0, 3.0), **NO_ROTORS, **NO_DRAG)
    for _ in range(100):
        sim.step(act(sim, 1.0))
    torch.testing.assert_close(sim.vel[0], torch.tensor([1.0, 2.0, 3.0 - G], dtype=F64))
    torch.testing.assert_close(sim.pos[0], torch.tensor([1.0, 2.0, 100 + 3 - G / 2], dtype=F64))
    _, accel = sim.imu()
    assert accel.abs().max() < 1e-9  # weightless


@pytest.mark.parametrize("randomize", [0.0, 1.0])
def test_hover_action_holds_altitude(randomize):
    sim = make(64, randomize=randomize, **CALM)
    weight = sim.mass[:, 0] * G
    torch.testing.assert_close((sim.kf * sim.motor**2).sum(1), weight)  # motors start at hover speed
    for _ in range(300):
        sim.step(act(sim, sim.hover_action()))
    assert (sim.pos[:, 2] - 100).abs().max() < 0.02
    assert sim.vel.abs().max() < 0.02
    _, accel = sim.imu()
    torch.testing.assert_close(accel[:, 2], torch.full((64,), G, dtype=F64), atol=0.01, rtol=0)


def test_hover_action_value():
    """Nominal hover: thrust fraction from weight, idle thrust and 6:1 full thrust (battery sag off)."""
    sim = make(**NO_SAG)
    p = sim.params
    idle, full = 4 * p.kf * p.w_min**2, 4 * p.kf * p.w_max**2
    expected = 2 * (0.75 * G - idle) / (full - idle) - 1
    assert sim.hover_action().item() == pytest.approx(expected, rel=1e-9)


def sustained_twr(p, mass, kf, resistance, soc):
    """Independent full-throttle equilibrium. P = 4 km w^3 / eff, I = P/V + I0, V = OCV - R I, w = k V."""
    ocv = p.cells * (p.cell_empty + (p.cell_full - p.cell_empty) * soc)

    # nominal reference voltage: w = w_max, nominal pack, V^2 - (OCV - R I0) V + R P = 0
    b = p.cells * p.cell_full - p.battery_r * p.avionics_current
    v_ref = (b + math.sqrt(b * b - 4 * p.battery_r * 4 * p.kappa * p.kf * p.w_max**3 / p.power_eff)) / 2
    lo, hi = torch.zeros_like(ocv), ocv  # bisection on V
    for _ in range(60):
        v = (lo + hi) / 2
        w = p.w_max * v / v_ref
        excess = ocv - resistance * (4 * p.kappa * kf * w**3 / p.power_eff / v + p.avionics_current) - v
        lo, hi = torch.where(excess > 0, v, lo), torch.where(excess > 0, hi, v)
    return 4 * kf * (p.w_max * lo / v_ref) ** 2 / (mass * G), lo


def test_full_throttle_acceleration_matches_thrust_to_weight():
    sim = make(z=1e4, **NO_DRAG)
    for _ in range(50):
        sim.step(act(sim, 1.0))
    v0 = sim.vel[0, 2].item()
    sim.step(act(sim, 1.0))
    twr = (sim.vel[0, 2].item() - v0) / 0.01 / G + 1
    assert twr == pytest.approx(4 * 1.51e-6 * 2703**2 / (0.75 * G), rel=0.015)  # 1.5 %: charge used so far
    assert twr == pytest.approx(6.0, rel=0.02)


def test_randomised_thrust_to_weight_stays_in_band():
    sim = make(4000, z=1e4, randomize=1.0, **NO_DRAG, **CALM)
    for _ in range(50):
        sim.step(act(sim, 1.0))
    v0 = sim.vel[:, 2]
    sim.step(act(sim, 1.0))
    twr = (sim.vel[:, 2] - v0) / 0.01 / G + 1
    expected, volts = sustained_twr(sim.params, sim.mass[:, 0], sim.kf[:, 0], sim.battery_r[:, 0], sim.soc[:, 0])
    torch.testing.assert_close(twr, expected, rtol=2e-3, atol=0)
    torch.testing.assert_close(sim.voltage[:, 0], volts, rtol=1e-3, atol=0)
    assert twr.min() > 4.0 and twr.max() < 8.0


def test_terminal_velocity():
    sim = make(z=1e4)
    for _ in range(1500):
        sim.step(act(sim, -1.0))
    # weight = idle thrust + rotor drag (scaled by idle/hover speed) v + quadratic drag v^2
    w_hover = math.sqrt(0.75 * G / (4 * 1.51e-6))
    b, a = 0.42 * 340 / w_hover, 0.0153
    c = 4 * 1.51e-6 * 340**2 - 0.75 * G
    v = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
    assert -sim.vel[0, 2].item() == pytest.approx(v, rel=1e-3)
    assert 12 < v < 30


def test_top_speed_is_plausible():
    """Full throttle, 75 deg nose down: thrust and drag balance between 80 and 180 km/h."""
    pitch = torch.tensor([math.radians(75)], dtype=F64)
    sim = make(z=1e4, quat=quat_from_euler(0 * pitch, pitch, 0 * pitch), **NO_SAG)
    for _ in range(1500):
        sim.step(act(sim, 1.0))
    assert 22 < sim.vel[0, 0].item() < 50
    # steady state: thrust + drag + weight = 0, recomputed here in the body frame
    vb = quat_rotate_inv(sim.quat, sim.vel)[0]
    speed_ratio = 2703 / math.sqrt(0.75 * G / (4 * 1.51e-6))
    drag = (torch.tensor([0.26, 0.28, 0.42], dtype=F64) * speed_ratio
            + torch.tensor([0.0040, 0.0146, 0.0153], dtype=F64) * vb.norm()) * vb  # fmt: skip
    force = torch.tensor([0.0, 0.0, 4 * 1.51e-6 * 2703**2], dtype=F64) - drag
    total = quat_rotate(sim.quat[0], force) - torch.tensor([0.0, 0.0, 0.75 * G], dtype=F64)
    assert total.norm() < 0.02


def test_wind_carries_a_drag_dominated_body():
    """Drag acts on air-relative velocity: a tumbling-free falling body ends up drifting with the wind."""
    sim = make(z=1e4, **NO_LATENCY)
    sim.wind_steady = torch.tensor([[3.0, -2.0, 0.0]], dtype=F64)
    for _ in range(3000):
        sim.step(act(sim, -1.0))
    torch.testing.assert_close(sim.vel[0, :2], torch.tensor([3.0, -2.0], dtype=F64), atol=0.01, rtol=0)


def test_work_energy_relation():
    """No drag, constant collective, rotating: change of kinetic energy = work of thrust and gravity."""
    sim = make(dt=0.002, substeps=1, vel=(3.0, 0.0, 0.0), **NO_DRAG, **NO_SAG, latency_range=(0.0, 0.0), latency=0.0)
    m, kf = 0.75, 1.51e-6

    def force():
        thrust = kf * (sim.motor**2).sum()
        return thrust * quat_to_mat(sim.quat)[0, :, 2] - torch.tensor([0.0, 0.0, m * G], dtype=F64)

    e0, work, f, v = 0.5 * m * sim.vel.square().sum(), 0.0, force(), sim.vel[0]
    for _ in range(500):
        sim.step(act(sim, 0.0, 0.2, 0.15, 0.1))
        f2, v2 = force(), sim.vel[0]
        work = work + 0.5 * ((f * v).sum() + (f2 * v2).sum()) * 0.002
        f, v = f2, v2
    gained = 0.5 * m * sim.vel.square().sum() - e0
    assert gained > 20  # joules, so the relative check below means something
    assert gained.item() == pytest.approx(work.item(), rel=1e-3)


def test_ground_effect():
    def vertical_specific_force(height_over_radius):
        sim = make(z=height_over_radius * 0.0635 - 0.02, latency=0.0)
        sim.step(act(sim, sim.hover_action()))
        return sim.imu()[1][0, 2].item() / G

    assert vertical_specific_force(1.0) == pytest.approx(16 / 15, rel=2e-3)  # 1/(1-1/16)
    assert vertical_specific_force(2.0) == pytest.approx(64 / 63, rel=1e-3)
    assert vertical_specific_force(20.0) == pytest.approx(1.0, abs=3e-4)
    assert vertical_specific_force(0.0) == pytest.approx(4 / 3, rel=1e-2)  # floor at z = R/2


# ---------------------------------------------------------------------- rotation


def test_torque_free_rotation_conserves_momentum_and_energy():
    sim = make(omega=(6.0, 5.0, -4.0), **NO_ROTORS, **NO_DRAG)
    inertia = torch.tensor(sim.params.inertia, dtype=F64)

    def invariants():
        return quat_rotate(sim.quat, inertia * sim.omega)[0], 0.5 * (inertia * sim.omega**2).sum()

    h0, e0 = invariants()
    start = sim.omega.clone()
    moved = 0.0
    for _ in range(300):
        sim.step(act(sim, 0.0))
        moved = max(moved, (sim.omega - start).norm().item())
    h1, e1 = invariants()
    assert moved > 1.0  # it really precesses
    assert (h1 - h0).norm() / h0.norm() < 5e-4
    assert abs(e1 - e0) / e0 < 2e-4


def test_rotor_spin_up_exchanges_momentum_with_body():
    """Aerodynamics off, rotors spinning at unequal and changing speed: body + rotor momentum is fixed."""
    jr = 2e-5  # exaggerated so the gyroscopic coupling dominates
    sim = make(omega=(4.0, -3.0, 1.0), kf=0.0, rotor_inertia=jr, **NO_DRAG, **NO_SAG)
    sim.motor = torch.tensor([[500.0, 2500.0, 2000.0, 800.0]], dtype=F64)
    inertia, spin = torch.tensor(sim.params.inertia, dtype=F64), torch.tensor(MOTOR_SPIN, dtype=F64)

    def momentum():
        h = inertia * sim.omega[0]
        h[2] += jr * (spin * sim.motor[0]).sum()
        return quat_rotate(sim.quat[0], h)

    h0, wz0 = momentum(), sim.omega[0, 2].item()
    for _ in range(50):
        sim.step(act(sim, 0.5))
    assert abs(sim.omega[0, 2].item() - wz0) > 1.0
    assert (momentum() - h0).norm() / h0.norm() < 1e-3


def test_allocation_matrix_and_inverse():
    sim = make()
    torch.testing.assert_close(sim.alloc @ sim.alloc_inv, torch.eye(4, dtype=F64))
    up = torch.tensor([0.0, 0.0, 1.0], dtype=F64)
    for i in range(4):
        r = torch.tensor([0.0783 * MOTOR_SIGN_X[i], 0.1161 * MOTOR_SIGN_Y[i], 0.0], dtype=F64)
        expected = torch.linalg.cross(r, up) - MOTOR_SPIN[i] * (2.37e-8 / 1.51e-6) * up
        torch.testing.assert_close(sim.alloc[i, 1:], expected)
    # diagonal motors spin alike, neighbours opposite
    assert all(s == -x * y for s, x, y in zip(MOTOR_SPIN, MOTOR_SIGN_X, MOTOR_SIGN_Y))


@pytest.mark.parametrize("axis,t90_max", [(0, 0.10), (1, 0.10), (2, 0.25)])
@pytest.mark.parametrize("amp", [0.25, 1.0, -1.0])
def test_rate_step_response(axis, t90_max, amp):
    """Includes the 20 ms transport delay. Small roll/pitch steps should look like the designed
    second-order loop (45 rad/s), large ones are limited by motor authority."""
    sim = make()
    target = amp * (12.0, 12.0, 6.0)[axis]
    cmd = [0.0, 0.0, 0.0]
    cmd[axis] = amp
    trace = []
    for _ in range(60):
        sim.step(act(sim, sim.hover_action(), *cmd))
        trace.append(sim.omega[0] / target)
    trace = torch.stack(trace)
    on, off = trace[:, axis], trace[:, [i for i in range(3) if i != axis]]
    assert on[:1].abs() < 1e-9  # nothing before the latency has passed
    t90 = 0.01 * (1 + int((on > 0.9).nonzero()[0]))
    assert 0.03 < t90 < t90_max
    assert on.max() < 1.08
    assert (on[-10:] - 1).abs().max() < 0.03
    assert off.abs().max() < 0.03  # little cross-coupling


@pytest.mark.parametrize("thrust", [-1.0, 1.0])
def test_mixer_keeps_attitude_authority_at_throttle_limits(thrust):
    sim = make(z=1e3)
    for _ in range(30):
        sim.step(act(sim, thrust))
    for _ in range(15):
        sim.step(act(sim, thrust, roll=1.0))
    assert sim.omega[0, 0] > 10.0


# ------------------------------------------------------------ motors, battery, latency


def test_motor_first_order_lag():
    sim = make(5, dt=0.002, substeps=1, randomize=torch.linspace(0, 1, 5, dtype=F64), **NO_SAG, **CALM,
               soc_range=(1.0, 1.0), battery_r_range=(0.0, 0.0), latency=0.0, latency_range=(0.0, 0.0))  # fmt: skip
    w0 = sim.motor.clone()
    tau = -0.002 / torch.log(sim.decay)
    assert tau[0].item() == pytest.approx(0.030)
    assert tau.min() >= 0.025 and tau.max() <= 0.039
    for i in range(1, 60):
        sim.step(act(sim, 1.0))
        expected = 2703 + (w0 - 2703) * torch.exp(-0.002 * i / tau)
        torch.testing.assert_close(sim.motor, expected, rtol=1e-6, atol=0)


def test_motor_speed_limits():
    sim = make(**NO_SAG, z=1e4)
    for _ in range(100):
        sim.step(act(sim, -1.0))
    torch.testing.assert_close(sim.motor, torch.full((1, 4), 340.0, dtype=F64), rtol=1e-6, atol=0)
    for _ in range(100):
        sim.step(act(sim, 5.0))  # out-of-range action is clipped
    torch.testing.assert_close(sim.motor, torch.full((1, 4), 2703.0, dtype=F64), rtol=1e-6, atol=0)


def test_battery_sag():
    sim = make(z=1e5)
    v_hover = sim.voltage.item()
    drained, used = 0.0, []
    for i in range(1000):
        sim.step(act(sim, 1.0))
        soc = sim.soc.item()
        ocv = 6 * (3.5 + 0.7 * soc)
        drained += (ocv - sim.voltage.item()) / 0.030 * 0.01  # ohm's law current, integrated
        used.append((sim.voltage.item(), sim.motor.mean().item()))
    _, v_early = sustained_twr(sim.params, 0.75, 1.51e-6, 0.030, torch.tensor(1.0, dtype=F64))
    assert 24.0 < v_hover < 25.2
    assert used[30][0] == pytest.approx(v_early.item(), rel=5e-3)  # sag with current
    assert 1 - sim.soc.item() == pytest.approx(drained / 3960, rel=1e-9)  # coulomb counting
    assert 0.2 < 1 - sim.soc.item() < 0.4  # ~110 A for 10 s is ~1100 C
    # sag with charge: rotor speed follows voltage down
    assert used[-1][0] < used[30][0] - 0.5
    assert used[-1][1] / used[30][1] == pytest.approx(used[-1][0] / used[30][0], rel=2e-3)


@pytest.mark.parametrize("latency_ms", [0, 4, 10, 14, 20, 26, 30])
def test_latency_is_the_configured_number_of_ms(latency_ms):
    """Two identical sims, one gets a throttle step at t=0. With 2 ms substeps the paths must be
    identical up to exactly the latency and differ one substep later."""
    a, b = (make(latency=latency_ms / 1000) for _ in range(2))
    hover = act(a, a.hover_action())
    diff = []
    for _ in range(6):
        a.step(hover)
        b.step(act(b, 1.0))
        diff.append((a.last_path - b.last_path)[0, 1:, 2].abs())
    first = int((torch.cat(diff) > 0).nonzero()[0])  # index of the first substep with the new command
    assert first * 2 == latency_ms


def test_randomised_latency_distribution():
    sim = make(5000, randomize=1.0)
    ms = sim.latency * 1000
    assert ms.min() >= 10 - 1e-6 and ms.max() <= 30 + 1e-6
    assert ms.mean().item() == pytest.approx(20, abs=0.4)
    assert ms.unique().numel() == 11


WALK = dict(latency_walk=0.004, latency_jitter=0.002)


def test_latency_walk_is_off_by_default_and_inert_at_level_zero():
    p = QuadParams()
    assert p.latency_walk == 0 and p.latency_jitter == 0 and not p.tw_range
    gen = torch.Generator().manual_seed(4)
    sims = [make(16, randomize=0.0, dtype=torch.float32, seed=2, **kw) for kw in ({}, dict(WALK, tw_range=(3.0, 10.0)))]
    for _ in range(100):
        u = torch.rand(16, 4, generator=gen) * 2 - 1
        for s in sims:
            s.step(u)
    for k in ("pos", "vel", "quat", "omega", "motor", "voltage", "cmd"):
        assert torch.equal(getattr(sims[0], k), getattr(sims[1], k)), k


def test_dynamic_latency_path_matches_fixed_latency_when_it_does_not_move():
    """The per-step rebuild of the delay weights must reproduce the reset-time weights exactly."""
    gen = torch.Generator().manual_seed(5)
    sims = [make(64, randomize=1.0, dtype=torch.float32, seed=7, **kw) for kw in ({}, dict(latency_walk=1e-9))]
    assert torch.equal(sims[0].latency, sims[1].latency)
    for _ in range(80):
        u = torch.rand(64, 4, generator=gen) * 2 - 1
        for s in sims:
            s.step(u)
        assert torch.equal(sims[0]._delay_w, sims[1]._delay_w)
    assert torch.equal(sims[0].pos, sims[1].pos)


def test_latency_walk_bounds_mean_and_movement():
    sim = make(4000, randomize=1.0, dtype=torch.float32, **WALK)
    trace = []
    for _ in range(400):
        sim.step(act(sim, sim.hover_action()))
        trace.append(sim.latency_now[:, 0] * 1000)
    ms = torch.stack(trace)                                    # (T, N)
    assert ms.min() >= 10 - 1e-4 and ms.max() <= 30 + 1e-4
    assert ms.mean().item() == pytest.approx(20, abs=0.3)       # symmetric draw and bounds about 20 ms
    within = ms.std(0)                                          # it really moves during a flight ...
    assert within.median() > 1.5 and within.median() < 6
    step = (ms[1:] - ms[:-1]).std().item()                    # ... by sqrt(2 jitter^2 + walk kick^2) = 2.9 ms per step
    assert 2.3 < step < 3.3
    half = make(4000, randomize=0.5, dtype=torch.float32, **WALK)
    for _ in range(50):
        half.step(act(half, half.hover_action()))
    assert half.latency_now.min() >= 0.015 - 1e-7 and half.latency_now.max() <= 0.025 + 1e-7


def test_varying_latency_applies_commands_in_order():
    """Each command carries its step number. Independent reference: at substep k of step t the command due is the newest one
    issued at least the latency earlier, and a command older than the one already applied is never used again."""
    n, s = 512, 5
    sim = make(n, randomize=1.0, dtype=torch.float32, seed=11, latency_walk=0.006, latency_jitter=0.004, latency_tau=0.1)
    applied, lat = [], []
    for t in range(300):
        a = act(sim, 0.0, (t + 1) / 1000)
        sim.step(a)
        applied.append(torch.round(sim.cmd[:, :, 1] * 1000).long() - 1)       # issue step of the command in force, -1 = initial
        lat.append(torch.round(sim.latency_now[:, 0] / 0.002).long())          # whole substeps
    applied, lat = torch.stack(applied), torch.stack(lat)                      # (T, N, s), (T, N)
    seen = torch.full((n,), -1, dtype=torch.long)
    expected = torch.empty_like(applied)
    for t in range(300):
        for k in range(s):
            due = torch.div(t * s + k - lat[t], s, rounding_mode="floor")
            seen = torch.maximum(seen, due.clamp(min=-1))
            expected[t, :, k] = seen
    assert torch.equal(applied, expected)
    flat = applied.permute(1, 0, 2).reshape(n, -1)
    assert (flat[:, 1:] >= flat[:, :-1]).all()
    skips = (flat[:, 1:] - flat[:, :-1]).max()
    assert skips >= 2                                          # latency drops do skip commands
    holds = (lat[1:] > lat[:-1]).sum()
    assert holds > 0


def test_wide_thrust_to_weight():
    p = QuadParams(tw_range=(3.0, 10.0))
    sim = make(4000, z=1e4, randomize=1.0, tw_range=(3.0, 10.0), soc_range=(1.0, 1.0), **NO_DRAG, **CALM)
    for _ in range(50):
        sim.step(act(sim, 1.0))
    v0 = sim.vel[:, 2]
    sim.step(act(sim, 1.0))
    twr = (sim.vel[:, 2] - v0) / 0.01 / G + 1
    expected, _ = sustained_twr(p, sim.mass[:, 0], sim.kf[:, 0], sim.battery_r[:, 0], sim.soc[:, 0])
    torch.testing.assert_close(twr, expected, rtol=3e-3, atol=0)
    fresh = 4 * sim.kf[:, 0] * p.w_max**2 / (sim.mass[:, 0] * G)               # full throttle on a fresh nominal pack
    assert fresh.min() >= 3.0 - 1e-3 and fresh.max() <= 10.0 + 1e-3
    assert fresh.min() < 3.1 and fresh.max() > 9.7
    assert (fresh < 6.0).float().mean().item() == pytest.approx(math.log(2) / math.log(10 / 3), abs=0.03)   # log-uniform
    # battery resistance scales with the airframe's power, so sag changes T/W only as much as on the nominal quad
    # (randomised resistance 27-40 mOhm around 30, and 1.5 % of the charge used)
    assert (twr / fresh).min() > 0.85 and (twr / fresh).max() < 1.06


@pytest.mark.parametrize("tw", [3.0, 10.0])
def test_rate_loop_is_retuned_for_the_airframe(tw):
    """A 3:1 and a 10:1 quad follow the same roll-rate step as the nominal one, as a tuned flight controller would."""
    fixed = dict(rand_mass=0.0, rand_inertia=0.0, rand_inertia_axis=0.0, rand_drag=0.0, rand_gain=0.0,
                 motor_tau_range=(0.03, 0.03), battery_r_range=(0.03, 0.03), soc_range=(1.0, 1.0), latency_range=(0.02, 0.02))
    traces = []
    for kw in (dict(), dict(tw_range=(tw, tw))):
        sim = make(randomize=1.0, **CALM, **fixed, **kw)
        tr = []
        for _ in range(15):
            sim.step(act(sim, sim.hover_action(), 0.25))
            tr.append(sim.omega[0, 0] / 3.0)
        traces.append(torch.stack(tr))
    assert (traces[0] - traces[1]).abs().max() < 0.1


# ------------------------------------------------------- reset, randomisation, sensors


def test_zero_randomisation_is_exactly_nominal():
    sim = make(8, randomize=0.0, dtype=torch.float32)
    p = sim.params
    for got, want in ((sim.kf, p.kf), (sim.battery_r, p.battery_r), (sim.soc, 1.0), (sim.level, 0.0)):
        assert (got == torch.tensor(want, dtype=torch.float32)).all()
    assert (sim.inertia == torch.tensor(p.inertia)).all()
    assert (sim.inv_mass == 1 / torch.tensor(p.mass)).all()
    torch.testing.assert_close(sim.latency, torch.full((8, 1), p.latency))
    for _ in range(50):
        sim.step(act(sim, 0.1, 0.2, -0.1, 0.3))
    assert (sim.wind == 0).all()
    gyro, accel = sim.imu()
    assert (gyro == sim.omega).all() and (accel == sim._force).all()
    assert all((v == v[:1]).all() for v in snapshot(sim).values())  # every env identical


def test_randomisation_scales_per_env():
    level = torch.cat((torch.zeros(2000), torch.full((2000,), 0.5), torch.ones(2000))).to(F64)
    sim = make(6000, randomize=level)
    for block, width in ((slice(0, 2000), 0.0), (slice(2000, 4000), 0.5), (slice(4000, 6000), 1.0)):
        dm = (sim.mass[block] / 0.75 - 1).abs().max().item()
        assert dm <= 0.10 * width + 1e-9 and dm >= 0.098 * width
        assert sim.wind_steady[block].norm(dim=1).max().item() <= 4.0 * width + 1e-9
    j = sim.inertia
    assert (j[:, 2] < j[:, 0] + j[:, 1]).all()  # physically realisable


def test_masked_reset_isolation():
    n = 32
    gen = torch.Generator().manual_seed(1)
    a, b = (make(n, randomize=1.0, dtype=torch.float32, seed=5) for _ in range(2))
    for _ in range(20):
        u = torch.rand(n, 4, generator=gen) * 2 - 1
        a.step(u), b.step(u)
    mask = torch.arange(n) % 3 == 0
    before = snapshot(a)
    new = torch.randn(n, 3, generator=gen)
    q = quat_normalize(torch.randn(n, 4, generator=gen))
    a.reset(mask, new, new * 2, q, new * 3, randomize=1.0)
    after = snapshot(a)
    assert set(before) >= {"pos", "motor", "soc", "voltage", "_hist", "_ctrl", "_par", "last_path", "_delay_w"}
    for k in before:
        assert torch.equal(before[k][~mask], after[k][~mask]), k
    assert torch.equal(a.pos[mask], new[mask]) and torch.equal(a.omega[mask], (new * 3)[mask])
    # and their future, noise included, is unaffected by the reset of the others
    for _ in range(20):
        u = torch.rand(n, 4, generator=gen) * 2 - 1
        a.step(u), b.step(u)
    sa, sb = snapshot(a), snapshot(b)
    for k in sa:
        assert torch.equal(sa[k][~mask], sb[k][~mask]), k


def test_reset_erases_all_history():
    """After a reset the state depends only on the reset arguments, never on what happened before."""
    n = 16
    sims = [make(n, randomize=0.0, seed=3) for _ in range(2)]
    for _ in range(25):  # only the first one gets a wild past
        sims[0].step(torch.rand(n, 4, dtype=F64) * 2 - 1)
        sims[0].push(all_true(sims[0]), torch.ones(n, 3, dtype=F64), torch.ones(n, 3, dtype=F64))
    pos = torch.rand(n, 3, dtype=F64) + 5
    quat = torch.tensor([[1.0, 0, 0, 0]], dtype=F64).expand(n, 4)
    for s in sims:
        s.reset(all_true(s), pos, 0 * pos, quat, randomize=0.0)
    one, two = map(snapshot, sims)
    for k in one:
        assert torch.equal(one[k], two[k]), k
    for s in sims:
        s.step(act(s, 0.3, 0.1, 0.2, 0.3))
    assert torch.equal(sims[0].pos, sims[1].pos) and torch.equal(sims[0].omega, sims[1].omega)


def test_wind_statistics():
    sim = make(4000, randomize=1.0, dtype=torch.float32)
    steady = sim.wind_steady.clone()
    g0 = (sim.wind - steady).clone()
    for _ in range(100):
        sim.step(act(sim, 0.0))
    g1 = sim.wind - steady
    for g in (g0, g1):  # stationary from the start
        torch.testing.assert_close(g.std(0), torch.tensor([1.2, 1.2, 0.5]), rtol=0.05, atol=0)
    corr = (g0 * g1).mean(0) / (g0.std(0) * g1.std(0))
    torch.testing.assert_close(corr, torch.full((3,), math.exp(-1)), atol=0.06, rtol=0)  # 1 s at tau = 1 s


def test_imu_noise_and_bias_walk():
    sim = make(4000, randomize=1.0, gyro_bias_rw=0.05)
    err = []
    for _ in range(100):
        sim.step(act(sim, sim.hover_action()))
        gyro, accel = sim.imu()
        assert torch.equal(gyro, sim.imu()[0])
        err.append(torch.stack((gyro - sim.omega, accel - sim._force)))
    err = torch.stack(err)
    white = (err[1:] - err[:-1]).std(dim=(0, 2)) / math.sqrt(2)
    torch.testing.assert_close(white[0], torch.full((3,), 0.05, dtype=F64), rtol=0.03, atol=0)
    torch.testing.assert_close(white[1], torch.full((3,), 0.5, dtype=F64), rtol=0.03, atol=0)
    # bias variance grows as b0^2 + rw^2 t, plus the white part
    expected = math.sqrt(0.02**2 + 0.05**2 * 1.0 + 0.05**2)
    torch.testing.assert_close(err[-1, 0].std(0), torch.full((3,), expected, dtype=F64), rtol=0.06, atol=0)


def test_push_and_last_path():
    sim = make(4)
    mask = torch.tensor([True, False, True, False])
    dv, dw = torch.tensor([[1.0, 2.0, 3.0]], dtype=F64).expand(4, 3), torch.full((4, 3), 0.5, dtype=F64)
    sim.push(mask, dv, dw)
    torch.testing.assert_close(sim.vel, dv * mask[:, None])
    torch.testing.assert_close(sim.omega, dw * mask[:, None])
    start = sim.pos
    sim.step(act(sim, 0.0))
    assert sim.last_path.shape == (4, 6, 3)
    assert torch.equal(sim.last_path[:, 0], start) and torch.equal(sim.last_path[:, -1], sim.pos)
    torch.testing.assert_close(sim.last_path[0, 1] - start[0], dv[0] * 0.002, atol=1e-4, rtol=0)


def test_long_random_flight_stays_finite_and_unit():
    n = 256
    sim = make(n, randomize=1.0, dtype=torch.float32)
    gen = torch.Generator().manual_seed(0)
    for i in range(2000):
        sim.step(torch.rand(n, 4, generator=gen) * 2 - 1)
        if i % 100 == 0:
            assert (sim.quat.norm(dim=1) - 1).abs().max() < 1e-5
    assert (sim.quat.norm(dim=1) - 1).abs().max() < 1e-5
    for k, v in snapshot(sim).items():
        assert torch.isfinite(v).all(), k
    assert sim.omega.abs().max() < 40 and sim.vel.norm(dim=1).max() < 80


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_matches_cpu():
    sims = [make(8, device=d, dtype=torch.float32) for d in ("cpu", "mps")]
    for i in range(100):
        for s in sims:
            s.step(act(s, 0.2 * math.sin(0.1 * i), 0.3, -0.2 * math.cos(0.05 * i), 0.1))
    torch.testing.assert_close(sims[0].pos, sims[1].pos.cpu(), atol=2e-3, rtol=0)
    torch.testing.assert_close(sims[0].quat, sims[1].quat.cpu(), atol=1e-3, rtol=0)
    sim = make(512, device="mps", dtype=torch.float32, randomize=1.0)
    for _ in range(20):
        sim.step(torch.rand(512, 4, device="mps") * 2 - 1)
    assert torch.isfinite(sim.pos).all() and torch.isfinite(sim.voltage).all()


def test_params_from_overrides():
    from dronerl.physics import params_from
    p = params_from(["latency_walk=0.004", "tw_range=3,10", "cells=4"])
    assert p.latency_walk == 0.004 and p.tw_range == (3.0, 10.0) and p.cells == 4 and isinstance(p.cells, int)
    assert params_from([]) == QuadParams()
    with pytest.raises(AttributeError):
        params_from(["no_such_field=1"])
