"""Vectorised 5-inch FPV quadcopter simulator (pure PyTorch, no GPU syncs in reset/step).

Action (N,4) in [-1,1] = [thrust, roll rate, pitch rate, yaw rate], body FLU axes:
  * thrust: collective c=(a+1)/2 is the fraction of the rotor-speed-squared range, i.e. commanded
    thrust is LINEAR in a. -1 = all motors at idle speed, +1 = the most the battery can give right now.
    The top end is not voltage compensated, so a sagging pack weakens the same stick position.
  * rates: a * max_rate. Right-handed about x forward, y left, z up: + roll = right side down,
    + pitch = nose DOWN, + yaw = turn left.

Signal path:  action -> delay buffer -> rate PID (every substep) -> mixer -> motor lag -> forces.

Integrator. Each substep is one explicit-midpoint step: exact exponential motor update sampled at the
half step, midpoint rule for omega, exponential-map quaternion update from the midpoint omega, and forces
evaluated at the half-step attitude and velocity (half-step velocity predicted with the previous
acceleration). Errors against a 0.2 ms RK4 reference after a 0.3 s tumble at ~9 m/s, 2 ms substeps:
    semi-implicit Euler  3.3 mm   36 mm/s    47 mrad/s    1 force evaluation per substep
    this scheme          0.02 mm  0.16 mm/s  0.22 mrad/s  1 force evaluation per substep
    RK4                  ~1e-5 mm                         4 evaluations, 3.5x the dynamics time on MPS
So the midpoint scheme is ~200x more accurate than semi-implicit Euler for a few extra ops, and its error
is already far below the modelling error, which makes RK4's cost pointless.

There is no ground contact: the ground only appears through ground effect, crashes are course.py's job.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor

__all__ = ["QuadParams", "QuadSim", "params_from"]


@dataclass
class QuadParams:
    """Nominal scalars, plus half-widths (or ranges) of the domain randomisation at randomize=1."""

    # Sources: [Sun] Sun et al. 2022, arXiv 2109.01365, Table I, 5-inch quad. [MonoRace] arXiv 2601.15222.
    # --- airframe ---
    mass: float = 0.75  # kg [Sun]
    gravity: float = 9.81
    arm_x: float = 0.0783  # m [Sun]: l cos(beta), l = 0.14 m, beta = 56 deg (their eq. 5, pitch row)
    arm_y: float = 0.1161  # m [Sun]: l sin(beta) (roll row)
    inertia: tuple = (2.5e-3, 2.1e-3, 4.3e-3)  # kg m^2 [Sun]
    # --- rotors ---
    kf: float = 1.51e-6  # N/(rad/s)^2 [Sun]
    kappa: float = 2.37e-8 / 1.51e-6  # m; km/kf with km = 2.37e-8 N m/(rad/s)^2 [Sun]
    w_min: float = 340.0  # rad/s; identified minimum 342 [MonoRace]
    # rad/s; design choice: 4 kf w^2 / (m g) = 6.0 on a fresh pack under its own full-throttle sag. The
    # unsagged limit is w_max*OCV/v_ref = 3120, matching the 3100-3295 maxima reported for other 5" quads
    # (MonoRace; One Net, arXiv 2504.21586). [Sun] lists 8.5 N per rotor, i.e. 4.6:1.
    w_max: float = 2703.0
    motor_tau: float = 0.030  # s; literature 25 [MonoRace], 33 [NeuroBEM], 39 ms [Agilicious]
    motor_tau_range: tuple = (0.025, 0.039)  # s; uniform at randomize=1
    rotor_inertia: float = 1.4e-6  # kg m^2; INFERRED from MonoRace's yaw term, no direct measurement found
    rotor_radius: float = 0.0635  # m; 5 inch diameter
    rotor_height: float = 0.02  # m; assumption, rotor plane above the body origin (ground effect only)
    # --- aerodynamics ---
    # kg/s [Sun], taken as the value at hover. Scaled by summed rotor speed / hover value, because blade
    # drag and inflow thrust loss (the z term) are proportional to rotor speed (same form as MonoRace).
    drag_linear: tuple = (0.26, 0.28, 0.42)
    # kg/m, F = -c |v| v. x,y: 0.0041 and 0.0151 1/m times 0.966 kg [MonoRace]. z: assumption,
    # 0.5 * 1.225 * Cd*A with Cd*A = 0.025 m^2 for the top view.
    drag_quad: tuple = (0.0040, 0.0146, 0.0153)
    ground_effect: float = 1.0  # 1 = Cheeseman-Bennett, 0 = off
    # --- battery: 6S LiPo; all values are assumptions, no 6S race-pack measurement was found ---
    cells: int = 6
    cell_full: float = 4.20  # V open circuit at 100 %
    cell_empty: float = 3.50  # V at 0 %; linear in between (final knee below ~10 % not modelled)
    battery_r: float = 0.030  # ohm; 6 x 4.5 mohm (lower bound per cell, arXiv 2109.04741) + 3 mohm leads
    battery_r_range: tuple = (0.027, 0.040)  # ohm; uniform at randomize=1
    battery_c: float = 3960.0  # coulomb; 1100 mAh
    power_eff: float = 0.75  # motor * ESC efficiency
    avionics_current: float = 0.8  # A; flight controller, camera, video transmitter
    # --- rate controller ---
    max_rate: tuple = (12.0, 12.0, 6.0)  # rad/s; ~690 and 340 deg/s
    # Gains in physical units at nominal parameters: kp [1/s] angular acceleration per rate error,
    # ki [1/s^2], kd [-]. With motor lag tau: wn = sqrt(kp/tau), zeta = (1+kd)/(2 sqrt(kp tau)).
    # roll/pitch: wn = 45 rad/s, zeta = 0.75. Yaw has little authority, so a slower loop and no D.
    kp: tuple = (60.0, 60.0, 22.0)
    ki: tuple = (150.0, 150.0, 40.0)
    kd: tuple = (1.0, 1.0, 0.0)
    i_relax: float = 2.0  # rad/s; integration fades to zero at this error (cf. Betaflight iterm_relax)
    i_limit: float = 0.10  # integrator clamp, motor fraction
    pid_limit: tuple = (0.5, 0.5, 0.20)  # motor-fraction clamp per axis; yaw small so it cannot eat the mix
    gyro_lpf_hz: float = 100.0  # first-order gyro filter
    dterm_lpf_hz: float = 80.0  # extra first-order filter on D
    # --- latency ---
    # Pure transport delay. The published ~40 ms command-to-force figure may already contain motor lag.
    latency: float = 0.020
    latency_range: tuple = (0.010, 0.030)  # s; uniform at randomize=1
    # Latency that changes during the flight (off when both are 0, the default). Each control step the latency follows a
    # mean-reverting walk around the episode's draw, plus white jitter, kept inside latency_range. Both scale with randomize.
    # Commands stay in order: a drop skips ahead to the newest command that is due, a rise holds the current one.
    latency_walk: float = 0.0  # s; stationary standard deviation of the walk (e.g. 0.004)
    latency_tau: float = 0.5  # s; its correlation time
    latency_jitter: float = 0.0  # s; standard deviation of the per-step jitter on top (e.g. 0.002)
    # --- IMU (all scale with randomize) ---
    gyro_noise: float = 0.05  # rad/s rms per 2 ms sample; frame vibration dominates sensor noise
    accel_noise: float = 0.5  # m/s^2 rms, vibration
    gyro_bias: float = 0.02  # rad/s, initial 1 sigma (~1 deg/s)
    accel_bias: float = 0.15  # m/s^2, initial 1 sigma
    gyro_bias_rw: float = 0.002  # rad/s/sqrt(s)
    accel_bias_rw: float = 0.02  # m/s^2/sqrt(s)
    # --- wind (scales with randomize) ---
    wind_max: float = 4.0  # m/s; steady horizontal wind, uniform speed and heading
    gust_std: tuple = (1.2, 1.2, 0.5)  # m/s; OU stationary std
    gust_tau: float = 1.0  # s; OU correlation time
    # --- randomisation half-widths (fractions) at randomize=1 ---
    rand_mass: float = 0.10  # battery size, camera, payload
    rand_inertia: float = 0.15  # common scale
    rand_inertia_axis: float = 0.03  # per axis on top; small enough to keep Jz < Jx + Jy
    rand_kf: float = 0.12  # prop type, wear, air density
    rand_drag: float = 0.30
    rand_gain: float = 0.10
    soc_range: tuple = (0.75, 1.0)  # initial state of charge; nominal is 1.0
    # Wide thrust-to-weight randomisation (off when empty, the default). At randomize=1 the fresh-pack full-throttle T/W is
    # log-uniform over this range, at 0 it is the nominal 6.0. Replaces rand_kf; kf follows the drawn mass so T/W is exact.
    # A stronger airframe gets a matching tune and pack: rate gains and battery resistance scale with 1/kf, so the rate loop
    # and the relative sag stay those of the nominal quad. Not given to the policy.
    tw_range: tuple = ()  # e.g. (3.0, 10.0)

    @property
    def v_ref(self) -> float:
        """Voltage of a fresh nominal pack at sustained full throttle, where rotor speed tops out at w_max."""
        ocv = self.cells * self.cell_full - self.battery_r * self.avionics_current
        power = 4 * self.kappa * self.kf * self.w_max**3 / self.power_eff
        return 0.5 * (ocv + math.sqrt(ocv * ocv - 4 * self.battery_r * power))


def params_from(overrides=(), base: QuadParams | None = None) -> QuadParams:
    """QuadParams with "name=value" overrides; tuples as comma lists, e.g. ["latency_walk=0.004", "tw_range=3,10"]."""
    p = QuadParams() if base is None else base
    kw = {}
    for kv in overrides:
        k, v = kv.split("=")
        old = getattr(p, k)  # AttributeError for an unknown field
        kw[k] = tuple(float(x) for x in v.split(",") if x) if isinstance(old, tuple) else type(old)(float(v))
    return replace(p, **kw)


# Motor order follows Betaflight: rear-right, front-right, rear-left, front-left. "Props in" spin
# directions, +1 = counter-clockwise seen from above (angular momentum along +z).
MOTOR_SIGN_X = (-1.0, 1.0, -1.0, 1.0)
MOTOR_SIGN_Y = (-1.0, -1.0, 1.0, 1.0)
MOTOR_SPIN = (-1.0, 1.0, 1.0, -1.0)


def _quat_derivative_table() -> list:
    """C (12,4) such that q*(0,v) = flatten(outer(q, v)) @ C."""
    c = [[0.0] * 4 for _ in range(12)]
    # (q index, v index, output index, sign)
    for q, v, out, s in (
        (1, 0, 0, -1), (2, 1, 0, -1), (3, 2, 0, -1),
        (0, 0, 1, 1), (2, 2, 1, 1), (3, 1, 1, -1),
        (0, 1, 2, 1), (3, 0, 2, 1), (1, 2, 2, -1),
        (0, 2, 3, 1), (1, 1, 3, 1), (2, 0, 3, -1),
    ):  # fmt: skip
        c[q * 3 + v][out] = float(s)
    return c


def _quat_mat_table() -> list:
    """C (16,9) such that flatten(R(q)) = flatten(outer(q, q)) @ C (homogeneous, so scales as |q|^2)."""
    c = [[0.0] * 9 for _ in range(16)]
    w, x, y, z = range(4)
    for out, signs in ((0, (1, 1, -1, -1)), (4, (1, -1, 1, -1)), (8, (1, -1, -1, 1))):
        for i, s in enumerate(signs):
            c[i * 4 + i][out] = float(s)
    for out, a, b, s in (
        (1, x, y, 1), (1, w, z, -1), (2, x, z, 1), (2, w, y, 1),
        (3, x, y, 1), (3, w, z, 1), (5, y, z, 1), (5, w, x, -1),
        (6, x, z, 1), (6, w, y, -1), (7, y, z, 1), (7, w, x, 1),
    ):  # fmt: skip
        c[a * 4 + b][out] = 2.0 * s
    return c


class QuadSim:
    """N independent quadcopters. State tensors are replaced, never modified in place, so references
    taken before step()/reset() stay valid snapshots."""

    # Layout of the per-env parameter block: name -> width
    _LAYOUT = (
        ("inv_mass", 1), ("inertia", 3), ("inv_inertia", 3), ("kf", 1), ("decay_half", 1), ("decay", 1),
        ("drag_rotor", 3), ("drag_body", 3), ("kp", 3), ("ki", 3), ("kd", 3), ("battery_r", 1),
        ("wind_steady", 3), ("level", 1), ("latency", 1), ("w_hover", 1),
    )  # fmt: skip

    def __init__(self, num_envs, device, params: QuadParams | None = None, dt=0.01, substeps=5, seed=0,
                 dtype=torch.float32):  # fmt: skip
        self.num_envs, self.device, self.dtype = num_envs, torch.device(device), dtype
        self.params = p = QuadParams() if params is None else params
        self.dt, self.substeps, self.h = dt, substeps, dt / substeps
        # Separate streams: resets must not change the noise the other envs see later.
        self._gen_reset = torch.Generator(device=self.device).manual_seed(seed)
        self._gen_step = torch.Generator(device=self.device).manual_seed(seed + 1_000_003)
        h = self.h

        def t(x):
            return torch.tensor(x, device=self.device, dtype=dtype)

        # Wrench = per-motor thrust @ alloc: [Fz, tau_x, tau_y, tau_z] with tau = r x F and the
        # aerodynamic reaction torque opposing the spin.
        self.alloc = t([[1.0, p.arm_y * sy, -p.arm_x * sx, -p.kappa * s]
                        for sx, sy, s in zip(MOTOR_SIGN_X, MOTOR_SIGN_Y, MOTOR_SPIN)])  # fmt: skip
        # The columns of alloc are orthogonal for a symmetric X, so the inverse is the scaled transpose.
        self.alloc_inv = t([[0.25, 0.25 * sy / p.arm_y, -0.25 * sx / p.arm_x, -0.25 * s / p.kappa]
                            for sx, sy, s in zip(MOTOR_SIGN_X, MOTOR_SIGN_Y, MOTOR_SPIN)]).T  # fmt: skip
        # PID output is in motor-fraction units per axis; the mixer then only needs signs.
        self._mix = t([[sy, -sx, -s] for sx, sy, s in zip(MOTOR_SIGN_X, MOTOR_SIGN_Y, MOTOR_SPIN)]).T
        fmax = p.kf * p.w_max**2  # nominal max thrust per motor, the flight controller's idea of scale
        arms = (p.arm_y, p.arm_x, p.kappa)
        unit = [j / (4 * a * fmax) if fmax > 0 else 0.0 for j, a in zip(p.inertia, arms)]
        self._gain_nom = t([[g * u for g, u in zip(k, unit)] for k in (p.kp, p.ki, p.kd)])  # (3,3)
        self._spin_and_sum = t([[s, 1.0] for s in MOTOR_SPIN])
        self._pid_hi, self._pid_lo = t(p.pid_limit), -t(p.pid_limit)
        self._max_rate = t([1.0, *p.max_rate])
        self._inertia_nom = t(p.inertia)
        w_hover = math.sqrt(p.mass * p.gravity / (4 * p.kf)) if p.kf > 0 else p.w_max
        w_hover = max(min(w_hover, p.w_max), p.w_min, 1.0)
        self._rotor_nom = t(p.drag_linear) / (4 * w_hover)  # per rad/s of summed rotor speed
        self._body_nom = t(p.drag_quad)
        self._ez = t([0.0, 0.0, 1.0])
        self._g = t([0.0, 0.0, -p.gravity])
        self._dq_table, self._mat_table = t(_quat_derivative_table()), t(_quat_mat_table())
        self._a_gyro = 1 - math.exp(-2 * math.pi * p.gyro_lpf_hz * h)
        self._a_dterm = 1 - math.exp(-2 * math.pi * p.dterm_lpf_hz * h)
        self._gust_decay = math.exp(-dt / p.gust_tau)
        self._gust_std = t(p.gust_std)
        self._gust_kick = self._gust_std * math.sqrt(1 - self._gust_decay**2)
        # Noise layout: gyro per substep, gyro at the end of the step, accel, gust, two bias walks.
        noise_std = [p.gyro_noise] * (3 * substeps + 3) + [p.accel_noise] * 3 + self._gust_kick.tolist()
        noise_std += [p.gyro_bias_rw * math.sqrt(dt)] * 3 + [p.accel_bias_rw * math.sqrt(dt)] * 3
        self._noise_std = t(noise_std)

        # Delay buffer: newest action first. Row k of _delay_w (N, substeps, H) selects the action in
        # force during substep k, so latency is resolved to one substep.
        self._hist_len = 1 + math.ceil(max(p.latency, *p.latency_range) / dt - 1e-9)
        self._steps_ago = t([float(i) for i in range(self._hist_len)])
        self._substep_idx = t([float(k) for k in range(substeps)])
        self._lat_dyn = p.latency_walk > 0 or p.latency_jitter > 0
        self._lat_bounds = (min(p.latency_range), max(p.latency_range))
        self._lat_decay = math.exp(-dt / p.latency_tau)
        self._lat_kick = p.latency_walk * math.sqrt(1 - self._lat_decay**2)
        self._gen_lat = torch.Generator(device=self.device).manual_seed(seed + 2_000_003)
        self._tw_nom = 4 * p.kf * p.w_max**2 / (p.mass * p.gravity) if p.kf > 0 else 1.0

        n = num_envs
        z3 = torch.zeros(n, 3, device=self.device, dtype=dtype)
        self.pos = self.vel = self.omega = z3
        self.quat = t([1.0, 0.0, 0.0, 0.0]).expand(n, 4).clone()
        self.motor = torch.zeros(n, 4, device=self.device, dtype=dtype)
        self.wind = self._gust = z3
        # Controller block: integrator, filtered gyro, filtered D-term.
        self._ctrl = torch.zeros(n, 9, device=self.device, dtype=dtype)
        self._acc = z3  # last world acceleration, for the half-step velocity prediction
        # Sensor block: gyro bias, accel bias, current gyro noise, current accel noise.
        self._sensor = torch.zeros(n, 12, device=self.device, dtype=dtype)
        self._force = z3  # last body-frame specific force
        self.soc = torch.ones(n, 1, device=self.device, dtype=dtype)
        self.voltage = torch.ones(n, 1, device=self.device, dtype=dtype)
        self._hist = torch.zeros(n, self._hist_len, 4, device=self.device, dtype=dtype)
        self._delay_w = torch.zeros(n, substeps, self._hist_len, device=self.device, dtype=dtype)
        self.cmd = torch.zeros(n, substeps, 4, device=self.device, dtype=dtype)  # command in force per substep, last step
        if self._lat_dyn:
            self._lat = torch.full((n, 4), p.latency, device=self.device, dtype=dtype)
            self._applied = torch.zeros(n, 1, device=self.device, dtype=dtype)
            self._lat_now = torch.zeros(n, 1, device=self.device, dtype=dtype)
        self.last_path = torch.zeros(n, substeps + 1, 3, device=self.device, dtype=dtype)
        self._par = torch.ones(n, sum(w for _, w in self._LAYOUT), device=self.device, dtype=dtype)
        self._unpack()
        # Start from a valid nominal hover at the origin.
        self.reset(torch.ones(n, dtype=torch.bool, device=self.device), z3, z3, self.quat)

    # ------------------------------------------------------------------ reset
    def _unpack(self):
        """Expose the columns of the parameter block as attributes (mass, kf, ...)."""
        parts = torch.split(self._par, [w for _, w in self._LAYOUT], dim=1)
        for (name, _), part in zip(self._LAYOUT, parts):
            setattr(self, name, part.contiguous())

    @property
    def mass(self) -> Tensor:
        return 1.0 / self.inv_mass

    @property
    def latency_now(self) -> Tensor:
        """(N,1) latency in force during the last step, s (before rounding to a substep in the dynamic case)."""
        return self._lat_now if self._lat_dyn else self.latency

    @torch.no_grad()
    def reset(self, mask, pos, vel, quat, omega=None, randomize=0.0):
        """Re-initialise the envs where mask is True; all others stay bit-identical.

        randomize in 0..1 (scalar or (N,)) interpolates every parameter between nominal and its sample.
        """
        p, n = self.params, self.num_envs
        r = torch.as_tensor(randomize, dtype=self.dtype, device=self.device).expand(n).reshape(n, 1)
        rnd = torch.rand(n, 27, generator=self._gen_reset, device=self.device, dtype=self.dtype)
        sym = (2 * rnd - 1) * r  # symmetric, already scaled by the level; exactly 0 at level 0
        normal = torch.randn(n, 9, generator=self._gen_reset, device=self.device, dtype=self.dtype) * r

        def mix(nominal, bounds, u):  # nominal at level 0, uniform over bounds at level 1
            return nominal + r * (bounds[0] + (bounds[1] - bounds[0]) * u - nominal)

        mass = p.mass * (1 + p.rand_mass * sym[:, 0:1])
        inertia = self._inertia_nom * (1 + p.rand_inertia * sym[:, 1:2]) * (1 + p.rand_inertia_axis * sym[:, 2:5])
        kf = p.kf * (1 + p.rand_kf * sym[:, 5:6])
        tune = None
        if p.tw_range:  # drawn after everything else, so the default stream is unchanged
            u = torch.rand(n, 1, generator=self._gen_reset, device=self.device, dtype=self.dtype)
            lo, hi = (math.log(x / self._tw_nom) for x in p.tw_range)
            tune = torch.exp(r * (lo + (hi - lo) * u))  # kf scale for the same mass; exactly 1 at level 0
            kf = p.kf * tune * (mass / p.mass)
        tau = mix(p.motor_tau, p.motor_tau_range, rnd[:, 6:7])
        drag_rotor = self._rotor_nom * (1 + p.rand_drag * sym[:, 7:10])
        drag_body = self._body_nom * (1 + p.rand_drag * sym[:, 10:13])
        gains = self._gain_nom.reshape(1, 9) * (1 + p.rand_gain * sym[:, 13:22])
        batt_r = mix(p.battery_r, p.battery_r_range, rnd[:, 22:23])
        if tune is not None:
            gains, batt_r = gains / tune, batt_r / tune
        soc = mix(1.0, p.soc_range, rnd[:, 23:24])
        lat_s = mix(p.latency, p.latency_range, rnd[:, 24:25])
        lat_sub = torch.round(lat_s / self.h)  # whole substeps
        heading = 2 * math.pi * rnd[:, 25:26]
        speed = p.wind_max * r * rnd[:, 26:27]
        wind = torch.cat((speed * torch.cos(heading), speed * torch.sin(heading), torch.zeros_like(r)), 1)
        w_hover = torch.sqrt(mass * p.gravity / (4 * kf)).clamp(p.w_min, p.w_max)

        new_par = torch.cat(
            (1 / mass, inertia, 1 / inertia, kf, torch.exp(-0.5 * self.h / tau), torch.exp(-self.h / tau),
             drag_rotor, drag_body, gains, batt_r, wind, r, lat_sub * self.h, w_hover), dim=1)  # fmt: skip

        # Substep k of the current step uses the action issued ceil((lat_sub - k)/substeps) steps ago.
        ago = torch.ceil((lat_sub - self._substep_idx) / self.substeps - 1e-4).clamp_min(0)
        delay_w = (ago[:, :, None] == self._steps_ago).to(self.dtype)
        if self._lat_dyn:  # walk state: current, centre, lower and upper bound (s); index of the command now applied
            lo, hi = (p.latency + r * (b - p.latency) for b in self._lat_bounds)
            lat = torch.cat((lat_s, lat_s, lo, hi), 1)
            self._lat_now = torch.where(mask[:, None], lat_sub * self.h, self._lat_now)
            self._lat = torch.where(mask[:, None], lat, self._lat)
            self._applied = torch.where(mask[:, None], ago[:, :1] - 1, self._applied)

        # Pack voltage already loaded by the hover current
        ocv = self._ocv(soc)
        voltage = ocv - batt_r * (self._power(kf, w_hover.expand(n, 4)) / ocv + p.avionics_current)
        hover = self._hover_fraction(w_hover, voltage) * 2 - 1
        hist = torch.cat((hover, torch.zeros_like(wind)), 1)[:, None, :]

        omega = torch.zeros_like(pos) if omega is None else omega
        gust = normal[:, 0:3] * self._gust_std
        bias = torch.cat((normal[:, 3:6] * p.gyro_bias, normal[:, 6:9] * p.accel_bias), 1)
        zeros = torch.zeros_like(pos)
        force = (w_hover.square() * kf * 4 / mass) * self._ez

        m1 = mask[:, None]
        m2 = mask[:, None, None]
        self._par = torch.where(m1, new_par, self._par)
        self._unpack()
        self._delay_w = torch.where(m2, delay_w, self._delay_w)
        self._hist = torch.where(m2, hist, self._hist)
        self.cmd = torch.where(m2, hist, self.cmd)
        self.pos = torch.where(m1, pos, self.pos)
        self.vel = torch.where(m1, vel, self.vel)
        self.quat = torch.where(m1, quat, self.quat)
        self.omega = torch.where(m1, omega, self.omega)
        self.motor = torch.where(m1, w_hover, self.motor)
        self.soc = torch.where(m1, soc, self.soc)
        self.voltage = torch.where(m1, voltage, self.voltage)
        # Gyro filter starts settled on the true rate, integrator and D-term at zero.
        self._ctrl = torch.where(m1, torch.cat((zeros, omega + bias[:, :3], zeros), 1), self._ctrl)
        self._acc = torch.where(m1, zeros, self._acc)
        self._force = torch.where(m1, force, self._force)
        self._sensor = torch.where(m1, torch.cat((bias, zeros, zeros), 1), self._sensor)
        self._gust = torch.where(m1, gust, self._gust)
        self.wind = torch.where(m1, wind + gust, self.wind)
        self.last_path = torch.where(m2, pos[:, None, :], self.last_path)

    # ---------------------------------------------------------------- battery
    def _ocv(self, soc):
        p = self.params
        return p.cells * p.cell_empty + p.cells * (p.cell_full - p.cell_empty) * soc

    def _power(self, kf, motor):
        """Electrical power drawn by the four motors (N,1)."""
        p = self.params
        return kf * (motor * motor * motor).sum(1, keepdim=True) * (p.kappa / p.power_eff)

    def _w2_max(self, voltage):
        """Highest reachable rotor speed squared: no-load speed is proportional to voltage."""
        return (voltage * (self.params.w_max / self.params.v_ref)).square()

    def _hover_fraction(self, w_hover, voltage):
        w2_min = self.params.w_min**2
        return ((w_hover.square() - w2_min) / (self._w2_max(voltage) - w2_min).clamp_min(1.0)).clamp(0, 1)

    @torch.no_grad()
    def hover_action(self) -> Tensor:
        """(N,) thrust action that balances weight at the present battery voltage (no wind, no ground effect)."""
        return self._hover_fraction(self.w_hover, self.voltage)[:, 0] * 2 - 1

    # ------------------------------------------------------------------- step
    @torch.no_grad()
    def step(self, action: Tensor):
        """Advance dt with the action held constant (it takes effect after each env's latency)."""
        p, h, n, s = self.params, self.h, self.num_envs, self.substeps
        noise = torch.randn(n, self._noise_std.numel(), generator=self._gen_step, device=self.device,
                            dtype=self.dtype) * (self._noise_std * self.level)  # fmt: skip
        gyro_noise = noise[:, : 3 * s].reshape(n, s, 3).unbind(1)
        self._gust = self._gust * self._gust_decay + noise[:, 3 * s + 6 : 3 * s + 9]
        self.wind = wind = self.wind_steady + self._gust
        bias = self._sensor[:, :6] + noise[:, 3 * s + 9 :]
        gyro_bias = bias[:, :3]

        self._hist = torch.cat((action.clamp(-1.0, 1.0)[:, None, :], self._hist[:, :-1]), 1)
        if self._lat_dyn:
            self._step_latency()
        self.cmd = torch.bmm(self._delay_w, self._hist)
        setpoints = self.cmd * self._max_rate  # (N, substeps, 4)
        rate_sp = setpoints[:, :, 1:].unbind(1)
        collective = (0.5 * setpoints[:, :, :1] + 0.5).unbind(1)

        # Battery: one update per control step, much faster than the motor lag it feeds.
        current = self._power(self.kf, self.motor) / self.voltage + p.avionics_current
        self.soc = (self.soc - current * (self.dt / p.battery_c)).clamp_min(0.0)
        self.voltage = self._ocv(self.soc) - self.battery_r * current
        w2_min = p.w_min**2
        w2_span = (self._w2_max(self.voltage) - w2_min).clamp_min(0.0)

        pos, vel, quat, omega, motor, acc = self.pos, self.vel, self.quat, self.omega, self.motor, self._acc
        integ, gyro_f, dterm = self._ctrl.split(3, 1)
        ki_h = self.ki * h
        spin_gain = (self.decay - 1) * (p.rotor_inertia / h)
        path = [pos]

        for k in range(s):
            # --- rate PID on the filtered gyro, output in motor-fraction units
            prev = gyro_f
            gyro_f = torch.lerp(prev, omega + gyro_bias + gyro_noise[k], self._a_gyro)
            dterm = torch.lerp(dterm, (gyro_f - prev) / h, self._a_dterm)
            err = rate_sp[k] - gyro_f
            relax = (1.0 - err.abs() / p.i_relax).clamp_min(0.0)  # anti-windup: integrate near target only
            integ = torch.addcmul(integ, ki_h * relax, err).clamp(-p.i_limit, p.i_limit)
            u = torch.addcmul(torch.addcmul(integ, self.kp, err), self.kd, dterm, value=-1.0)
            u = torch.clamp(u, self._pid_lo, self._pid_hi)

            # --- mixer: shrink the torque demand only if it exceeds the full motor range, then move
            # the collective to whatever level lets that torque through (attitude before thrust).
            mix = u @ self._mix
            hi, lo = mix.amax(1, keepdim=True), mix.amin(1, keepdim=True)
            scale = 1.0 / (hi - lo).clamp_min(1.0)
            c = torch.maximum(torch.minimum(collective[k], 1.0 - hi * scale), -lo * scale)
            frac = torch.addcmul(c, mix, scale).clamp(0.0, 1.0)

            # --- motors: exact first-order response, sampled at mid and end of the substep
            w_cmd = torch.sqrt(frac * w2_span + w2_min)
            lag = motor - w_cmd
            w_mid = torch.addcmul(w_cmd, lag, self.decay_half)
            motor = torch.addcmul(w_cmd, lag, self.decay)
            wrench = (self.kf * w_mid * w_mid) @ self.alloc
            rotor = w_mid @ self._spin_and_sum  # [sum(spin*w), sum(w)]
            spin_h = rotor[:, :1] * p.rotor_inertia  # net rotor angular momentum along body z
            # Torque on the airframe, less the reaction to the rotors' own spin-up
            torque = wrench[:, 1:] - ((lag @ self._spin_and_sum)[:, :1] * spin_gain) * self._ez

            # --- rotation: J dw/dt = torque - w x (J w + h_rotor), midpoint rule
            spin_vec = spin_h * self._ez
            dw = self.inv_inertia * (
                torque - torch.linalg.cross(omega, torch.addcmul(spin_vec, self.inertia, omega)))  # fmt: skip
            w_half = omega + dw * (0.5 * h)
            dw = self.inv_inertia * (
                torque - torch.linalg.cross(w_half, torch.addcmul(spin_vec, self.inertia, w_half)))  # fmt: skip
            omega = omega + dw * h

            # q_new ~ q * (1, tan(phi) n), tan expanded to third order; normalised afterwards.
            half = w_half * (0.5 * h)
            phi2 = (half * half).sum(1, keepdim=True)
            half = half * (1.0 + phi2 / 3.0)
            dq = (quat[:, :, None] * half[:, None, :]).reshape(n, 12) @ self._dq_table
            q_mid = quat + 0.5 * dq
            quat = quat + dq
            quat = quat * torch.rsqrt((quat * quat).sum(1, keepdim=True))
            q_mid = q_mid * torch.rsqrt((q_mid * q_mid).sum(1, keepdim=True))
            rot = ((q_mid[:, :, None] * q_mid[:, None, :]).reshape(n, 16) @ self._mat_table).view(n, 3, 3)

            # --- forces in the body frame at the half step
            v_mid = vel + acc * (0.5 * h)
            v_air = torch.bmm((v_mid - wind)[:, None, :], rot)[:, 0]  # R^T v
            airspeed = torch.sqrt((v_air * v_air).sum(1, keepdim=True))
            thrust = wrench[:, :1]
            if p.ground_effect:
                # Cheeseman-Bennett 1/(1-(R/4z)^2), z floored at R/2 (factor 1.33), faded out with tilt
                height = torch.addcmul(pos[:, 2:] + p.rotor_height, vel[:, 2:], self._ez[2:], value=0.5 * h)
                x = (0.25 * p.rotor_radius) / height.clamp_min(0.5 * p.rotor_radius)
                x = x * x
                thrust = thrust * (1.0 + p.ground_effect * x / (1.0 - x) * rot[:, 2:, 2].clamp_min(0.0))
            damping = torch.addcmul(self.drag_rotor * rotor[:, 1:], self.drag_body, airspeed)
            force = torch.addcmul(thrust * self._ez, damping, v_air, value=-1.0) * self.inv_mass
            acc = torch.bmm(rot, force[:, :, None])[:, :, 0] + self._g
            pos = pos + vel * h + acc * (0.5 * h * h)
            vel = vel + acc * h
            path.append(pos)

        self.pos, self.vel, self.quat, self.omega, self.motor, self._acc = pos, vel, quat, omega, motor, acc
        self._ctrl = torch.cat((integ, gyro_f, dterm), 1)
        self._force = force
        self._sensor = torch.cat((bias, noise[:, 3 * s : 3 * s + 6]), 1)
        self.last_path = torch.stack(path, 1)

    def _step_latency(self):
        """Move each env's latency one control step and rebuild the delay weights, keeping the commands in order."""
        lat, ctr, lo, hi = self._lat.split(1, 1)
        z = torch.randn(self.num_envs, 2, generator=self._gen_lat, device=self.device, dtype=self.dtype) * self.level
        lat = torch.minimum(torch.maximum(torch.lerp(ctr, lat, self._lat_decay) + self._lat_kick * z[:, :1], lo), hi)
        now = torch.minimum(torch.maximum(lat + self.params.latency_jitter * z[:, 1:], lo), hi)
        self._lat = torch.cat((lat, ctr, lo, hi), 1)
        self._lat_now = now
        lat_sub = torch.round(now / self.h)
        # Wanted: the newest command at least the latency old. Never one older than the command already applied.
        want = torch.ceil((lat_sub - self._substep_idx) / self.substeps - 1e-4).clamp(0, self._hist_len - 1)
        cur, ago = self._applied + 1, []
        for k in range(self.substeps):
            cur = torch.minimum(cur, want[:, k:k + 1])
            ago.append(cur)
        self._applied = cur
        self._delay_w = (torch.cat(ago, 1)[:, :, None] == self._steps_ago).to(self.dtype)

    # ---------------------------------------------------------------- sensors
    @torch.no_grad()
    def imu(self):
        """(gyro, accel) sampled at the end of the last step. Repeated calls return the same sample."""
        bg, ba, ng, na = self._sensor.split(3, 1)
        return self.omega + bg + ng, self._force + ba + na

    @torch.no_grad()
    def push(self, mask, dv, domega):
        """Impulsive disturbance: add dv (world, m/s) and domega (body, rad/s) where mask is True."""
        self.vel = torch.where(mask[:, None], self.vel + dv, self.vel)
        self.omega = torch.where(mask[:, None], self.omega + domega, self.omega)
