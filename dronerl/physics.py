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



# ------------------------------------------------------------------ fused Metal step (metal.py)
# One GPU thread per env runs the whole control step of QuadSim.step (gusts, IMU bias walk, battery, the five PID/mixer/motor/
# rigid-body substeps) with the same operations in the same order; ~330 small PyTorch kernels become one. The noise is still
# drawn by torch from the step generator and the command delay (_hist, _step_latency, cmd) is still done in torch, so the random
# streams and the latency logic are untouched. Constants are baked into the source as float32 literals (one compile per
# QuadParams/dt/substeps); per-env constants come from the parameter block _par.
_STEP_SRC = r"""
#define S @S@
#define NNOISE @NNOISE@
#define NPAR @NPAR@
inline float lerp_t(float a, float b, float w) {   // torch.lerp (ATen formula)
    return w < 0.5f ? a + w * (b - a) : b - (b - a) * (1.0f - w);
}
inline float3 lerp3(float3 a, float3 b, float w) { return float3(lerp_t(a.x, b.x, w), lerp_t(a.y, b.y, w), lerp_t(a.z, b.z, w)); }
inline float3 cross3(float3 a, float3 b) { return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
inline float3 ld3(constant float* p) { return float3(p[0], p[1], p[2]); }
inline void st3(device float* p, float3 v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; }

kernel void quad_step(
    constant float* par [[buffer(0)]], constant float* cmd [[buffer(1)]], constant float* rnd [[buffer(2)]],
    constant float* noise_std [[buffer(3)]], constant float* pos_in [[buffer(4)]], constant float* vel_in [[buffer(5)]],
    constant float* quat_in [[buffer(6)]], constant float* omega_in [[buffer(7)]], constant float* motor_in [[buffer(8)]],
    constant float* acc_in [[buffer(9)]], constant float* ctrl_in [[buffer(10)]], constant float* sensor_in [[buffer(11)]],
    constant float* soc_in [[buffer(12)]], constant float* volt_in [[buffer(13)]], constant float* gust_in [[buffer(14)]],
    device float* pos_o [[buffer(15)]], device float* vel_o [[buffer(16)]], device float* quat_o [[buffer(17)]],
    device float* omega_o [[buffer(18)]], device float* motor_o [[buffer(19)]], device float* acc_o [[buffer(20)]],
    device float* ctrl_o [[buffer(21)]], device float* force_o [[buffer(22)]], device float* sensor_o [[buffer(23)]],
    device float* soc_o [[buffer(24)]], device float* volt_o [[buffer(25)]], device float* gust_o [[buffer(26)]],
    device float* wind_o [[buffer(27)]], device float* path_o [[buffer(28)]], constant int& n_envs [[buffer(29)]],
    uint e [[thread_position_in_grid]]) {
    if ((int)e >= n_envs) return;
    constant float* P = par + e * NPAR;
    const float inv_mass = P[0];
    const float3 inertia = float3(P[1], P[2], P[3]), inv_inertia = float3(P[4], P[5], P[6]);
    const float kf = P[7], decay_half = P[8], decay = P[9];
    const float3 drag_rotor = float3(P[10], P[11], P[12]), drag_body = float3(P[13], P[14], P[15]);
    const float3 kp = float3(P[16], P[17], P[18]), ki = float3(P[19], P[20], P[21]), kd = float3(P[22], P[23], P[24]);
    const float battery_r = P[25];
    const float3 wind_steady = float3(P[26], P[27], P[28]);
    const float level = P[29];

    // noise = randn * (noise_std * level)
    float nz[NNOISE];
    for (int k = 0; k < NNOISE; ++k) nz[k] = rnd[e * NNOISE + k] * (noise_std[k] * level);
    const float3 gust = ld3(gust_in + 3 * e) * @GUST_DECAY@ + float3(nz[3 * S + 6], nz[3 * S + 7], nz[3 * S + 8]);
    const float3 wind = wind_steady + gust;
    float bias[6];
    for (int k = 0; k < 6; ++k) bias[k] = sensor_in[12 * e + k] + nz[3 * S + 9 + k];
    const float3 gyro_bias = float3(bias[0], bias[1], bias[2]);

    // battery, once per control step
    float4 motor = float4(motor_in[4 * e], motor_in[4 * e + 1], motor_in[4 * e + 2], motor_in[4 * e + 3]);
    float4 m3 = motor * motor * motor;
    float power = kf * (((m3.x + m3.y) + m3.z) + m3.w) * @KAPPA_EFF@;
    float current = power / volt_in[e] + @AVIONICS@;
    float soc = max(soc_in[e] - current * @DT_OVER_C@, 0.0f);
    float voltage = (@OCV_A@ + @OCV_B@ * soc) - battery_r * current;
    float wmx = voltage * @WMAX_VREF@;
    const float w2_span = max(wmx * wmx - @W2MIN@, 0.0f);

    float3 pos = ld3(pos_in + 3 * e), vel = ld3(vel_in + 3 * e), omega = ld3(omega_in + 3 * e), acc = ld3(acc_in + 3 * e);
    float4 quat = float4(quat_in[4 * e], quat_in[4 * e + 1], quat_in[4 * e + 2], quat_in[4 * e + 3]);
    float3 integ = ld3(ctrl_in + 9 * e), gyro_f = ld3(ctrl_in + 9 * e + 3), dterm = ld3(ctrl_in + 9 * e + 6);
    const float3 ki_h = ki * @H@;
    const float spin_gain = (decay - 1.0f) * @RI_OVER_H@;
    float3 force = float3(0.0f);
    st3(path_o + 3 * (S + 1) * e, pos);

    for (int k = 0; k < S; ++k) {
        constant float* c = cmd + (e * S + k) * 4;
        const float coll = 0.5f * (c[0] * 1.0f) + 0.5f;
        const float3 rate_sp = float3(c[1] * @MR0@, c[2] * @MR1@, c[3] * @MR2@);
        // rate PID on the filtered gyro
        const float3 prev = gyro_f;
        gyro_f = lerp3(prev, (omega + gyro_bias) + float3(nz[3 * k], nz[3 * k + 1], nz[3 * k + 2]), @A_GYRO@);
        dterm = lerp3(dterm, (gyro_f - prev) / @H@, @A_DTERM@);
        const float3 err = rate_sp - gyro_f;
        const float3 relax = max(1.0f - abs(err) / @I_RELAX@, 0.0f);
        integ = clamp(integ + (ki_h * relax) * err, -@I_LIMIT@, @I_LIMIT@);
        float3 u = (integ + kp * err) - kd * dterm;
        u = clamp(u, float3(@PID_LO@), float3(@PID_HI@));
        // mixer
        float mix[4];
@MIX@
        const float hi = max(max(mix[0], mix[1]), max(mix[2], mix[3]));
        const float lo = min(min(mix[0], mix[1]), min(mix[2], mix[3]));
        const float scale = 1.0f / max(hi - lo, 1.0f);
        const float cc = max(min(coll, 1.0f - hi * scale), -lo * scale);
        // motors: exact first-order response, mid and end of the substep
        float wm[4], lag[4];
        for (int m = 0; m < 4; ++m) {
            const float frac = clamp(cc + mix[m] * scale, 0.0f, 1.0f);
            const float w_cmd = precise::sqrt(frac * w2_span + @W2MIN@);
            lag[m] = motor[m] - w_cmd;
            wm[m] = w_cmd + lag[m] * decay_half;
            motor[m] = w_cmd + lag[m] * decay;
        }
        float f4[4];
        for (int m = 0; m < 4; ++m) f4[m] = (kf * wm[m]) * wm[m];
        float wrench[4];
@ALLOC@
        const float rotor0 = @SPIN0@, rotor1 = @SUMW@, lagspin = @LAGSPIN@;
        const float spin_h = rotor0 * @ROTOR_INERTIA@;
        const float3 torque = float3(wrench[1], wrench[2], wrench[3] - lagspin * spin_gain);
        // rotation, midpoint rule
        const float3 spin_vec = float3(0.0f, 0.0f, spin_h);
        float3 dw = inv_inertia * (torque - cross3(omega, spin_vec + inertia * omega));
        const float3 w_half = omega + dw * @HALF_H@;
        dw = inv_inertia * (torque - cross3(w_half, spin_vec + inertia * w_half));
        omega = omega + dw * @H@;
        float3 hv = w_half * @HALF_H@;
        const float phi2 = (hv.x * hv.x + hv.y * hv.y) + hv.z * hv.z;
        hv = hv * (1.0f + phi2 / 3.0f);
        const float qw = quat.x, qx = quat.y, qy = quat.z, qz = quat.w;
        const float4 dq = float4(((-(qx * hv.x)) - qy * hv.y) - qz * hv.z,
                                 ((qw * hv.x) + qy * hv.z) - qz * hv.y,
                                 ((qw * hv.y) + qz * hv.x) - qx * hv.z,
                                 ((qw * hv.z) + qx * hv.y) - qy * hv.x);
        float4 q_mid = quat + 0.5f * dq;
        quat = quat + dq;
        quat = quat * precise::rsqrt(((quat.x * quat.x + quat.y * quat.y) + quat.z * quat.z) + quat.w * quat.w);
        q_mid = q_mid * precise::rsqrt(((q_mid.x * q_mid.x + q_mid.y * q_mid.y) + q_mid.z * q_mid.z) + q_mid.w * q_mid.w);
        const float w = q_mid.x, x = q_mid.y, y = q_mid.z, z = q_mid.w;
        const float r00 = ((w * w + x * x) - y * y) - z * z, r11 = ((w * w - x * x) + y * y) - z * z, r22 = ((w * w - x * x) - y * y) + z * z;
        const float r01 = 2.0f * (x * y) - 2.0f * (w * z), r10 = 2.0f * (x * y) + 2.0f * (w * z);
        const float r02 = 2.0f * (x * z) + 2.0f * (w * y), r20 = 2.0f * (x * z) - 2.0f * (w * y);
        const float r12 = 2.0f * (y * z) - 2.0f * (w * x), r21 = 2.0f * (y * z) + 2.0f * (w * x);
        // forces in the body frame at the hv step
        const float3 v_mid = vel + acc * @HALF_H@;
        const float3 va = v_mid - wind;
        const float3 v_air = float3((va.x * r00 + va.y * r10) + va.z * r20, (va.x * r01 + va.y * r11) + va.z * r21,
                                    (va.x * r02 + va.y * r12) + va.z * r22);
        const float airspeed = precise::sqrt((v_air.x * v_air.x + v_air.y * v_air.y) + v_air.z * v_air.z);
        float thrust = wrench[0];
#if @GROUND@
        const float height = (pos.z + @ROTOR_HEIGHT@) + @HALF_H@ * (vel.z * 1.0f);
        float xg = @QR@ / max(height, @HALF_R@);
        xg = xg * xg;
        thrust = thrust * (1.0f + ((@GE@ * xg) / (1.0f - xg)) * max(r22, 0.0f));
#endif
        const float3 damping = drag_rotor * rotor1 + drag_body * airspeed;
        force = (float3(0.0f, 0.0f, thrust) - damping * v_air) * inv_mass;
        acc = float3((r00 * force.x + r01 * force.y) + r02 * force.z, (r10 * force.x + r11 * force.y) + r12 * force.z,
                     (r20 * force.x + r21 * force.y) + r22 * force.z) + float3(0.0f, 0.0f, @MINUS_G@);
        pos = (pos + vel * @H@) + acc * @HALF_H2@;
        vel = vel + acc * @H@;
        st3(path_o + 3 * ((S + 1) * e + k + 1), pos);
    }
    st3(pos_o + 3 * e, pos); st3(vel_o + 3 * e, vel); st3(omega_o + 3 * e, omega); st3(acc_o + 3 * e, acc);
    for (int m = 0; m < 4; ++m) { quat_o[4 * e + m] = quat[m]; motor_o[4 * e + m] = motor[m]; }
    st3(ctrl_o + 9 * e, integ); st3(ctrl_o + 9 * e + 3, gyro_f); st3(ctrl_o + 9 * e + 6, dterm);
    st3(force_o + 3 * e, force);
    for (int k = 0; k < 6; ++k) { sensor_o[12 * e + k] = bias[k]; sensor_o[12 * e + 6 + k] = nz[3 * S + k]; }
    soc_o[e] = soc; volt_o[e] = voltage;
    st3(gust_o + 3 * e, gust); st3(wind_o + 3 * e, wind);
}
"""


def _f32(x) -> str:
    """A float32 literal equal to float32(x), as torch would round a Python scalar."""
    import struct
    return "%.9ef" % struct.unpack("f", struct.pack("f", float(x)))[0]


def _signed(coef, term):
    return f"{term}" if coef == 1.0 else f"(-({term}))" if coef == -1.0 else f"({_f32(coef)} * {term})"


def _sum_terms(terms):
    """Left-to-right sum of the nonzero terms, as a matmul with a 0/+-1 table accumulates them (up to order)."""
    terms = [t for t in terms if t is not None]
    if not terms:
        return "0.0f"
    s = terms[0]
    for t in terms[1:]:
        s = f"({s} + {t})"
    return s


def step_source(sim) -> str:
    p, h, dt = sim.params, sim.h, sim.dt
    mixT = sim._mix.T.tolist()          # (4 motors, 3 axes), entries +-1
    alloc = sim.alloc.tolist()          # (4 motors, 4 wrench rows)
    mix_lines = "\n".join(f"        mix[{m}] = " + _sum_terms([_signed(c, f"u.{'xyz'[a]}") if c else None for a, c in enumerate(mixT[m])]) + ";"
                          for m in range(4))
    alloc_lines = "\n".join(f"        wrench[{r}] = " + _sum_terms([f"(f4[{m}] * {_f32(alloc[m][r])})" if alloc[m][r] != 0 else None
                                                                    for m in range(4)]) + ";" for r in range(4))
    spin = [s for s, _ in sim._spin_and_sum.tolist()]
    spin_sum = lambda v: _sum_terms([_signed(s, f"{v}[{m}]") for m, s in enumerate(spin)])
    sub = {
        "S": sim.substeps, "NNOISE": sim._noise_std.numel(), "NPAR": sim._par.shape[1],
        "GUST_DECAY": _f32(sim._gust_decay), "KAPPA_EFF": _f32(p.kappa / p.power_eff), "AVIONICS": _f32(p.avionics_current),
        "DT_OVER_C": _f32(dt / p.battery_c), "OCV_A": _f32(p.cells * p.cell_empty), "OCV_B": _f32(p.cells * (p.cell_full - p.cell_empty)),
        "WMAX_VREF": _f32(p.w_max / p.v_ref), "W2MIN": _f32(p.w_min ** 2), "H": _f32(h), "RI_OVER_H": _f32(p.rotor_inertia / h),
        "MR0": _f32(p.max_rate[0]), "MR1": _f32(p.max_rate[1]), "MR2": _f32(p.max_rate[2]),
        "A_GYRO": _f32(sim._a_gyro), "A_DTERM": _f32(sim._a_dterm), "I_RELAX": _f32(p.i_relax), "I_LIMIT": _f32(p.i_limit),
        "PID_LO": ", ".join(_f32(-x) for x in p.pid_limit), "PID_HI": ", ".join(_f32(x) for x in p.pid_limit),
        "MIX": mix_lines, "ALLOC": alloc_lines, "SPIN0": spin_sum("wm"), "SUMW": _sum_terms([f"wm[{m}]" for m in range(4)]),
        "LAGSPIN": spin_sum("lag"), "ROTOR_INERTIA": _f32(p.rotor_inertia), "HALF_H": _f32(0.5 * h), "HALF_H2": _f32(0.5 * h * h),
        "GROUND": 1 if p.ground_effect else 0, "ROTOR_HEIGHT": _f32(p.rotor_height), "QR": _f32(0.25 * p.rotor_radius),
        "HALF_R": _f32(0.5 * p.rotor_radius), "GE": _f32(p.ground_effect), "MINUS_G": _f32(-p.gravity),
    }
    out = _STEP_SRC
    for k, v in sub.items():
        out = out.replace(f"@{k}@", str(v))
    assert "@" not in out, "unfilled placeholder"
    return out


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
        # Fused Metal step (metal.py) on MPS in float32 unless DRONERL_FUSED=0; the PyTorch step below is the reference and fallback.
        from .metal import use_fused
        self.backend = "metal" if use_fused(self.device) and dtype == torch.float32 else "torch"
        self._step_lib = None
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
    def reset_draws(self):
        """The reset generator's draws for one reset() call, in the order reset() uses them."""
        n, kw = self.num_envs, dict(generator=self._gen_reset, device=self.device, dtype=self.dtype)
        rnd, normal = torch.rand(n, 27, **kw), torch.randn(n, 9, **kw)
        return rnd, normal, torch.rand(n, 1, **kw) if self.params.tw_range else None

    @torch.no_grad()
    def reset(self, mask, pos, vel, quat, omega=None, randomize=0.0, draws=None):
        """Re-initialise the envs where mask is True; all others stay bit-identical.

        randomize in 0..1 (scalar or (N,)) interpolates every parameter between nominal and its sample.
        draws: reset_draws() made beforehand (so that a compiled caller has no random draws inside), else drawn here.
        """
        p, n = self.params, self.num_envs
        r = torch.as_tensor(randomize, dtype=self.dtype, device=self.device).expand(n).reshape(n, 1)
        rnd, normal, u_tw = self.reset_draws() if draws is None else draws
        sym = (2 * rnd - 1) * r  # symmetric, already scaled by the level; exactly 0 at level 0
        normal = normal * r

        def mix(nominal, bounds, u):  # nominal at level 0, uniform over bounds at level 1
            return nominal + r * (bounds[0] + (bounds[1] - bounds[0]) * u - nominal)

        mass = p.mass * (1 + p.rand_mass * sym[:, 0:1])
        inertia = self._inertia_nom * (1 + p.rand_inertia * sym[:, 1:2]) * (1 + p.rand_inertia_axis * sym[:, 2:5])
        kf = p.kf * (1 + p.rand_kf * sym[:, 5:6])
        tune = None
        if p.tw_range:  # drawn after everything else, so the default stream is unchanged
            u = u_tw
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
        if self.backend == "metal":
            return self._step_metal(action)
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

    @torch.compiler.disable     # a custom kernel: torch.compile'd callers (RaceEnv.step with DRONERL_COMPILE) call it as is
    def _step_metal(self, action: Tensor):
        """step() as one Metal kernel per control step (module-level _STEP_SRC); same noise draws, delay logic and results up to
        float rounding. Every state tensor is a new one, as in the PyTorch step."""
        n, s = self.num_envs, self.substeps
        rnd = torch.randn(n, self._noise_std.numel(), generator=self._gen_step, device=self.device, dtype=self.dtype)
        self._hist = torch.cat((action.clamp(-1.0, 1.0)[:, None, :], self._hist[:, :-1]), 1)
        if self._lat_dyn:
            self._step_latency()
        self.cmd = torch.bmm(self._delay_w, self._hist)
        if self._step_lib is None:
            from .metal import library
            self._step_lib = library("quad_step:" + str(hash(step_source(self))), step_source(self))
        e = lambda *shape: torch.empty(n, *shape, device=self.device, dtype=self.dtype)
        out = dict(pos=e(3), vel=e(3), quat=e(4), omega=e(3), motor=e(4), _acc=e(3), _ctrl=e(9), _force=e(3), _sensor=e(12),
                   soc=e(1), voltage=e(1), _gust=e(3), wind=e(3), last_path=e(s + 1, 3))
        c = lambda x: x.contiguous()
        self._step_lib.quad_step(c(self._par), c(self.cmd), rnd, self._noise_std, c(self.pos), c(self.vel), c(self.quat), c(self.omega),
                                 c(self.motor), c(self._acc), c(self._ctrl), c(self._sensor), c(self.soc), c(self.voltage), c(self._gust),
                                 *out.values(), n, threads=n)
        for k, v in out.items():
            setattr(self, k, v)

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

    # ------------------------------------------------------- state snapshots
    # Everything that evolves during a flight, in the order of the flat vector get_state() returns. Together with the parameter
    # block (get_params) it determines every later step exactly, apart from the noise the step generator draws.
    # DYNAMIC is the part a training reset copies from a recorded flight (demo starts): rigid body, motors, rate controller,
    # delayed commands and the last acceleration. Battery, wind, gusts and IMU errors then stay those of the training reset.
    DYNAMIC = ("pos", "vel", "quat", "omega", "motor", "_ctrl", "_acc", "_force", "_hist")

    def state_layout(self):
        """((name, width), ...) of get_state()."""
        return (("pos", 3), ("vel", 3), ("quat", 4), ("omega", 3), ("motor", 4), ("_ctrl", 9), ("_acc", 3), ("_force", 3),
                ("_hist", 4 * self._hist_len), ("soc", 1), ("voltage", 1), ("wind", 3), ("_gust", 3), ("_sensor", 12))

    @torch.no_grad()
    def get_state(self) -> Tensor:
        """(N,S) copy of the evolving state, see state_layout()."""
        n = self.num_envs
        return torch.cat([getattr(self, k).reshape(n, -1) for k, _ in self.state_layout()], 1)

    @torch.no_grad()
    def get_params(self) -> Tensor:
        """(N,P) the per-env constants drawn at reset: parameter block, then the latency selection weights."""
        return torch.cat((self._par, self._delay_w.reshape(self.num_envs, -1)), 1)

    @torch.no_grad()
    def set_state(self, mask, state, params=None, keys=None):
        """Where mask (N,) is True, overwrite the state with rows of `state` (N,S) laid out as get_state(), and the constants with
        `params` (N,P) from get_params() if given. keys: restrict to these state names (e.g. DYNAMIC). Other envs stay bit-identical."""
        n, off, m1 = self.num_envs, 0, mask[:, None]
        for k, w in self.state_layout():
            if keys is None or k in keys:
                old = getattr(self, k)
                setattr(self, k, torch.where(m1, state[:, off:off + w], old.reshape(n, w)).reshape(old.shape))
            off += w
        if off != state.shape[1]:
            raise ValueError(f"state has {state.shape[1]} columns, this simulator's layout has {off}")
        if params is not None:
            P = self._par.shape[1]
            if params.shape[1] != P + self._delay_w[0].numel():
                raise ValueError(f"params has {params.shape[1]} columns, expected {P + self._delay_w[0].numel()}")
            self._par = torch.where(m1, params[:, :P], self._par)
            self._unpack()
            self._delay_w = torch.where(mask[:, None, None], params[:, P:].reshape(self._delay_w.shape), self._delay_w)
        # the swept path of the next step starts at the new position
        self.last_path = torch.where(mask[:, None, None], self.pos[:, None, :], self.last_path)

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
