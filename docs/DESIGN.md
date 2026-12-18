# Module contracts

Conventions: SI units. World frame z up, ground z=0. Body frame FLU (x forward, y left, z up). Quaternions (w,x,y,z), body->world.
N = number of envs. All tensors float32 on `device` (mps, cuda or cpu). Pure PyTorch, fully batched, no Python loop over envs.
MPS performance rules: no `.item()`, no `.cpu()`, no boolean-mask indexing and no `nonzero` in hot paths (each forces a GPU sync);
use `torch.where` with masks. Keep op count low. No float64 on MPS.

## dronerl/mathutils.py (owned by physics)
`quat_mul(a,b)`, `quat_rotate(q,v)`, `quat_rotate_inv(q,v)`, `quat_to_mat(q)`, `quat_from_euler(roll,pitch,yaw)` (ZYX), `quat_normalize(q)`.
All broadcast over leading dims.

## dronerl/physics.py
```
@dataclass QuadParams        # nominal scalars, every value commented with its source/rationale
class QuadSim:
    __init__(num_envs, device, params=QuadParams(), dt=0.01, substeps=5, seed=0)
    # state: pos(N,3) vel(N,3) world; quat(N,4); omega(N,3) body rad/s; motor(N,4) rotor speed rad/s; battery state; PID state
    reset(mask, pos, vel, quat, omega=None, randomize=0.0)   # mask (N,) bool; others full-size (N,..). randomize 0..1 scales domain randomisation
    step(action)              # action (N,4) in [-1,1]: [thrust, roll rate, pitch rate, yaw rate]; advances dt
    last_path                 # (N, substeps+1, 3) positions over the last step, incl. start, for swept collision checks
    imu()                     # -> gyro(N,3), accel(N,3) body-frame specific force, with noise + bias
    push(mask, dv, domega)    # impulsive disturbance
    wind                      # (N,3) world wind velocity used in drag, set by gust model in step()
    hover_action()            # (N,) thrust action that hovers for each env's randomised params
```

## dronerl/course.py
Gate frame: origin at opening centre, +x = required pass direction: yaw about world z, then tilt (pitch) about the gate's own
horizontal y axis, so tilt +pi/2 is a horizontal gate flown upwards and -pi/2 one flown downwards. `course.to_gate` and
`course.gate_axes` are the only definition; checks, observations (corners, virtual targets), renderer, map and courses use them.
With tilt 0 every result is bit for bit that of the yaw-only frame (tests/test_tilt.py against tests/data/tilt0_golden.json).
A gate within `loop_dist` (5 m) of the previous one is reached by a power loop (the same gate listed twice, or the one beside
it): "behind" then counts from `loop_overshoot` (8 m), the way back across the plane must pass above the frame, and on the
side variant the first gate again is a miss. The observation window then uses the gate's own heading; the renderer and the
map draw a repeated gate once. Gate roll (banking) does not exist: spiral gates are pitched along the climb only.
```
@dataclass CourseState:      # tensors
    gate_pos(N,2,3) gate_yaw(N,2)
    cyl_xy(N,C,2) cyl_r(N,C) cyl_h(N,C) cyl_on(N,C) bool         # vertical cylinders standing on the ground
    box_pos(N,B,3) centre, box_half(N,B,3), box_yaw(N,B), box_on(N,B) bool
    start_pos(N,3) start_yaw(N) gate_tilt(N,2) (optional when constructing, zeros)
@dataclass CourseCfg: gate_half=0.76 (inner half-opening), gate_border=0.20 (frame width), gate_depth=0.10 (full),
    drone_radius=0.17, bounds_lo=(-4,-8,0), bounds_hi=(46,8,6), num_cyl=4, num_box=2, ...
class Course:
    __init__(num_envs, device, cfg, seed)
    state: CourseState
    reset(mask, difficulty)        # difficulty (N,) in [0,1]: 0 = fixed-ish gates, no obstacles; 1 = full gate randomisation + all obstacles
    check(path, next_gate)         # path (N,K,3) swept points, next_gate (N,) long in {0,1,2}; 2 = both passed
        -> dict(passed(N,) bool, missed(N,) bool, crashed(N,) bool, reason(N,) long)
    obstacle_obs(pos)              # (N,C+B,4): world vector from pos to closest surface point (3), signed clearance (1); far sentinel when off
```
Layout: start near x=0, gate 1 near x=8, gate 2 near x=22, obstacles between the gates (and some between start and gate 1 at high difficulty).

## dronerl/render.py
```
class Renderer:
    __init__(course_cfg, width, height, hfov_deg, device)
    render(course_state, cam_pos(N,3), cam_quat(N,4), drone_pos=None, drone_quat=None) -> uint8 rgb (N,H,W,3), depth (N,H,W)
    # cam frame: FLU like the body (x = optical axis)
def fpv_camera_pose(pos, quat, uptilt_deg) -> cam_pos, cam_quat
```
