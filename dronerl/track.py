"""Long courses: any number of gates with turns, height changes and obstacles on every leg.

Leg k runs from gate k-1 (or the start) to gate k and owns cylinders 2k, 2k+1 and box k. Policies see a sliding window in
the two-gate observation format: the next two gates and the obstacles of the current and next leg. Collisions are checked
against the whole course, not only the window. All gate rules are those of course.py.

Courses never cross or come back within `leg_clear` metres of themselves, so very long ones are a little straighter than the
turn limit alone suggests. Sampling is slow compared with a simulation step, so training
draws from a bank of ready-made layouts (`build_bank`) that the environment renews regularly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .metal import cdist_min, use_fused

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
    leg_cyl: int = 2             # cylinder and box slots per leg. More than 2 / 1 makes dense courses: the placement rules are
    leg_box: int = 1             # the same (so not every slot gets an obstacle), the observation window shows the nearest 2
                                 # cylinders and 1 box of each of its two legs, and check() tests every obstacle of three legs
    window_cyl: int = 4          # observation slots, as in the two-gate course
    window_box: int = 2
    marks: bool = False         # the renderer colours gates in rainbow order and adds symbols (render.gate_style)
    layout: object = None        # TrackState of ready-made courses (courses.load): flown in turn instead of random ones
    layout_ref: object = None    # ... and their reference routes (N,G,K,2), used as Track.ref instead of refpath.reference (e.g. the
                                 # facing-aware routes of courses with gate pairs, scripts/gate_pairs_eval.py)
    ref_path: bool = False       # also keep the obstacle-aware shortest path of every course (dronerl/refpath.py) in Track.ref;
                                 # RaceEnv switches it on when its cross-track reward k_xt is used
    ref_inflate: float = 0.27    # obstacles grown by this for the reference path: drone radius 0.17 + 0.10 margin
    ref_inflate_min: float = 0.0 # > 0: adaptive margin (refpath module docstring): ref_inflate where there is room, down to this
                                 # beside a close neighbour, so narrow gaps stay open to the route; 0: ref_inflate everywhere
    ref_points: int = 24         # vertices kept per leg (longer polylines are thinned evenly, shorter ones padded)
    gap_share: float = 0.0       # gap curriculum: this share of random courses gets cylinder pairs with 1.2-3 m gaps on the
                                 # straight line of about half their legs (dronerl/gaps.py), at every difficulty

    # new course generator (dronerl/coursegen.py); 0 = the original sampler above, bit-identical to before
    gen: int = 0                 # 1: varied FPV-style courses: obstacle density class per course, straights, sweepers, S-bends,
                                 # hairpins, climbs and dives, chicanes / poles on the line / gaps, every layout checked with refpath
    density_mix: tuple = (0.15, 0.25, 0.30, 0.30)   # gen 1: share of courses with no, sparse, normal and dense obstacles
    density_fill: tuple = (0.0, 0.1, 0.4, 1.0)      # ... and the chance that each obstacle slot is used, in that class
    gen_gate_z: tuple = (1.0, 5.5)                  # gen 1: gate heights at difficulty 1 (centre of the opening)
    old_share: float = 0.0       # gen 1: this share of the courses comes from the original sampler instead (same slots, its gap_share),
                                 # validated the same way; a training mix that keeps what the earlier policies learnt
    # moving obstacles ("extra hard" tier, coursegen.add_motion); 0 = off and bit-identical to before
    move_share: float = 0.0      # share of courses whose obstacles move
    move_frac: float = 0.8       # ... and the share of obstacles that move on such a course
    move_speed: tuple = (0.2, 1.0)   # m/s, peak speed of each obstacle's sinusoid
    move_amp: tuple = (0.5, 2.5)     # m, amplitude (half the travel)
    move_keep: float = 3.0       # m: the swept area stays out of this much approach and exit corridor of every gate

    # gate pairs and decoys (dronerl/companions.py): gates side by side where only the right one counts; 0 = off, bit-identical.
    # Either one switches on crossover mode (CourseCfg.wrong_gate: WRONG_GATE rule, partner exemption, per-gate time limit).
    pair_p: float = 0.0          # share of courses with crossover pairs: a later gate of the sequence placed beside an earlier one
    pair_max: int = 2            # ... 1 to this many pairs per course
    pair_from: int = 2           # ... the earlier gate is gate pair_from + 1 or later ("from the 3rd gate on")
    pair_next: float = 0.3       # ... share of pairs whose later gate is the very next one (hardest case)
    decoy_p: float = 0.0         # share of courses with decoy gates: never in the sequence, showing a wrong number
    decoy_max: int = 2           # ... 1 to this many per course; the state gets this many extra gate columns for them
    decoy_from: int = 0          # ... beside gate decoy_from + 1 or later
    decoy_plausible: float = 0.5 # ... share of decoys showing a plausible number (the one after the gate they stand by, or the one
                                 # before it); the others show a random wrong number from 1 to n_gates + 2
    comp_gap: tuple = (1.0, 4.0) # m between the two frames when side by side
    comp_stack: float = 0.15     # share placed above or below instead of beside (where the heights allow)
    comp_stack_gap: tuple = (1.6, 4.0)   # m between the frames when stacked (the 1.5 m number board fits between)
    comp_flip: float = 0.5       # share facing the opposite way to the gate they stand by
    comp_yaw_deg: float = 15.0   # +- facing jitter
    comp_tries: int = 8          # candidate placements per companion; where none validates the course keeps fewer companions
    # tilted gates (coursegen.add_tilt, gate frame course.to_gate); 0 = off, bit-identical to before (no random numbers drawn)
    tilt_share: float = 0.0      # share of courses with tilted gates (any generator; drawn after everything else)
    tilt_gates: float = 0.6      # ... on such a course, the chance that each gate before the finish is tilted (the finish stays upright)
    tilt_max_deg: float = 30.0   # ... pitch and roll each uniform in +- this (training curriculum: raised from ~10 to 30)
    tilt_fixed: bool = False     # test sets: every tilted gate has pitch, roll or both (one third each) of exactly +- tilt_max_deg
    tilt_lead: float = 2.0       # feasibility (coursegen.tilt_ok): m of straight flight along the pass direction before and after
    tilt_incidence_deg: float = 70.0   # ... largest angle between a leg (3D, centre to centre) and the pass direction
    tilt_speed: float = 10.0     # ... speed (m/s) at which the turn onto the lead line must stay within tilt_accel
    tilt_accel: float = 25.0     # ... m/s^2 (a 4:1 thrust-to-weight quad has ~29 m/s^2 of lateral authority at hover thrust)
    # power loops (coursegen.add_loop; rules course.py POWER LOOP); 0 = off, bit-identical (no random numbers drawn)
    loop_share: float = 0.0      # share of courses with one power loop: an inner gate listed twice in a row
    loop_speed: float = 8.0      # feasibility (coursegen.loop_envelope): entry speed (m/s) of the reference loop ...
    loop_tw: float = 4.0         # ... flown at this thrust-to-weight (the low end of the airframes), at most max_rate pitch rate
    loop_margin: float = 0.5     # m kept between the loop's top and the ceiling
    # three-gate power loop (owner's definition; coursegen.add_pl3): gate x, gate x+1 above x and offset sideways by pl3_mid of the
    # lateral spacing, facing the other way (flown backwards at the top of the loop), gate x+2 beside x at its height on the same
    # side, flown like x. 0 = off, bit-identical (no random numbers drawn).
    pl3_share: float = 0.0       # share of courses with one such element
    pl3_vert: tuple = (1.92, 5.0)   # centre spacing x -> x+1 upwards (1.92 = outer frame width 2 (gate_half + gate_border): frames touching)
    pl3_lat: tuple = (1.92, 5.0)    # centre spacing x -> x+2 sideways (never below the outer frame width)
    pl3_touch: float = 0.3       # chance, per axis on its own, that the spacing is exactly touching (else uniform in the range)
    pl3_mid: float = 0.5         # x+1's sideways offset as a share of x -> x+2's
    pl3_lead: float = 6.0        # least distance (m) from the gate before x to x, room to slow down for the loop
    pl3_room: bool = False       # gen courses draw at most max_gates - 2 gates, so the element's two new gates always fit
    # split-S (AGENTS.md 3D stage item 3; coursegen.add_split): an existing gate becomes the upper gate U, flown as before; a new lower
    # gate L stands split_vert below it (frames touching at 1.92 m), within split_lat sideways, facing the other way. The drone goes
    # through U, half-rolls and pulls through a descending half-loop beyond the gates and comes back through L. The rest of the
    # course turns round with it (rotated about U) and leaves L split_exit_deg to one side of straight back. 0 = off, bit-identical.
    split_share: float = 0.0     # share of courses with one split-S (courses with a three-gate or same-gate loop get none)
    split_vert: tuple = (1.92, 4.5)  # centre spacing U -> L downwards
    split_touch: float = 0.3     # chance that the spacing is exactly touching (else uniform in the range)
    split_lat: float = 0.5       # L's sideways offset from under U, uniform in +-this (m)
    split_exit_deg: tuple = (25.0, 65.0)   # the leg after L turns this far left or right of straight back (50/50)
    split_lead: float = 8.0      # least plan distance (m) from the gate before U to U: room to slow down for the half-loop
    split_floor: float = 1.2     # lowest centre height of L (m)
    split_clear: float = 3.0     # least distance (m, 3D) between the course before U and the turned course after L, away from the element
    split_tries: int = 4         # placements tried per course (gate, spacing, side) before it keeps no split-S
    # level courses (21 Dec, student height drift): gate-test-like plain courses, all gates at one height, gentle turns. Drawn
    # last (generator 2: after every element and tilt, replacing those courses), so they carry no element. 0 = off, bit-identical.
    level_share: float = 0.0     # share of courses replaced by a level course from the original sampler (its gap_share applies)
    level_turn_deg: float = 20.0 # ... largest turn per leg on a level course
    split_pl3: bool = False      # a split-S may also go on a course with a three-gate loop (both elements on one course): U is then
                                 # none of the loop's gates x, x+1, x+2 nor the gate before x; a loop after U turns rigidly with the
                                 # rest of the course. False: courses with a three-gate loop get no split-S (bit-identical)
    split_room: bool = False     # gen courses draw one gate fewer (with pl3_room: max_gates - 3), so the split-S's gate always fits
    # dive (owner's sketch, 23 Dec 2026; coursegen.add_dive): five gates. An existing gate becomes gate 1 (upright, flown level); gates
    # 2, 3 and 4 lie flat (pitch -90 deg: flown straight down), stacked on one vertical line; gate 2's near edge meets gate 1's bottom bar
    # (an L joint) and extends forward along gate 1's heading; gate 5 is upright again, hanging from gate 4's far edge (its top bar
    # against it), flown forward in gate 1's direction, in line with gate 1 sideways. The rest of the course moves forward with gate 5.
    # 0 = off, bit-identical (no random numbers drawn).
    dive_share: float = 0.0      # share of courses with one dive (courses with a loop, three-gate loop or split-S get none)
    dive_vert: tuple = (0.6, 2.0)    # centre spacing gate 2 -> 3 and 3 -> 4 (equal), m. 0.6: tightest; 2.0: the 8 m ceiling's limit
    dive_touch: float = 0.3      # chance that the spacing is the tightest, dive_vert[0] (else uniform in the range)
    dive_floor: float = 1.2      # lowest centre height of gate 5 (its frame bottom then 0.24 m above the ground)
    dive_lead: float = 8.0       # least plan distance (m) from the gate before gate 1 to gate 1: room to slow down
    dive_clear: float = 3.0      # least distance (m, 3D) between the course before gate 1 and the moved course after gate 5
    dive_tries: int = 4          # placements (gate, spacing) tried per course before it keeps no dive
    # multi-loop power loop (24 Dec 2026, owner: "a powerloop have multiple gates so it does multiple loops before exiting";
    # coursegen.add_mloop): the three-gate loop chained, all separate gates: x, x+1 above (flown backwards), x+2 beside x, x+3 above
    # again (flown backwards), x+4 beside x+2, ... so the drone flies mloop_loops loops, drifting sideways one spacing per loop.
    # Courses with a three-gate or same-gate loop get none. 0 = off, bit-identical (no random numbers drawn).
    mloop_share: float = 0.0     # share of courses (without a three-gate loop) with one multi-loop element
    mloop_loops: tuple = (2, 3)  # loops per element, uniform over the integers in this range (2 new gates per loop)
    mloop_vert: tuple = (1.92, 4.0)  # centre spacing bottom -> top gate (pl3_touch: chance of exactly touching frames)
    mloop_lat: tuple = (1.92, 4.0)   # sideways drift per loop (centre spacing of the bottom gates)
    mloop_exit_deg: float = 60.0 # the leg from the last bottom gate to the next gate meets that gate's heading within this angle
    mloop_room: bool = False     # gen courses draw 2 x max loops fewer gates (instead of pl3_room's two), so the element always fits
    # 180-degree hairpins (24 Dec 2026; coursegen.add_hairpin): an inner gate A keeps its place and heading; a new gate B stands
    # hp_lat to one side (frames side by side at 2 m), hp_along ahead of A, facing back, so the drone turns 180 deg between them; the
    # rest of the course moves rigidly with B and leaves it hp_exit_deg away from the approach side. 0 = off, bit-identical.
    hp_share: float = 0.0        # share of courses with one hairpin (moving-obstacle and dive courses get none)
    hp_lat: tuple = (2.0, 8.0)   # sideways centre spacing A -> B (m), either side
    hp_along: tuple = (-1.0, 2.0)  # B's position along A's heading (m)
    hp_dz: float = 1.0           # B's height differs from A's by up to this (m)
    hp_exit_deg: tuple = (20.0, 60.0)  # the leg after B leaves this far from straight back, away from the approach
    hp_lead: float = 6.0         # least plan distance (m) from the gate before A to A
    hp_clear: float = 3.0        # least distance (m, 3D) between the course up to A and the moved course after B, away from the element
    hp_tries: int = 6            # placements tried per course
    hp_room: bool = False        # gen courses draw one gate fewer, so the hairpin's gate always fits
    # longer tracks (24 Dec 2026): a share of generator-1 courses draws long_gates gates instead; gates_hi caps the others
    long_share: float = 0.0      # 0 = off, bit-identical (no random numbers drawn)
    long_gates: tuple = (15, 20) # inclusive range of base gates on those courses (elements add theirs); capped by the room left
    gates_hi: int = 0            # > 0: the other generator-1 courses draw at most this many base gates (else from max_gates)
    sample_chunk: int = 1024     # courses generated per batch when sampling (lower it on 16 GB machines; 1024 = as before; from tilt2 4fff44f)
    old_max_gates: int = 0       # > 0: the original sampler (old_share courses) draws at most this many gates instead of max_gates
    pad_gates: int = 0           # > the gates sampled: state tensors get this many gate columns (unused ones off), so that layouts
                                 # with more gates, e.g. recorded flights for demo starts, can be written into the same state
    # loop-de-loop (24 Dec 2026, owner; coursegen.add_ldl): one vertical 360-degree loop with five gates at its quarter points, in
    # order: G1 at the bottom (an existing gate, upright, flown forward), G2 on the rising side lying flat (pitch +90 deg, flown
    # upwards), G3 at the top (upright, facing back: flown backwards, inverted), G4 on the falling side lying flat (pitch -90 deg, flown
    # downwards), G5 at the bottom again (upright, flown forward), drifted ldl_lat sideways (corkscrew, like pl3) and ldl_fwd forward
    # so that it never coincides with G1; G2-G4 take 1/4, 1/2, 3/4 of the drift. 0 = off, bit-identical (no random numbers drawn).
    ldl_share: float = 0.0       # share of courses (with four spare gate columns) with one loop-de-loop
    ldl_radius: tuple = (1.6, 2.8)   # loop radius R (m): G2 / G4 stand R above G1 and R ahead / behind it, G3 2 R above (coursegen.ldl_ok)
    ldl_lat: tuple = (1.92, 3.0) # sideways drift G1 -> G5 (m; 1.92 = frames touching), left or right at random
    ldl_fwd: tuple = (0.0, 1.5)  # forward drift G1 -> G5 (m)
    ldl_lead: float = 8.0        # least plan distance (m) from the gate before G1 to G1, and from G5 to the gate after it
    ldl_exit_deg: float = 60.0   # the leg from G5 to the next gate meets that gate's heading within this angle
    ldl_tries: int = 4           # placements (gate, radius, drift) tried per course
    ldl_room: bool = False       # gen courses draw four gates fewer, so the element always fits
    # horizontal gates (24 Dec 2026; coursegen.add_hgate): ordinary gates turned flat (pitch +-90 deg), flown climbing (+90) or diving
    # (-90) through, at their place, the heading of the leg into them as yaw. 0 = off, bit-identical (no random numbers drawn).
    hg_share: float = 0.0        # share of courses with horizontal gates
    hg_gates: float = 0.3        # ... chance that each eligible gate (ordinary, not the finish, no neighbouring flat gate) is turned
    hg_max: int = 2              # ... at most this many per course
    hg_climb: float = 0.5        # ... share flown climbing (else diving)
    hg_turn: float = 1.5         # m: least radius of the quarter turns into and out of a horizontal gate (coursegen.hgate_ok)
    hg_rise: tuple = (1.5, 2.5)  # m: the gate stands this far (uniform per gate, >= hg_turn) above the approach height (climbing) or
                                 # below it (diving), so the drone comes in level and turns a quarter circle of that radius into
                                 # the vertical pass; the next gate is moved to the exit level (the same distance beyond the gate).
                                 # Version 2 (25 Dec): version 1 kept the gate near the approach height (65 % within 0.5 m) and the
                                 # next gate wherever it was, so most horizontal gates needed a dip-and-reverse; el1a passed < 1 %
    hg_lead: float = 6.0         # least plan distance (m) to the gates before and after
    # vertically moving blocks (24 Dec 2026; coursegen.add_vmotion): floating boxes bob up and down, z(t) = cz + a sin(w t + phase),
    # plan position fixed (so every plan rule holds at every instant). Drawn after everything else; 0 = off, bit-identical.
    vmove_share: float = 0.0     # share of courses with such blocks
    vmove_frac: float = 0.7      # ... share of their floating boxes (without plan motion) that bob
    vmove_amp: tuple = (0.3, 1.2)    # m, amplitude (capped: 0.3 m above the ground, 0.2 m under the ceiling)
    vmove_speed: tuple = (0.3, 1.2)  # m/s, peak vertical speed a w
    # sliding gates (24 Dec 2026; coursegen.add_gate_motion): ordinary upright gates slide side to side (along their opening's left
    # edge) or up and down, no rotation: centre(t) = c + a sin(w t + phase). The pass rule uses the gate's position at the crossing
    # (course.py MOVING GATES). Drawn after everything else; 0 = off, bit-identical.
    mg_share: float = 0.0        # share of courses with sliding gates (not on courses whose obstacles move in plan)
    mg_gates: float = 0.4        # ... chance per eligible gate (ordinary, upright, not the finish, not next to an element)
    mg_vert: float = 0.4         # ... share sliding up and down (else sideways)
    mg_travel: tuple = (0.5, 2.0)    # m, full travel (2 a); capped where obstacles or the ground / ceiling are near
    mg_period: tuple = (2.0, 5.0)    # s


# Named TrackCfg presets (TrackCfg(**PRESETS[name]); scripts/train.py --preset NAME).
# pl3_family: the shared course family of the "time to learn the three-gate power loop" experiment (20 Dec 2026): short generator-1
# courses of 5-6 gates (3-4 drawn, then the element's two new gates) that contain one three-gate power loop, left/right 50/50, full
# spacing range (1.92 m touching .. 5 m, each axis touching with chance 0.3), normal obstacle density. The difficulty curriculum
# (set_curriculum) is the only curriculum: it scales the number of gates, turns, gate heights and obstacles as usual. The spacings
# and the element's share are not ramped.
PRESETS = {
    "pl3_family": dict(gen=1, min_gates=3, max_gates=6, pl3_share=1.0, pl3_room=True, ref_inflate=0.7, ref_inflate_min=0.35),
}


@dataclass
class TrackState(CourseState):   # gate_* (N,G), cyl_* (N,2G), box_* (N,G); gates from n_gates on are copies far below ground
    n_gates: torch.Tensor = None     # (N,)
    gate_last: torch.Tensor = None   # (N,G) 1 for the finish gate; the renderer paints it blue and all others orange, unless cfg.marks
    mate: torch.Tensor = None        # (N,G) long: column of the gate standing beside this one (crossover partner or decoy), -1: none
    decoy_num: torch.Tensor = None   # (N,G) number shown by a decoy in this column (decoys sit in columns >= n_gates), 0: not a decoy

    def __post_init__(self):         # states made without companions: none
        super().__post_init__()
        if self.mate is None:
            self.mate = torch.full(self.gate_yaw.shape, -1, dtype=torch.long, device=self.gate_yaw.device)
        if self.decoy_num is None:
            self.decoy_num = torch.zeros_like(self.gate_yaw)


@dataclass
class MovingTrackState(TrackState):
    """A TrackState whose obstacles may move: each slot slides along a straight segment in plan view,
    xy(t) = c + a sin(w t + phase), t the time since the episode began. *_mv (N,S,4) holds (a_x, a_y, w, phase); a = 0 is static.
    cyl_xy and box_pos hold the position at the current time (Track.advance) and are what everything else reads."""
    cyl_c: torch.Tensor = None     # (N,2G) centre of the motion
    cyl_mv: torch.Tensor = None    # (N,2G,4)
    box_c: torch.Tensor = None     # (N,G,2)
    box_mv: torch.Tensor = None    # (N,G,4)
    # 24 Dec 2026 (absent in older saved states: filled as standing still). Boxes bobbing up and down: z(t) = box_cz + a sin(w t + phase),
    # box_zmv (N,G,3) = (a, w, phase), a = 0 still. Sliding gates: centre(t) = gate_c + (a_x, a_y, a_z) sin(w t + phase), gate_mv (N,G,5).
    # Only slots / gates with a != 0 are rewritten by Track.advance, so builders that move standing ones need no sync.
    box_cz: torch.Tensor = None    # (N,G)
    box_zmv: torch.Tensor = None   # (N,G,3)
    gate_c: torch.Tensor = None    # (N,G,3)
    gate_mv: torch.Tensor = None   # (N,G,5)

    def __post_init__(self):
        super().__post_init__()
        if self.box_cz is None:
            self.box_cz = self.box_pos[..., 2].clone()
        if self.box_zmv is None:
            self.box_zmv = torch.zeros(*self.box_pos.shape[:2], 3, dtype=self.box_pos.dtype, device=self.box_pos.device)
        if self.gate_c is None:
            self.gate_c = self.gate_pos.clone()
        if self.gate_mv is None:
            self.gate_mv = torch.zeros(*self.gate_pos.shape[:2], 5, dtype=self.gate_pos.dtype, device=self.gate_pos.device)


def as_moving(st: TrackState) -> MovingTrackState:
    """The same courses as a MovingTrackState with every obstacle standing still (returns st if it already is one)."""
    if isinstance(st, MovingTrackState):
        return st
    z = lambda x: torch.zeros(*x.shape[:2], 4, dtype=x.dtype, device=x.device)
    return MovingTrackState(**vars(st), cyl_c=st.cyl_xy, cyl_mv=z(st.cyl_xy), box_c=st.box_pos[..., :2], box_mv=z(st.box_pos))


def zmotion_at(cz, zmv, t):
    """Heights and vertical velocities of bobbing boxes: cz (N,S), zmv (N,S,3), t broadcastable to (N,S) -> z, vz (N,S)."""
    ph = zmv[..., 1] * t + zmv[..., 2]
    return cz + zmv[..., 0] * ph.sin(), zmv[..., 0] * zmv[..., 1] * ph.cos()


def gate_motion_at(c, mv, t):
    """Centres and velocities of sliding gates: c (N,G,3), mv (N,G,5), t broadcastable to (N,G) -> pos, vel (N,G,3)."""
    ph = mv[..., 3] * t + mv[..., 4]
    return c + mv[..., :3] * ph.sin()[..., None], mv[..., :3] * (mv[..., 3] * ph.cos())[..., None]


def motion_at(c, mv, t):
    """Positions and velocities of moving slots: c (N,S,2), mv (N,S,4), t broadcastable to (N,S) -> xy, v (N,S,2)."""
    ph = mv[..., 2] * t + mv[..., 3]
    return c + mv[..., :2] * ph.sin()[..., None], mv[..., :2] * (mv[..., 2] * ph.cos())[..., None]


def per_leg(st: TrackState) -> tuple[int, int]:
    """(cylinder slots, box slots) per leg of a state: cylinders C k .. C k + C - 1 and boxes B k .. B k + B - 1 belong to leg k."""
    G = st.gate_yaw.shape[1]
    return st.cyl_r.shape[1] // G, st.box_yaw.shape[1] // G


def leg_obstacles(st: TrackState):
    """Every obstacle slot grouped by leg, boxes first: xy (N,G,L,2), bounding radius R, on, zlo, zhi (N,G,L), is_box (L,)."""
    N, G = st.gate_yaw.shape
    C, B = per_leg(st)
    g = lambda x: x.reshape(N, G, -1, *x.shape[2:])
    cat = lambda b, c: torch.cat((g(b), g(c)), 2)
    xy = cat(st.box_pos[..., :2], st.cyl_xy)
    R = cat(st.box_half[..., :2].norm(dim=-1), st.cyl_r)
    on = cat(st.box_on, st.cyl_on)
    zlo = cat(st.box_pos[..., 2] - st.box_half[..., 2], torch.zeros_like(st.cyl_h))
    zhi = cat(st.box_pos[..., 2] + st.box_half[..., 2], st.cyl_h)
    is_box = torch.arange(B + C, device=xy.device) < B
    return xy, R, on, zlo, zhi, is_box


def pad_state(st: TrackState, cols) -> TrackState:
    """The same courses with `cols` gate columns (2 cols cylinder and cols box slots): added gates lie far below ground, added
    obstacles are off. Returns st itself if it is wide enough."""
    G = st.gate_yaw.shape[1]
    if cols <= G:
        return st
    k = cols - G
    C, B = per_leg(st)
    def more(x, per_gate, fill):
        shape = (x.shape[0], k * per_gate, *x.shape[2:])
        return torch.cat((x, torch.full(shape, fill, dtype=x.dtype, device=x.device)), 1)
    out = {}
    for name, x in vars(st).items():
        if name.startswith("cyl_"):
            out[name] = more(x, C, False if name == "cyl_on" else 0.1)
        elif name.startswith("box_"):
            out[name] = more(x, B, False if name == "box_on" else 0.1 if name == "box_half" else 0.0)
        elif name in ("gate_yaw", "gate_last", "decoy_num", "gate_pitch", "gate_roll"):
            out[name] = more(x, 1, 0.0)
        elif name == "mate":
            out[name] = more(x, 1, -1)
        elif name in ("gate_pos", "gate_c"):
            far = torch.tensor([0.0, 0.0, -500.0], device=x.device).expand(x.shape[0], k, 3)
            out[name] = torch.cat((x, far), 1)
        elif name == "gate_mv":
            out[name] = more(x, 1, 0.0)
        else:
            out[name] = x
    return type(st)(**out)


def cfg_tilted(cfg) -> bool:
    """True if courses made with this config can have tilted gates (random ones, dives, or a ready-made layout with some)."""
    if getattr(cfg, "tilt_share", 0) > 0 or getattr(cfg, "dive_share", 0) > 0:
        return True
    lay = getattr(cfg, "layout", None)
    return lay is not None and bool((lay.gate_pitch.abs() + lay.gate_roll.abs()).sum() > 0)


def cfg_loops(cfg) -> bool:
    """True if courses made with this config can list a gate twice in a row (power loop)."""
    if getattr(cfg, "loop_share", 0) > 0:
        return True
    lay = getattr(cfg, "layout", None)
    return lay is not None and bool(loop_legs(lay).any())


def loop_legs(st):
    """(N,G) bool: leg k (from gate k-1 to gate k) is a power loop, gate k standing where gate k-1 stands (same gate again)."""
    p = st.gate_pos
    same = (p[:, 1:] - p[:, :-1]).abs().amax(-1) < 0.05
    real = torch.arange(1, p.shape[1], device=p.device)[None] < st.n_gates[:, None]
    return torch.cat((torch.zeros_like(same[:, :1]), same & real), 1)


def pl3_legs(st):
    """(N,G) bool: leg k (gate k-1 to gate k) is inside a three-gate power loop (x -> x+1 or x+1 -> x+2), a multi-loop or a split-S,
    or is a 180-degree hairpin (hairpin_legs): the two gates stand less than 8.5 m apart in plan view and face opposite ways (ordinary
    legs turn at most 70 degrees, so no ordinary leg qualifies; the threshold was 6 m before the hairpins, the same legs). A crossover pair flown one after
    the other (companions.py: gate k's mate is gate k-1, e.g. a flipped "next gate" pair) is not an element leg."""
    p, y = st.gate_pos, st.gate_yaw
    close = (p[:, 1:, :2] - p[:, :-1, :2]).norm(dim=-1) < 8.5     # 6 m until the hairpins (24 Dec; up to 8.25 m): no other leg type qualifies
    opp = torch.cos(y[:, 1:] - y[:, :-1]) < -0.866
    real = torch.arange(1, p.shape[1], device=p.device)[None] < st.n_gates[:, None]
    # legs touching a flat gate (dives, loop-de-loops, horizontal gates: dive_legs) are not loop legs; no element before them had such legs
    return torch.cat((torch.zeros_like(close[:, :1]), close & opp & real & ~_mated_legs(st)), 1) & ~dive_legs(st)


def hairpin_legs(st):
    """(N,G) bool: leg k is a 180-degree hairpin (coursegen.add_hairpin): an element leg (pl3_legs) between gates at nearly the same
    height (|dz| < 1.5 m; a loop's or split-S's legs climb or drop at least 1.92 m) and at least 1.9 m apart in plan view."""
    p = st.gate_pos
    flat = (p[:, 1:, 2] - p[:, :-1, 2]).abs() < 1.5
    wide = (p[:, 1:, :2] - p[:, :-1, :2]).norm(dim=-1) >= 1.9
    return pl3_legs(st) & torch.cat((torch.zeros_like(flat[:, :1]), flat & wide), 1)


def element_runs(st):
    """Per course, the loop elements as gate columns: (first, last) of the first run of consecutive loop legs (pl3_legs minus split-S
    and hairpin legs): first = gate x, last = the final bottom gate (x + 2 for a three-gate loop, x + 2 L for L loops); -1 where none.
    Also the number of loops in that run."""
    el = pl3_legs(st) & ~split_legs(st) & ~hairpin_legs(st)
    N, G = el.shape
    has = el.any(1)
    first = el.float().argmax(1)                                  # first loop leg (gate x + 1)
    col = torch.arange(G, device=el.device)[None]
    after = (col >= first[:, None]) & ~el                         # first non-loop leg at or after it ends the run
    end = torch.where(after.any(1), after.float().argmax(1), torch.full_like(first, G))
    x = torch.where(has, first - 1, -1)
    last = torch.where(has, end - 1, -1)
    return x, last, torch.where(has, (last - x) // 2, 0)


def _mated_legs(st):
    """(N,G-1) bool: gate k (k >= 1) has gate k-1 as its companion (TrackState.mate)."""
    mate = getattr(st, "mate", None)
    if mate is None:
        return torch.zeros(st.gate_yaw.shape[0], st.gate_yaw.shape[1] - 1, dtype=torch.bool, device=st.gate_yaw.device)
    return mate[:, 1:] == torch.arange(st.gate_yaw.shape[1] - 1, device=mate.device)[None]


def split_legs(st):
    """(N,G) bool: leg k (gate k-1 to gate k) is a split-S: gate k-1 stands at least 1.8 m above gate k, within 0.8 m of it in plan
    view, and they face opposite ways. (pl3_legs is True on these legs as well, so the three-gate loop's frame, shaping and cost
    rules apply to them.)"""
    p, y = st.gate_pos, st.gate_yaw
    plan = (p[:, 1:, :2] - p[:, :-1, :2]).norm(dim=-1) < 0.8
    down = (p[:, :-1, 2] - p[:, 1:, 2]) > 1.8
    opp = torch.cos(y[:, 1:] - y[:, :-1]) < -0.866
    real = torch.arange(1, p.shape[1], device=p.device)[None] < st.n_gates[:, None]
    return torch.cat((torch.zeros_like(plan[:, :1]), plan & down & opp & real & ~_mated_legs(st)), 1)


def flat_gates(st):
    """(N,G) bool: real gates lying flat (|pitch| > 60 deg; the dive's gates 2-4, flown straight down)."""
    real = torch.arange(st.gate_yaw.shape[1], device=st.gate_yaw.device)[None] < st.n_gates[:, None]
    return (st.gate_pitch.abs() > math.radians(60.0)) & real


def dive_legs(st):
    """(N,G) bool: leg k (gate k-1 to gate k) belongs to a dive: gate k or gate k-1 lies flat (flat_gates). For a dive at gate 1 =
    column j these are legs j+1 (gate 1 -> 2) to j+4 (gate 4 -> 5)."""
    f = flat_gates(st)
    prev = torch.cat((torch.zeros_like(f[:, :1]), f[:, :-1]), 1)
    real = torch.arange(f.shape[1], device=f.device)[None] < st.n_gates[:, None]
    return (f | prev) & real & (torch.arange(f.shape[1], device=f.device)[None] > 0)


def ldl_first(st):
    """(N,) column of G1 of the first loop-de-loop (coursegen.add_ldl) of every course, -1 where none: gate j upright, j+1 flat flown
    upwards (pitch > 60 deg), j+2 upright facing opposite to j, j+3 flat flown downwards (pitch < -60 deg), j+4 upright, all real."""
    p, y = st.gate_pitch, st.gate_yaw
    N, G = p.shape
    if G < 5:
        return torch.full((N,), -1, dtype=torch.long, device=p.device)
    up, dn, flat = p > math.radians(60.0), p < -math.radians(60.0), p.abs() > math.radians(60.0)
    sh = lambda x, i: x[:, i:G - 4 + i]
    hit = (~sh(flat, 0) & sh(up, 1) & ~sh(flat, 2) & sh(dn, 3) & ~sh(flat, 4) & (torch.cos(sh(y, 2) - sh(y, 0)) < -0.866)
           & (torch.arange(4, G, device=p.device)[None] < st.n_gates[:, None]))
    return torch.where(hit.any(1), hit.float().argmax(1), -1)


def ldl_gates(st):
    """(N,G) bool: the five gates of the first loop-de-loop of every course."""
    j = ldl_first(st)
    col = torch.arange(st.gate_yaw.shape[1], device=j.device)[None]
    return (j[:, None] >= 0) & (col >= j[:, None]) & (col <= j[:, None] + 4)


def hgates(st):
    """(N,G) bool: horizontal gates (coursegen.add_hgate): flat gates with no flat neighbour that are not part of a loop-de-loop."""
    f = flat_gates(st)
    z = torch.zeros_like(f[:, :1])
    nb = torch.cat((z, f[:, :-1]), 1) | torch.cat((f[:, 1:], z), 1)
    return f & ~nb & ~ldl_gates(st)


def dive_gates(st):
    """(N,G) bool: the five gates of every dive (gate 1 before the first flat gate, the flat ones, gate 5 after them)."""
    d = dive_legs(st)
    return d | torch.cat((d[:, 1:], torch.zeros_like(d[:, :1])), 1)


def _box_sd(p, pos, half, yaw):
    """Signed distance from points p (N,3) to yawed boxes (N,K): centre pos (N,K,3), half extents half (N,K,3), yaw (N,K)."""
    rel = p[:, None] - pos
    c, s = yaw.cos(), yaw.sin()
    loc = torch.stack((rel[..., 0] * c + rel[..., 1] * s, rel[..., 1] * c - rel[..., 0] * s, rel[..., 2]), -1)
    q = loc.abs() - half
    return torch.where(q.amax(-1) < 0, q.amax(-1), torch.relu(q).norm(dim=-1))


def _gather(x, idx):
    return x.gather(1, idx.view(*idx.shape, *[1] * (x.dim() - 2)).expand(*idx.shape, *x.shape[2:]))


class Track(Course):
    LEG_POINTS = 8

    def __init__(self, num_envs, device, cfg: TrackCfg | None = None, seed: int = 0):
        self.num_envs, self.device = num_envs, torch.device(device)
        self.cfg = cfg = cfg or TrackCfg()
        self.G = cfg.layout.gate_yaw.shape[1] if cfg.layout else cfg.fixed_gates or cfg.max_gates
        self.D = cfg.decoy_max if cfg.decoy_p > 0 and not cfg.layout else 0     # decoy columns, after all others
        self.cols = max(self.G, cfg.pad_gates) + self.D   # gate columns of the state; G is what layouts are sampled with
        self.companions = (cfg.pair_p > 0 or cfg.decoy_p > 0 or cfg.wrong_gate
                           or (cfg.layout is not None and bool((getattr(cfg.layout, "mate", None) is not None) and (cfg.layout.mate >= 0).any())))
        if self.companions and not cfg.wrong_gate:
            import dataclasses
            self.cfg = cfg = dataclasses.replace(cfg, wrong_gate=True)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)
        self._lo = torch.tensor(cfg.bounds_lo, dtype=torch.float32, device=self.device)
        self._hi = torch.tensor(cfg.bounds_hi, dtype=torch.float32, device=self.device)
        self._far = torch.tensor((cfg.far, 0.0, 0.0, cfg.far), device=self.device)
        self._sub_t = {}
        self.bank = self.bank_level = self.pick_idx = self.bank_ref = None
        self._ref_cache = None          # (state, path) of the last coursegen sample, whose routes were made while validating it
        self.vel = None                 # moving obstacles: (cyl (N,S,2), box (N,S,2)) plan-view velocities at the current time
        # tilted gates: checks and observations use the pitch/roll frame; otherwise the original yaw-only code (bit-identical)
        self.tilted = cfg_tilted(cfg)
        self.loops = cfg_loops(cfg)
        self.pl3 = getattr(cfg, "pl3_share", 0) > 0 or getattr(cfg, "split_share", 0) > 0 or getattr(cfg, "mloop_share", 0) > 0 or getattr(cfg, "hp_share", 0) > 0 or (getattr(cfg, "layout", None) is not None and bool(pl3_legs(cfg.layout).any()))     # power loops: the loop rule in check, a loop leg's own frame (else the code as before)
        # dives: flat gates (checks in the tilted frame, nearest two gates' frames tested, a dive leg's own frame)
        self.dive = (getattr(cfg, "dive_share", 0) > 0 or getattr(cfg, "ldl_share", 0) > 0 or getattr(cfg, "hg_share", 0) > 0
                     or (getattr(cfg, "layout", None) is not None and bool(dive_legs(cfg.layout).any())))   # loop-de-loops and horizontal
                                                                                                          # gates have flat gates too
        lay = getattr(cfg, "layout", None)
        # bobbing boxes and sliding gates: checks, advance and the live route follow them (else the code as before)
        self.vbox = getattr(cfg, "vmove_share", 0) > 0 or (isinstance(lay, MovingTrackState) and bool(lay.box_zmv[..., 0].abs().sum() > 0))
        self.mgates = getattr(cfg, "mg_share", 0) > 0 or (isinstance(lay, MovingTrackState) and bool(lay.gate_mv[..., :3].abs().sum() > 0))
        self.gate_vel = None            # sliding gates: (N,G,3) velocities at the current time (critic input, EnvCfg.priv_gate_vel)
        self.state: TrackState = self.sample(torch.zeros(num_envs, device=self.device))
        self.ref = self._ref(self.state)     # (N,G,K,2) reference polyline of every leg, or None
        from .metal import compiled
        self._reset_from_bank = compiled(self._reset_from_bank, self.device)

    # ------------------------------------------------------------------ layout
    def build_bank(self, levels: torch.Tensor):
        self.bank, self.bank_level = self.sample(levels), levels
        self.bank_ref = self._ref(self.bank)

    def _ref(self, st):
        """Per leg, the polyline of the shortest route around the obstacles (refpath.reference), as (N,G,ref_points,2)."""
        if not self.cfg.ref_path:
            return None
        if self._ref_cache is not None and self._ref_cache[0] is st:
            return self._ref_cache[1]
        from .refpath import reference
        path = reference(st, inflate=self.cfg.ref_inflate, drone_radius=self.cfg.drone_radius, gate_half=self.cfg.gate_half,
                         inflate_min=self.cfg.ref_inflate_min or None)["path"]
        return self.thin(path)

    def thin(self, path):
        K, k = path.shape[2], self.cfg.ref_points
        if K > k:
            path = path[:, :, torch.linspace(0, K - 1, k, device=path.device).round().long()]
        elif K < k:
            path = torch.cat((path[:, :, :1].expand(-1, -1, k - K, -1), path), 2)
        return path

    def pick(self) -> torch.Tensor:
        """Choose a bank layout per env for the next reset; returns their difficulties."""
        self.pick_idx = torch.randint(len(self.bank_level), (self.num_envs,), generator=self.gen, device=self.device)
        return self.bank_level[self.pick_idx]

    def reset(self, mask, difficulty):
        if self.pick_idx is not None and type(self.bank) is type(self.state):    # the common case: pure gathers, compiled with
            idx, self.pick_idx = self.pick_idx, None                            # DRONERL_COMPILE=1
            self._reset_from_bank(mask, idx)
            return
        if self.pick_idx is not None:
            new = type(self.bank)(**{k: v[self.pick_idx] for k, v in vars(self.bank).items()})
            ref = self.bank_ref[self.pick_idx] if self.bank_ref is not None else None
            self.pick_idx = None
        else:
            new = self.sample(difficulty)
            ref = self._ref(new)
        if isinstance(new, MovingTrackState) and not isinstance(self.state, MovingTrackState):
            self.state = as_moving(self.state)      # the moving tier was switched on during training
        elif isinstance(self.state, MovingTrackState) and not isinstance(new, MovingTrackState):
            new = as_moving(new)                    # static courses written into a moving-capable state get no motion
        for k, v in vars(new).items():
            o = getattr(self.state, k)
            setattr(self.state, k, torch.where(mask.view(-1, *([1] * (v.dim() - 1))), v, o))
        if ref is not None:
            self.ref = torch.where(mask.view(-1, 1, 1, 1), ref, self.ref)

    def _reset_from_bank(self, mask, idx):
        """reset() from bank layouts idx (N,) where mask is True (bank and state of the same type)."""
        for k, v in vars(self.bank).items():
            o = getattr(self.state, k)
            setattr(self.state, k, torch.where(mask.view(-1, *([1] * (v.dim() - 1))), v[idx], o))
        if self.bank_ref is not None:
            self.ref = torch.where(mask.view(-1, 1, 1, 1), self.bank_ref[idx], self.ref)

    def sample(self, difficulty, chunk=None) -> TrackState:
        chunk = chunk or getattr(self.cfg, "sample_chunk", 1024)
        if self.cfg.layout:
            i = torch.arange(len(difficulty), device=self.device) % len(self.cfg.layout.n_gates)
            st = pad_state(type(self.cfg.layout)(**{k: v.to(self.device)[i] for k, v in vars(self.cfg.layout).items()}), self.cols)
            if self.cfg.layout_ref is not None and self.cols == self.G:
                self._ref_cache = (st, self.thin(self.cfg.layout_ref.to(self.device)[i]))
            return st
        assert self.cfg.gen or (self.cfg.tilt_share == 0 and self.cfg.loop_share == 0 and self.cfg.pl3_share == 0 and self.cfg.split_share == 0
                                and self.cfg.dive_share == 0 and self.cfg.mloop_share == 0 and self.cfg.hp_share == 0
                                and self.cfg.long_share == 0), \
            "tilted gates and loops come with generator 2"
        if self.cfg.gen:
            from .coursegen import sample
            parts = [sample(self, d) for d in difficulty.to(torch.float32).clamp(0, 1).split(chunk)]
            st = pad_state(type(parts[0][0])(**{k: torch.cat([getattr(p, k) for p, _, _ in parts]) for k in vars(parts[0][0])}), self.cols)
            if self.cfg.ref_path and self.cols == self.G + self.D:
                ref = torch.cat([r for _, r, _ in parts])
                if self.D:                              # decoy columns are not legs: repeat the last column, as unused legs do
                    ref = torch.cat((ref, ref[:, -1:].expand(-1, self.D, -1, -1)), 1)
                self._ref_cache = (st, ref)
            info = {k: torch.cat([i[k] for _, _, i in parts]) for k in ("density", "elements", "patterns")}
            rej = sum(i["rejected"] for _, _, i in parts)
            self.gen_stats = dict(info=info, rejected=self.gen_stats["rejected"] + rej if hasattr(self, "gen_stats") else rej, last_rejected=rej)
            return self._companions(st)
        parts = [vars(self._level(self._sample_chunk(d), d)) for d in difficulty.to(torch.float32).clamp(0, 1).split(chunk)]
        st = pad_state(TrackState(**{k: torch.cat([p[k] for p in parts]) for k in parts[0]}), self.cols)
        return self._companions(st)

    def _level(self, st, d):
        """Replace a level_share of the courses by level courses (drawn last, so the others are unchanged; off at 0)."""
        if self.cfg.level_share <= 0:
            return st
        lev = torch.rand(d.shape[0], generator=self.gen, device=self.device) < self.cfg.level_share
        so = self._sample_chunk(d, level=True)
        if type(so) is not type(st):
            from .track import as_moving
            st, so = as_moving(st), as_moving(so)
        return type(st)(**{k: torch.where(lev.view(-1, *[1] * (v.dim() - 1)), getattr(so, k), v) for k, v in vars(st).items()})

    def _companions(self, st):
        """Gate pairs and decoys (companions.add), drawn last so that courses without them are unchanged. Legs whose route had
        to change get the facing-aware route found while validating them in the reference path."""
        if not (self.cfg.pair_p > 0 or self.cfg.decoy_p > 0):
            return st
        from .companions import add
        base = self._ref_cache[1] if self._ref_cache is not None and self._ref_cache[0] is st else None
        new, legs, routes, info = add(st, self.cfg, self.gen, base_ref=base)
        self.comp_stats = info
        if self.cfg.ref_path:
            ref = base if base is not None else self._ref(new)
            self._ref_cache = (new, torch.where(legs[..., None, None], self.thin(routes), ref))
        return new

    def _route(self, d, n_gates, tries=12, level=None):
        """One attempt per env at a route, grown leg by leg: each leg takes the first of `tries` random turns and lengths
        that stays clear of the earlier legs and fits the arena. Returns validity and start, gates, headings, leg points."""
        cfg, N, G, P, dev = self.cfg, d.shape[0], self.G, self.LEG_POINTS, self.device
        fused = use_fused(dev)
        rand = lambda *s: torch.rand(N, *s, generator=self.gen, device=dev)
        lerp = lambda ab: (ab[0] + (ab[1] - ab[0]) * d)[:, None]
        t = (torch.arange(P, device=dev) / (P - 1)).view(-1, 1)
        room = (self._hi - self._lo)[:2] - 24                                      # 12 m run-off on every side
        # easy but long courses must turn more than the difficulty asks for, or they would not fit the arena
        turn = torch.deg2rad(torch.maximum(lerp(cfg.turn_deg), (6.0 * (n_gates[:, None] - 10)).clamp(0, 70)))
        if level is not None:                                                      # level courses: gentle turns
            turn = torch.where(level[:, None], turn.clamp(max=math.radians(cfg.level_turn_deg)), turn)
        w = torch.arange(tries, 0, -1, device=dev, dtype=torch.float32)
        p, head = [torch.zeros(N, 2, device=dev)], []
        pts = torch.zeros(N, G, P, 2, device=dev)
        lo = hi = p[0]
        ok = torch.ones(N, dtype=torch.bool, device=dev)
        for k in range(G):
            u = rand(tries, 2)
            if k == 0:
                h, L = 2 * math.pi * u[..., 0], 6.5 + 3 * u[..., 1]                # short run-up, as in the two-gate course
            else:
                h = head[-1][:, None] + turn * (2 * u[..., 0] - 1)
                L = lerp(cfg.leg_min) + (lerp(cfg.leg_max) - lerp(cfg.leg_min)) * u[..., 1]
            step = L[..., None] * torch.stack((h.cos(), h.sin()), -1)              # (N,T,2)
            new = p[-1][:, None, None] + t * step[:, :, None]                      # (N,T,P,2)
            nlo, nhi = torch.minimum(lo[:, None], new[:, :, -1]), torch.maximum(hi[:, None], new[:, :, -1])
            legal = (nhi - nlo <= room).all(-1)
            if k >= 2:
                if fused:                   # one Metal kernel, bit-identical (metal.cdist_min)
                    gap = cdist_min(new.flatten(1, 2), pts[:, :k - 1].flatten(1, 2), P, (k - 1) * P)[..., 0]
                else:
                    gap = torch.cdist(new.flatten(1, 2), pts[:, :k - 1].flatten(1, 2)).view(N, tries, -1).amin(-1)
                legal &= gap >= cfg.leg_clear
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
        z = 1.7 + (zmid - 1.7) * d[:, None] + (0.2 + (zhalf - 0.2) * d[:, None]) * (2 * rand(G) - 1)
        if level is not None:                                                      # level courses: every gate at the first one's height
            z = torch.where(level[:, None], z[:, :1].expand_as(z), z)
        return ok, dict(p=p + off, head=head, z=z, pts=pts + off[:, None])

    def _sample_chunk(self, d, level=False) -> TrackState:
        """level=True: every course is a level course (TrackCfg.level_share)."""
        cfg, N, G, dev = self.cfg, d.shape[0], self.G, self.device
        rand = lambda *s: torch.rand(N, *s, generator=self.gen, device=dev)
        lerp = lambda ab: (ab[0] + (ab[1] - ab[0]) * d)[:, None]
        if cfg.fixed_gates:
            n = torch.full((N,), G, device=dev)
        else:
            hi = min(cfg.old_max_gates, cfg.max_gates) if cfg.old_max_gates else cfg.max_gates
            n = cfg.min_gates + (rand() * (1 + d * (hi - cfg.min_gates))).long().clamp(max=hi - cfg.min_gates)
        lk = dict(level=torch.ones(N, dtype=torch.bool, device=dev)) if level else {}     # subclasses with a fixed route take no level
        ok, r = self._route(d, n, **lk)
        for _ in range(200):
            if bool(ok.all()):
                break
            ok2, r2 = self._route(d, n, **lk)
            take = ok2 & ~ok
            r = {k: torch.where(take.view(-1, *[1] * (v.dim() - 1)), r2[k], v) for k, v in r.items()}
            ok = ok | ok2
        else:
            raise RuntimeError(f"no legal layout for {int((~ok).sum())} courses; enlarge the arena or soften the turns")
        p, head = r["p"], r["head"]
        k = torch.arange(G, device=dev)[None]
        on = k < n[:, None]
        last = k == n[:, None] - 1
        nxt = torch.cat((head[:, 1:], head[:, -1:]), 1)
        gate_yaw = torch.where(last, head, (head + nxt) / 2) + torch.deg2rad(lerp(cfg.yaw_jitter_deg)) * (2 * rand(G) - 1)
        gate_pos = torch.cat((p[:, 1:], r["z"][..., None]), -1)

        # obstacles: slots of leg j are boxes B j .. B j + B - 1, then cylinders C j .. C j + C - 1 (default: box j, cylinders 2j, 2j+1)
        C, B = cfg.leg_cyl, cfg.leg_box
        L = B + C
        S = L * G
        leg = torch.arange(S, device=dev) // L
        is_box = torch.arange(S, device=dev) % L < B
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
        nrm = torch.stack((-D[..., 1], D[..., 0]), -1) / D.norm(dim=-1, keepdim=True)
        P = A[:, :, None] + (0.22 + 0.56 * c[..., :1]) * D[:, :, None] + 3.4 * (c[..., 1:2] + c[..., 2:] - 1) * nrm[:, :, None]
        Re = R[..., None]
        legal = (P - p[:, None, None, 0]).norm(dim=-1) >= Re + cfg.start_clear
        frame = cfg.gate_half + cfg.gate_border + cfg.min_gap
        cg, sg = gate_yaw.cos(), gate_yaw.sin()
        Q = P.flatten(1, 2)                                                            # (N,S*T,2)
        rq = Re.expand(-1, -1, T).flatten(1)
        rel = Q[:, :, None] - gate_pos[:, None, :, :2]
        gx, gy = rel[..., 0] * cg[:, None] + rel[..., 1] * sg[:, None], rel[..., 1] * cg[:, None] - rel[..., 0] * sg[:, None]
        over = torch.relu(gx.abs() - cfg.gate_clear)
        good = (over * over + gy * gy >= (rq[..., None] + cfg.corridor_half) ** 2) & (gx * gx + gy * gy >= (rq[..., None] + frame) ** 2)
        legal &= (good | ~on[:, None]).all(-1).view(N, S, T)
        # out of the way of every other leg, so an obstacle that has left the window is not on the racing line
        dleg = (cdist_min(Q, r["pts"].flatten(1, 2), 1, r["pts"].shape[2]).view(N, S, T, G) if use_fused(dev) else
                torch.cdist(Q, r["pts"].flatten(1, 2)).view(N, S, T, G, -1).amin(-1))
        other = (leg[:, None] != k) & on[:, None]
        legal &= ((dleg >= Re[..., None] + 1.7) | ~other[:, :, None]).all(-1)
        want = (rand(S) < d[:, None]) & on[:, leg] & ((leg > 0) | (torch.arange(S, device=dev) % L == B))   # one slot on leg 0
        w = torch.arange(T, 0, -1, device=dev, dtype=torch.float32)
        xy, son = torch.zeros(N, S, 2, device=dev), torch.zeros(N, S, dtype=torch.bool, device=dev)
        for i in range(S):
            j0 = max(0, i - 3 * L)              # three legs back; leg_clear separates the rest
            l = legal[:, i]
            if i:
                q = ((P[:, i, :, None] - xy[:, None, j0:i]) ** 2).sum(-1)
                l = l & ((q >= (R[:, i, None] + R[:, j0:i] + cfg.min_gap)[:, None] ** 2) | ~son[:, None, j0:i]).all(-1)
            best = (l * w).argmax(1)
            xy[:, i] = P[:, i].gather(1, best[:, None, None].expand(-1, 1, 2)).squeeze(1)
            son[:, i] = l.any(1) & want[:, i]
        slots = torch.arange(S, device=dev)
        b, cy = slots[is_box], slots[~is_box]
        gate_pos = torch.where(on[..., None], gate_pos, torch.tensor([0.0, 0.0, -500.0], device=dev))
        st = TrackState(
            gate_pos=gate_pos, gate_yaw=gate_yaw, cyl_xy=xy[:, cy], cyl_r=cyl_r[:, cy], cyl_h=cyl_h[:, cy], cyl_on=son[:, cy],
            box_pos=torch.cat((xy[:, b], bz[:, b, None]), -1), box_half=half[:, b], box_yaw=(rand(B * G) * 2 - 1) * math.pi, box_on=son[:, b],
            start_pos=torch.cat((p[:, 0] + 0.3 * (2 * rand(2) - 1), 1.25 + 0.25 * (2 * rand(1) - 1)), 1),
            start_yaw=head[:, 0] + 0.15 * (2 * rand() - 1), n_gates=n, gate_last=last.float())
        if cfg.gap_share > 0:                   # drawn last, so courses without it are unchanged
            from .gaps import random_pairs
            st, _ = random_pairs(st, cfg, cfg.gap_share, self.gen)
        if cfg.move_share > 0:
            from .coursegen import add_motion
            st = add_motion(st, cfg, self.gen)
        return st

    # ------------------------------------------------------------------ moving obstacles
    @property
    def moving(self):
        return isinstance(self.state, MovingTrackState)

    def advance(self, t):
        """Move the obstacles of moving courses to their positions at time t (N,) since each episode began."""
        st = self.state
        if not isinstance(st, MovingTrackState):
            return
        cxy, cv = motion_at(st.cyl_c, st.cyl_mv, t[:, None])
        bxy, bv = motion_at(st.box_c, st.box_mv, t[:, None])
        bz = st.box_pos[..., 2:]
        if self.vbox:                   # bobbing boxes: only those with an amplitude are rewritten
            z, vz = zmotion_at(st.box_cz, st.box_zmv, t[:, None])
            bob = st.box_zmv[..., 0] != 0
            bz = torch.where(bob, z, bz[..., 0])[..., None]
            cv = torch.cat((cv, torch.zeros_like(cv[..., :1])), -1)
            bv = torch.cat((bv, torch.where(bob, vz, 0.0)[..., None]), -1)
        st.cyl_xy, st.box_pos = cxy, torch.cat((bxy, bz), -1)
        self.vel = (cv, bv)
        if self.mgates:                 # sliding gates
            gp, gv = gate_motion_at(st.gate_c, st.gate_mv, t[:, None])
            slide = (st.gate_mv[..., :3] != 0).any(-1)
            st.gate_pos = torch.where(slide[..., None], gp, st.gate_pos)
            self.gate_vel = torch.where(slide[..., None], gv, 0.0)

    def leg_moving(self, rows, legs):
        """(B,) True where leg legs[i] of env rows[i] has a switched-on obstacle that moves."""
        st = self.state
        C, B = per_leg(st)
        mc = (st.cyl_mv[..., :2].abs().sum(-1) > 0) & st.cyl_on
        mb = ((st.box_mv[..., :2].abs().sum(-1) > 0) | (st.box_zmv[..., 0] != 0)) & st.box_on
        out = (mc.index_select(0, rows).gather(1, C * legs[:, None] + torch.arange(C, device=rows.device)).any(1)
               | mb.index_select(0, rows).gather(1, B * legs[:, None] + torch.arange(B, device=rows.device)).any(1))
        if self.mgates:                 # a leg whose end gate (or the gate it leaves) slides
            sg = (st.gate_mv[..., :3] != 0).any(-1).index_select(0, rows)
            out = out | sg.gather(1, legs[:, None])[:, 0] | (sg.gather(1, (legs - 1).clamp(min=0)[:, None])[:, 0] & (legs > 0))
        return out

    def replan(self, rows, legs):
        """Live route (EnvCfg.route_replan): re-plan the reference route of leg legs[i] of env rows[i] from where the obstacles
        are now (refpath.leg_routes; current positions only, never velocities or future positions). Only legs with a moving
        obstacle are rewritten, so static legs keep exactly the route made with the layout. Sync-free."""
        from .refpath import leg_routes
        path, ok = leg_routes(self.state, rows, legs, self.cfg.ref_inflate, self.cfg.ref_inflate_min or None, K=self.ref.shape[2])
        use = ok & self.leg_moving(rows, legs)
        self.ref = self.ref.index_put((rows, legs), torch.where(use[:, None, None], path, self.ref[rows, legs]))

    # ------------------------------------------------------------------ checks
    def goal(self):
        return self.state.n_gates

    def check(self, path, next_gate, t0=None, dt=None):
        """t0 (N,), dt: on moving courses, the time at path[:, 0] and the time the path spans. Obstacles are then tested at the
        time of every sample of the sweep (their exact sinusoid), so the check stays exact for moving obstacles."""
        """Same rules and result as Course.check. The frame, cylinders and box near enough to touch are picked first."""
        st = self.state
        g, h = torch.minimum(next_gate, st.n_gates - 1), (next_gate - 1).clamp(min=0)
        here = path[:, 0]
        d2 = (st.gate_pos - here[:, None]).square().sum(-1)
        if self.companions or self.dive:    # a partner or decoy stands 1-4 m beside its gate; a dive's gates stand 0.6-2 m apart:
                                            # the nearest two can be touched or flown through
            gi = torch.cat((torch.stack((g, h), 1), d2.topk(2, largest=False).indices), 1)
        else:
            gi = torch.stack((g, h, d2.argmin(1)), 1)                                # gates stand metres apart: one can be touched
        far = lambda on, x: torch.where(on, x, 1e9)
        # obstacles stand min_gap apart, so the nearest two cylinders and box are all one can touch in a step
        dc = far(st.cyl_on, (st.cyl_xy - here[:, None, :2]).norm(dim=-1) - st.cyl_r)
        db = far(st.box_on, (st.box_pos[..., :2] - here[:, None, :2]).norm(dim=-1) - st.box_half[..., :2].norm(dim=-1))
        ci, bi = dc.topk(2, largest=False).indices, db.topk(1, largest=False).indices
        C, B = per_leg(st)
        if C != 2 or B != 1:        # dense courses: also every obstacle of the previous, current and next leg, whatever the distance
            legs = torch.stack((h, g, torch.minimum(g + 1, st.n_gates - 1)), 1)                  # (N,3)
            ci = torch.cat((ci, (C * legs[..., None] + torch.arange(C, device=g.device)).flatten(1)), 1)
            bi = torch.cat((bi, (B * legs[..., None] + torch.arange(B, device=g.device)).flatten(1)), 1)
        sub = self._select(gi, ci, bi)
        zero = torch.zeros_like(g)
        motion = None
        gmotion = None
        if isinstance(st, MovingTrackState) and t0 is not None:
            cc, cm, bc, bm = _gather(st.cyl_c, ci), _gather(st.cyl_mv, ci), _gather(st.box_c, bi), _gather(st.box_mv, bi)
            bz = _gather(st.box_pos, bi)[..., 2]
            if self.vbox:
                bcz, bzm = _gather(st.box_cz, bi), _gather(st.box_zmv, bi)

            def motion(tau):                    # tau (M,) in [0, 1] along the path -> (N,M,c,2), (N,M,b,3)
                t = (t0[:, None] + dt * tau[None])[..., None]
                z = bz[:, None].expand(-1, len(tau), -1)
                if self.vbox:
                    z = torch.where(bzm[:, None, :, 0] != 0, zmotion_at(bcz[:, None], bzm[:, None], t)[0], z)
                return motion_at(cc[:, None], cm[:, None], t)[0], torch.cat((motion_at(bc[:, None], bm[:, None], t)[0], z[..., None]), -1)
            if self.mgates:
                gc, gm, gcur = _gather(st.gate_c, gi), _gather(st.gate_mv, gi), _gather(st.gate_pos, gi)

                def gmotion(tau):               # tau (M,) -> centres (N,M,g,3) of the selected gates at those times
                    t = (t0[:, None] + dt * tau[None])[..., None]
                    slide = (gm[..., :3] != 0).any(-1)[:, None, :, None]
                    return torch.where(slide, gate_motion_at(gc[:, None], gm[:, None], t)[0], gcur[:, None])
        has_prev = next_gate >= 1
        wrong = exempt = None
        if self.companions:     # crossover mode: every gate but the next is wrong to fly through (course.py)
            other = gi[:, 1:]                                                           # the gate just passed and the nearest two
            gpos = _gather(st.gate_pos, g[:, None])
            same = (_gather(st.gate_pos, other) - gpos).abs().amax(-1) < 0.05            # a repeated gate is never wrong
            wrong = (torch.arange(1, gi.shape[1], device=g.device).expand(len(g), -1), (other != g[:, None]) & ~same,
                     (other == h[:, None]) & has_prev[:, None])
            exempt = has_prev & (_gather(st.mate, g[:, None])[:, 0] == h)              # the partner was just flown: loop back
        return self._check(path, sub, zero, zero + 1, next_gate < st.n_gates, has_prev, motion, wrong=wrong, exempt=exempt, tilt=self.tilted,
                           loops=self.loops, gmotion=gmotion)

    def _select(self, gi, ci, bi):
        s = self.state
        return CourseState(
            gate_pos=_gather(s.gate_pos, gi), gate_yaw=_gather(s.gate_yaw, gi),
            gate_pitch=_gather(s.gate_pitch, gi) if self.tilted else None, gate_roll=_gather(s.gate_roll, gi) if self.tilted else None,
            cyl_xy=_gather(s.cyl_xy, ci), cyl_r=_gather(s.cyl_r, ci), cyl_h=_gather(s.cyl_h, ci), cyl_on=_gather(s.cyl_on, ci),
            box_pos=_gather(s.box_pos, bi), box_half=_gather(s.box_half, bi), box_yaw=_gather(s.box_yaw, bi), box_on=_gather(s.box_on, bi),
            start_pos=s.start_pos, start_yaw=s.start_yaw)

    # ------------------------------------------------------------------ observation
    def window(self, next_gate, pos=None) -> CourseState:
        """Obstacles of the current and next leg in the slots the two-gate networks know: cylinders 0, 1 and box 0 lie beyond
        the next gate, cylinders 2, 3 and box 1 before it. On the last leg its own obstacles take the first slots.
        Dense courses (more slots per leg): of each leg the 2 cylinders and 1 box nearest to pos (N,3) in plan view (surface
        distance; switched-off slots last), the two cylinders kept in slot order so that they do not swap places."""
        st = self.state
        n = st.n_gates
        cur = torch.minimum(next_gate, n - 1)
        last = cur == n - 1
        x = torch.where(last, cur, cur + 1)
        C, B = per_leg(st)
        if C == 2 and B == 1:
            ci, bi = torch.stack((2 * x, 2 * x + 1, 2 * cur, 2 * cur + 1), 1), torch.stack((x, cur), 1)
        else:
            here = pos[:, None, None, :2]
            def nearest(legs, per, xy, r, on, k):
                idx = per * legs[:, :, None] + torch.arange(per, device=legs.device)                   # (N,2,per)
                d = (_gather(xy, idx.flatten(1)).view(*idx.shape, 2) - here).norm(dim=-1) - _gather(r, idx.flatten(1)).view(idx.shape)
                d = torch.where(_gather(on, idx.flatten(1)).view(idx.shape), d, 1e9)
                pick = d.topk(k, largest=False).indices.sort(-1).values                                # slot order
                return idx.gather(2, pick).flatten(1)
            legs = torch.stack((x, cur), 1)
            ci = nearest(legs, C, st.cyl_xy, st.cyl_r, st.cyl_on, 2)
            bi = nearest(legs, B, st.box_pos[..., :2], st.box_half[..., :2].norm(dim=-1), st.box_on, 1)
        w = self._select(torch.stack((cur, torch.minimum(cur + 1, n - 1)), 1), ci, bi)
        if self.vel is not None and isinstance(st, MovingTrackState):     # privileged (critic) input only
            w.cyl_v, w.box_v = _gather(self.vel[0], ci), _gather(self.vel[1], bi)
        keep = ~last[:, None]
        w.cyl_on = torch.cat((w.cyl_on[:, :2], w.cyl_on[:, 2:] & keep), 1)
        w.box_on = torch.cat((w.box_on[:, :1], w.box_on[:, 1:] & keep), 1)
        if self.companions and pos is not None:
            self._frames_into_boxes(w, cur, pos)
        return w

    FRAME_SEEN = 15.0       # m: partner and decoy frames farther than this are not shown as obstacles

    def _frames_into_boxes(self, w, cur, pos):
        """Crossover courses: the frames of partner and decoy gates (every gate with a mate, except the next gate itself) are
        solid obstacles the policy must see. Each is shown as a floating box filling the frame and its opening (half extents
        depth/2, outer, outer; the gate's yaw) in the two box slots of the window: of the window's two boxes and the two nearest
        such frames, the two nearest (surface distance) are kept, a kept box in its own slot, frames in the others. Courses
        without companions are unchanged, so trained networks see exactly what they saw before. self.frames_shown and
        self.boxes_displaced (N,) count what happened at this step."""
        st, cfg = self.state, self.cfg
        N, G = st.gate_yaw.shape
        outer = cfg.gate_half + cfg.gate_border
        half = torch.tensor([cfg.gate_depth / 2, outer, outer], device=pos.device)
        col = torch.arange(G, device=pos.device)
        cand = (st.mate >= 0) & (col[None] != cur[:, None])
        inf = torch.tensor(float("inf"), device=pos.device)
        sd = _box_sd(pos, st.gate_pos, half.expand(N, G, 3), st.gate_yaw)
        sd = torch.where(cand & (sd < self.FRAME_SEEN), sd, inf)
        fv, fi = sd.topk(2, largest=False)                                                  # (N,2) nearest frames
        bsd = torch.where(w.box_on, _box_sd(pos, w.box_pos, w.box_half, w.box_yaw), inf)  # (N,2) window boxes
        allv = torch.cat((bsd, fv), 1)                                                     # box0, box1, f1, f2
        four = torch.arange(4, device=pos.device)
        rank = (allv[:, None, :] < allv[:, :, None]).sum(-1) + ((allv[:, None, :] == allv[:, :, None])
                                                               & (four[None, :] < four[:, None])[None]).sum(-1)
        sel = (rank < 2) & torch.isfinite(allv)
        k1 = ~sel[:, 1]                                                                    # slot 1 (current leg) takes f1
        use = torch.stack((~sel[:, 0], k1), 1)
        pick = torch.stack((torch.where(k1, 1, 0), torch.zeros_like(k1, dtype=torch.long)), 1)   # which frame per slot
        fcol, fval = fi.gather(1, pick), fv.gather(1, pick)
        fon = torch.isfinite(fval) & sel[:, 2:].gather(1, pick)
        u = use & fon
        self.boxes_displaced = (use & w.box_on).sum(1)
        self.near_boxes_displaced = (use & w.box_on & (bsd < 3.0)).sum(1)      # a real box within 3 m hidden by a frame
        self.frames_shown = u.sum(1)
        w.box_pos = torch.where(u[..., None], _gather(st.gate_pos, fcol), w.box_pos)
        w.box_half = torch.where(u[..., None], half, w.box_half)
        w.box_yaw = torch.where(u, _gather(st.gate_yaw, fcol), w.box_yaw)
        w.box_on = torch.where(use, fon, w.box_on)
        if hasattr(w, "box_v"):
            w.box_v = torch.where(u[..., None], 0.0, w.box_v)

    def frame(self, next_gate):
        """(origin (N,2), heading (N,)) of the local frame used in observations. Its x axis runs along the current leg and the
        next gate sits at x = 8, or 22 for the finish gate, where the two-gate course has gates 1 and 2."""
        s = self.state
        cur = torch.minimum(next_gate, s.n_gates - 1)
        b = _gather(s.gate_pos, cur[:, None])[:, 0, :2]
        a = torch.where((cur > 0)[:, None], _gather(s.gate_pos, (cur - 1).clamp(min=0)[:, None])[:, 0, :2], s.start_pos[:, :2])
        d = b - a
        th = torch.atan2(d[:, 1], d[:, 0])
        if self.pl3:            # inside a three-gate power loop the frame takes the next gate's heading (its pass direction)
            th = torch.where(pl3_legs(s).gather(1, cur[:, None])[:, 0], _gather(s.gate_yaw, cur[:, None])[:, 0], th)
        if self.dive:           # inside a dive (legs to the flat gates and to gate 5) the frame takes the element's heading
            th = torch.where(dive_legs(s).gather(1, cur[:, None])[:, 0], _gather(s.gate_yaw, cur[:, None])[:, 0], th)
        if self.loops:          # a loop leg has no length: its frame takes the gate's heading (as branch ae21)
            th = torch.where(d.square().sum(1) < 0.0025, _gather(s.gate_yaw, cur[:, None])[:, 0], th)
        x = torch.where(cur == s.n_gates - 1, 22.0, 8.0)[:, None]
        return b - x * torch.stack((th.cos(), th.sin()), 1), th
