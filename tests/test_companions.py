"""Gate pairs and decoys: the WRONG_GATE rule (hand geometry), the partner exemption and its bounds, frames as teacher
obstacles, the generator's guarantees, the student camera (numbers, no visual tell, no flashing decoy) and bit-identity when off."""
import hashlib
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dronerl.course import Course, CourseCfg, Reason
from dronerl.env import EnvCfg, RaceEnv
from dronerl.mathutils import quat_from_euler
from dronerl.track import Track, TrackCfg, TrackState

INNER, OUTER, R = 0.76, 0.96, 0.17


def line(a, b, k=6):
    """(1,k,3) straight path from a to b."""
    a, b = torch.tensor(a), torch.tensor(b)
    return (a + torch.linspace(0, 1, k)[:, None] * (b - a))[None]


# ------------------------------------------------------------------ two-gate course, hand geometry
def two_gate(wrong):
    c = Course(1, "cpu", CourseCfg(wrong_gate=wrong), seed=0)
    s = c.state
    s.gate_pos = torch.tensor([[[8.0, 0.0, 2.0], [22.0, 0.0, 2.0]]])
    s.gate_yaw = torch.zeros(1, 2)
    s.cyl_on, s.box_on = torch.zeros_like(s.cyl_on), torch.zeros_like(s.box_on)
    return c


@pytest.mark.parametrize("y, expect", [(0.0, Reason.WRONG_GATE), (INNER - R - 0.01, Reason.WRONG_GATE),
                                       (INNER - R + 0.02, Reason.HIT_GATE), (OUTER + R + 0.05, Reason.MISSED_GATE)])   # beside it: only the old "behind gate 1"
def test_wrong_gate_uses_the_pass_geometry(y, expect):
    c = two_gate(True)
    out = c.check(line((21.5, y, 2.0), (22.5, y, 2.0)), torch.tensor([0]))     # through gate 2 while gate 1 is next
    assert int(out["reason"][0]) == expect
    assert bool(out["missed"][0]) == (expect in (Reason.WRONG_GATE, Reason.MISSED_GATE))
    assert not out["passed"][0]


def test_wrong_gate_either_direction_and_the_next_gate_still_passes():
    c = two_gate(True)
    nxt0 = torch.tensor([0])
    assert int(c.check(line((22.5, 0.0, 2.0), (21.5, 0.0, 2.0)), nxt0)["reason"][0]) == Reason.WRONG_GATE   # backwards through gate 2
    out = c.check(line((7.5, 0.0, 2.0), (8.5, 0.0, 2.0)), nxt0)
    assert out["passed"][0] and not out["missed"][0]
    nxt1 = torch.tensor([1])
    assert int(c.check(line((8.5, 0.0, 2.0), (7.5, 0.0, 2.0)), nxt1)["reason"][0]) == Reason.BACKWARDS      # just-passed gate, backwards
    assert int(c.check(line((7.5, 0.0, 2.0), (8.5, 0.0, 2.0)), nxt1)["reason"][0]) == Reason.WRONG_GATE     # ... flown again forwards
    nxt2 = torch.tensor([2])                                                                                # finished: nothing counts
    assert not c.check(line((21.5, 0.0, 2.0), (22.5, 0.0, 2.0)), nxt2)["missed"][0]


def test_without_crossover_mode_a_later_gate_is_not_wrong():
    c = two_gate(False)
    r = int(c.check(line((21.5, 0.0, 2.0), (22.5, 0.0, 2.0)), torch.tensor([0]))["reason"][0])
    assert r == Reason.MISSED_GATE          # the old rule: far behind gate 1


# ------------------------------------------------------------------ long track, hand-made state
def hand_track(partner=False, decoy=True, n=4):
    """Gates along x at 10, 20, 30, 40 (yaw 0, z 2). partner: gate 3 (column 2) stands beside gate 2 (column 1), 3 m to its
    left (frames 1.08 m apart), same facing. decoy: column n stands 3 m right of gate 2 and shows 4."""
    G = n + 1
    gp = torch.zeros(1, G, 3)
    gp[0, :, 0] = torch.tensor([10.0 * (k + 1) for k in range(G)])
    gp[0, :, 2] = 2.0
    gp[0, n] = torch.tensor([20.0, -3.0, 2.0])
    mate = torch.full((1, G), -1)
    dn = torch.zeros(1, G)
    if decoy:
        mate[0, 1], mate[0, n], dn[0, n] = n, 1, 4.0
    else:
        gp[0, n, 2] = -500.0
    if partner:
        gp[0, 2] = torch.tensor([20.0, 3.0, 2.0])
        mate[0, 1], mate[0, 2] = 2, 1
    off = lambda k: torch.zeros(1, k, dtype=torch.bool)
    return TrackState(gate_pos=gp, gate_yaw=torch.zeros(1, G), cyl_xy=torch.zeros(1, 2 * G, 2), cyl_r=torch.full((1, 2 * G), 0.2),
                      cyl_h=torch.full((1, 2 * G), 3.0), cyl_on=off(2 * G), box_pos=torch.zeros(1, G, 3), box_half=torch.full((1, G, 3), 0.3),
                      box_yaw=torch.zeros(1, G), box_on=off(G), start_pos=torch.tensor([[0.0, 0.0, 1.5]]), start_yaw=torch.zeros(1),
                      n_gates=torch.tensor([n]), gate_last=(torch.arange(G) == n - 1).float()[None], mate=mate, decoy_num=dn)


def track_of(st, **kw):
    return Track(1, "cpu", TrackCfg(layout=st, **kw), seed=0)


def test_decoy_is_wrong_and_solid_on_a_track():
    t = track_of(hand_track())
    assert t.companions and t.cfg.wrong_gate          # a layout with mates switches crossover mode on
    nxt = torch.tensor([1])
    assert int(t.check(line((19.5, -3.0, 2.0), (20.5, -3.0, 2.0)), nxt)["reason"][0]) == Reason.WRONG_GATE   # through the decoy
    assert int(t.check(line((19.5, -3.0 + 0.85, 2.0), (20.5, -3.0 + 0.85, 2.0)), nxt)["reason"][0]) == Reason.HIT_GATE  # its frame
    out = t.check(line((19.5, 0.0, 2.0), (20.5, 0.0, 2.0)), nxt)                                            # the true gate
    assert out["passed"][0] and int(out["reason"][0]) == Reason.NONE
    assert int(t.check(line((39.5, 0.0, 2.0), (40.5, 0.0, 2.0)), nxt)["reason"][0]) == Reason.WRONG_GATE     # a later gate


def test_partner_exemption_only_right_after_the_partner():
    t = track_of(hand_track(partner=True, decoy=False))
    nxt = torch.tensor([2])                          # gate 2 (column 1) just passed; gate 3 stands 3 m to its left
    # leaving gate 2 straight on: beside gate 3 and more than miss_overshoot beyond its plane -> allowed (loop back)
    out = t.check(line((20.1, 0.0, 2.0), (23.0, 0.0, 2.0)), nxt)
    assert not out["missed"][0] and not out["crashed"][0]
    # looping back round and through gate 3 in the pass direction counts
    out = t.check(line((19.5, 3.0, 2.0), (20.5, 3.0, 2.0)), nxt)
    assert out["passed"][0]
    # through gate 3 backwards is still a miss, through gate 2 again forwards is wrong
    assert int(t.check(line((20.5, 3.0, 2.0), (19.5, 3.0, 2.0)), nxt)["reason"][0]) == Reason.BACKWARDS
    assert int(t.check(line((19.5, 0.0, 2.0), (20.5, 0.0, 2.0)), nxt)["reason"][0]) == Reason.WRONG_GATE
    # the same flight with gate 3 not the partner of gate 2 (no mate): the old rules, a miss
    st = hand_track(partner=True, decoy=False)
    st.mate = torch.full_like(st.mate, -1)
    t2 = Track(1, "cpu", TrackCfg(layout=st, wrong_gate=True), seed=0)
    assert int(t2.check(line((20.1, 0.0, 2.0), (23.0, 0.0, 2.0)), nxt)["reason"][0]) == Reason.MISSED_GATE


@pytest.mark.parametrize("lat", [2.0, 5.0])
def test_skirting_past_the_true_next_gate_still_fails(lat):
    """Crossover mode must not open a hack: flying past the next gate beside it (not its partner case) is a miss, as before."""
    t = track_of(hand_track())                       # decoy course, crossover mode on
    nxt = torch.tensor([2])                          # gate 3 at x = 30 is next; gate 2 was not its partner
    out = t.check(line((29.0, lat, 2.0), (33.0, lat, 2.0)), nxt)
    assert out["missed"][0] and int(out["reason"][0]) == Reason.MISSED_GATE


def env_on(st, **ecfg):
    e = RaceEnv(1, "cpu", EnvCfg(push_prob=0.0, **ecfg), TrackCfg(layout=st), seed=0, auto_reset=False)
    e.fixed_difficulty = 0.0
    e.reset_mask(torch.ones(1, dtype=torch.bool))
    return e


def test_per_gate_time_limit_bounds_loitering():
    e = env_on(hand_track(partner=True, decoy=False), cross_gate_time=0.5)
    assert e.gate_steps == 50
    hover = torch.tensor([[e.sim.hover_action().item(), 0.0, 0.0, 0.0]])
    reasons = []
    for _ in range(60):
        *_, done, _, info = e.step(hover)
        reasons.append(int(info["reason"][0]))
        if done[0]:
            break
    assert done[0] and info["missed"][0] and reasons[-1] == Reason.MISSED_GATE and len(reasons) == 50
    # off without companions
    st = hand_track(decoy=False)
    assert env_on(st).gate_steps == 0


# ------------------------------------------------------------------ teacher observation
def test_decoy_frame_is_a_box_obstacle_and_the_nearest_object_wins():
    st = hand_track()
    e = env_on(st)
    e.next_gate = torch.tensor([1])
    pos = torch.tensor([[17.0, -1.0, 2.0]])
    w = e.course.window(e.next_gate, pos)
    # the decoy (centre (20, -3, 2), yaw 0) appears as a box with half extents (0.05, 0.96, 0.96)
    k = int(torch.where(w.box_on[0])[0][0])
    assert torch.allclose(w.box_pos[0, k], torch.tensor([20.0, -3.0, 2.0]))
    assert torch.allclose(w.box_half[0, k], torch.tensor([0.05, OUTER, OUTER]))
    # its obstacle feature: closest point on the frame face x = 19.95, y in [-3.96, -2.04] -> (19.95, -2.04, 2)
    oo = e.course.obstacle_obs(pos, w)[0, 4 + k]
    assert torch.allclose(oo[:3], torch.tensor([2.95, -1.04, 0.0]), atol=1e-5)
    assert abs(float(oo[3]) - math.hypot(2.95, 1.04)) < 1e-5
    # a real box of the current leg nearer than the frame keeps its slot
    st2 = hand_track()
    st2.box_on[0, 1] = True
    st2.box_pos[0, 1] = torch.tensor([17.0, -2.0, 2.0])
    e2 = env_on(st2)
    w2 = e2.course.window(torch.tensor([1]), pos)
    assert w2.box_on[0].all() and torch.allclose(w2.box_pos[0, 1], torch.tensor([17.0, -2.0, 2.0]))
    assert torch.allclose(w2.box_pos[0, 0], torch.tensor([20.0, -3.0, 2.0]))     # the frame takes the other slot


def test_off_is_bit_identical_to_before():
    """Rollouts hashed with the code before gate pairs existed (commit bf5389b, CPU, torch 2.15): unchanged."""
    def rollout(tc, ec, n=32, T=150):
        e = RaceEnv(n, "cpu", ec, tc, seed=4, auto_reset=True)
        e.set_curriculum(1.0)
        g = torch.Generator().manual_seed(0)
        h = hashlib.sha256()
        for _ in range(T):
            a = torch.rand(n, 4, generator=g) * 2 - 1
            a[:, 0] = 0.1 + 0.3 * a[:, 0]
            obs, priv, r, d, _, info = e.step(a)
            for x in (obs, priv, r, d.float(), info["reason"].float(), e.next_gate.float()):
                h.update(x.contiguous().numpy().tobytes())
        return h.hexdigest()[:16]
    assert rollout(TrackCfg(), EnvCfg(bank_size=64)) == "006ad827056f236d"
    assert rollout(TrackCfg(gen=1, leg_cyl=5, leg_box=2, old_share=0.3, pair_p=0.0, decoy_p=0.0),
                   EnvCfg(bank_size=64, route_obs=4, k_xt=0.05)) == "82f1e7bdcbf8ed7f"


# ------------------------------------------------------------------ generator
@pytest.fixture(scope="module")
def comp():
    t = Track(48, "cpu", TrackCfg(pair_p=1.0, decoy_p=1.0, ref_path=True, pair_next=0.5), seed=7)
    t.reset(torch.ones(48, dtype=torch.bool), torch.ones(48))
    return t


def test_generator_pairs_and_decoys(comp):
    st, cfg = comp.state, comp.cfg
    N, G = st.gate_yaw.shape
    assert G == cfg.max_gates + cfg.decoy_max
    n = st.n_gates
    col = torch.arange(G)[None]
    has = st.mate >= 0
    assert has.any(1).float().mean() > 0.8
    m = st.mate.clamp(min=0)
    assert (st.mate.gather(1, m)[has] == col.expand(N, -1)[has]).all()                       # symmetric
    dec = st.decoy_num > 0
    assert (col.expand(N, -1)[dec] >= cfg.max_gates).all() and (has[dec]).all()              # decoys in the extra columns, beside a gate
    own = st.mate[dec] + 1                                                                    # number of the gate it stands by
    assert (st.decoy_num[dec] != own.float()).all() and (st.decoy_num[dec] >= 1).all()
    real_pair = has & ~dec & (col < n[:, None]) & (m < n[:, None])
    assert (torch.minimum(col.expand(N, -1), m)[real_pair] >= cfg.pair_from).all()           # "from the 3rd gate on"
    # spacing: frames 1-4 m apart beside, 1.6-4 m stacked (centre distance minus the two frame halves)
    a, b = st.gate_pos[has], st.gate_pos.gather(1, m[..., None].expand(-1, -1, 3))[has]
    side = (a[:, 2] - b[:, 2]).abs() < 1e-4
    dxy = (a[:, :2] - b[:, :2]).norm(dim=-1)
    assert ((dxy[side] - 2 * OUTER) >= 1.0 - 1e-4).all() and ((dxy[side] - 2 * OUTER) <= 4.0 + OUTER * math.sin(math.radians(15)) + 1e-3).all()
    dz = (a[:, 2] - b[:, 2]).abs()[~side]
    assert ((dz - 2 * OUTER) >= 1.6 - 1e-4).all()
    # a gate stacked below another keeps its opening 0.6 m or more above the ground (or is a sampled gate, >= 1.2 m)
    low = torch.minimum(a[:, 2], b[:, 2])[~side]
    assert (low - INNER >= min(0.6, cfg.gate_z[0] - INNER) - 1e-4).all()


def test_generator_routes_avoid_every_frame(comp):
    """Track.ref of courses with companions keeps clear of every frame except where it passes the openings of its own leg."""
    from dronerl.refpath import _seg_rect
    st, ref = comp.state, comp.ref
    N, G = st.gate_yaw.shape
    for i in range(N):
        n = int(st.n_gates[i])
        frames = [c for c in range(G) if c < n or st.decoy_num[i, c] > 0]
        for k in range(n):
            p = ref[i, k]
            for c in frames:
                if c in (k, k - 1):
                    continue
                stacked = lambda g: int(st.mate[i, g]) == c and abs(float(st.gate_pos[i, c, 2] - st.gate_pos[i, g, 2])) > 1e-4
                if (stacked(k) or (k > 0 and stacked(k - 1))) and c >= 0:
                    continue                     # stacked above or below the gate itself: same plan view, clear in height
                y = st.gate_yaw[i, c]
                rot = lambda v: torch.stack((v[..., 0] * y.cos() + v[..., 1] * y.sin(), v[..., 1] * y.cos() - v[..., 0] * y.sin()), -1)
                q = rot(p - st.gate_pos[i, c, :2])
                d = _seg_rect(q[:-1], q[1:], torch.tensor([0.05, OUTER]).expand(len(q) - 1, 2))
                assert float(d.min()) > 0.05, (i, k, c)


def test_flying_the_routes_through_the_correct_gates_counts_every_gate(comp):
    """Replaying each course's reference route as a path (gate heights interpolated) passes every gate and is never WRONG_GATE."""
    st, ref = comp.state, comp.ref
    N = st.n_gates.shape[0]
    nxt = torch.zeros(N, dtype=torch.long)
    for k in range(int(st.n_gates.max())):
        live = k < st.n_gates
        p = ref[:, k]
        z0 = torch.where(torch.tensor(k > 0), st.gate_pos[:, max(k - 1, 0), 2], st.start_pos[:, 2])
        cum = torch.cat((torch.zeros(N, 1), (p[:, 1:] - p[:, :-1]).norm(dim=-1).cumsum(1)), 1)
        f = cum / cum[:, -1:].clamp(min=1e-6)                                     # by arc length (padding repeats a point)
        z = z0[:, None] + f * (st.gate_pos[:, k, 2] - z0)[:, None]
        path = torch.cat((p, z[..., None]), -1)
        y = st.gate_yaw[:, k]
        end = st.gate_pos[:, k] + 0.3 * torch.stack((y.cos(), y.sin(), torch.zeros_like(y)), -1)
        path = torch.cat((path, end[:, None]), 1)
        for s in range(path.shape[1] - 1):
            out = comp.check(path[:, s:s + 2], nxt)
            assert not (out["reason"] == Reason.WRONG_GATE)[live & (nxt == k)].any()     # while the replay is on schedule
            nxt = nxt + out["passed"].long()
    assert (nxt == st.n_gates).float().mean() > 0.9      # linear heights can graze a frame on steep legs; nearly all pass


# ------------------------------------------------------------------ student camera
def test_decoy_looks_exactly_like_a_real_gate_and_never_flashes():
    from dronerl.student import GateLights, Sensors
    n = 6
    def course(decoy):
        st = hand_track(n=n, decoy=True)
        st.mate = torch.full_like(st.mate, -1)
        Q = torch.tensor([20.0, -3.0, 2.0])
        if decoy:                                 # column n: a decoy at Q showing 5; gate 5 (column 4) far away
            st.decoy_num[0, n] = 5.0
            st.gate_pos[0, 4] = torch.tensor([50.0, 40.0, 2.0])
            st.mate[0, 1], st.mate[0, n] = n, 1
        else:                                     # the real gate 5 stands at Q; no decoy
            st.decoy_num[0, n] = 0.0
            st.gate_pos[0, 4] = Q
            st.gate_pos[0, n] = torch.tensor([0.0, 0.0, -500.0])
            st.mate[0, 1], st.mate[0, 4] = 4, 1
        return st
    imgs = []
    for decoy in (True, False):
        st = course(decoy)
        e = RaceEnv(1, "cpu", EnvCfg(push_prob=0.0), TrackCfg(layout=st, numbers=True), seed=0, auto_reset=False)
        e.fixed_difficulty = 0.0
        e.reset_mask(torch.ones(1, dtype=torch.bool))
        e.next_gate = torch.tensor([1])
        sen = Sensors(e, seed=3, appearance=0.0, leds=GateLights(p_on=1.0, p_flash=1.0), window=True)
        sen.reset_all()
        z = torch.zeros(1)
        e.sim.reset(torch.ones(1, dtype=torch.bool), torch.tensor([[12.0, -1.5, 1.3]]), torch.zeros(1, 3), quat_from_euler(z, z, z))
        imgs.append(sen._shoot().clone())
        glow = sen.gate_glow(torch.arange(st.gate_yaw.shape[1])[None])
        assert glow[0, n] == sen.led_level[0] and glow[0, 4] == sen.led_level[0]    # decoy / gate 5: steady
    assert torch.equal(imgs[0], imgs[1])


def test_replay_video_draws_decoys_like_real_gates():
    """dronerl.video: a decoy showing 5 renders like a real gate 5 at the same spot (chase view, FPV inset), and a decoy that is
    dropped from the course (decoy_num 0) changes the picture, so it really is drawn. LEDs on: gate 2 is next and flashes."""
    from dronerl.video import _frames
    n = 6

    def course(decoy, drop=False):
        st = hand_track(n=n, decoy=True)
        st.mate = torch.full_like(st.mate, -1)
        Q = torch.tensor([20.0, -3.0, 2.0])
        if decoy:
            st.decoy_num[0, n] = 0.0 if drop else 5.0
            st.gate_pos[0, 4] = torch.tensor([50.0, 40.0, 2.0])
        else:
            st.decoy_num[0, n] = 0.0
            st.gate_pos[0, 4] = Q
            st.gate_pos[0, n] = torch.tensor([0.0, 0.0, -500.0])
        return st

    T = 3
    pos = torch.tensor([[12.0, -1.5, 1.6]]).expand(T, 3).clone()
    pos[:, 0] += torch.arange(T) * 0.05
    traj = dict(pos=pos, quat=torch.tensor([[1.0, 0, 0, 0]]).expand(T, 4), vel=torch.tensor([[5.0, 0, 0]]).expand(T, 3),
                action=torch.zeros(T, 4), gates_passed=torch.ones(T, dtype=torch.long), leds=True, cam_uptilt=45.0)

    def first(st):
        f = dict(traj, course=st, cfg=TrackCfg(numbers=True))
        return next(iter(_frames(f, 50, 1.0, 320, 180, device="cpu")))

    a, b, c = first(course(True)), first(course(False)), first(course(True, drop=True))
    diff = (a.astype(int) - b.astype(int)).__abs__().sum(-1)
    gone = (a.astype(int) - c.astype(int)).__abs__().sum(-1)
    assert gone.sum() > 0                           # the decoy is drawn
    # where the decoy is drawn, a real gate 5 at the same place looks the same; what differs is far gate 5 + the map
    assert (diff[gone > 0] == 0).mean() > 0.9
