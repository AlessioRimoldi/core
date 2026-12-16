"""Cue strike against the published closed forms it contains as limits."""

import numpy as np
import pytest

from snooker_physics import BallParams, TableSpec
from snooker_physics import types as T
from snooker_physics.sim import BallSim

P = BallParams()


def struck(device, params=P, **shot):
    n = max(np.size(v) for v in shot.values())
    sim = BallSim(n, params=params, device=device)
    sim.strike(**shot)
    return sim


def test_centre_hit_speed_follows_restitution_and_mass_ratio(device):
    sim = struck(device, speed=[0.5, 2.0, 4.0], azimuth=0.3)
    v = sim.vel.numpy()[:, T.CUE_BALL]
    expected = (1 + P.e_tip) * np.array([0.5, 2.0, 4.0]) / (1 + P.m / P.m_cue)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), expected, rtol=1e-12)
    np.testing.assert_allclose(np.arctan2(v[:, 1], v[:, 0]), 0.3, atol=1e-12)
    np.testing.assert_allclose(sim.omega.numpy()[:, T.CUE_BALL], 0.0, atol=1e-9)
    assert np.all(sim.state.numpy()[:, T.CUE_BALL] == T.SLIDING)
    # the cue receives the opposite impulse
    np.testing.assert_allclose(sim.recoil.numpy()[:, :2], -P.m * v, rtol=1e-12)


def test_offset_hits_without_end_mass_match_alciatore_tp_a30(device):
    """v = (1+e) V / (1 + m/M + 2.5 (x/R)^2) and w = 2.5 v x / R^2 for a tip offset x."""
    p = BallParams(m_end=0.0, r_tip=0.0)  # TP A-30 has no tip edge
    x = np.array([0.1, 0.25, 0.4, 0.5])
    speed = 2.0
    for kind in ("height", "side"):
        sim = struck(device, params=p, speed=speed, azimuth=0.0, **{kind: x})
        v = sim.vel.numpy()[:, T.CUE_BALL]
        w = sim.omega.numpy()[:, T.CUE_BALL]
        expected_v = (1 + p.e_tip) * speed / (1 + p.m / p.m_cue + 2.5 * x**2)
        np.testing.assert_allclose(v[:, 0], expected_v, rtol=1e-12)
        np.testing.assert_allclose(v[:, 1], 0.0, atol=1e-12)  # no squirt without end-mass
        spin = 2.5 * expected_v * x / p.R
        if kind == "height":  # above centre -> topspin about +y for a shot along +x
            np.testing.assert_allclose(w, np.stack([0 * x, spin, 0 * x], 1), atol=1e-9)
        else:  # left of centre -> clockwise spin seen from above
            np.testing.assert_allclose(w, np.stack([0 * x, 0 * x, -spin], 1), atol=1e-9)


def test_squirt_matches_alciatore_tp_a31(device):
    """Side offset b deflects the ball by atan(2.5 b' sqrt(1-b'^2) / (1 + m/m_end + 2.5 (1-b'^2))), b' = b/R."""
    for ratio in (20.0, 30.0, 50.0):
        p = BallParams(m_end=P.m / ratio, r_tip=0.0)  # TP A-31 has no tip edge
        b = np.array([0.25, 0.375, 0.5])
        sim = struck(device, params=p, speed=2.0, azimuth=0.0, side=b)
        v = sim.vel.numpy()[:, T.CUE_BALL]
        squirt = np.rad2deg(np.arctan2(-v[:, 1], v[:, 0]))  # hit on the left -> ball goes right
        expected = np.rad2deg(np.arctan(2.5 * b * np.sqrt(1 - b**2) / (1 + ratio + 2.5 * (1 - b**2))))
        np.testing.assert_allclose(squirt, expected, atol=2e-3)
    sim = struck(device, params=BallParams(m_end=P.m / 30.0, r_tip=0.0), speed=2.0, azimuth=0.0, side=0.5)
    v = sim.vel.numpy()[0, T.CUE_BALL]
    assert abs(np.rad2deg(np.arctan2(-v[1], v[0])) - 1.886) < 0.002


def test_elevated_cue_presses_into_the_bed_and_gives_swerve_spin(device):
    elevation = np.deg2rad(8.0)
    sim = struck(device, speed=2.0, azimuth=0.0, elevation=elevation, side=[0.0, 0.4])
    v = sim.vel.numpy()[:, T.CUE_BALL]
    w = sim.omega.numpy()[:, T.CUE_BALL]
    assert np.all(sim.bed_impulse.numpy() > 0)
    # the recoil balances the ball's momentum in the plane and the bed impulse vertically
    np.testing.assert_allclose(sim.recoil.numpy()[:, :2], -P.m * v, rtol=1e-12)
    np.testing.assert_allclose(sim.recoil.numpy()[:, 2], sim.bed_impulse.numpy(), rtol=1e-12)
    # side offset with elevation gives spin about the direction of travel (the cause of swerve)
    assert abs(w[0, 0]) < 1e-9 and abs(w[1, 0]) > 5.0


def test_miscue_leaves_the_ball_alone(device):
    sim = struck(device, speed=2.0, azimuth=0.0, side=[0.3, 0.7])
    status = sim.status.numpy()
    assert status[0] & T.ST_MISCUE == 0 and status[1] & T.ST_MISCUE != 0
    assert np.linalg.norm(sim.vel.numpy()[1, T.CUE_BALL]) == 0.0
    assert np.all(sim.recoil.numpy()[1] == 0.0)
    # the friction limit alone also triggers it
    sim = struck(device, params=BallParams(mu_tip=0.2), speed=2.0, azimuth=0.0, side=0.4)
    assert sim.status.numpy()[0] & T.ST_MISCUE


def test_tip_edge_hit_is_a_miscue(device):
    """The dome meets the ball with its edge beyond a cue-axis offset of d_tip/2 * (R + r_tip) / r_tip."""
    nickel = 0.0106045
    edge = 0.5 * P.d_tip * (P.R + nickel) / (nickel * P.R)  # 0.66 of the ball radius for our 10 mm tip
    assert 0.65 < edge < 0.67
    sim = struck(device, params=BallParams(r_tip=nickel), speed=2.0, azimuth=0.0, side=[0.65, 0.67])
    assert list(sim.status.numpy() & T.ST_MISCUE != 0) == [False, True]


def test_point_tip_slips_at_the_friction_limit_and_never_beyond_max_offset(device):
    """Without a dome or end-mass the tip slips where the contact normal is atan(mu_tip) off the cue
    axis (offset mu / sqrt(1 + mu^2) = 0.51 R), well inside max_offset (the end-mass's sideways give
    moves it out, to about 0.55 R); with a grippier tip max_offset decides."""
    slip = P.mu_tip / np.sqrt(1 + P.mu_tip**2)
    assert 0.51 < slip < 0.52
    sim = struck(device, params=BallParams(r_tip=0.0, m_end=0.0), speed=2.0, azimuth=0.0, side=[0.51, 0.52])
    assert list(sim.status.numpy() & T.ST_MISCUE != 0) == [False, True]
    grippy = BallParams(r_tip=0.0, mu_tip=2.0)
    sim = struck(device, params=grippy, speed=2.0, azimuth=0.0, side=[grippy.max_offset - 0.01, grippy.max_offset + 0.01])
    assert list(sim.status.numpy() & T.ST_MISCUE != 0) == [False, True]


def test_mask_selects_environments(device):
    sim = BallSim(3, device=device)
    sim.strike(speed=2.0, azimuth=0.0, mask=[1, 0, 1])
    moving = np.linalg.norm(sim.vel.numpy()[:, T.CUE_BALL], axis=1) > 0
    assert list(moving) == [True, False, True]


def red_rolling_up_the_table(device, params):
    """One environment: the cue ball at rest and red 1 rolling at 1.5 m/s towards the top cushion."""
    sim = BallSim(1, params=params, device=device)
    pos = np.zeros((T.NUM_BALLS, 2))
    pos[T.CUE_BALL] = [0.3, -1.0]
    on_table = np.zeros(T.NUM_BALLS, dtype=bool)
    on_table[[T.CUE_BALL, 1]] = True
    sim.reset(pos, on_table)
    vel, omega, state = sim.vel.numpy(), sim.omega.numpy(), sim.state.numpy()
    vel[0, 1] = [0.0, 1.5]
    omega[0, 1] = [-1.5 / params.R, 0.0, 0.0]
    state[0, 1] = T.ROLLING
    sim.vel.assign(vel)
    sim.omega.assign(omega)
    sim.state.assign(state)
    sim.invalidate_cache()
    return sim


def test_miscue_while_a_ball_moves_keeps_its_events_on_time(device):
    """A miscue restarts the shot clock, so the moving red's cached events must be rebuilt.

    Before the fix the red's cushion contact stayed cached at its old absolute time and fired 0.5 s
    late, after the red had passed 0.67 m through the cushion.
    """
    params = BallParams(k_nap=0.0)
    y_nose = TableSpec().length / 2 - params.R * np.sqrt(1 - params.sin_theta**2)
    dt = 1 / 120

    def miscue_then_roll(reset_cache_by_hand):
        sim = red_rolling_up_the_table(device, params)
        for _ in range(60):  # 0.5 s
            sim.advance(dt)
        sim.strike(speed=1.0, azimuth=np.pi / 2, side=0.9)  # beyond the 0.5 R miscue limit
        assert sim.status.numpy()[0] & T.ST_MISCUE
        assert sim.cache_valid.numpy()[0] == 0
        if reset_cache_by_hand:
            sim.invalidate_cache()
        y = []
        for _ in range(360):
            sim.advance(dt)
            y.append(sim.pos.numpy()[0, 1, 1])
        cushion = next(ev["time"] for ev in sim.events(0) if ev["type"] == "cushion")
        return max(y), cushion

    max_y, cushion = miscue_then_roll(False)
    _, cushion_ref = miscue_then_roll(True)
    assert max_y <= y_nose + 1e-9
    assert cushion == pytest.approx(cushion_ref, abs=1e-12)


def test_strike_clears_the_previous_shots_status_flags(device):
    sim = BallSim(1, device=device)
    left_over = T.ST_LOG_OVERFLOW | T.ST_REFINE_CAP | T.ST_ZERO_TIME_CASCADE | T.ST_EVENT_CAP
    sim.status.assign(np.array([left_over], dtype=np.int32))
    sim.strike(speed=0.3, azimuth=0.0)
    assert sim.rollout().status[0] == T.ST_AT_REST


def test_side_and_height_are_cue_axis_offsets(device):
    """The tip's dome touches the ball at R / (R + r_tip) of the cue-axis offset (Alciatore TP B-1)."""
    sim = struck(device, speed=2.0, azimuth=0.0, side=[0.3, 0.0, -0.2], height=[0.0, 0.25, -0.1])
    contact = sim.contact.numpy()
    scale = P.R / (P.R + P.r_tip)
    # azimuth 0: the cue points along +x, "left" is +y, "up" is +z
    np.testing.assert_allclose(contact[:, 1] / P.R, np.array([0.3, 0.0, -0.2]) * scale, atol=1e-12)
    np.testing.assert_allclose(contact[:, 2] / P.R, np.array([0.0, 0.25, -0.1]) * scale, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(contact, axis=1), P.R, rtol=1e-12)


def test_a_potted_or_absent_cue_ball_is_not_struck(device):
    on = np.ones(T.NUM_BALLS, dtype=bool)
    on[T.CUE_BALL] = False
    sim = BallSim(1, device=device)
    sim.reset(on_table=on)
    sim.strike(speed=2.0, azimuth=np.pi / 2)
    assert sim.status.numpy()[0] & T.ST_NO_CUE_BALL
    np.testing.assert_array_equal(sim.recoil.numpy()[0], 0.0)
    result = sim.rollout()
    assert result.state[0, T.CUE_BALL] == T.ABSENT and result.first_contact[0] == -1


def test_the_bed_never_pulls(device):
    """A level cue below centre with an end-mass would need the bed to pull the ball down: the ball
    lifts instead (no bed impulse). Pressing down (elevated cue) still gives a positive one."""
    sim = struck(device, speed=2.0, azimuth=0.0, height=[0.0, -0.2, -0.4], elevation=0.0)
    assert np.all(sim.bed_impulse.numpy() >= 0.0)
    sim = struck(device, speed=2.0, azimuth=0.0, elevation=np.radians(10.0))
    assert sim.bed_impulse.numpy()[0] > 0.0
