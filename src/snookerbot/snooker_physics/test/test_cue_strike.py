"""Cue strike against the published closed forms it contains as limits."""

import numpy as np

from snooker_physics import BallParams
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
    """The dome meets the ball with its edge beyond a contact offset of d_tip/2 * R / r_tip."""
    nickel, dime = 0.0106045, 0.0089535
    edge = 0.5 * P.d_tip / nickel  # 0.47 of the ball radius for our 10 mm tip
    assert 0.46 < edge < 0.48
    sim = struck(device, params=BallParams(r_tip=nickel), speed=2.0, azimuth=0.0, side=[0.46, 0.48])
    assert list(sim.status.numpy() & T.ST_MISCUE != 0) == [False, True]
    # a dime dome reaches its edge only beyond the 0.5 R miscue limit, a point tip never
    for r_tip in (dime, 0.0):
        sim = struck(device, params=BallParams(r_tip=r_tip), speed=2.0, azimuth=0.0, side=[0.5, 0.51])
        assert list(sim.status.numpy() & T.ST_MISCUE != 0) == [False, True]


def test_mask_selects_environments(device):
    sim = BallSim(3, device=device)
    sim.strike(speed=2.0, azimuth=0.0, mask=[1, 0, 1])
    moving = np.linalg.norm(sim.vel.numpy()[:, T.CUE_BALL], axis=1) > 0
    assert list(moving) == [True, False, True]
