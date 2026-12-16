"""Whole shots: invariants, determinism, stepping against rollout, pots and cushions."""

import numpy as np
import pytest

from snooker_physics import BallParams, TableSpec, build_geometry, standard_layout
from snooker_physics import types as T
from snooker_physics.sim import BallSim

P = BallParams()
# The exactness tests below (stepping vs rollout, cache vs recompute) check the quadratic engine
# without the nap; test_nap.py covers them with the nap, where chaos needs looser tolerances.
NO_NAP = BallParams(k_nap=0.0)
SPEC = TableSpec()
OFFSET = P.R * np.sqrt(1 - P.sin_theta**2)  # closest a ball centre gets to a cushion nose line


def random_shots(n, seed):
    """Shots from the D aimed roughly at the pack or the colours, with varied speed and spin."""
    rng = np.random.default_rng(seed)
    layout = standard_layout(SPEC, P.R)
    target = layout[rng.integers(1, T.NUM_BALLS, n)]
    aim = target - layout[T.CUE_BALL]
    return {
        "speed": rng.uniform(0.5, 4.5, n),
        "azimuth": np.arctan2(aim[:, 1], aim[:, 0]) + rng.normal(0, 0.03, n),
        "elevation": np.deg2rad(rng.uniform(0.0, 8.0, n)),
        "side": (offset := rng.uniform(0.0, 0.45, n)) * np.cos(direction := rng.uniform(0, 2 * np.pi, n)),
        "height": offset * np.sin(direction),  # cue-axis offsets well inside the miscue limits
    }


def kinetic_energy(sim):
    v, w = sim.vel.numpy(), sim.omega.numpy()
    return 0.5 * P.m * np.sum(v**2, axis=(1, 2)) + 0.5 * 0.4 * P.m * P.R**2 * np.sum(w**2, axis=(1, 2))


def assert_valid_rest_state(sim, result):
    assert np.all(result.status & T.ST_AT_REST), "not every environment came to rest"
    assert not np.any(result.status & (T.ST_EVENT_CAP | T.ST_MISCUE))
    on_table = result.state < T.POCKETED
    assert np.all(np.isin(result.state, [T.STATIONARY, T.POCKETED, T.ABSENT]))
    assert np.all(sim.vel.numpy() == 0.0) and np.all(sim.omega.numpy() == 0.0)
    # no two balls overlap
    d = np.linalg.norm(result.pos[:, :, None] - result.pos[:, None], axis=-1)
    both = on_table[:, :, None] & on_table[:, None] & ~np.eye(T.NUM_BALLS, dtype=bool)
    assert not both.any() or d[both].min() > 2 * P.R - 1e-9
    # every ball left on the table is inside the cushions, or in a pocket mouth
    x, y = np.abs(result.pos[..., 0]), np.abs(result.pos[..., 1])
    inside = (x <= SPEC.width / 2 - OFFSET + 1e-9) & (y <= SPEC.length / 2 - OFFSET + 1e-9)
    pockets = build_geometry(SPEC).pocket_c
    near_pocket = np.linalg.norm(result.pos[:, :, None] - pockets[None, None], axis=-1).min(-1) < 0.16
    assert np.all(inside | near_pocket | ~on_table)


@pytest.mark.parametrize("bb_model", [T.BB_CLOSED_FORM, T.BB_CLOTH_TERM, T.BB_MATHAVAN])
def test_random_shots_end_in_a_valid_rest_state(device, bb_model):
    n = 48 if bb_model != T.BB_MATHAVAN else 12
    sim = BallSim(n, device=device, bb_model=bb_model)
    sim.strike(**random_shots(n, seed=bb_model))
    result = sim.rollout()
    assert_valid_rest_state(sim, result)
    assert np.all(result.time > 0.5) and np.all(result.time < 120.0)
    assert np.mean(result.first_contact >= 0) > 0.5  # most shots hit something


def test_energy_never_increases_and_stepping_matches_rollout(device):
    n = 16
    shots = random_shots(n, seed=21)
    whole = BallSim(n, params=NO_NAP, device=device)
    whole.strike(**shots)
    reference = whole.rollout()

    stepped = BallSim(n, params=NO_NAP, device=device)
    stepped.strike(**shots)
    energy = kinetic_energy(stepped)
    for _ in range(int(reference.time.max() / 0.05) + 2):
        stepped.advance(0.05)
        new_energy = kinetic_energy(stepped)
        # each resolved contact may add at most the minimum-separation energy
        assert np.all(new_energy <= energy + 1e-4)
        energy = new_energy
    result = stepped.result()
    np.testing.assert_allclose(result.pos, reference.pos, atol=1e-9)
    np.testing.assert_allclose(result.time, reference.time, atol=1e-9)
    np.testing.assert_array_equal(result.potted_mask, reference.potted_mask)
    np.testing.assert_array_equal(stepped.ev_count.numpy(), whole.ev_count.numpy())


def test_same_shot_gives_identical_results_and_small_launches_change_nothing(device):
    n = 8
    shots = random_shots(n, seed=4)
    results = []
    for max_events in (256, 256, 3):
        sim = BallSim(n, params=NO_NAP, device=device, max_events_per_launch=max_events)
        sim.strike(**shots)
        results.append(sim.rollout())
    np.testing.assert_array_equal(results[0].pos, results[1].pos)
    # Stopping a launch every 3 events rebuilds the event cache, which shifts root-finding
    # intervals and so changes results at rounding level only.
    np.testing.assert_allclose(results[0].pos, results[2].pos, atol=1e-9)
    np.testing.assert_allclose(results[0].time, results[2].time, atol=1e-9)


MOUTHS = np.array(
    [[sx * SPEC.width / 2, sy * SPEC.length / 2] for sy in (-1, 1) for sx in (-1, 1)]
    + [[sx * SPEC.width / 2, 0.0] for sx in (-1, 1)]
)


def straight_pot_layout(mouth, approach, distance_object=0.5, distance_cue=0.9):
    """Cue ball, object ball (red 1) and the centre of a pocket mouth in one line; nothing else on the table.

    ``approach`` is the unit direction the balls travel in.
    """
    pos = np.zeros((T.NUM_BALLS, 2))
    pos[1] = mouth - distance_object * approach
    pos[T.CUE_BALL] = mouth - distance_cue * approach
    on_table = np.zeros(T.NUM_BALLS, dtype=bool)
    on_table[[T.CUE_BALL, 1]] = True
    return pos, on_table, np.arctan2(approach[1], approach[0])


@pytest.mark.parametrize("pocket_index", range(6))
@pytest.mark.parametrize("off_axis_deg", [0.0, 15.0, -15.0])
def test_straight_pot_into_every_pocket(device, pocket_index, off_axis_deg):
    """A ball rolled at the centre of a pocket mouth is potted, also from 15 degrees off the pocket's axis."""
    mouth = MOUTHS[pocket_index]
    axis = np.sign(mouth) / np.linalg.norm(np.sign(mouth))  # outwards through the mouth
    a = np.deg2rad(off_axis_deg)
    approach = np.array([np.cos(a) * axis[0] - np.sin(a) * axis[1], np.sin(a) * axis[0] + np.cos(a) * axis[1]])
    pos, on_table, azimuth = straight_pot_layout(mouth, approach)
    sim = BallSim(1, device=device)
    sim.reset(pos, on_table)
    sim.strike(speed=1.5, azimuth=azimuth)
    result = sim.rollout()
    assert result.first_contact[0] == 1
    assert result.potted_mask[0] & (1 << 1), sim.events(0)
    assert result.state[0, 1] == T.POCKETED
    np.testing.assert_allclose(result.pos[0, 1], build_geometry(SPEC).pocket_c[pocket_index])
    assert [e for e in sim.events(0) if e["type"] == "pocket"][0]["b"] == pocket_index


def test_ball_aimed_at_a_jaw_rattles_or_stays_out(device):
    """A ball sent at the jaw of a corner pocket instead of its mouth hits the jaw."""
    mouth = MOUTHS[0]
    approach = -np.array([0.0, 1.0])  # straight down the table, 6 cm inside the side cushion
    pos, on_table, azimuth = straight_pot_layout(mouth + np.array([0.06, 0.0]), approach)
    sim = BallSim(1, device=device)
    sim.reset(pos, on_table)
    sim.strike(speed=1.5, azimuth=azimuth)
    result = sim.rollout()
    assert_valid_rest_state(sim, result)
    assert any(e["type"] in ("jaw", "cushion") and e["a"] == 1 for e in sim.events(0))


def test_single_ball_bounces_off_cushions_and_stays_on_the_table(device):
    n = 64
    rng = np.random.default_rng(9)
    pos = np.zeros((n, T.NUM_BALLS, 2))
    pos[:, T.CUE_BALL] = rng.uniform(-0.5, 0.5, (n, 2))
    on_table = np.zeros(T.NUM_BALLS, dtype=bool)
    on_table[T.CUE_BALL] = True
    sim = BallSim(n, device=device)
    sim.reset(pos, on_table)
    sim.strike(speed=rng.uniform(2.0, 5.0, n), azimuth=rng.uniform(0, 2 * np.pi, n), side=rng.uniform(-0.4, 0.4, n))
    result = sim.rollout()
    assert_valid_rest_state(sim, result)
    cushions = [sum(e["type"] in ("cushion", "jaw") for e in sim.events(k)) for k in range(n)]
    assert np.mean(np.array(cushions) >= 1) > 0.9


def test_hard_shot_into_the_pack(device):
    layout = standard_layout(SPEC, P.R)
    layout[T.CUE_BALL] = [-0.45, 0.55]
    aim = layout[5] - layout[T.CUE_BALL]  # obliquely into the flank of the pack
    sim = BallSim(4, device=device)
    sim.reset(layout)
    sim.strike(speed=[3.0, 4.0, 5.0, 6.0], azimuth=np.arctan2(aim[1], aim[0]))
    result = sim.rollout()
    assert_valid_rest_state(sim, result)
    assert np.all((result.first_contact >= 1) & (result.first_contact <= 15))
    moved = np.linalg.norm(result.pos[:, 1:16] - layout[1:16], axis=-1) > 0.01
    assert np.all(moved.sum(1) >= 6), moved.sum(1)  # the pack is broken up


def test_straight_hit_along_a_row_passes_through_like_newtons_cradle(device):
    layout = standard_layout(SPEC, P.R)
    layout[T.CUE_BALL] = [-0.6, layout[7, 1]]  # in line with the row of reds 7-8-9-10
    sim = BallSim(1, device=device)
    sim.reset(layout)
    sim.strike(speed=1.0, azimuth=0.0)
    result = sim.rollout()
    assert_valid_rest_state(sim, result)
    travelled = np.linalg.norm(result.pos[0, 7:11] - layout[7:11], axis=-1)
    assert travelled[3] > 0.2 and np.all(travelled[:3] < 0.05), travelled


def test_touching_balls_at_rest_stay_put_and_frozen_pair_can_be_played(device):
    pos = np.zeros((T.NUM_BALLS, 2))
    pos[1] = [0.0, 0.5]
    pos[2] = [0.0, 0.5 + 2 * P.R]  # exactly touching red 1
    pos[T.CUE_BALL] = [0.0, -0.3]
    on_table = np.zeros(T.NUM_BALLS, dtype=bool)
    on_table[[T.CUE_BALL, 1, 2]] = True
    sim = BallSim(1, device=device)
    sim.reset(pos, on_table)
    result = sim.rollout()  # nothing is moving: the shot is over immediately
    assert result.status[0] & T.ST_AT_REST and result.time[0] == 0.0
    sim.strike(speed=2.0, azimuth=np.pi / 2)
    # Stop just after the cue ball arrives: the far ball of the frozen pair takes nearly all the speed.
    while sim.first_contact.numpy()[0] < 0:
        sim.advance(1e-3)
    v = sim.vel.numpy()[0]
    assert v[2, 1] > 10 * v[1, 1] > 0
    assert [e["type"] for e in sim.events(0)][-2:] == ["ball-ball", "ball-ball"]
    assert_valid_rest_state(sim, sim.rollout())


def test_per_environment_parameters(device):
    """Two environments with different rolling resistance: the ball rolls further on the faster cloth."""
    params = P.to_array(2)
    params[1, T.P_MU_R] *= 0.5
    pos = np.zeros((T.NUM_BALLS, 2))
    pos[T.CUE_BALL] = [0.0, -1.0]
    on_table = np.zeros(T.NUM_BALLS, dtype=bool)
    on_table[T.CUE_BALL] = True
    sim = BallSim(2, params=params, device=device)
    sim.reset(pos, on_table)
    sim.strike(speed=0.5, azimuth=np.pi / 2)  # slow enough that neither ball reaches the top cushion
    result = sim.rollout()
    travelled = result.pos[:, T.CUE_BALL, 1] + 1.0
    assert travelled[1] > 1.6 * travelled[0] > 0


def test_torch_view_shares_memory_and_warp_arrays_can_drive_a_strike(device):
    torch = pytest.importorskip("torch")
    import warp as wp

    sim = BallSim(3, device=device)
    pos = sim.torch_view("pos")
    assert pos.shape == (3, T.NUM_BALLS, 2) and pos.dtype == torch.float64
    before = pos[:, T.CUE_BALL].clone()
    speed = torch.tensor([0.5, 1.0, 1.5], dtype=torch.float64, device=pos.device)
    sim.strike(speed=wp.from_torch(speed), azimuth=0.0)
    sim.advance(0.2)
    moved = (pos[:, T.CUE_BALL] - before).norm(dim=1)  # the view shows the new state without copying
    assert bool((moved[1:] > moved[:-1]).all()) and float(moved[0]) > 0.05


@pytest.mark.parametrize("bb_model", [T.BB_CLOSED_FORM, T.BB_CLOTH_TERM, T.BB_MATHAVAN])
@pytest.mark.parametrize("cushion_model", [T.CUSHION_MATHAVAN, T.CUSHION_MIRROR])
def test_event_cache_gives_the_same_shots_as_recomputing_everything(device, bb_model, cushion_model):
    """cache_mode 1 (recompute only what an event changed) against 0 (recompute every ball after every event)."""
    n = 24 if bb_model != T.BB_MATHAVAN else 8
    shots = random_shots(n, seed=100 + bb_model)
    results = []
    for mode in (0, 1):
        sim = BallSim(n, params=NO_NAP, device=device, bb_model=bb_model, cushion_model=cushion_model)
        sim.cache_mode = mode
        sim.strike(**shots)
        results.append((sim.rollout(), sim.ev_count.numpy().copy(), sim.ev_type.numpy().copy()))
    (ref, ref_count, ref_types), (got, got_count, got_types) = results
    # Pack splits are chaotic: rounding-level differences in event times grow, so compare the shots
    # whose event sequences agree exactly (most of them) tightly, and require that most do.
    same = np.array([ref_count[k] == got_count[k] and np.array_equal(ref_types[k], got_types[k]) for k in range(n)])
    assert same.mean() > 0.7, same
    np.testing.assert_allclose(got.pos[same], ref.pos[same], atol=1e-9)
    np.testing.assert_array_equal(got.potted_mask[same], ref.potted_mask[same])
    np.testing.assert_array_equal(got.first_contact, ref.first_contact)


def test_event_cache_misses_no_collision_when_balls_stop_in_a_moving_ball_s_path(device):
    """A slow ball rolling towards balls that come to rest in front of it (regression test)."""
    n = 64
    sim = BallSim(n, device=device)
    sim.strike(**random_shots(n, seed=0))
    result = sim.rollout()
    assert_valid_rest_state(sim, result)


GEO = build_geometry(SPEC)
OFFSET = P.R * np.sqrt(1 - P.sin_theta**2)  # how close a ball centre gets to a cushion nose


@pytest.mark.parametrize("overlap", [2e-9, 1e-6, 1e-3])
def test_a_ball_starting_inside_a_cushion_bounces_out(device, overlap):
    """A ball that starts (or is pushed) inside a nose line and moves further in must bounce, at any
    depth (it used to tunnel through for overlaps above 1 nm and stop metres off the table)."""
    pos = np.zeros((T.NUM_BALLS, 2))
    pos[T.CUE_BALL] = [0.3, SPEC.length / 2 - OFFSET + overlap]
    on_table = np.eye(1, T.NUM_BALLS, dtype=bool)[0]
    sim = BallSim(1, device=device)
    sim.reset(pos, on_table)
    sim.strike(speed=1.0, azimuth=np.pi / 2)
    result = sim.rollout()
    assert sim.events(0)[0]["type"] == "cushion"
    assert result.pos[0, T.CUE_BALL, 1] < SPEC.length / 2 - OFFSET


def test_default_layout_uses_each_environments_ball_radius(device):
    params = P.to_array(3)
    params[:, T.P_R] = [0.0262, P.R, 0.0264]
    sim = BallSim(3, params=params, device=device)
    pos = sim.pos.numpy()
    for e in range(3):
        d = np.linalg.norm(pos[e, :, None] - pos[e, None], axis=-1) + np.eye(T.NUM_BALLS)
        assert d.min() >= 2 * params[e, T.P_R]


def test_parameters_are_validated():
    def bad(**kw):
        return BallParams(**kw).to_array(1)

    for params in (bad(nap_x=0.0, nap_y=0.0), bad(mu_r=0.0), bad(alpha_sp=0.0), bad(e_bb=1.2), bad(sin_theta=1.0)):
        with pytest.raises(ValueError):
            BallSim(1, params=params)
    sim = BallSim(1)
    with pytest.raises(ValueError, match="k_nap"):
        sim.set_params(bad(k_nap=1.0))
    with pytest.raises(ValueError, match="horizon"):
        sim.horizon = 0.0
    sim.set_params(bad(k_nap=0.3))
    assert sim.params.numpy()[0, T.P_K_NAP] == 0.3


def test_first_contact_and_potted_mask_agree_with_the_event_log(device):
    """first_contact is the cue ball's first ball contact, potted_mask holds every ball potted."""
    n = 256
    shots = random_shots(n, seed=11)
    shots["speed"] = shots["speed"] * 1.8
    sim = BallSim(n, device=device)
    sim.strike(**shots)
    result = sim.rollout()
    ev_count = sim.ev_count.numpy()
    for e in range(n):
        potted = sum(1 << b for b in range(T.NUM_BALLS) if result.state[e, b] == T.POCKETED)
        assert result.potted_mask[e] == potted, e
        if ev_count[e] > T.MAX_LOGGED_EVENTS:
            continue
        first = next((x["b"] if x["a"] == 0 else x["a"] for x in sim.events(e) if x["type"] == "ball-ball" and 0 in (x["a"], x["b"])), -1)
        assert result.first_contact[e] == first, e
    # Two pots in one shot: a straight pot with follow, the cue ball runs in after the red.
    mouth = MOUTHS[3]
    axis = np.sign(mouth) / np.linalg.norm(np.sign(mouth))
    pos, on_table, azimuth = straight_pot_layout(mouth, axis, distance_object=0.3, distance_cue=0.6)
    sim = BallSim(1, device=device)
    sim.reset(pos, on_table)
    sim.strike(speed=2.5, azimuth=azimuth, height=0.45)
    assert sim.rollout().potted_mask[0] == (1 << T.CUE_BALL) | (1 << 1)


def test_gently_pushed_touching_balls_never_overlap(device):
    """A ball rolling at 0.5 mm/s into a ball it touches (1e-10 m overlap, inside the contact
    tolerance) is a contact at once, not a slow overlap."""
    pos = np.zeros((T.NUM_BALLS, 2))
    pos[1] = [0.0, 2 * P.R - 1e-10]
    on_table = np.zeros(T.NUM_BALLS, dtype=bool)
    on_table[[T.CUE_BALL, 1]] = True
    sim = BallSim(1, device=device)
    sim.reset(pos, on_table)
    v = np.zeros((1, T.NUM_BALLS, 2))
    v[0, 0] = [0.0, 5e-4]
    w = np.zeros((1, T.NUM_BALLS, 3))
    w[0, 0] = [-5e-4 / P.R, 0.0, 0.0]
    st = sim.state.numpy().copy()
    st[0, 0] = T.ROLLING
    sim.vel.assign(v)
    sim.omega.assign(w)
    sim.state.assign(st)
    sim.invalidate_cache()
    sim.advance(0.1)
    events = sim.events(0)
    assert events[0]["type"] == "ball-ball" and events[0]["time"] == 0.0
    p = sim.pos.numpy()[0]
    assert np.linalg.norm(p[1] - p[0]) >= 2 * P.R - 1e-12


def test_simultaneous_contacts_are_resolved_in_ball_index_order(device):
    """Two reds touched at exactly the same time: the lower index is resolved first (README)."""
    pos = np.zeros((T.NUM_BALLS, 2))
    pos[T.CUE_BALL] = [0.0, -0.5]
    pos[1], pos[2] = [-P.R, 0.0], [P.R, 0.0]
    on_table = np.zeros(T.NUM_BALLS, dtype=bool)
    on_table[[T.CUE_BALL, 1, 2]] = True
    sim = BallSim(1, device=device)
    sim.reset(pos, on_table)
    # Rolling exactly along +y (a strike at azimuth pi/2 would carry cos(pi/2) = 6e-17 sideways).
    v = np.zeros((1, T.NUM_BALLS, 2))
    v[0, 0] = [0.0, 1.0]
    w = np.zeros((1, T.NUM_BALLS, 3))
    w[0, 0] = [-1.0 / P.R, 0.0, 0.0]
    st = sim.state.numpy().copy()
    st[0, 0] = T.ROLLING
    sim.vel.assign(v)
    sim.omega.assign(w)
    sim.state.assign(st)
    sim.invalidate_cache()
    sim.rollout()
    contacts = [{e["a"], e["b"]} for e in sim.events(0) if e["type"] == "ball-ball"]
    assert contacts[:2] == [{0, 1}, {0, 2}]


def _wall_clearance(points):
    """Distance from each point (k, 2) to the nearest cushion segment or jaw arc."""
    p0, p1 = GEO.line_p0, GEO.line_p1
    d = p1 - p0
    t = np.clip(((points[:, None] - p0) * d).sum(-1) / (d * d).sum(-1), 0.0, 1.0)
    seg = np.linalg.norm(points[:, None] - (p0 + t[..., None] * d), axis=-1).min(1)
    rel = points[:, None] - GEO.arc_c
    dist = np.linalg.norm(rel, axis=-1)
    inside = (rel * GEO.arc_dir).sum(-1) >= GEO.arc_cos_half * dist
    sh = np.sqrt(1 - GEO.arc_cos_half**2)
    ends = []
    for s in (1, -1):
        u = GEO.arc_dir
        rot = np.stack([u[:, 0] * GEO.arc_cos_half - s * u[:, 1] * sh, s * u[:, 0] * sh + u[:, 1] * GEO.arc_cos_half], -1)
        ends.append(np.linalg.norm(points[:, None] - (GEO.arc_c + GEO.arc_r[:, None] * rot), axis=-1))
    arc = np.where(inside, np.abs(dist - GEO.arc_r), np.minimum(*ends)).min(1)
    return np.minimum(seg, arc)


@pytest.mark.parametrize("pocket_index", range(6))
def test_balls_entering_a_pocket_close_beside_either_jaw_are_potted(device, pocket_index):
    """Straight rolling paths into the mouth that pass each jaw with 0.2 mm to spare are potted: the
    cushion segments must end where the jaws begin (no invisible wall in the mouth)."""
    c, r_cap = GEO.pocket_c[pocket_index], GEO.pocket_r[pocket_index]
    axis = np.sign(MOUTHS[pocket_index]) / np.linalg.norm(np.sign(MOUTHS[pocket_index]))
    side = np.array([-axis[1], axis[0]])
    s = np.linspace(0.0, 1.0, 801)
    clear = []
    for lateral in np.arange(-0.12, 0.12, 0.0001):
        start = c - 0.6 * axis + lateral * side
        path = start + s[:, None] * (c + lateral * side - start)
        path = path[np.linalg.norm(path - c, axis=1) > r_cap]  # up to where the capture circle takes it
        if len(path) and _wall_clearance(path).min() >= OFFSET + 2e-4 and np.all(np.abs(path) < [1.2, 2.0]):
            clear.append(lateral)
    lateral = np.array([min(clear), max(clear)])  # the paths closest to either jaw
    assert lateral[1] - lateral[0] > 0.02
    n = len(lateral)
    pos = np.zeros((n, T.NUM_BALLS, 2))
    pos[:, T.CUE_BALL] = c - 0.6 * axis + lateral[:, None] * side
    on_table = np.eye(1, T.NUM_BALLS, dtype=bool)[0]
    sim = BallSim(n, params=BallParams(k_nap=0.0), device=device)
    sim.reset(pos, on_table)
    v = np.zeros((n, T.NUM_BALLS, 2))
    v[:, 0] = 1.2 * axis
    w = np.zeros((n, T.NUM_BALLS, 3))
    w[:, 0, 0], w[:, 0, 1] = -v[:, 0, 1] / P.R, v[:, 0, 0] / P.R
    st = sim.state.numpy().copy()
    st[:, 0] = T.ROLLING
    sim.vel.assign(v)
    sim.omega.assign(w)
    sim.state.assign(st)
    sim.invalidate_cache()
    result = sim.rollout()
    for e in range(n):
        assert result.state[e, T.CUE_BALL] == T.POCKETED, (lateral[e], sim.events(e))
