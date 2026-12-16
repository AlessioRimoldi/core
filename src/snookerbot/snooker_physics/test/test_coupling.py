"""The Newton coupling, checked on the test rig (cue on a sliding joint, no robot)."""

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

newton = pytest.importorskip("newton")

from snooker_physics import BallParams  # noqa: E402
from snooker_physics import types as T  # noqa: E402
from snooker_physics.coupling import CUE_TIP_OFFSET, NewtonBallCoupling, build_rig_scene  # noqa: E402
from snooker_physics.sim import BallSim  # noqa: E402

P = BallParams()
DT = 1.0e-3
JOINT_X = 0.14  # the sliding joint sits this far in front of the rig's main body
JOINT_Z = 0.0075


def make(device, n=1, side=0.0, height=0.0, params=P, fast_forward=False):
    """Rig aimed along +x at a cue ball at the table centre; the tip starts 10 cm from the ball.

    By default shots play out in real time, step by step (fast_forward=False).
    """
    pos = np.zeros((T.NUM_BALLS, 2))
    pos[1] = [0.6, 0.0]  # one red further along the shot line
    on_table = np.zeros(T.NUM_BALLS, dtype=bool)
    on_table[[T.CUE_BALL, 1]] = True
    sim = BallSim(n, params=params, device=device)
    sim.reset(pos, on_table)
    if not fast_forward:
        sim.fast_forward.zero_()
    tip_start = np.array([-P.R - 0.10, side * P.R, P.R + height * P.R])
    rig = tip_start - [JOINT_X + CUE_TIP_OFFSET, 0.0, JOINT_Z]
    model, coupling, linmot_dof = build_rig_scene(sim, rig)
    solver = newton.solvers.SolverMuJoCo(model)
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    coupling.write_ball_poses(state_0)
    return sim, model, coupling, solver, [state_0, state_1], control, linmot_dof


def run(sim, model, coupling, solver, states, control, linmot_dof, steps, push_until=0.08, force=12.0):
    """Push the cue with a constant force over the first part of its stroke, then let it coast."""
    cue = coupling.cue_body.numpy()
    history = []
    for _ in range(steps):
        state_0, state_1 = states
        state_0.clear_forces()
        coupling.apply_recoil(state_0, DT)
        stroke = state_0.joint_q.numpy()[model.joint_q_start.numpy()[model.joint_child.numpy().tolist().index(cue[0])]]
        joint_f = np.zeros(model.joint_dof_count, dtype=np.float32)
        if stroke < push_until:
            joint_f[linmot_dof] = force
        control.joint_f.assign(joint_f)
        solver.step(state_0, state_1, control, None, DT)
        coupling.step(state_1, DT)
        strikes = int(coupling.mask.numpy().sum())
        states[0], states[1] = state_1, state_0
        history.append((strikes, state_1.body_qd.numpy()[cue, 0].copy(), sim.vel.numpy()[:, T.CUE_BALL].copy()))
    return history


def test_kinematic_balls_follow_the_ball_simulator(device):
    sim, model, coupling, solver, states, control, dof = make(device)
    sim.strike(speed=1.0, azimuth=0.3)  # move the cue ball without the rig
    ball_bodies = [i for i, name in enumerate(model.body_label) if "ball_" in name]
    for _ in range(200):
        states[0].clear_forces()
        solver.step(states[0], states[1], control, None, DT)
        sim.advance(DT)
        coupling.write_ball_poses(states[1])
        states.reverse()
    body_q = states[0].body_q.numpy()[ball_bodies]
    pos, state = sim.pos.numpy()[0], sim.state.numpy()[0]
    on = state < T.POCKETED
    np.testing.assert_allclose(body_q[on, :2], pos[on], atol=1e-6)
    np.testing.assert_allclose(body_q[on, 2], P.R, atol=1e-6)
    assert np.all(body_q[~on, 2] < -0.4)  # absent balls are parked below the bed
    assert np.linalg.norm(pos[T.CUE_BALL]) > 0.1  # and the cue ball really moved


def test_centre_strike_gives_the_expected_ball_speed_and_recoil(device):
    params = BallParams(m_end=0.0)  # no squirt term, so the closed form below is exact
    setup = make(device, params=params)
    sim = setup[0]
    history = run(*setup, steps=250)
    hits = [k for k, h in enumerate(history) if h[0] > 0]
    assert len(hits) == 1, hits
    k = hits[0]
    v_cue_before = history[k][1][0]
    v_ball = history[k + 2][2][0]
    assert 1.0 < v_cue_before < 4.0
    np.testing.assert_allclose(sim.contact.numpy()[0], [-P.R, 0.0, 0.0], atol=1e-5)
    expected = (1 + params.e_tip) * v_cue_before / (1 + params.m / params.m_cue)
    assert abs(v_ball[0] - expected) / expected < 2e-3 and abs(v_ball[1]) < 1e-6
    # the cue loses the momentum the ball gained (the push has ended, so nothing else acts on it)
    v_cue_after = history[k + 3][1][0]
    np.testing.assert_allclose(params.m_cue * (v_cue_before - v_cue_after), params.m * expected, rtol=2e-2)
    assert not sim.status.numpy()[0] & T.ST_MISCUE
    # the shot then plays out in the ball simulator: the cue ball reaches the red
    for _ in range(1500):
        setup[2].step(setup[4][0], DT)
    assert sim.first_contact.numpy()[0] == 1


@pytest.mark.parametrize("r_tip", [0.0, P.r_tip])
def test_offset_rig_gives_side_spin_and_draw(device, r_tip):
    """A cue axis offset (0.3, -0.2) R strikes the ball at that offset times R / (R + r_tip) (Alciatore TP B-1)."""
    params = BallParams(r_tip=r_tip)
    setup = make(device, side=0.3, height=-0.2, params=params)
    sim = setup[0]
    history = run(*setup, steps=250)
    assert sum(h[0] for h in history) == 1
    contact = sim.contact.numpy()[0]
    offset = np.array([0.3, -0.2]) * P.R / (P.R + r_tip)
    np.testing.assert_allclose(contact[1:] / P.R, offset, atol=2e-3)
    np.testing.assert_allclose(np.linalg.norm(contact), P.R, rtol=1e-9)
    k = [i for i, h in enumerate(history) if h[0]][0]
    sim_ref = BallSim(1, params=params, device=device)
    sim_ref.reset(sim.pos.numpy() * 0, np.eye(1, T.NUM_BALLS, dtype=bool)[0])
    sim_ref.strike(speed=float(history[k][1][0]), azimuth=0.0, side=0.3, height=-0.2)
    # same result as striking the ball simulator directly with that speed and cue-axis offset
    hit_state = BallSim(1, params=params, device=device)
    hit_state.reset(sim.pos.numpy() * 0, np.eye(1, T.NUM_BALLS, dtype=bool)[0])
    hit_state.strike_with_cue(tip_vel=sim.tip_vel.numpy(), cue_axis=sim.cue_axis.numpy(), contact=sim.contact.numpy())
    np.testing.assert_allclose(hit_state.vel.numpy()[0, 0], sim_ref.vel.numpy()[0, 0], rtol=5e-3, atol=1e-4)
    w = sim_ref.omega.numpy()[0, 0]
    assert w[2] < -5.0 and w[1] < -5.0  # left-hand side gives clockwise spin; below centre gives backspin


def test_several_worlds_and_a_missed_ball(device):
    n = 3
    sim, model, coupling, solver, states, control, dof = make(device, n=n)
    pos = sim.pos.numpy().copy()
    pos[2, T.CUE_BALL] = [0.0, 0.2]  # in the third world the cue ball is not in front of the cue
    sim.pos.assign(pos)
    sim.invalidate_cache()
    coupling.write_ball_poses(states[0])
    history = run(sim, model, coupling, solver, states, control, dof, steps=250)
    assert sum(h[0] for h in history) == 2
    speed = np.linalg.norm(sim.vel.numpy()[:, T.CUE_BALL], axis=1)
    assert speed[0] > 1.0 and abs(speed[0] - speed[1]) < 1e-6 and speed[2] == 0.0


def test_a_newton_camera_sees_the_cue_ball_move(device):
    """Render an overhead view before and after a strike: the cue ball's pixels move along the shot."""
    import warp as wp
    from newton.sensors import SensorTiledCamera

    setup = make(device)
    sim, model, states = setup[0], setup[1], setup[4]
    camera = SensorTiledCamera(model=model)
    width = height = 128
    rays = camera.utils.compute_camera_rays_pinhole(width, height, camera_fovs=np.deg2rad(60.0))
    shape_index = camera.utils.create_shape_index_image_output(width, height, 1)
    depth = camera.utils.create_depth_image_output(width, height, 1)
    # 1.2 m above the table centre, looking straight down (the camera looks along its -z axis)
    pose = wp.transformf(wp.vec3f(0.0, 0.0, 1.2), wp.quatf(0.0, 0.0, 0.0, 1.0))
    transforms = wp.array([[pose]], dtype=wp.transformf, device=model.device)

    def render():
        model.bvh_refit_shapes(states[0])
        camera.update(states[0], transforms, rays, depth_image=depth, shape_index_image=shape_index)
        return shape_index.numpy().reshape(height, width), depth.numpy().reshape(height, width)

    # The cue ball starts directly below the camera: the centre pixel shows its top.
    ids, d = render()
    cue_ball_id = ids[height // 2, width // 2]
    assert abs(d[height // 2, width // 2] - (1.2 - 2 * P.R)) < 2e-3

    def ball_pixels():
        ids, _ = render()
        rows, cols = np.nonzero(ids == cue_ball_id)
        assert len(rows) > 10, "the cue ball is not in the image"
        return np.array([cols.mean(), rows.mean()])

    before = ball_pixels()
    run(*setup, steps=600)
    assert np.linalg.norm(sim.pos.numpy()[0, T.CUE_BALL]) > 0.2
    after = ball_pixels()
    shift = after - before
    assert abs(shift[0]) > 10 and abs(shift[1]) < 2  # moved along the image axis that maps to table x


def test_fast_forward_finishes_the_shot_in_the_strike_step(device):
    setup = make(device, fast_forward=True)
    sim = setup[0]
    history = run(*setup, steps=250)
    k = [i for i, h in enumerate(history) if h[0]][0]
    assert sum(h[0] for h in history) == 1
    assert sim.shot_done.numpy()[0] == 1 and sim.status.numpy()[0] & T.ST_AT_REST
    assert np.all(history[k][2] == 0.0)  # at rest right after the strike step
    assert sim.first_contact.numpy()[0] == 1
    # same outcome as striking a separate simulator with the detected cue state and rolling out
    ref = BallSim(1, device=device)
    ref.reset(make_layout()[0], make_layout()[1])
    ref.strike_with_cue(tip_vel=sim.tip_vel.numpy(), cue_axis=sim.cue_axis.numpy(), contact=sim.contact.numpy())
    result = ref.rollout()
    np.testing.assert_allclose(sim.pos.numpy()[0], result.pos[0], atol=1e-9)
    np.testing.assert_array_equal(sim.state.numpy()[0], result.state[0])


def make_layout():
    pos = np.zeros((T.NUM_BALLS, 2))
    pos[1] = [0.6, 0.0]
    on_table = np.zeros(T.NUM_BALLS, dtype=bool)
    on_table[[T.CUE_BALL, 1]] = True
    return pos, on_table


@pytest.mark.parametrize("fast_forward", [False, True])
def test_coupled_step_runs_inside_a_cuda_graph(device, fast_forward):
    """Capture recoil + solver + coupling steps in a CUDA graph: replaying it gives the eager result.

    Any transfer to the host inside the step would make the capture fail.
    """
    import warp as wp

    if not wp.get_device(device).is_cuda:
        pytest.skip("CUDA graphs need a CUDA device")
    results = []
    for use_graph in (False, True):
        sim, model, coupling, solver, states, control, dof = make(device, n=2, fast_forward=fast_forward)
        joint_f = np.zeros(model.joint_dof_count, dtype=np.float32)
        joint_f[dof] = 6.0  # constant push, the same in both runs
        control.joint_f.assign(joint_f)

        def two_steps(states=states, coupling=coupling, solver=solver, control=control):
            for a, b in ((0, 1), (1, 0)):
                states[a].clear_forces()
                coupling.apply_recoil(states[a], DT)
                solver.step(states[a], states[b], control, None, DT)
                coupling.step(states[b], DT)

        two_steps()  # compile everything outside the capture
        if use_graph:
            with wp.ScopedCapture(device=device) as capture:
                two_steps()
            for _ in range(124):
                wp.capture_launch(capture.graph)
        else:
            for _ in range(124):
                two_steps()
        wp.synchronize_device(device)
        results.append(
            (
                sim.pos.numpy().copy(),
                sim.vel.numpy().copy(),
                sim.shot_done.numpy().copy(),
                states[0].body_q.numpy().copy(),
            )
        )
    eager, graph = results
    assert np.linalg.norm(eager[0][0, T.CUE_BALL]) > 0.05  # the cue ball was struck and moved
    for a, b in zip(eager, graph, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-6)


def fake_cue_state(device, apex_x, v):
    """Stand-in for a Newton state: body 0 is the cue, its tip apex at (apex_x, 0, R), moving at v along +x."""
    n = 1 + T.NUM_BALLS
    q = np.zeros((n, 7), np.float32)
    q[:, 6] = 1.0  # identity rotation
    q[0, :3] = [apex_x - CUE_TIP_OFFSET, 0.0, P.R]
    qd = np.zeros((n, 6), np.float32)
    qd[0, :3] = [v, 0.0, 0.0]
    return SimpleNamespace(body_q=wp.array(q, dtype=wp.transformf, device=device),
                           body_qd=wp.array(qd, dtype=wp.spatial_vectorf, device=device),
                           body_f=wp.zeros(n, dtype=wp.spatial_vectorf, device=device))


@pytest.mark.parametrize("order", ["step", "substep"])
def test_real_time_strike_keeps_the_ball_clock_on_the_robot_clock(device, order):
    """After a strike at t*, the shot clock reads t_k - t* once the robot is at t_k, in both call orders.

    step: called after the solver step, with the state at t_k. substep: Isaac Lab's force callback,
    called before the solver substep with the state still at t_{k-1}. No solver: the cue moves on a
    prescribed path at constant speed.
    """
    dt, v, t_star = 1 / 480, 2.0, 3.3 / 480  # the apex reaches the ball 0.3 of the way into substep 4
    sim = BallSim(1, device=device)
    on_table = np.zeros(T.NUM_BALLS, dtype=bool)
    on_table[T.CUE_BALL] = True
    sim.reset(np.zeros((T.NUM_BALLS, 2)), on_table)
    sim.fast_forward.zero_()
    model = SimpleNamespace(device=wp.get_device(device), body_com=wp.zeros(1 + T.NUM_BALLS, dtype=wp.vec3f, device=device))
    coupling = NewtonBallCoupling(model, sim, np.array([0]), np.arange(1, 1 + T.NUM_BALLS))
    x0 = -P.R - v * t_star
    struck = False
    for k in range(1, 11):
        if order == "step":
            coupling.step(fake_cue_state(device, x0 + v * k * dt, v), dt)
        else:
            coupling.substep(fake_cue_state(device, x0 + v * (k - 1) * dt, v), dt)
        struck = struck or bool(coupling.mask.numpy()[0])
        if struck:  # float32 body poses limit t* to ~1e-7 s; the bug was a whole substep (2e-3 s)
            assert float(sim.time.numpy()[0]) == pytest.approx(k * dt - t_star, abs=1e-6)
    assert struck


def test_a_follow_through_double_hit_keeps_the_shot_and_flags_it(device):
    """A red 3 cm ahead: the stunned cue ball stops near it and the cue's follow-through touches it
    again. The shot goes on (first contact still the red) and ST_DOUBLE_HIT marks the foul."""
    setup = make(device, fast_forward=True)
    sim, coupling, states = setup[0], setup[2], setup[4]
    pos = np.zeros((T.NUM_BALLS, 2))
    pos[1] = [0.0825, 0.0]
    on_table = np.zeros(T.NUM_BALLS, dtype=bool)
    on_table[[T.CUE_BALL, 1]] = True
    sim.reset(pos, on_table)
    coupling.write_ball_poses(states[0])
    history = run(*setup, steps=300, push_until=0.2)
    assert sum(h[0] for h in history) >= 2
    assert sim.status.numpy()[0] & T.ST_DOUBLE_HIT
    assert sim.first_contact.numpy()[0] == 1
    # a new shot attempt re-arms the strike
    coupling.reset_tip()
    assert coupling.armed.numpy()[0] == 1


def test_reset_tip_drops_a_recoil_not_yet_applied(device):
    setup = make(device, fast_forward=True)
    model, coupling, states = setup[1], setup[2], setup[4]
    for _ in range(300):
        if run(*setup, steps=1)[0][0]:
            break
    assert np.any(coupling.pending.numpy()[0] != 0)
    coupling.reset_tip()
    state = model.state()
    state.body_q.assign(states[0].body_q)
    state.clear_forces()
    coupling.apply_recoil(state, DT)
    np.testing.assert_array_equal(state.body_f.numpy()[coupling.cue_body.numpy()[0]], 0.0)
