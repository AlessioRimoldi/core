"""Coupling of the ball simulator to a Newton robot simulation.

Newton simulates the cue (and whatever carries it). The balls exist in Newton only as
kinematic spheres without collision, welded to the world so the solver carries no degrees of
freedom for them; their transforms come from BallSim and are written into ``state.body_q`` so
renderers and cameras see them. Per simulation step in plain Newton::

    state_0.clear_forces()
    coupling.apply_recoil(state_0, dt)      # reaction of the previous step's strike on the cue
    solver.step(state_0, state_1, control, contacts, dt)
    coupling.step(state_1, dt)              # detect the tip strike, advance the balls, write poses
    state_0, state_1 = state_1, state_0

In Isaac Lab, ``substep`` runs from a force callback before every solver substep and
``write_ball_poses`` once per environment step (see snooker_physics/isaac). Every call is made of
kernel launches only, with no transfer to the host, so it can sit inside a captured CUDA graph.

The tip strike is detected geometrically: the tip's dome (a sphere of radius ``r_tip`` touching
the tip apex from behind) is swept over the step against the cue ball, relative to the ball's
own motion. On a hit the cue-strike model gets the tip velocity, the cue axis and the contact
point, which lies on the line between the ball centre and the dome centre (Alciatore TP B-1). With
``sim.fast_forward[e] = 1`` (the default) the struck shot is then rolled out to rest within the
same step, so its outcome (``sim.shot_done``, ``first_contact``, ``potted_mask``, ``pos``) is
known immediately; with 0 the balls move on in real time.

Table frame: BallSim's origin (centre of the playing area) sits at ``table_origin`` in every
Newton world, with the bed surface at that height; x, y and z axes are parallel.

``build_rig_scene`` builds the test rig used to check all this without a robot: the cue
end-effector fixed in the world with the cue on a prismatic joint (assets/cue_rig.urdf).
"""

from pathlib import Path

import newton
import numpy as np
import warp as wp

from . import types as T
from .sim import BallSim

CUE_RIG_URDF = Path(__file__).parent / "assets" / "cue_rig.urdf"
CUE_TIP_OFFSET = 0.135  # tip position along +x in the rig's "cue" link frame [m]
HIDDEN_DEPTH = 0.5  # potted and absent balls are parked this far below the bed


@wp.kernel(enable_backward=False)
def _detect_strike(
    body_q: wp.array[wp.transformf],
    body_qd: wp.array[wp.spatial_vectorf],
    body_com: wp.array[wp.vec3f],
    cue_body: wp.array[int],
    tip_local: wp.vec3f,
    axis_local: wp.vec3f,
    table_origin: wp.array[wp.vec3d],
    dt: T.Scalar,
    ahead: int,
    pos: wp.array2d[T.vec2],
    vel: wp.array2d[T.vec2],
    state: wp.array2d[int],
    params: wp.array2d[T.Scalar],
    fast_forward: wp.array[int],
    tip_prev: wp.array[wp.vec3d],
    tip_valid: wp.array[int],
    mask: wp.array[int],
    tip_vel: wp.array[T.vec3],
    cue_axis: wp.array[T.vec3],
    contact: wp.array[T.vec3],
    budget: wp.array[T.Scalar],
):
    """Sweep the cue tip's dome from its previous position to the current one against the cue ball.

    The dome is a sphere of radius r_tip whose front point is the tip apex. It touches the ball
    when its centre is R + r_tip from the ball centre, at the point R along that line (Alciatore
    TP B-1). r_tip = 0 sweeps the apex itself. The sphere is wider than the real tip: an axis that
    passes the ball so far out that the real tip misses still touches, at a contact the strike
    rejects as a miscue (beyond max_offset or the tip edge).

    Sets ``mask[e]`` and the cue state at contact when the tip reaches the ball, and the time
    budget the balls get for this step: all of ``dt``, the part of ``dt`` after the strike, or
    "until rest" when the environment fast-forwards its shots.

    ``ahead`` is how many steps the balls are past the start of the sweep. 0 after the solver step
    (``step``): the balls are at the start of the swept interval and cover it. 1 in a callback that
    runs before the solver step (``substep``): the sweep covers the previous substep, the balls are
    already at its end, and a struck ball must also cover the coming substep.
    """
    e = wp.tid()
    zero = T.Scalar(0.0)
    one = T.Scalar(1.0)
    body = cue_body[e]
    xf = body_q[body]
    r_tip = params[e, T.P_R_TIP]
    p1f = wp.transform_point(xf, tip_local)
    af = wp.normalize(wp.transform_vector(xf, axis_local))
    # Dome centre, r_tip behind the apex; tip_prev holds the previous step's.
    p1 = wp.vec3d(T.Scalar(p1f[0]), T.Scalar(p1f[1]), T.Scalar(p1f[2])) - r_tip * wp.vec3d(
        T.Scalar(af[0]), T.Scalar(af[1]), T.Scalar(af[2])
    )
    p0 = tip_prev[e]
    tip_prev[e] = p1
    mask[e] = 0
    budget[e] = dt
    if tip_valid[e] == 0:
        tip_valid[e] = 1  # first step: there is no previous tip position to sweep from
        return
    if state[e, T.CUE_BALL] >= T.POCKETED:
        return
    R = params[e, T.P_R]
    reach = R + r_tip
    c = table_origin[e] + wp.vec3d(pos[e, T.CUE_BALL][0], pos[e, T.CUE_BALL][1], R)
    # The sweep starts where the ball was at the start of the swept interval.
    c = c - T.Scalar(ahead) * dt * wp.vec3d(vel[e, T.CUE_BALL][0], vel[e, T.CUE_BALL][1], zero)
    # First s in [0, 1] where the dome reaches the ball, coming from outside. The sweep is relative
    # to the ball, which may itself be moving (it leaves faster than the cue follows).
    d = p1 - p0 - dt * wp.vec3d(vel[e, T.CUE_BALL][0], vel[e, T.CUE_BALL][1], zero)
    f = p0 - c
    qa = wp.dot(d, d)
    qb = T.Scalar(2.0) * wp.dot(f, d)
    qc = wp.dot(f, f) - reach * reach
    if qc <= zero or qa <= zero or qb >= zero:
        return
    disc = qb * qb - T.Scalar(4.0) * qa * qc
    if disc < zero:
        return
    s = (-qb - wp.sqrt(disc)) / (T.Scalar(2.0) * qa)
    if s < zero or s > one:
        return
    # Tip velocity = velocity of the body's centre of mass + omega x lever arm.
    qd = body_qd[body]
    lever = p1f - wp.transform_point(xf, body_com[body])
    vf = wp.spatial_top(qd) + wp.cross(wp.spatial_bottom(qd), lever)
    mask[e] = 1
    tip_vel[e] = T.vec3(T.Scalar(vf[0]), T.Scalar(vf[1]), T.Scalar(vf[2]))
    cue_axis[e] = T.vec3(T.Scalar(af[0]), T.Scalar(af[1]), T.Scalar(af[2]))
    contact[e] = (p0 + s * d - c) * (R / reach)
    if fast_forward[e] == 1:
        budget[e] = T.Scalar(T.T_INF)
    else:
        budget[e] = dt * (one + T.Scalar(ahead) - s)


@wp.kernel(enable_backward=False)
def _stage_recoil(
    mask: wp.array[int],
    status: wp.array[int],
    recoil: wp.array[T.vec3],
    contact: wp.array[T.vec3],
    pos: wp.array2d[T.vec2],
    params: wp.array2d[T.Scalar],
    table_origin: wp.array[wp.vec3d],
    pending: wp.array[wp.vec3f],
    pending_point: wp.array[wp.vec3f],
):
    e = wp.tid()
    if mask[e] == 0 or (status[e] & T.ST_MISCUE) != 0:
        return
    j = recoil[e]
    pending[e] = wp.vec3f(wp.float32(j[0]), wp.float32(j[1]), wp.float32(j[2]))
    p = table_origin[e] + wp.vec3d(pos[e, T.CUE_BALL][0], pos[e, T.CUE_BALL][1], params[e, T.P_R]) + contact[e]
    pending_point[e] = wp.vec3f(wp.float32(p[0]), wp.float32(p[1]), wp.float32(p[2]))


@wp.kernel(enable_backward=False)
def _apply_recoil(
    body_q: wp.array[wp.transformf],
    body_com: wp.array[wp.vec3f],
    cue_body: wp.array[int],
    dt: wp.float32,
    pending: wp.array[wp.vec3f],
    pending_point: wp.array[wp.vec3f],
    body_f: wp.array[wp.spatial_vectorf],
):
    e = wp.tid()
    j = pending[e]
    if wp.length_sq(j) == 0.0:
        return
    body = cue_body[e]
    force = j / dt
    lever = pending_point[e] - wp.transform_point(body_q[body], body_com[body])
    body_f[body] = body_f[body] + wp.spatial_vector(force, wp.cross(lever, force))
    pending[e] = wp.vec3f(0.0, 0.0, 0.0)


@wp.kernel(enable_backward=False)
def _clear_where(env_mask: wp.array[int], flag: wp.array[int]):
    e = wp.tid()
    if env_mask[e] != 0:
        flag[e] = 0


@wp.kernel(enable_backward=False)
def _reset_tip_where(
    env_mask: wp.array[int], tip_valid: wp.array[int], armed: wp.array[int], pending: wp.array[wp.vec3f]
):
    e = wp.tid()
    if env_mask[e] != 0:
        tip_valid[e] = 0
        armed[e] = 1
        pending[e] = wp.vec3f(0.0, 0.0, 0.0)


@wp.kernel(enable_backward=False)
def _write_ball_poses(
    pos: wp.array2d[T.vec2],
    state: wp.array2d[int],
    params: wp.array2d[T.Scalar],
    table_origin: wp.array[wp.vec3d],
    ball_body: wp.array2d[int],
    body_q: wp.array[wp.transformf],
    body_qd: wp.array[wp.spatial_vectorf],
):
    e, b = wp.tid()
    z = params[e, T.P_R]
    if state[e, b] >= T.POCKETED:
        z = -T.Scalar(HIDDEN_DEPTH)
    p = table_origin[e] + wp.vec3d(pos[e, b][0], pos[e, b][1], z)
    body = ball_body[e, b]
    body_q[body] = wp.transformf(
        wp.vec3f(wp.float32(p[0]), wp.float32(p[1]), wp.float32(p[2])), wp.quat_identity(dtype=wp.float32)
    )
    body_qd[body] = wp.spatial_vectorf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


class NewtonBallCoupling:
    def __init__(
        self,
        model: newton.Model,
        sim: BallSim,
        cue_body: np.ndarray,
        ball_bodies: np.ndarray,
        tip_local=(CUE_TIP_OFFSET, 0.0, 0.0),
        axis_local=(1.0, 0.0, 0.0),
        table_origin=(0.0, 0.0, 0.0),
    ):
        """
        cue_body: (num_envs,) index of the Newton body that carries the cue tip, per world.
        ball_bodies: (num_envs, 22) indices of the kinematic ball bodies (see ``add_rig_world``).
        tip_local, axis_local: the tip point and the butt-to-tip direction in that body's frame.
        table_origin: position of BallSim's origin on the bed surface: one (x, y, z) for every
            world, or one per world (num_envs, 3).
        """
        self.model, self.sim = model, sim
        device = model.device
        if wp.get_device(device) != sim.device:
            raise ValueError("the Newton model and the ball simulator must be on the same device")
        radii = sim.params.numpy()[:, T.P_R]
        if np.any(radii != radii[0]):
            raise ValueError("every environment needs the same ball radius: the Newton ball spheres share one radius")
        n = sim.num_envs
        ball_bodies = np.asarray(ball_bodies, dtype=np.int32).reshape(n, T.NUM_BALLS)
        self.ball_body = wp.array(ball_bodies, dtype=int, device=device)
        self.cue_body = wp.array(np.asarray(cue_body, dtype=np.int32), dtype=int, device=device)
        self.tip_local = wp.vec3f(*tip_local)
        self.axis_local = wp.vec3f(*axis_local)
        origins = np.broadcast_to(np.asarray(table_origin, dtype=np.float64), (n, 3))
        self.table_origin = wp.array(np.ascontiguousarray(origins), dtype=wp.vec3d, device=device)
        self.tip_prev = wp.zeros(n, dtype=wp.vec3d, device=device)
        self.tip_valid = wp.zeros(n, dtype=int, device=device)
        self.mask = wp.zeros(n, dtype=int, device=device)  # 1 where the cue struck the ball in the last call
        self.pending = wp.zeros(n, dtype=wp.vec3f, device=device)
        self.pending_point = wp.zeros(n, dtype=wp.vec3f, device=device)
        # 1 until the cue strikes; a further tip contact in the same shot is a double hit (ST_DOUBLE_HIT)
        self.armed = wp.full(n, 1, dtype=int, device=device)

    def reset_tip(self, env_mask=None):
        """Start a new shot attempt for all or the masked environments (after teleporting the cue):
        forget the previous tip position and any recoil not yet applied, and arm the next strike."""
        if env_mask is None:
            self.tip_valid.zero_()
            self.pending.zero_()
            self.armed.fill_(1)
        else:
            wp.launch(
                _reset_tip_where,
                dim=self.sim.num_envs,
                inputs=[env_mask, self.tip_valid, self.armed, self.pending],
                device=self.model.device,
            )

    def apply_recoil(self, state: newton.State, dt: float):
        """Add the reaction of the last strike to the cue body's force for this step (once)."""
        wp.launch(
            _apply_recoil,
            dim=self.sim.num_envs,
            inputs=[
                state.body_q,
                self.model.body_com,
                self.cue_body,
                dt,
                self.pending,
                self.pending_point,
                state.body_f,
            ],
            device=self.model.device,
        )

    def strike_and_advance(self, state: newton.State, dt: float, ahead: int = 0):
        """Detect a tip strike over the last ``dt``, apply it to the cue ball and advance the balls.

        Only kernel launches with fixed shapes and no transfers to the host, so the call can be
        captured in a CUDA graph. After it, ``self.mask`` marks the environments that were struck
        and the recoil is staged for ``apply_recoil``.
        """
        sim, device = self.sim, self.model.device
        wp.launch(
            _detect_strike,
            dim=sim.num_envs,
            inputs=[
                state.body_q,
                state.body_qd,
                self.model.body_com,
                self.cue_body,
                self.tip_local,
                self.axis_local,
                self.table_origin,
                dt,
                ahead,
                sim.pos,
                sim.vel,
                sim.state,
                sim.params,
                sim.fast_forward,
                self.tip_prev,
                self.tip_valid,
                self.mask,
                sim.tip_vel,
                sim.cue_axis,
                sim.contact,
                sim.budget,
            ],
            device=device,
        )
        sim.strike_with_cue(mask=self.mask, armed=self.armed)
        wp.launch(_clear_where, dim=sim.num_envs, inputs=[self.mask, self.armed], device=device)  # one strike per shot
        wp.launch(
            _stage_recoil,
            dim=sim.num_envs,
            inputs=[
                self.mask,
                sim.status,
                sim.recoil,
                sim.contact,
                sim.pos,
                sim.params,
                self.table_origin,
                self.pending,
                self.pending_point,
            ],
            device=device,
        )
        sim.advance()  # uses the per-environment budgets set by the detection

    def step(self, state: newton.State, dt: float):
        """One step in plain Newton: call with the state the solver just produced.

        Detects the strike, advances the balls and writes their poses into ``state``. The recoil is
        applied by ``apply_recoil`` before the next solver step. Graph-capturable.
        """
        self.strike_and_advance(state, dt)
        self.write_ball_poses(state)

    def substep(self, state: newton.State, dt: float):
        """For a force callback that runs before every solver substep (Isaac Lab's Newton backend).

        ``state`` is at the start of the coming substep, so the strike is detected over the
        previous substep and a struck ball is advanced to the end of the coming one. Advances the
        balls by ``dt`` and adds the recoil to ``state.body_f`` for the coming substep. Ball poses
        are written separately, once per environment step, with ``write_ball_poses``.
        Graph-capturable.
        """
        self.strike_and_advance(state, dt, ahead=1)
        self.apply_recoil(state, dt)

    def write_ball_poses(self, state: newton.State):
        """Write the ball transforms into ``state.body_q`` (zero velocity in ``body_qd``).

        The ball bodies are kinematic and welded to the world (see ``add_rig_world``), so the solver
        neither moves them nor carries degrees of freedom for them; renderers and cameras read
        ``body_q``. Call it after the last solver substep of a step.
        """
        sim = self.sim
        wp.launch(
            _write_ball_poses,
            dim=(sim.num_envs, T.NUM_BALLS),
            inputs=[sim.pos, sim.state, sim.params, self.table_origin, self.ball_body, state.body_q, state.body_qd],
            device=self.model.device,
        )


def add_rig_world(builder: newton.ModelBuilder, rig_position, rig_yaw: float, radius: float, balls: bool = True):
    """Add the test rig and the 22 kinematic, non-colliding ball bodies to one world's builder.

    rig_position is in the world's frame (the table frame: bed surface at z = 0).
    """
    xform = wp.transform(wp.vec3(*rig_position), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), rig_yaw))
    builder.add_urdf(str(CUE_RIG_URDF), xform=xform, floating=False, enable_self_collisions=False)
    if not balls:
        return
    # Each ball is a kinematic body welded to the world. Newton's MuJoCo solver turns such bodies
    # into mocap bodies without degrees of freedom; as free-jointed kinematic bodies the 22 balls
    # would add 132 degrees of freedom per world and slow the solver down about 17 times.
    visual_only = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, density=0.0)
    hidden = wp.transform(wp.vec3(0.0, 0.0, -HIDDEN_DEPTH), wp.quat_identity())
    for b in range(T.NUM_BALLS):
        body = builder.add_link(xform=hidden, mass=1.0, is_kinematic=True, label=f"ball_{b}")
        builder.add_shape_sphere(body, radius=radius, cfg=visual_only)
        joint = builder.add_joint_fixed(-1, body, parent_xform=hidden, label=f"ball_{b}_weld")
        builder.add_articulation([joint], label=f"ball_{b}")


def find_rig_bodies(model: newton.Model, num_envs: int):
    """Indices of the cue body (num_envs,), the ball bodies (num_envs, 22) and the cue's sliding
    joint DOF (num_envs,) in a model built with ``add_rig_world``, ordered by world."""
    labels = model.body_label
    world = model.body_world.numpy()
    cue = [i for i, name in enumerate(labels) if name.endswith("/cue") or name == "cue"]
    balls = [i for i, name in enumerate(labels) if name.split("/")[-1].startswith("ball_")]
    cue = sorted(cue, key=lambda i: world[i])
    balls = sorted(balls, key=lambda i: (world[i], int(labels[i].split("ball_")[-1])))
    joints = [j for j, name in enumerate(model.joint_label) if name.endswith("cue_joint")]
    joint_world = model.joint_world.numpy()
    joints = sorted(joints, key=lambda j: joint_world[j])
    linmot_dof = model.joint_qd_start.numpy()[joints]
    return np.array(cue), np.array(balls).reshape(num_envs, T.NUM_BALLS), np.asarray(linmot_dof)


def build_rig_scene(sim: BallSim, rig_position, rig_yaw: float = 0.0, device=None):
    """The test rig in every world, plus the 22 kinematic ball bodies, in plain Newton.

    rig_position: position of the rig's main body in the table frame (bed surface at z = 0).
    rig_yaw: direction the cue points in, as an azimuth [rad] from +x towards +y.
    Returns (model, coupling, linmot_dof): ``linmot_dof[e]`` is the index of the cue's sliding
    joint in the joint velocity / force arrays of world e.
    """
    world = newton.ModelBuilder()
    add_rig_world(world, rig_position, rig_yaw, float(sim.params.numpy()[0, T.P_R]))
    scene = newton.ModelBuilder()
    scene.replicate(world, sim.num_envs)
    model = scene.finalize(device=device or sim.device)
    cue_body, ball_bodies, linmot_dof = find_rig_bodies(model, sim.num_envs)
    return model, NewtonBallCoupling(model, sim, cue_body, ball_bodies), linmot_dof
