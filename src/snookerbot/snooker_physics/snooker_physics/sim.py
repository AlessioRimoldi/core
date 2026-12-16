"""BallSim: the host-side interface to the ball simulator.

Typical use, ball-only (shot-selection policy, calibration)::

    sim = BallSim(num_envs=4096)
    sim.reset()
    sim.strike(speed=2.0, azimuth=1.2, side=0.2)
    result = sim.rollout()

Next to a robot simulation, call ``strike_with_cue`` when the tip reaches the cue ball and
``advance(dt)`` once per step. Both use the same kernel, so a shot split into steps ends exactly
where ``rollout`` would end.
"""

from dataclasses import dataclass

import numpy as np
import warp as wp

from . import types as T
from .cue_strike import shot_to_cue, strike
from .params import BallParams, validate
from .step import advance
from .table import TableSpec, build_geometry, standard_layout

EVENT_NAMES = {
    T.EV_BALL_BALL: "ball-ball",
    T.EV_CUSHION_LINE: "cushion",
    T.EV_CUSHION_ARC: "jaw",
    T.EV_POCKET: "pocket",
    T.EV_SLIDE_TO_ROLL: "slide->roll",
    T.EV_ROLL_END: "roll end",
    T.EV_SPIN_END: "spin end",
}


@dataclass
class ShotResult:
    """Outcome of a shot for every environment (NumPy arrays)."""

    pos: np.ndarray  # (E, 22, 2) final ball positions
    state: np.ndarray  # (E, 22) final motion states (POCKETED for potted balls)
    time: np.ndarray  # (E,) duration of the shot
    first_contact: np.ndarray  # (E,) first ball the cue ball touched, -1 if none
    potted_mask: np.ndarray  # (E,) bit i set if ball i was potted in this shot
    status: np.ndarray  # (E,) status flags (types.ST_*)


@wp.kernel(enable_backward=False)
def _reset_envs(
    env_mask: wp.array[int],
    default_pos: wp.array2d[T.vec2],
    default_state: wp.array2d[int],
    pos: wp.array2d[T.vec2],
    vel: wp.array2d[T.vec2],
    omega: wp.array2d[T.vec3],
    state: wp.array2d[int],
    status: wp.array[int],
    time: wp.array[T.Scalar],
    budget: wp.array[T.Scalar],
    ev_count: wp.array[int],
    first_contact: wp.array[int],
    potted_mask: wp.array[int],
    shot_active: wp.array[int],
    shot_done: wp.array[int],
    cache_valid: wp.array[int],
):
    e = wp.tid()
    if env_mask[e] == 0:
        return
    zero = T.Scalar(0.0)
    for b in range(T.NUM_BALLS):
        pos[e, b] = default_pos[e, b]
        vel[e, b] = T.vec2(zero, zero)
        omega[e, b] = T.vec3(zero, zero, zero)
        state[e, b] = default_state[e, b]
    status[e] = 0
    time[e] = zero
    budget[e] = zero
    ev_count[e] = 0
    first_contact[e] = -1
    potted_mask[e] = 0
    shot_active[e] = 0
    shot_done[e] = 0
    cache_valid[e] = 0


class BallSim:
    def __init__(
        self,
        num_envs: int,
        table: TableSpec | None = None,
        params: BallParams | np.ndarray | None = None,
        device=None,
        bb_model: int = T.BB_CLOSED_FORM,
        cushion_model: int = T.CUSHION_MATHAVAN,
        bb_steps: int = 1000,
        cushion_steps: int = 128,
        max_events_per_launch: int = 4096,
    ):
        """
        params: one BallParams for every environment, or an array (num_envs, NUM_PARAMS) with a
            parameter set per environment (domain randomisation, calibration candidates).
        bb_steps: integration steps of the Mathavan ball-ball model (bb_model = BB_MATHAVAN only).
        cushion_steps: integration steps of the Mathavan cushion model.
        max_events_per_launch: safety cap on the events one kernel launch processes per
            environment (the longest shots seen so far had about 650). ``advance`` stops at the cap
            and sets ST_EVENT_CAP; ``rollout`` relaunches until every shot is finished.
        """
        self.num_envs = num_envs = int(num_envs)
        self.device = wp.get_device(device)
        self.table = table or TableSpec()
        self.bb_model = bb_model
        self.cushion_model = cushion_model
        self.bb_steps = bb_steps
        self.cushion_steps = cushion_steps
        self.max_events_per_launch = max_events_per_launch

        if params is None:
            params = BallParams()
        if isinstance(params, BallParams):
            params = params.to_array(num_envs)
        if params.shape != (num_envs, T.NUM_PARAMS):
            raise ValueError(f"params must have shape {(num_envs, T.NUM_PARAMS)}, got {params.shape}")
        validate(params)
        self.params = wp.array(params, dtype=T.Scalar, device=self.device)
        self.geometry = build_geometry(self.table).to_warp(self.device)

        d = self.device
        shape = (num_envs, T.NUM_BALLS)
        self.pos = wp.zeros(shape, dtype=T.vec2, device=d)
        self.vel = wp.zeros(shape, dtype=T.vec2, device=d)
        self.omega = wp.zeros(shape, dtype=T.vec3, device=d)
        self.state = wp.zeros(shape, dtype=int, device=d)
        self.time = wp.zeros(num_envs, dtype=T.Scalar, device=d)
        self.budget = wp.zeros(num_envs, dtype=T.Scalar, device=d)
        self.status = wp.zeros(num_envs, dtype=int, device=d)
        log_shape = (num_envs, T.MAX_LOGGED_EVENTS)
        self.ev_count = wp.zeros(num_envs, dtype=int, device=d)
        self.ev_type = wp.zeros(log_shape, dtype=int, device=d)
        self.ev_a = wp.zeros(log_shape, dtype=int, device=d)
        self.ev_b = wp.zeros(log_shape, dtype=int, device=d)
        self.ev_time = wp.zeros(log_shape, dtype=T.Scalar, device=d)
        self.ev_aux = wp.zeros(log_shape, dtype=T.Scalar, device=d)
        self.first_contact = wp.full(num_envs, -1, dtype=int, device=d)
        self.potted_mask = wp.zeros(num_envs, dtype=int, device=d)
        self.shot_active = wp.zeros(num_envs, dtype=int, device=d)  # a strike happened, balls still moving
        self.shot_done = wp.zeros(num_envs, dtype=int, device=d)  # the struck shot has come to rest
        # 1: a shot struck through the Newton coupling is rolled out to rest within the same step
        self.fast_forward = wp.full(num_envs, 1, dtype=int, device=d)
        # Event cache (see step.py)
        self.next_time = wp.zeros(shape, dtype=T.Scalar, device=d)
        self.next_kind = wp.zeros(shape, dtype=int, device=d)
        self.next_other = wp.zeros(shape, dtype=int, device=d)
        self.seg_end = wp.zeros(shape, dtype=T.Scalar, device=d)
        self.seg_acc = wp.zeros(shape, dtype=T.vec2, device=d)
        self.cache_valid = wp.zeros(num_envs, dtype=int, device=d)
        self.cache_mode = 1
        self._horizon = 1000.0  # look-ahead of a ball's event search [s]; see step.py
        # Cue strike inputs and outputs
        self.tip_vel = wp.zeros(num_envs, dtype=T.vec3, device=d)
        self.cue_axis = wp.zeros(num_envs, dtype=T.vec3, device=d)
        self.contact = wp.zeros(num_envs, dtype=T.vec3, device=d)
        self.recoil = wp.zeros(num_envs, dtype=T.vec3, device=d)
        self.bed_impulse = wp.zeros(num_envs, dtype=T.Scalar, device=d)
        self._armed_all = wp.full(num_envs, 1, dtype=int, device=d)  # BallSim strikes always start a new shot
        self.reset()

    # ------------------------------------------------------------------ set-up

    def reset(self, positions: np.ndarray | None = None, on_table: np.ndarray | None = None):
        """Place the balls at rest and clear all shot bookkeeping.

        positions: (22, 2) or (num_envs, 22, 2); default is the start-of-frame layout, built with each
            environment's own ball radius.
        on_table: boolean (22,) or (num_envs, 22); balls marked False are absent.
        """
        if positions is None:
            radii, which = np.unique(self.params.numpy()[:, T.P_R], return_inverse=True)
            positions = np.stack([standard_layout(self.table, R=float(r)) for r in radii])[which]
        positions = np.broadcast_to(np.asarray(positions, dtype=np.float64), (self.num_envs, T.NUM_BALLS, 2))
        if on_table is None:
            on_table = np.ones(T.NUM_BALLS, dtype=bool)
        on_table = np.broadcast_to(np.asarray(on_table, dtype=bool), (self.num_envs, T.NUM_BALLS))
        self.pos.assign(np.ascontiguousarray(positions))
        self.state.assign(np.where(on_table, T.STATIONARY, T.ABSENT).astype(np.int32))
        # kept for reset_envs
        self.default_pos = wp.clone(self.pos)
        self.default_state = wp.clone(self.state)
        self.vel.zero_()
        self.omega.zero_()
        self.status.zero_()
        self.time.zero_()
        self.ev_count.zero_()
        self.first_contact.fill_(-1)
        self.potted_mask.zero_()
        self.shot_active.zero_()
        self.shot_done.zero_()
        self.invalidate_cache()

    def reset_envs(self, env_mask: wp.array):
        """Put the environments with ``env_mask[e] != 0`` back to the layout of the last ``reset``.

        Runs on the device without transfers, so it can be used inside training loops.
        """
        wp.launch(
            _reset_envs,
            dim=self.num_envs,
            inputs=[
                env_mask,
                self.default_pos,
                self.default_state,
                self.pos,
                self.vel,
                self.omega,
                self.state,
                self.status,
                self.time,
                self.budget,
                self.ev_count,
                self.first_contact,
                self.potted_mask,
                self.shot_active,
                self.shot_done,
                self.cache_valid,
            ],
            device=self.device,
        )

    def invalidate_cache(self):
        """Call after writing ``pos``, ``vel``, ``omega``, ``state`` or ``params`` directly: the event cache is rebuilt."""
        self.cache_valid.zero_()

    def set_params(self, params: BallParams | np.ndarray):
        """Replace the parameters of every environment (checked with ``params.validate``)."""
        if isinstance(params, BallParams):
            params = params.to_array(self.num_envs)
        params = np.asarray(params, dtype=np.float64)
        if params.shape != (self.num_envs, T.NUM_PARAMS):
            raise ValueError(f"params must have shape {(self.num_envs, T.NUM_PARAMS)}, got {params.shape}")
        validate(params)
        self.params.assign(np.ascontiguousarray(params))
        self.invalidate_cache()

    @property
    def horizon(self) -> float:
        """Longest look-ahead of a translating ball's event search [s] (see step.py); must be positive."""
        return self._horizon

    @horizon.setter
    def horizon(self, value: float):
        if not value > 0.0:
            raise ValueError("horizon must be positive (re-checks at the horizon do not count as events)")
        self._horizon = float(value)

    def _per_env(self, value, dtype=np.float64) -> np.ndarray:
        return np.ascontiguousarray(np.broadcast_to(np.asarray(value, dtype=dtype), (self.num_envs,)))

    def _scalar_array(self, value) -> wp.array:
        """A float64 Warp array with one value per environment; Warp arrays are passed through."""
        if isinstance(value, wp.array):
            return value
        return wp.array(self._per_env(value), dtype=T.Scalar, device=self.device)

    def torch_view(self, name: str):
        """Zero-copy torch tensor of one of the simulator's arrays, e.g. 'pos', 'vel', 'state', 'status'.

        The tensor shares memory with the simulator (float64 for physical quantities), so it always
        shows the current state. Pass ``wp.from_torch(tensor)`` to ``strike`` to stay on the device.
        """
        return wp.to_torch(getattr(self, name))

    # ------------------------------------------------------------------ shots

    def strike(self, speed, azimuth, elevation=0.0, side=0.0, height=0.0, mask=None):
        """Strike the cue ball. Each argument is a scalar, an array with one value per environment,
        or a float64 Warp array on the simulator's device.

        speed: cue speed at impact [m/s]. azimuth: shot direction [rad], from +x towards +y.
        elevation: cue elevation [rad]. side, height: offset of the cue axis from the ball centre,
        as a fraction of the ball radius (side > 0 is left of the shot direction, height > 0 is
        above centre); the tip's dome touches the ball at R / (R + r_tip) of it (cue_strike.py).
        Starts a new shot in the struck environments: clears their event log and shot summary.
        """
        d = self.device
        args = [self._scalar_array(x) for x in (speed, azimuth, elevation, side, height)]
        wp.launch(
            shot_to_cue,
            dim=self.num_envs,
            inputs=[*args, self.params, self.tip_vel, self.cue_axis, self.contact],
            device=d,
        )
        self.strike_with_cue(mask=mask)

    def strike_with_cue(self, tip_vel=None, cue_axis=None, contact=None, mask=None, armed=None):
        """Strike the cue ball with a cue state taken from a robot simulation.

        tip_vel: (num_envs, 3) tip velocity. cue_axis: (num_envs, 3) unit vector from butt to tip.
        contact: (num_envs, 3) contact point relative to the cue-ball centre.
        Omitted arguments keep the values already stored in ``self.tip_vel`` etc.
        mask: environments to strike (default all); a Warp int array on the device keeps the call
        free of host transfers.
        armed: Warp int array; where it is 0 the strike is a second contact within the running shot
        (ST_DOUBLE_HIT, the shot's bookkeeping stays). Default: every strike starts a new shot.
        After the call ``self.recoil`` holds the impulse to apply to the cue.
        """
        for name, value in (("tip_vel", tip_vel), ("cue_axis", cue_axis), ("contact", contact)):
            if value is not None:
                getattr(self, name).assign(np.ascontiguousarray(np.asarray(value, dtype=np.float64)))
        if not isinstance(mask, wp.array):
            mask = wp.array(self._per_env(1 if mask is None else mask, np.int32), dtype=int, device=self.device)
        wp.launch(
            strike,
            dim=self.num_envs,
            inputs=[
                mask,
                self._armed_all if armed is None else armed,
                self.tip_vel,
                self.cue_axis,
                self.contact,
                self.params,
                self.vel,
                self.omega,
                self.state,
                self.status,
                self.recoil,
                self.bed_impulse,
                self.time,
                self.ev_count,
                self.first_contact,
                self.potted_mask,
                self.cache_valid,
                self.shot_active,
                self.shot_done,
            ],
            device=self.device,
        )

    def launch(self):
        """One launch of the event-loop kernel; uses up to ``self.budget`` seconds per environment."""
        g = self.geometry
        wp.launch(
            advance,
            dim=self.num_envs,
            inputs=[
                self.pos,
                self.vel,
                self.omega,
                self.state,
                self.time,
                self.budget,
                self.status,
                self.params,
                g["line_p0"],
                g["line_p1"],
                g["line_n"],
                g["arc_c"],
                g["arc_r"],
                g["arc_dir"],
                g["arc_cos_half"],
                g["pocket_c"],
                g["pocket_r"],
                self.next_time,
                self.next_kind,
                self.next_other,
                self.seg_end,
                self.seg_acc,
                self.cache_valid,
                self.ev_count,
                self.ev_type,
                self.ev_a,
                self.ev_b,
                self.ev_time,
                self.ev_aux,
                self.first_contact,
                self.potted_mask,
                self.shot_active,
                self.shot_done,
                self.bb_model,
                self.cushion_model,
                self.bb_steps,
                self.cushion_steps,
                self.max_events_per_launch,
                self.cache_mode,
                self.horizon,
            ],
            device=self.device,
        )

    def advance(self, dt: float | None = None):
        """Advance every environment by ``dt`` seconds (less if all its balls come to rest first).

        With ``dt=None`` the per-environment time budgets already in ``self.budget`` are used.
        One kernel launch and no transfer to the host, so it can be captured in a CUDA graph.
        An environment that hits the per-launch event cap stops early and sets ST_EVENT_CAP.
        """
        if dt is not None:
            self.budget.fill_(dt)
        self.launch()

    def rollout(self, max_time: float = 300.0) -> ShotResult:
        """Run every environment until all its balls are at rest (or ``max_time`` has passed)."""
        self.advance(max_time)
        while np.any(self.status.numpy() & T.ST_EVENT_CAP):
            self.launch()
        return self.result()

    # ------------------------------------------------------------------ read-out

    def result(self) -> ShotResult:
        return ShotResult(
            pos=self.pos.numpy().copy(),
            state=self.state.numpy().copy(),
            time=self.time.numpy().copy(),
            first_contact=self.first_contact.numpy().copy(),
            potted_mask=self.potted_mask.numpy().copy(),
            status=self.status.numpy().copy(),
        )

    def events(self, env: int = 0) -> list[dict]:
        """The logged events of one environment, in order: type, the balls or cushion involved, time, impulse."""
        n = min(int(self.ev_count.numpy()[env]), T.MAX_LOGGED_EVENTS)
        types, a, b = self.ev_type.numpy()[env, :n], self.ev_a.numpy()[env, :n], self.ev_b.numpy()[env, :n]
        times, aux = self.ev_time.numpy()[env, :n], self.ev_aux.numpy()[env, :n]
        return [
            {
                "type": EVENT_NAMES[int(types[k])],
                "a": int(a[k]),
                "b": int(b[k]),
                "time": float(times[k]),
                "impulse": float(aux[k]),
            }
            for k in range(n)
        ]
