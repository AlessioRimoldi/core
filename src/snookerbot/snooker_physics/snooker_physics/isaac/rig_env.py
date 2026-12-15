"""A minimal Isaac Lab environment on the cue test rig, to run the ball simulator inside Isaac Lab.

The rig (cue on a sliding joint, see assets/cue_rig.urdf) and the 22 kinematic ball bodies are
added to every Newton world with Isaac Lab's per-world builder hook, as ``build_rig_scene`` does
in plain Newton. The ball simulator is driven by two NewtonManager callbacks, registered when the
physics model is ready and before the solver is set up, so they are part of the captured CUDA
graph of the physics step:

- a state-force callback before every solver substep: tip-strike detection, strike, ball advance
  and the recoil force on the cue (``NewtonBallCoupling.substep``);
- a post-step callback once per environment step: ball poses into the Newton state.

Action: LinMot force as a fraction of ``max_force``. Observation: cue stroke and stroke speed,
cue-ball distance from the table centre, and whether a shot has finished. Reward: 1 when a
finished shot's cue ball hit another ball, else 0. An episode ends when the struck shot has come to rest (with
fast-forward that is the step of the strike) or on time-out.

This rig only exists to test the integration and to time it; it is not a model of the robot.
"""

from __future__ import annotations

from collections.abc import Sequence

import isaaclab.sim as sim_utils
import numpy as np
import torch
import warp as wp
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.physics import PhysicsEvent
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_newton.cloner import newton_builder_world_hook
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonManager

from .. import types as T
from ..coupling import CUE_TIP_OFFSET, NewtonBallCoupling, add_rig_world, find_rig_bodies
from ..params import BallParams
from ..sim import BallSim
from ..table import standard_layout
from ..table_collision import add_table_colliders

JOINT_X = 0.14  # sliding joint in front of the rig's main body (assets/cue_rig.urdf)
JOINT_Z = 0.0075


@configclass
class RigSceneCfg(InteractiveSceneCfg):
    # Isaac Lab only builds per-world Newton models when the scene has something to clone; this
    # small kinematic, non-colliding body is that something. The rig and balls come from the hook.
    anchor = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Anchor",
        spawn=sim_utils.SphereCfg(
            radius=0.005,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -1.0)),
    )


@configclass
class RigEnvCfg(DirectRLEnvCfg):
    decimation = 4
    episode_length_s = 2.0
    action_space = 1
    observation_space = 4
    state_space = 0
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 240,
        render_interval=4,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(njmax=8, nconmax=4, integrator="implicitfast"),
            num_substeps=2,
            use_cuda_graph=True,
        ),
    )
    scene: RigSceneCfg = RigSceneCfg(num_envs=16, env_spacing=5.0, replicate_physics=True)
    max_force = 20.0  # [N]
    fast_forward = True  # finish a struck shot within the step of the strike
    tip_gap = 0.10  # distance of the cue tip from the cue ball at reset [m]
    red_position = (0.6, 0.0)  # object ball, straight ahead of the cue ball [m]
    full_rack = False  # True: all 22 balls; the cue ball sits below the blue and is shot up the table
    use_ball_physics = True  # False: the same env without the ball simulator's callbacks (for timing)
    # The table's collision primitives as static shapes (obstacles for a robot). Off by default: the rig
    # has no collision shapes, and with them the step loses most of its CUDA-graph speed-up here
    # (17.7 -> 58 ms at 4,096 envs, cause not found yet; the GPU kernel time itself does not change).
    table_colliders = False


class RigEnv(DirectRLEnv):
    cfg: RigEnvCfg

    def __init__(self, cfg: RigEnvCfg, render_mode: str | None = None, **kwargs):
        self._radius = R = BallParams().R
        # Cue ball position and shot direction; the rig is placed behind the cue ball along it.
        if cfg.full_rack:
            self._cue_ball, self._yaw = np.array([0.0, -0.4]), np.pi / 2
        else:
            self._cue_ball, self._yaw = np.array([0.0, 0.0]), 0.0
        d = np.array([np.cos(self._yaw), np.sin(self._yaw)])
        tip = np.array([*(self._cue_ball - (R + cfg.tip_gap) * d), R])
        self._rig_position = tip - np.array([*((JOINT_X + CUE_TIP_OFFSET) * d), JOINT_Z])
        with newton_builder_world_hook(self._add_world):
            super().__init__(cfg, render_mode, **kwargs)
        self._linmot_dof_t = torch.as_tensor(self.linmot_dof, device=self.device, dtype=torch.long)

    # ------------------------------------------------------------------ scene

    def _add_world(self, builder, world_index: int, world_pos: np.ndarray, world_quat: np.ndarray):
        """Per-world builder hook: the rig, the balls and the table colliders, relative to the world's origin."""
        add_rig_world(builder, self._rig_position, self._yaw, self._radius)
        if self.cfg.table_colliders:
            add_table_colliders(builder)

    def _setup_scene(self):
        self.sim.physics_manager.register_callback(
            self._on_physics_ready, PhysicsEvent.PHYSICS_READY, wrap_weak_ref=False
        )

    def _on_physics_ready(self, _payload=None):
        """The Newton model exists: build the ball simulator and hook it into the physics step."""
        model = NewtonManager.get_model()
        n = self.num_envs
        cue_body, ball_bodies, self.linmot_dof = find_rig_bodies(model, n)
        # The table sits where the rig says it is: its main body is at table origin + rig position.
        # Body transforms are not computed yet at this point, so run forward kinematics here.
        import newton

        fk_state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, fk_state)
        body_q = fk_state.body_q.numpy()
        main = [i for i, name in enumerate(model.body_label) if name.endswith("/main") or name == "main"]
        main = sorted(main, key=lambda i: model.body_world.numpy()[i])
        origins = body_q[main, :3].astype(np.float64) - self._rig_position

        self.balls = BallSim(n, device=self.device)
        if self.cfg.full_rack:
            layout = standard_layout(R=self._radius)
            on_table = np.ones(T.NUM_BALLS, dtype=bool)
        else:
            layout = np.zeros((T.NUM_BALLS, 2))
            layout[1] = self.cfg.red_position
            on_table = np.zeros(T.NUM_BALLS, dtype=bool)
            on_table[[T.CUE_BALL, 1]] = True
        layout[T.CUE_BALL] = self._cue_ball
        self.balls.reset(layout, on_table)
        if not self.cfg.fast_forward:
            self.balls.fast_forward.zero_()
        self.coupling = NewtonBallCoupling(model, self.balls, cue_body, ball_bodies, table_origin=origins)
        self._dt_sub = self.cfg.sim.dt / self.cfg.sim.physics.num_substeps
        self._env_mask = wp.zeros(n, dtype=int, device=self.device)
        if self.cfg.use_ball_physics:
            NewtonManager.register_state_force_callback(self._force_callback)
            NewtonManager.register_post_step_callback(self._post_step_callback)

    def _force_callback(self, state):
        self.coupling.substep(state, self._dt_sub)

    def _post_step_callback(self):
        self.coupling.write_ball_poses(NewtonManager.get_state_0())

    # ------------------------------------------------------------------ MDP

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clamp(-1.0, 1.0)

    def _apply_action(self) -> None:
        joint_f = wp.to_torch(NewtonManager.get_control().joint_f)
        joint_f[self._linmot_dof_t] = self.cfg.max_force * self.actions[:, 0]

    def _stroke(self):
        state = NewtonManager.get_state_0()
        q = wp.to_torch(state.joint_q)
        qd = wp.to_torch(state.joint_qd)
        if not hasattr(self, "_linmot_q_t"):
            self._linmot_q_t = torch.as_tensor(self._q_start_of_linmot(), device=self.device, dtype=torch.long)
        return q[self._linmot_q_t], qd[self._linmot_dof_t]

    def _q_start_of_linmot(self):
        if not hasattr(self, "_linmot_q"):
            model = NewtonManager.get_model()
            dof_to_joint = {int(d): j for j, d in enumerate(model.joint_qd_start.numpy()[:-1])}
            joints = [dof_to_joint[int(d)] for d in self.linmot_dof]
            self._linmot_q = model.joint_q_start.numpy()[joints]
        return self._linmot_q

    def _get_observations(self) -> dict:
        stroke, stroke_vel = self._stroke()
        cue_ball = wp.to_torch(self.balls.pos)[:, T.CUE_BALL].to(torch.float32)
        shot_done = wp.to_torch(self.balls.shot_done).to(torch.float32)
        obs = torch.stack([stroke, stroke_vel, cue_ball.norm(dim=1), shot_done], dim=1)
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        done = wp.to_torch(self.balls.shot_done) == 1
        hit = wp.to_torch(self.balls.first_contact) >= 1
        foul = (wp.to_torch(self.balls.status) & T.ST_DOUBLE_HIT) != 0  # the cue touched the cue ball twice
        return (done & hit & ~foul).to(torch.float32)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        done = wp.to_torch(self.balls.shot_done) == 1
        time_out = self.episode_length_buf >= self.max_episode_length
        return done, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        super()._reset_idx(env_ids)
        mask = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        mask[env_ids] = 1
        wp.copy(self._env_mask, wp.from_torch(mask))
        self.balls.reset_envs(self._env_mask)
        self.coupling.reset_tip(self._env_mask)
        # Cue back to the start of its stroke, at rest, in both state buffers.
        q_index = torch.as_tensor(self._q_start_of_linmot(), device=self.device)[env_ids]
        for state in (NewtonManager.get_state_0(), NewtonManager.get_state_1()):
            wp.to_torch(state.joint_q)[q_index] = 0.0
            wp.to_torch(state.joint_qd)[self._linmot_dof_t[env_ids]] = 0.0
        wp.to_torch(NewtonManager.get_control().joint_f)[self._linmot_dof_t[env_ids]] = 0.0
        model = NewtonManager.get_model()
        newton_state = NewtonManager.get_state_0()
        import newton

        newton.eval_fk(model, newton_state.joint_q, newton_state.joint_qd, newton_state)
        self.coupling.write_ball_poses(newton_state)
