from collections.abc import Sequence

import torch

from isaaclab.actuators import ActuatorBase, ActuatorBaseCfg
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions


@configclass
class PIVelocityActuatorCfg(ActuatorBaseCfg):
    """PI velocity controller configuration."""

    class_type: type = None  # type: ignore

    # ==========================================================
    # PI controller parameters
    # ==========================================================
    p_gain: float = 1.0
    i_gain: float = 0.002
    integral_limit: float | None = None
    step_dt: float = 1.0 / 300.0  # 200Hzでの制御を想定

    # ==========================================================
    # Motor model parameters
    # ==========================================================
    torque_constant: float = 0.87  # N.m/A

    # T-N curve parameters
    base_speed: float = 11.5  # rad/s (~110 rpm)
    max_speed: float = 30.3  # rad/s (~289 rpm)

    current_limit: float = 23.0  # A

    # ==========================================================
    # Actuator / joint parameters
    # ==========================================================
    stiffness: float = 0.0
    damping: float = 0.0
    armature: float = 0.0105
    friction: float = 0.27675
    dynamic_friction: float = 0.1
    viscous_friction: float = 5.0e-5

    # ==========================================================
    # Limits
    # ==========================================================
    effort_limit: float = 12.0  # N.m
    velocity_limit: float = 30.0  # rad/s


class PIVelocityActuator(ActuatorBase):
    """PI velocity controller with T-N curve."""

    def __init__(
        self,
        cfg: PIVelocityActuatorCfg,
        joint_names,
        joint_ids,
        num_envs,
        device,
        stiffness,
        damping,
        armature,
        friction,
        dynamic_friction,
        viscous_friction,
        effort_limit,
        velocity_limit,
        
    ):
        super().__init__(
            cfg=cfg,
            joint_names=joint_names,
            joint_ids=joint_ids,
            num_envs=num_envs,
            device=device,
        )

        # ==========================================================
        # PI controller parameters
        # ==========================================================
        self.p_gain = cfg.p_gain
        self.i_gain = cfg.i_gain
        self.integral_limit = cfg.integral_limit
        self.step_dt = cfg.step_dt

        # ==========================================================
        # Motor model parameters
        # ==========================================================
        self.current_limit = cfg.current_limit
        self.torque_constant = cfg.torque_constant
        self.base_speed = cfg.base_speed
        self.max_speed = cfg.max_speed

        # ==========================================================
        # Actuator limits
        # ==========================================================
        self.effort_limit = effort_limit
        self.velocity_limit = velocity_limit

        # ==========================================================
        # Integral state
        # ==========================================================
        self.integral_error = torch.zeros(
            num_envs,
            self.num_joints,
            device=device,
        )

        # ==========================================================
        # Current tracking states
        # ==========================================================
        self.computed_current = torch.zeros(
            num_envs,
            self.num_joints,
            device=device,
        )

        self.applied_current = torch.zeros(
            num_envs,
            self.num_joints,
            device=device,
        )

    def reset(self, env_ids: Sequence[int]):
        """Reset the internal controller state."""
        if env_ids is None:
            self.integral_error.zero_()
            self.computed_current.zero_()
            self.applied_current.zero_()
        else:
            self.integral_error[env_ids] = 0.0
            self.computed_current[env_ids] = 0.0
            self.applied_current[env_ids] = 0.0

    def compute(
        self,
        control_action: ArticulationActions,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> ArticulationActions:
        """Compute motor effort from the velocity command."""

        # ==========================================================
        # Check control input
        # ==========================================================
        if control_action.joint_velocities is None:
            raise ValueError(
                "PIVelocityActuator requires joint_velocity commands."
            )

        velocity_target = control_action.joint_velocities

        # ==========================================================
        # Velocity error
        # ==========================================================
        velocity_error = velocity_target - joint_vel

        # ==========================================================
        # Integral term
        # ==========================================================
        integral_candidate = (
            self.integral_error
            + velocity_error * self.step_dt
        )

        # Integral windup protection
        if self.integral_limit is not None:
            integral_candidate = torch.clamp(
                integral_candidate,
                -self.integral_limit,
                self.integral_limit,
            )

        # ==========================================================
        # PI controller
        # ==========================================================
        current_unsaturated = (
            self.p_gain * velocity_error
            + self.i_gain * integral_candidate
        )

        # if control_action.joint_efforts is not None:
        #     current_unsaturated += control_action.joint_efforts

        # ==========================================================
        # Dynamic Current Limit (T-N Curve)
        # ==========================================================
        vel_abs = torch.abs(joint_vel)
        excess_vel = torch.clamp(
            vel_abs - self.base_speed,
            min=0.0,
        )
        speed_range = self.max_speed - self.base_speed
        if speed_range > 0.0:
            drop_ratio = excess_vel / speed_range
        else:
            drop_ratio = torch.zeros_like(excess_vel)

        drop_ratio = torch.clamp(
            drop_ratio,
            min=0.0,
            max=1.0,
        )
        dynamic_current_limit = (
            self.current_limit
            * (1.0 - drop_ratio)
        )
        actual_current_limit = torch.clamp(
            dynamic_current_limit,
            min=0.0,
            max=self.current_limit,
        )

        # ==========================================================
        # Current saturation
        # ==========================================================
        current = torch.clamp(
            current_unsaturated,
            -actual_current_limit,
            actual_current_limit,
        )

        # ==========================================================
        # Anti-windup
        # ==========================================================
        saturated_high = (current_unsaturated > actual_current_limit)
        saturated_low = (current_unsaturated < -actual_current_limit)

        integrate = ~(
            (saturated_high & (velocity_error > 0.0))
            | (saturated_low & (velocity_error < 0.0))
        )
        self.integral_error = torch.where(
            integrate,
            integral_candidate,
            self.integral_error,
        )

        # ==========================================================
        # Record controller states
        # ==========================================================
        self.computed_current[:] = current_unsaturated
        self.applied_current[:] = current

        # ==========================================================
        # Current -> torque
        # ==========================================================
        self.applied_effort[:] = torch.clamp(
            current * self.torque_constant,
            -self.effort_limit,
            self.effort_limit,
        )

        # ==========================================================
        # Return effort command to IsaacLab / PhysX
        # ==========================================================
        return ArticulationActions(
            joint_efforts=self.applied_effort,
        )


# ==============================================================
# Bind configuration to implementation
# ==============================================================

PIVelocityActuatorCfg.class_type = PIVelocityActuator