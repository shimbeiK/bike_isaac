# custom_pi_actuator.py
import torch
from collections.abc import Sequence

from isaaclab.actuators.actuator_base import ActuatorBase
from isaaclab.actuators.actuator_cfg import ActuatorBaseCfg
from isaaclab.utils import configclass

@configclass
class PIActuatorCfg(ActuatorBaseCfg):
    """PI速度制御器用の設定クラス"""
    class_type: type = None # 下記でクラスをバインドします
    
    # PIゲイン
    p_gain: float = 5.0
    i_gain: float = 0.5
    
    # 制限値
    effort_limit: float = 12.0
    velocity_limit: float = 20.0

class PIActuator(ActuatorBase):
    is_implicit_model = False

    def __init__(
        self,
        cfg,
        joint_names,
        joint_ids,
        num_envs,
        device,
        stiffness=0.0,
        damping=0.0,
        armature=0.0,
        friction=0.0,
        effort_limit=torch.inf,
        velocity_limit=torch.inf,
    ):
        super().__init__(
            cfg=cfg,
            joint_names=joint_names,
            joint_ids=joint_ids,
            num_envs=num_envs,
            device=device,
            stiffness=stiffness,
            damping=damping,
            armature=armature,
            friction=friction,
            effort_limit=effort_limit,
            velocity_limit=velocity_limit,
        )

        self.integral_error = torch.zeros(
            num_envs,
            self.num_joints,
            device=device,
        )

    def reset(self, env_ids: Sequence[int]):
        self.integral_error[env_ids] = 0.0

    def compute(
        self,
        control_action: ArticulationActions,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> ArticulationActions:
        if control_action.joint_position is None:
            raise ValueError(
                "PIActuator requires joint_position commands."
            )

        q_des = control_action.joint_position
        q = joint_pos

        error = q_des - q

        self.integral_error += error * self._dt

        effort = (
            self.stiffness * error
            + self.cfg.ki * self.integral_error
        )

        if control_action.joint_effort is not None:
            effort = effort + control_action.joint_effort

        self.computed_effort[:] = effort
        self.applied_effort[:] = self._clip_effort(effort)

        return ArticulationActions(
            joint_effort=self.applied_effort,
        )