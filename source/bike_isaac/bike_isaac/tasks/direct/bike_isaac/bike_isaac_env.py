# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations
import math
import os
import torch
from collections.abc import Sequence
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import sample_uniform, euler_xyz_from_quat
from isaaclab.sensors import ImuCfg, Imu
from .bike_isaac_env_cfg import BikeIsaacEnvCfg
from .actuator_net_driver import ActuatorNetDriver, load_actuator_net_cfg  # [ActuatorNet]
from pxr import UsdPhysics

# [ActuatorNet] 設定ファイルの既定の場所（env cfg に actuator_net_cfg_path があればそちらを使う）
DEFAULT_ACTUATOR_NET_CFG = os.path.join(os.path.dirname(__file__), "config", "actuator_net_env.yaml")


def debug_print(env, *args, **kwargs):
    if env.cfg.debug:
        if not hasattr(env, "_debug_counter"):
            env._debug_counter = 0

        if env._debug_counter % 50 == 0:
            print(*args, **kwargs)

        env._debug_counter += 1


class BikeIsaacEnv(DirectRLEnv):
    cfg: BikeIsaacEnvCfg
    IMU_SITE_PATH = "/World/envs/env_.*/Robot/imu_link"

    def __init__(self, cfg: BikeIsaacEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._fork_dof_idx, _ = self.robot.find_joints(self.cfg.fork_dof_name)
        self._back_tire_dof_idx, _ = self.robot.find_joints(self.cfg.back_tire_dof_name)
        self.joint_pos = self.robot.data.joint_pos
        self.joint_vel = self.robot.data.joint_vel
        self.calculated_roll = torch.zeros(self.num_envs, device=self.device)
        self.calculated_roll_vel = torch.zeros(self.num_envs, device=self.device)

        # [ActuatorNet] 初期化 ------------------------------------------------------------
        self.actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self._rear_target = torch.zeros(self.num_envs, 1, device=self.device)   # 後輪の速度目標 [rad/s]
        self._steer_target = torch.zeros(self.num_envs, 1, device=self.device)  # ステアの位置目標（関節角）[rad]
        self._physics_step_count = 0

        cfg_path = getattr(self.cfg, "actuator_net_cfg_path", DEFAULT_ACTUATOR_NET_CFG)
        an_cfg, base_dir = load_actuator_net_cfg(cfg_path)
        steer_cfg = an_cfg["steering"]
        self._steer_offset = float(steer_cfg.get("joint_offset", 0.0))
        self._steer_fixed_cmd = float(steer_cfg["fixed_cmd"])  # シミュレーションの関節角で書いた値

        rear = ActuatorNetDriver("rear_wheel", an_cfg["rear_wheel"], base_dir, self.num_envs, self.device)
        steer = ActuatorNetDriver("steering", steer_cfg, base_dir, self.num_envs, self.device)
        # 指令の変換（action_to_cmd）は無効でも使うので、ドライバーは常に持ち、推論するかは enabled で決める
        self.rear_net: ActuatorNetDriver = rear
        self.steer_net: ActuatorNetDriver = steer
        self._rear_every = self._steps_per_net(rear)
        self._steer_every = self._steps_per_net(steer)
        # ---------------------------------------------------------------------------------

    def _steps_per_net(self, driver: ActuatorNetDriver) -> int:
        """[ActuatorNet] ActuatorNet を物理演算の何ステップごとに回すか。"""
        sim_dt = self.cfg.sim.dt
        ratio = driver.net_dt / sim_dt
        every = max(1, round(ratio))
        if driver.enabled:
            if abs(ratio - every) > 1e-6:
                print(f"[ActuatorNet:{driver.name}] 警告: 周期 {driver.net_dt:.4f} s が sim.dt {sim_dt:.4f} s の"
                      f"整数倍ではありません。{every} ステップごとに回します")
            print(f"[ActuatorNet:{driver.name}] 有効: {driver.sample_rate_hz:.0f} Hz（物理演算 {every} ステップごと）")
        else:
            print(f"[ActuatorNet:{driver.name}] 無効（従来の動作）")
        return every

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self.imu_cfg = ImuCfg(
            prim_path=self.IMU_SITE_PATH,
            update_period=1 / 200,
            history_length=0.0,
            debug_vis=False,
        )
        self.imu = Imu(self.imu_cfg)
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0,
                dynamic_friction=0.8,
                restitution=0.0,
                friction_combine_mode="average",
                restitution_combine_mode="average",
            )
        ))
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations["robot"] = self.robot
        self.scene.sensors["imu_site"] = self.imu
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        debug_print(self, "RAW actions:", actions[:, 0])
        self.actions = actions.clone()
        debug_print(self, "input action:", self.actions[:, 0])

    # [ActuatorNet] ステアの指令（実機の角度の基準: 直進 = 0 rad）
    def _steer_cmd(self) -> torch.Tensor:
        if self.actions.shape[1] >= 2:
            return self.steer_net.action_to_cmd(self.actions[:, 1])
        return torch.full((self.num_envs,), self._steer_fixed_cmd - self._steer_offset, device=self.device)

    def _apply_action(self) -> None:
        rear_actuator = self.robot.actuators["back_tire_pitch"]
        velocity_limit = rear_actuator.velocity_limit_sim[:, 0]
        rear_idx = self._back_tire_dof_idx[0]
        fork_idx = self._fork_dof_idx[0]

        # --- 後輪: 指令 [%] → ActuatorNet → 角速度の予測 ω̂ → 速度目標 ---
        if not self.rear_net.enabled:
            # 従来どおり: 方策の出力 × 速度上限 をそのまま速度目標にする
            self._rear_target = self.actions[:, 0:1] * velocity_limit.unsqueeze(-1)
        elif self._physics_step_count % self._rear_every == 0:
            rear_cmd = self.rear_net.action_to_cmd(self.actions[:, 0])
            rear_vel = self.robot.data.joint_vel[:, rear_idx]
            omega_hat = self.rear_net.step(rear_cmd, rear_vel)
            self._rear_target = torch.clamp(omega_hat, -velocity_limit, velocity_limit).unsqueeze(-1)
            debug_print(self, "rear cmd [%]:", rear_cmd[0].item(), " predicted ω̂:", omega_hat[0].item())

        # --- ステア: 指令角 → ActuatorNet → ステア角の予測 θ̂ → 位置目標 ---
        steer_cmd = self._steer_cmd()
        if not self.steer_net.enabled:
            # 従来どおり: 指令角をそのまま位置目標にする
            self._steer_target = (steer_cmd + self._steer_offset).unsqueeze(-1)
        elif self._physics_step_count % self._steer_every == 0:
            steer_angle = self.robot.data.joint_pos[:, fork_idx] - self._steer_offset
            theta_hat = self.steer_net.step(steer_cmd, steer_angle)
            self._steer_target = (theta_hat + self._steer_offset).unsqueeze(-1)
            debug_print(self, "steer cmd [rad]:", steer_cmd[0].item(), " predicted θ̂:", theta_hat[0].item())

        self._physics_step_count += 1
        self.robot.set_joint_velocity_target(self._rear_target, joint_ids=self._back_tire_dof_idx)
        self.robot.set_joint_position_target(self._steer_target, joint_ids=self._fork_dof_idx)
        debug_print(self, "actual rear vel:", self.robot.data.joint_vel[0, rear_idx].item(),
                    " actual steer:", self.robot.data.joint_pos[0, fork_idx].item())
        debug_print(self, "")

    def _get_observations(self) -> dict:
        compute_imu_data(self, self.scene["imu_site"].data)
        obs = torch.cat(
            (
                self.calculated_roll.unsqueeze(dim=1),
                self.calculated_roll_vel.unsqueeze(dim=1),
                self.actions[:, 0].unsqueeze(dim=1),
            ),
            dim=-1,
        )
        observations = {"policy": obs}
        return observations

    def _get_rewards(self) -> torch.Tensor:
        reset_terminated = self._get_dones()[0]
        total_reward, rew_termination, rew_roll_angle, rew_roll_vel, rew_stable = compute_rewards(
            rew_scale_terminated=self.cfg.rew_scale_terminated,
            rew_scale_roll_angle=self.cfg.rew_scale_roll_angle,
            rew_scale_roll_vel=self.cfg.rew_scale_roll_vel,
            rew_scale_stable=self.cfg.rew_scale_stable,
            roll_angle=self.calculated_roll,
            roll_vel=self.calculated_roll_vel,
            input_back_tire=self.actions[:, 0],
            reset_terminated=reset_terminated,
        )
        self.extras["log"] = {
            "Reward/termination": rew_termination.median(),
            "Reward/roll_angle": rew_roll_angle.median(),
            "Reward/roll_vel": rew_roll_vel.median(),
            "Reward/stable": rew_stable.median(),
            "Reward/total": total_reward.median(),
        }
        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        terminated = self.calculated_roll.abs() > math.radians(10)
        if self.cfg.debug:
            time_out = torch.zeros_like(time_out)
            terminated = torch.zeros_like(terminated)
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        self.calculated_roll[env_ids] = 0.0
        self.calculated_roll_vel[env_ids] = 0.0
        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]
        default_root_state = self.robot.data.default_root_state[env_ids].clone()
        default_root_state[:, :3] += self.scene.env_origins[env_ids]
        self.joint_pos[env_ids] = joint_pos
        self.joint_vel[env_ids] = joint_vel
        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        # [ActuatorNet] リセットした環境の履歴を、静止状態がずっと続いていたものとして埋め直す
        # （__init__ の途中で呼ばれても落ちないよう、属性の有無を確認する）
        rear_net: ActuatorNetDriver | None = getattr(self, "rear_net", None)
        steer_net: ActuatorNetDriver | None = getattr(self, "steer_net", None)
        if rear_net is None or steer_net is None:
            return
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self.actions[ids] = 0.0
        rear_vel0 = joint_vel[:, self._back_tire_dof_idx[0]]
        steer_pos0 = joint_pos[:, self._fork_dof_idx[0]]
        self._rear_target[ids] = rear_vel0.unsqueeze(-1)
        self._steer_target[ids] = steer_pos0.unsqueeze(-1)
        if rear_net.enabled:
            rear_net.reset(ids, torch.zeros_like(rear_vel0), rear_vel0)
        if steer_net.enabled:
            steer_angle0 = steer_pos0 - self._steer_offset
            steer_net.reset(ids, steer_angle0, steer_angle0)  # 指令 = 現在角（動いていない状態）


@torch.jit.script
def compute_rewards(
    rew_scale_terminated: float,
    rew_scale_roll_angle: float,
    rew_scale_roll_vel: float,
    rew_scale_stable: float,
    roll_angle: torch.Tensor,
    roll_vel: torch.Tensor,
    input_back_tire: torch.Tensor,
    reset_terminated: torch.Tensor,
):
    rew_termination = rew_scale_terminated * reset_terminated.float()
    rew_roll_angle = rew_scale_roll_angle * torch.abs(roll_angle)
    rew_roll_vel = rew_scale_roll_vel * torch.abs(roll_vel)
    rew_stable = rew_scale_stable * torch.abs(input_back_tire)
    total_reward = rew_termination + rew_roll_angle + rew_roll_vel + rew_stable
    return total_reward, rew_termination, rew_roll_angle, rew_roll_vel, rew_stable


def compute_imu_data(self, imu_data) -> None:
    roll, pitch, yaw = euler_xyz_from_quat(imu_data.quat_w)
    self.calculated_roll = roll
    self.calculated_roll_vel = imu_data.ang_vel_b[:, 0]