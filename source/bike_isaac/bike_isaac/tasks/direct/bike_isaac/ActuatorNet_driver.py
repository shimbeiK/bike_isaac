"""
学習済み ActuatorNet（TorchScript）を Isaac Lab の環境から使うための小さなラッパー。

- 指令と車輪速度の履歴を、全環境ぶん GPU 上のリングバッファに持つ
- step() を ActuatorNet の周期（例: 50 Hz）で呼ぶと、次の周期の車輪角速度 ω̂ [rad/s] を返す
- 入力の並びは学習時と同じ: [cmd(t), cmd(t-s), ..., vel(t), vel(t-s), ...]
"""
from __future__ import annotations

import os

import torch
import yaml


class ActuatorNetDriver:
    def __init__(self, cfg_path: str, num_envs: int, device: str | torch.device):
        with open(cfg_path) as fp:
            cfg = yaml.safe_load(fp)
        base = os.path.dirname(os.path.abspath(cfg_path))
        resolve = lambda p: p if os.path.isabs(p) else os.path.join(base, p)

        with open(resolve(cfg["stats_path"])) as fp:
            stats = yaml.safe_load(fp)
        h = stats["history"]
        if h.get("predict_ahead", 1) != 1:
            raise ValueError("predict_ahead は 1（1周期先）のモデルだけに対応しています")

        self.enabled: bool = bool(cfg.get("enabled", True))
        self.sample_rate_hz: float = float(cfg["sample_rate_hz"])
        self.net_dt: float = 1.0 / self.sample_rate_hz
        self.cmd_scale: float = float(cfg["cmd_scale"])
        self.cmd_limit: float = float(cfg["cmd_limit_pct"])
        self.vel_noise_std: float = float(cfg.get("sim_vel_noise_std", 0.0))

        self.device = torch.device(device)
        self.model = torch.jit.load(resolve(cfg["model_path"]), map_location=self.device).eval()

        length, stride = int(h["length"]), int(h["stride"])
        self.buf_len = (length - 1) * stride + 1          # 例: 30点・ストライド3 → 88
        self.idx = torch.arange(length, device=self.device) * stride  # 0, 3, ..., 87（0 が最新）
        self.cmd_buf = torch.zeros(num_envs, self.buf_len, device=self.device)
        self.vel_buf = torch.zeros(num_envs, self.buf_len, device=self.device)
        self.target = torch.zeros(num_envs, device=self.device)

    def reset(self, env_ids: torch.Tensor, wheel_vel: torch.Tensor | None = None) -> None:
        """リセットした環境の履歴を、静止状態（指令0、現在の車輪速度）で埋める。"""
        v = torch.zeros(len(env_ids), device=self.device) if wheel_vel is None else wheel_vel
        self.cmd_buf[env_ids] = 0.0
        self.vel_buf[env_ids] = v.unsqueeze(-1)
        self.target[env_ids] = v

    def action_to_cmd(self, action: torch.Tensor) -> torch.Tensor:
        """方策の出力（-1〜1）→ ジョイスティック指令 [%]"""
        return torch.clamp(action * self.cmd_scale, -self.cmd_limit, self.cmd_limit)

    @torch.no_grad()
    def step(self, action: torch.Tensor, wheel_vel: torch.Tensor) -> torch.Tensor:
        """
        action:    (N,) 方策の出力
        wheel_vel: (N,) シミュレーション上の現在の車輪角速度 [rad/s]
        return:    (N,) 次の周期の車輪角速度の予測 ω̂ [rad/s]
        """
        cmd = self.action_to_cmd(action)
        vel = wheel_vel
        if self.vel_noise_std > 0:
            vel = vel + torch.randn_like(vel) * self.vel_noise_std

        self.cmd_buf = torch.roll(self.cmd_buf, shifts=1, dims=1)
        self.vel_buf = torch.roll(self.vel_buf, shifts=1, dims=1)
        self.cmd_buf[:, 0] = cmd
        self.vel_buf[:, 0] = vel

        x = torch.cat([self.cmd_buf[:, self.idx], self.vel_buf[:, self.idx]], dim=1)
        self.target = self.model(x).reshape(-1)
        return self.target
