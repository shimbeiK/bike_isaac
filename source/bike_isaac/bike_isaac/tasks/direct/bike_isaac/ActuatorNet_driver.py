"""
学習済み ActuatorNet（TorchScript）を Isaac Lab の環境から使うための小さなラッパー。
1つのアクチュエータにつき1つ作る（後輪用・ステア用）。

- 指令 cmd と応答 state の履歴を、全環境ぶん GPU 上のリングバッファに持つ
- step() を ActuatorNet の周期（例: 50 Hz）で呼ぶと、次の周期の state の予測を返す
    後輪:   cmd = 指令 [%],     state = 角速度 [rad/s]
    ステア: cmd = 指令角 [rad], state = 実測角 [rad]
- 入力の並びは学習時と同じ: [cmd(t), cmd(t-s), ..., state(t), state(t-s), ...]
"""
from __future__ import annotations

import os

import torch
import yaml


def load_actuator_net_cfg(cfg_path: str) -> tuple[dict, str]:
    """設定 yaml を読み、(中身, yaml のあるフォルダ) を返す。"""
    with open(cfg_path) as fp:
        cfg = yaml.safe_load(fp)
    return cfg, os.path.dirname(os.path.abspath(cfg_path))


class ActuatorNetDriver:
    def __init__(self, name: str, cfg: dict, base_dir: str, num_envs: int, device: str | torch.device):
        resolve = lambda p: p if os.path.isabs(p) else os.path.join(base_dir, p)

        self.name = name
        self.enabled: bool = bool(cfg.get("enabled", True))
        self.sample_rate_hz: float = float(cfg["sample_rate_hz"])
        self.net_dt: float = 1.0 / self.sample_rate_hz
        self.cmd_scale: float = float(cfg["cmd_scale"])
        self.cmd_limit: float = float(cfg["cmd_limit"])
        self.state_noise_std: float = float(cfg.get("sim_state_noise_std", 0.0))
        self.device = torch.device(device)
        if not self.enabled:
            return

        with open(resolve(cfg["stats_path"])) as fp:
            stats = yaml.safe_load(fp)
        h = stats["history"]
        if h.get("predict_ahead", 1) != 1:
            raise ValueError(f"[{name}] predict_ahead は 1（1周期先）のモデルだけに対応しています")
        trained_hz = stats.get("sample_rate_hz")
        if trained_hz is not None and abs(float(trained_hz) - self.sample_rate_hz) > 1e-6:
            raise ValueError(f"[{name}] 学習時の周期 {trained_hz} Hz と設定の {self.sample_rate_hz} Hz が違います")

        self.model = torch.jit.load(resolve(cfg["model_path"]), map_location=self.device).eval()

        length, stride = int(h["length"]), int(h["stride"])
        self.buf_len = (length - 1) * stride + 1
        self.idx = torch.arange(length, device=self.device) * stride  # 0 が最新
        self.cmd_buf = torch.zeros(num_envs, self.buf_len, device=self.device)
        self.state_buf = torch.zeros(num_envs, self.buf_len, device=self.device)
        self.prediction = torch.zeros(num_envs, device=self.device)

    def action_to_cmd(self, action: torch.Tensor) -> torch.Tensor:
        """方策の出力（-1〜1）→ 指令（cmd_scale 倍し、±cmd_limit で切る）"""
        return torch.clamp(action * self.cmd_scale, -self.cmd_limit, self.cmd_limit)

    def reset(self, env_ids: torch.Tensor, cmd: torch.Tensor, state: torch.Tensor) -> None:
        """リセットした環境の履歴を、その時点の指令と状態がずっと続いていたものとして埋める。"""
        self.cmd_buf[env_ids] = cmd.unsqueeze(-1)
        self.state_buf[env_ids] = state.unsqueeze(-1)
        self.prediction[env_ids] = state

    @torch.no_grad()
    def step(self, cmd: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """
        cmd:   (N,) 指令（action_to_cmd 済みの値）
        state: (N,) シミュレーション上の現在の状態
        return:(N,) 次の周期の状態の予測
        """
        if self.state_noise_std > 0:
            state = state + torch.randn_like(state) * self.state_noise_std

        self.cmd_buf = torch.roll(self.cmd_buf, shifts=1, dims=1)
        self.state_buf = torch.roll(self.state_buf, shifts=1, dims=1)
        self.cmd_buf[:, 0] = cmd
        self.state_buf[:, 0] = state

        x = torch.cat([self.cmd_buf[:, self.idx], self.state_buf[:, self.idx]], dim=1)
        self.prediction = self.model(x).reshape(-1)
        return self.prediction