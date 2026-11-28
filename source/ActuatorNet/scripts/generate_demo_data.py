"""
デモ用の合成データを作る（実機データではありません）。
バイク型ロボットを真似た2つの仮想アクチュエータに、論文 Table S.1 と同じ種類の指令を入れ、
後輪用（config/rear_wheel.yaml）とステア用（config/steering.yaml）の両方が読む CSV を書き出します。

  - 後輪: 指令 [%] → 角速度 [rad/s]（遅れ・不感帯・飽和・1次遅れ・静止摩擦・ノイズ）
  - ステア: 指令角 [rad] → 実測角 [rad]（遅れ・角度制限・速度制限・1次遅れ・ギアのがた・ノイズ）

CSV の列: t, rear_cmd, rear_vel, steer_cmd, steer_angle
後輪とステアの指令は、同じ種類の信号を別々の乱数で作ります（同時に動かしたデータになる）。

使い方: python generate_demo_data.py --config config/demo_data.yaml
"""
import argparse
import os

import numpy as np
import pandas as pd
import yaml


# ---------- 指令の生成 ----------

def n_steps(minutes, cfg):
    return int(minutes * 60 * cfg["sample_rate_hz"] * cfg["duration_scale"])


def gen_sine(p, cfg, rng):
    sr, total, out = cfg["sample_rate_hz"], n_steps(p["minutes"], cfg), []
    while sum(len(o) for o in out) < total:
        amp = rng.choice(p["amplitudes_pct"])
        f = rng.uniform(*p["freq_hz"])
        t = np.arange(int(sr * 3 / f)) / sr  # 3周期
        out += [amp * np.sin(2 * np.pi * f * t), np.zeros(sr)]
    return np.concatenate(out)[:total]


def gen_ramp(p, cfg, rng):
    sr, total, out = cfg["sample_rate_hz"], n_steps(p["minutes"], cfg), []
    while sum(len(o) for o in out) < total:
        amp = rng.choice(p["amplitudes_pct"])
        rise = rng.uniform(*p["rise_time_s"])
        up = np.linspace(0, amp, int(rise * sr))
        out += [up, np.full(sr, amp), up[::-1], np.zeros(sr)]
    return np.concatenate(out)[:total]


def gen_step(p, cfg, rng):
    sr, total, out = cfg["sample_rate_hz"], n_steps(p["minutes"], cfg), []
    levels = np.arange(-p["max_pct"], p["max_pct"] + 1, p["amplitude_step_pct"])
    while sum(len(o) for o in out) < total:
        amp = rng.choice(levels)
        hold = int(rng.uniform(*p["hold_s"]) * sr)
        out += [np.full(hold, amp), np.zeros(hold)]
    return np.concatenate(out)[:total]


def gen_zero(p, cfg, rng):
    return np.zeros(n_steps(p["minutes"], cfg))


def lowpass_noise(n, std, cutoff_hz, sr, rng):
    a = np.exp(-2 * np.pi * cutoff_hz / sr)
    x, y = rng.normal(0, 1, n), np.zeros(n)
    for i in range(1, n):
        y[i] = a * y[i - 1] + (1 - a) * x[i]
    return np.clip(y / (y.std() + 1e-9) * std, -100, 100)


def gen_balance(p, cfg, rng):
    return lowpass_noise(n_steps(p["minutes"], cfg), p["std_pct"], p["cutoff_hz"],
                         cfg["sample_rate_hz"], rng)


def gen_manual(p, cfg, rng):
    sr, total, out, cur = cfg["sample_rate_hz"], n_steps(p["minutes"], cfg), [], 0.0
    while sum(len(o) for o in out) < total:
        nxt = rng.uniform(-p["max_pct"], p["max_pct"])
        seg = int(rng.uniform(*p["segment_s"]) * sr)
        s = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, seg))  # なめらかに移る
        out.append(cur + (nxt - cur) * s)
        cur = nxt
    return np.concatenate(out)[:total]


GENERATORS = {"sine": gen_sine, "ramp": gen_ramp, "step": gen_step,
              "zero": gen_zero, "balance": gen_balance, "manual": gen_manual}


# ---------- 仮想アクチュエータ ----------

def delay(x, delay_s, sr):
    d = int(round(delay_s * sr))
    return np.concatenate([np.full(d, x[0] if len(x) else 0.0), x[:len(x) - d]])


def simulate_rear(cmd, a, sr, rng):
    """後輪: cmd[%] → 角速度 [rad/s]"""
    delayed = delay(cmd, a["delay_s"], sr)
    db = a["deadband_pct"]
    eff = np.sign(delayed) * np.maximum(np.abs(delayed) - db, 0) / (100 - db)
    target = np.clip(eff, -1, 1) * a["max_vel"]

    alpha = (1 / sr) / a["time_constant_s"]
    h = a["hysteresis"]
    vel = np.zeros(len(cmd))
    for i in range(1, len(cmd)):
        err = target[i] - vel[i - 1]
        # 止まっているときは、小さな差では動き出さない（静止摩擦の代わり）
        err = np.sign(err) * max(abs(err) - h, 0) if abs(vel[i - 1]) < h else err
        vel[i] = vel[i - 1] + alpha * err
    return vel + rng.normal(0, a["noise_std"], len(vel))


def simulate_steer(cmd, a, sr, rng):
    """ステア: 指令角 [rad] → 実測角 [rad]"""
    target = np.clip(delay(cmd, a["delay_s"], sr), -a["angle_limit"], a["angle_limit"])
    alpha = (1 / sr) / a["time_constant_s"]
    max_step = a["max_rate"] / sr
    b = a["backlash"]
    motor = np.zeros(len(cmd))
    shaft = np.zeros(len(cmd))
    for i in range(1, len(cmd)):
        step = np.clip(alpha * (target[i] - motor[i - 1]), -max_step, max_step)
        motor[i] = motor[i - 1] + step
        # ギアのがた: モーターと前輪の差が backlash を超えたときだけ前輪が動く
        s = shaft[i - 1]
        if motor[i] - s > b:
            s = motor[i] - b
        elif s - motor[i] > b:
            s = motor[i] + b
        shaft[i] = s
    return shaft + rng.normal(0, a["noise_std"], len(shaft))


def write_csv(path, rear_cmd, rear_vel, steer_cmd, steer_angle, sr):
    t = np.arange(len(rear_cmd)) / sr
    pd.DataFrame({"t": np.round(t, 4),
                  "rear_cmd": np.round(rear_cmd, 3),
                  "rear_vel": np.round(rear_vel, 5),
                  "steer_cmd": np.round(steer_cmd, 5),
                  "steer_angle": np.round(steer_angle, 5)}).to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/demo_data.yaml")
    args = ap.parse_args()
    with open(args.config) as fp:
        cfg = yaml.safe_load(fp)

    rng = np.random.default_rng(cfg["seed"])
    sr = cfg["sample_rate_hz"]
    os.makedirs(cfg["output_dir"], exist_ok=True)

    for split in ("train", "val"):
        for name, p in cfg[f"{split}_signals"].items():
            rear_cmd = GENERATORS[name](p, cfg, rng)
            steer_cmd = GENERATORS[name](p, cfg, rng) * cfg["steer_cmd_per_pct"]
            n = min(len(rear_cmd), len(steer_cmd))
            rear_cmd, steer_cmd = rear_cmd[:n], steer_cmd[:n]
            rear_vel = simulate_rear(rear_cmd, cfg["rear_actuator"], sr, rng)
            steer_angle = simulate_steer(steer_cmd, cfg["steer_actuator"], sr, rng)
            path = os.path.join(cfg["output_dir"], f"{split}_{name}.csv")
            write_csv(path, rear_cmd, rear_vel, steer_cmd, steer_angle, sr)
            print(f"{path}: {n} 行 ({n / sr / 60:.1f} 分)")


if __name__ == "__main__":
    main()
