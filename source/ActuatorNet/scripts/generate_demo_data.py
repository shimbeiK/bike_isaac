"""
デモ用の合成データを作る（実機データではありません）。
油圧駆動を真似た仮想アクチュエータ（遅れ・不感帯・飽和・1次遅れ・ヒステリシス・ノイズ）に、
論文 Table S.1 と同じ種類の指令を入れ、actuator_net.yaml が読む形式の CSV を書き出します。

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

def simulate_actuator(cmd, a, sr, rng):
    """cmd[%] → 左右の車輪角速度 [rad/s]"""
    d = int(round(a["delay_s"] * sr))
    delayed = np.concatenate([np.zeros(d), cmd[:len(cmd) - d]])

    db = a["deadband_pct"]
    eff = np.sign(delayed) * np.maximum(np.abs(delayed) - db, 0) / (100 - db)
    target = np.clip(eff, -1, 1) * a["max_wheel_vel"]

    alpha = (1 / sr) / a["time_constant_s"]
    h = a["hysteresis_rad_s"]
    vel = np.zeros(len(cmd))
    for i in range(1, len(cmd)):
        err = target[i] - vel[i - 1]
        # 小さな誤差では動き出さない（ヒステリシス・静止摩擦の代わり）
        err = np.sign(err) * max(abs(err) - h, 0) if abs(vel[i - 1]) < h else err
        vel[i] = vel[i - 1] + alpha * err

    left = vel + rng.normal(0, a["noise_std"], len(vel))
    right = vel * a["right_gain"] + rng.normal(0, a["noise_std"], len(vel))
    return left, right


def write_csv(path, cmd, left, right, sr):
    t = np.arange(len(cmd)) / sr
    pd.DataFrame({"t": np.round(t, 4), "cmd": np.round(cmd, 3),
                  "wheel_vel_left": np.round(left, 5),
                  "wheel_vel_right": np.round(right, 5)}).to_csv(path, index=False)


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
            cmd = GENERATORS[name](p, cfg, rng)
            left, right = simulate_actuator(cmd, cfg["actuator"], sr, rng)
            path = os.path.join(cfg["output_dir"], f"{split}_{name}.csv")
            write_csv(path, cmd, left, right, sr)
            print(f"{path}: {len(cmd)} 行 ({len(cmd) / sr / 60:.1f} 分)")


if __name__ == "__main__":
    main()
