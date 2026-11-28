"""
学習用CSVが dataset.py の前提を満たしているか確認する。
使い方: python check_dataset.py --config config/actuator_net.yaml
"""
import argparse

import numpy as np
import pandas as pd
import yaml


def check_file(path, cfg):
    d = cfg["data"]
    cols, chk = d["columns"], d["check"]
    vel_cols = cols["wheel_vel"] if isinstance(cols["wheel_vel"], list) else [cols["wheel_vel"]]
    need = [cols["time"], cols["cmd"], *vel_cols]
    problems = []

    df = pd.read_csv(path)
    missing = [c for c in need if c not in df.columns]
    if missing:
        return [f"列がありません: {missing}"]

    if df[need].isna().any().any():
        problems.append(f"欠損値(NaN)が {int(df[need].isna().sum().sum())} 個あります")

    dt = np.diff(df[cols["time"]].to_numpy())
    expect = 1.0 / d["sample_rate_hz"]
    bad = np.abs(dt - expect) > chk["dt_tolerance"]
    if bad.any():
        problems.append(f"時刻間隔が {expect:.3f} s でない箇所が {int(bad.sum())} 個あります"
                        f"（最初: {int(np.argmax(bad))} 行目付近）。途切れた所でファイルを分けてください")

    lo, hi = chk["cmd_range"]
    c = df[cols["cmd"]]
    if (c < lo).any() or (c > hi).any():
        problems.append(f"cmd が範囲 [{lo}, {hi}] を外れています（最小 {c.min():.1f}, 最大 {c.max():.1f}）")

    v = df[vel_cols].abs().to_numpy().max()
    if v > chk["max_abs_wheel_vel"]:
        problems.append(f"車輪速度の最大値 {v:.2f} rad/s が上限 {chk['max_abs_wheel_vel']} を超えています（単位を確認）")

    h = cfg["history"]
    min_len = (h["length"] - 1) * h["stride"] + h["predict_ahead"] + 1
    if len(df) < min_len:
        problems.append(f"行数 {len(df)} が履歴に必要な {min_len} 行より少ないです")

    dur = len(df) / d["sample_rate_hz"]
    print(f"{path}: {len(df)} 行, {dur / 60:.1f} 分")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/actuator_net.yaml")
    args = ap.parse_args()
    with open(args.config) as fp:
        cfg = yaml.safe_load(fp)

    ok = True
    for f in cfg["data"]["train_files"] + cfg["data"]["val_files"]:
        try:
            probs = check_file(f, cfg)
        except FileNotFoundError:
            probs = ["ファイルが見つかりません"]
            print(f"{f}:")
        for p in probs:
            print(f"  NG: {p}")
        ok &= not probs
    print("すべてOK" if ok else "問題があります")


if __name__ == "__main__":
    main()
