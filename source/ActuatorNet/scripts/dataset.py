"""
ログCSVから actuator net の学習サンプル（履歴特徴量と目標値）を作る。torch 不要。

1つのアクチュエータにつき「指令 cmd」と「応答 state」の2列を使う。
  - 後輪:     cmd = 後輪の指令 [%],        state = 後輪の角速度 [rad/s]
  - ステア:   cmd = ステア角の指令 [rad],  state = ステア角の実測値 [rad]
どの列を使うかは設定 yaml の data.columns で決める。
"""
import numpy as np
import pandas as pd


def load_log(path, cfg):
    """1本のログを読み、(cmd, state) の1次元配列を返す。state が複数列なら平均する。"""
    cols = cfg["data"]["columns"]
    df = pd.read_csv(path)
    cmd = df[cols["cmd"]].to_numpy(dtype=np.float64)
    state_cols = cols["state"]
    if isinstance(state_cols, str):
        state_cols = [state_cols]
    state = df[state_cols].to_numpy(dtype=np.float64).mean(axis=1)
    return cmd, state


def history_indices(cfg):
    """現在時刻からさかのぼるオフセット。例: [0, 3, 6, ..., 87]"""
    h = cfg["history"]
    return np.arange(h["length"]) * h["stride"]


def make_samples(cmd, state, cfg):
    """
    特徴量 X: [cmd(t), cmd(t-s), ..., state(t), state(t-s), ...]  形状 (N, 2*length)
    目標値 y: state(t + predict_ahead)                             形状 (N,)
    """
    offs = history_indices(cfg)
    ahead = cfg["history"]["predict_ahead"]
    start = offs[-1]
    end = len(cmd) - ahead
    if end <= start:
        return np.empty((0, 2 * len(offs))), np.empty((0,))
    t = np.arange(start, end)
    idx = t[:, None] - offs[None, :]
    X = np.concatenate([cmd[idx], state[idx]], axis=1)
    y = state[t + ahead]
    return X, y


def build_dataset(files, cfg):
    Xs, ys = [], []
    for f in files:
        cmd, state = load_log(f, cfg)
        X, y = make_samples(cmd, state, cfg)
        Xs.append(X)
        ys.append(y)
    return np.concatenate(Xs), np.concatenate(ys)


def compute_stats(X, y):
    """標準化用の平均・標準偏差（学習データのみから計算）。"""
    eps = 1e-8
    return {
        "x_mean": X.mean(axis=0),
        "x_std": X.std(axis=0) + eps,
        "y_mean": float(y.mean()),
        "y_std": float(y.std() + eps),
    }


def estimate_lag(pred, true, max_lag):
    """相互相関が最大になるずれ [step]。正なら予測が遅れている。"""
    best, best_lag = -np.inf, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = pred[lag:], true[: len(true) - lag]
        else:
            a, b = pred[:lag], true[-lag:]
        c = np.corrcoef(a, b)[0, 1]  # 重なり長さに依存しない正規化相関
        if c > best:
            best, best_lag = c, lag
    return best_lag


def error_metrics(pred, true, sample_rate_hz, max_lag):
    err = np.abs(pred - true)
    return {
        "mae": float(err.mean()),
        "std": float(err.std()),
        "p95": float(np.percentile(err, 95)),
        "lag_s": estimate_lag(pred, true, max_lag) / sample_rate_hz,
    }
