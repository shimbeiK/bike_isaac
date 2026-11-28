"""
actuator net を学習し、1ステップ評価・自己回帰評価・TorchScript 書き出しまで行う。
使い方: python train_actuator_net.py --config config/rear_wheel.yaml
        python train_actuator_net.py --config config/steering.yaml

rollout 対策（config の train セクション）:
  - state_noise_std / state_bias_std: 学習時に「state（後輪速度・ステア角）の履歴」へノイズとずれを足す。
    自分の予測誤差が履歴に入っても、正しい値へ戻るように学習させるため。
  - select_by: rollout にすると、検証データの rollout 誤差が最小のモデルを採用する。
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import yaml

from dataset import build_dataset, compute_stats, error_metrics, history_indices, load_log


ACTIVATIONS = {"softsign": nn.Softsign, "tanh": nn.Tanh, "elu": nn.ELU}


class ActuatorMLP(nn.Module):
    def __init__(self, in_dim, hidden, activation):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), ACTIVATIONS[activation]()]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class NormalizedActuatorNet(nn.Module):
    """標準化を内蔵した推論用モデル。入力は生の値（cmd, state）、出力は state と同じ単位。"""

    def __init__(self, mlp, stats):
        super().__init__()
        self.mlp = mlp
        self.register_buffer("x_mean", torch.tensor(stats["x_mean"], dtype=torch.float32))
        self.register_buffer("x_std", torch.tensor(stats["x_std"], dtype=torch.float32))
        self.y_mean = float(stats["y_mean"])
        self.y_std = float(stats["y_std"])

    def forward(self, x):
        z = (x - self.x_mean) / self.x_std
        return self.mlp(z) * self.y_std + self.y_mean


# ---------- rollout（予測値を履歴に戻して回す） ----------

def rollout_predict(model, cmd, vel, cfg, device="cpu"):
    """最初の履歴だけ実測値を使い、あとは予測値を履歴に戻して回す。(pred, true) を返す。"""
    offs = history_indices(cfg)
    sr = cfg["data"]["sample_rate_hz"]
    sec = cfg["eval"]["rollout_seconds"]
    start = offs[-1]
    end = len(cmd) - 1 if sec is None else min(len(cmd) - 1, start + int(sec * sr))
    sim_vel = vel.copy()
    x = torch.empty(1, 2 * len(offs), dtype=torch.float32, device=device)
    with torch.no_grad():
        for t in range(start, end):
            idx = t - offs
            x[0] = torch.from_numpy(np.concatenate([cmd[idx], sim_vel[idx]]).astype(np.float32))
            sim_vel[t + 1] = model(x).item()
    return sim_vel[start + 1:end + 1], vel[start + 1:end + 1]


def mean_rollout_mae(model, logs, cfg, device):
    maes = []
    for cmd, vel in logs:
        p, y = rollout_predict(model, cmd, vel, cfg, device)
        maes.append(np.abs(p - y).mean())
    return float(np.mean(maes))


# ---------- 学習 ----------

def train(cfg):
    tc = cfg["train"]
    torch.manual_seed(tc["seed"])
    np.random.seed(tc["seed"])
    dev = torch.device(tc["device"])
    L = cfg["history"]["length"]

    Xtr, ytr = build_dataset(cfg["data"]["train_files"], cfg)
    Xva, yva = build_dataset(cfg["data"]["val_files"], cfg)
    stats = compute_stats(Xtr, ytr)
    print(f"train samples: {len(ytr)}, val samples: {len(yva)}")

    def to_t(X, y):
        Xn = (X - stats["x_mean"]) / stats["x_std"]
        yn = (y - stats["y_mean"]) / stats["y_std"]
        return (torch.tensor(Xn, dtype=torch.float32, device=dev),
                torch.tensor(yn, dtype=torch.float32, device=dev))

    Xtr_t, ytr_t = to_t(Xtr, ytr)
    Xva_t, yva_t = to_t(Xva, yva)

    # state の履歴（後半 L 列）に足すノイズ・ずれを、標準化後の単位に直しておく
    vel_scale = torch.tensor(1.0 / stats["x_std"][L:], dtype=torch.float32, device=dev)
    noise_std = float(tc.get("state_noise_std", 0.0))
    bias_std = float(tc.get("state_bias_std", 0.0))

    mc = cfg["model"]
    mlp = ActuatorMLP(Xtr.shape[1], mc["hidden"], mc["activation"]).to(dev)
    wrapped = NormalizedActuatorNet(mlp, stats).to(dev)  # rollout 評価用（mlp と重みを共有）
    opt = torch.optim.Adam(mlp.parameters(), lr=tc["lr"])
    loss_fn = nn.MSELoss()

    select_by = tc.get("select_by", "val_loss")
    eval_every = int(tc.get("rollout_eval_every", 5))
    val_logs = [load_log(f, cfg) for f in cfg["data"]["val_files"]]

    best_score, best_state, wait = np.inf, None, 0
    n = len(ytr_t)
    for epoch in range(tc["max_epochs"]):
        mlp.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, tc["batch_size"]):
            b = perm[i:i + tc["batch_size"]]
            xb = Xtr_t[b].clone()
            if noise_std > 0 or bias_std > 0:
                noise = torch.randn(len(b), L, device=dev) * noise_std
                bias = torch.randn(len(b), 1, device=dev) * bias_std
                xb[:, L:] += (noise + bias) * vel_scale
            opt.zero_grad()
            loss = loss_fn(mlp(xb), ytr_t[b])
            loss.backward()
            opt.step()

        mlp.eval()
        with torch.no_grad():
            val = loss_fn(mlp(Xva_t), yva_t).item()

        if select_by == "rollout":
            if epoch % eval_every != 0:
                continue
            score = mean_rollout_mae(wrapped, val_logs, cfg, dev)
            msg = f"epoch {epoch:4d}  val_mse(norm) {val:.5f}  rollout_mae {score:.4f}"
            step = eval_every
        else:
            score = val
            msg = f"epoch {epoch:4d}  val_mse(norm) {val:.5f}"
            step = 1

        if score < best_score - 1e-6:
            best_score, wait = score, 0
            best_state = {k: v.clone() for k, v in mlp.state_dict().items()}
        else:
            wait += step
        if select_by == "rollout" or epoch % 10 == 0:
            print(f"{msg}  best {best_score:.5f}")
        if wait >= tc["early_stop_patience"]:
            print(f"early stop at epoch {epoch}")
            break

    mlp.load_state_dict(best_state)
    return NormalizedActuatorNet(mlp.cpu(), stats).eval(), stats


# ---------- 評価・書き出し ----------

def one_step_eval(model, files, cfg):
    sr, ml = cfg["data"]["sample_rate_hz"], cfg["eval"]["max_lag_steps"]
    for f in files:
        X, y = build_dataset([f], cfg)
        with torch.no_grad():
            p = model(torch.tensor(X, dtype=torch.float32)).numpy()
        print(f"[1-step]   {os.path.basename(f)}: {error_metrics(p, y, sr, ml)}")


def rollout_eval(model, files, cfg):
    """予測値を履歴に戻して回す。シミュレーション内での誤差の累積を確認する。"""
    sr, ml = cfg["data"]["sample_rate_hz"], cfg["eval"]["max_lag_steps"]
    for f in files:
        cmd, vel = load_log(f, cfg)
        p, y = rollout_predict(model, cmd, vel, cfg)
        print(f"[rollout]  {os.path.basename(f)}: {error_metrics(p, y, sr, ml)}")


def export(model, stats, cfg):
    oc = cfg["output"]
    os.makedirs(oc["dir"], exist_ok=True)
    in_dim = 2 * cfg["history"]["length"]
    traced = torch.jit.trace(model, torch.zeros(1, in_dim))
    path = os.path.join(oc["dir"], oc["torchscript_name"])
    traced.save(path)
    with open(os.path.join(oc["dir"], oc["stats_name"]), "w") as fp:
        yaml.safe_dump({
            "x_mean": stats["x_mean"].tolist(), "x_std": stats["x_std"].tolist(),
            "y_mean": stats["y_mean"], "y_std": stats["y_std"],
            "input_layout": "[cmd(t), cmd(t-stride), ..., state(t), state(t-stride), ...]",
            "columns": cfg["data"]["columns"],
            "sample_rate_hz": cfg["data"]["sample_rate_hz"],
            "history": cfg["history"],
        }, fp)
    print(f"saved: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/rear_wheel.yaml")
    args = ap.parse_args()
    with open(args.config) as fp:
        cfg = yaml.safe_load(fp)

    model, stats = train(cfg)
    one_step_eval(model, cfg["data"]["val_files"], cfg)
    rollout_eval(model, cfg["data"]["val_files"], cfg)
    export(model, stats, cfg)


if __name__ == "__main__":
    main()
