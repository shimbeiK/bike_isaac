"""
actuator net を学習し、1ステップ評価・自己回帰評価・TorchScript 書き出しまで行う。

使い方:
    python train_actuator_net.py --config config/actuator_net.yaml

自己回帰評価対策（設定ファイルの train セクション）:
  - vel_noise_std / vel_bias_std:
    学習時に「車輪速度の履歴」へノイズとずれを加える。
    自分の予測誤差が履歴に入っても、正しい値へ戻るように学習させるため。
  - select_by:
    rollout に設定すると、検証データの自己回帰誤差が最小のモデルを採用する。
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import yaml

from dataset import build_dataset, compute_stats, error_metrics, history_indices, load_log


活性化関数 = {
    "softsign": nn.Softsign,
    "tanh": nn.Tanh,
    "elu": nn.ELU,
}

class アクチュエータMLP(nn.Module):
    def __init__(self, 入力次元, 隠れ層構成, 活性化関数):
        super().__init__()

        層構成, 次元 = [], 入力次元

        for 隠れ層の次元 in 隠れ層構成:
            層構成 += [
                nn.Linear(次元, 隠れ層の次元),
                活性化関数[活性化関数](),
            ]
            次元 = 隠れ層の次元

        層構成.append(nn.Linear(次元, 1))
        self.net = nn.Sequential(*層構成)

    def forward(self, 入力):
        return self.net(入力).squeeze(-1)


class 正規化内蔵アクチュエータネットワーク(nn.Module):
    """
    標準化処理を内蔵した推論用モデル。

    入力:
        生の値（指令値[%], 車輪速度[rad/s]）

    出力:
        車輪速度[rad/s]
    """

    def __init__(self, MLP, 統計量):
        super().__init__()

        self.mlp = MLP

        self.register_buffer(
            "入力平均",
            torch.tensor(統計量["x_mean"], dtype=torch.float32),
        )

        self.register_buffer(
            "入力標準偏差",
            torch.tensor(統計量["x_std"], dtype=torch.float32),
        )

        self.出力平均 = float(統計量["y_mean"])
        self.出力標準偏差 = float(統計量["y_std"])

    def forward(self, 入力):
        標準化入力 = (入力 - self.入力平均) / self.入力標準偏差

        return (
            self.mlp(標準化入力)
            * self.出力標準偏差
            + self.出力平均
        )


# ---------- 自己回帰評価（予測値を履歴に戻して繰り返し予測） ----------


def 自己回帰予測(モデル, 指令値, 車輪速度, 設定, デバイス="cpu"):
    """
    最初の履歴だけ実測値を使い、
    以降は予測値を履歴に戻して繰り返し予測する。

    戻り値:
        (予測値, 正解値)
    """

    履歴インデックス = history_indices(設定)
    サンプリング周波数 = 設定["data"]["sample_rate_hz"]
    評価秒数 = 設定["eval"]["rollout_seconds"]

    開始時刻 = 履歴インデックス[-1]

    終了時刻 = (
        len(指令値) - 1
        if 評価秒数 is None
        else min(
            len(指令値) - 1,
            開始時刻 + int(評価秒数 * サンプリング周波数),
        )
    )

    シミュレーション速度 = 車輪速度.copy()

    入力 = torch.empty(
        1,
        2 * len(履歴インデックス),
        dtype=torch.float32,
        device=デバイス,
    )

    with torch.no_grad():
        for 時刻 in range(開始時刻, 終了時刻):

            インデックス = 時刻 - 履歴インデックス

            入力[0] = torch.from_numpy(
                np.concatenate(
                    [
                        指令値[インデックス],
                        シミュレーション速度[インデックス],
                    ]
                ).astype(np.float32)
            )

            シミュレーション速度[時刻 + 1] = モデル(入力).item()

    return (
        シミュレーション速度[開始時刻 + 1:終了時刻 + 1],
        車輪速度[開始時刻 + 1:終了時刻 + 1],
    )


def 平均自己回帰MAE(モデル, ログ一覧, 設定, デバイス):
    """
    各ログに対して自己回帰予測を実行し、
    平均絶対誤差（MAE）の平均を求める。
    """

    MAE一覧 = []

    for 指令値, 車輪速度 in ログ一覧:
        予測値, 正解値 = 自己回帰予測(
            モデル,
            指令値,
            車輪速度,
            設定,
            デバイス,
        )

        MAE一覧.append(np.abs(予測値 - 正解値).mean())

    return float(np.mean(MAE一覧))


# ---------- 学習 ----------


def 学習(設定):
    学習設定 = 設定["train"]

    torch.manual_seed(学習設定["seed"])
    np.random.seed(学習設定["seed"])

    デバイス = torch.device(学習設定["device"])

    履歴長 = 設定["history"]["length"]

    学習入力, 学習正解 = build_dataset(
        設定["data"]["train_files"],
        設定,
    )

    検証入力, 検証正解 = build_dataset(
        設定["data"]["val_files"],
        設定,
    )

    統計量 = compute_stats(学習入力, 学習正解)

    print(f"学習サンプル数: {len(学習正解)}, 検証サンプル数: {len(検証正解)}")

    def テンソル変換(入力, 正解):
        標準化入力 = (入力 - 統計量["x_mean"]) / 統計量["x_std"]
        標準化正解 = (正解 - 統計量["y_mean"]) / 統計量["y_std"]

        return (
            torch.tensor(
                標準化入力,
                dtype=torch.float32,
                device=デバイス,
            ),
            torch.tensor(
                標準化正解,
                dtype=torch.float32,
                device=デバイス,
            ),
        )

    学習入力テンソル, 学習正解テンソル = テンソル変換(
        学習入力,
        学習正解,
    )

    検証入力テンソル, 検証正解テンソル = テンソル変換(
        検証入力,
        検証正解,
    )

    # 車輪速度の履歴（後半の履歴長列）に加えるノイズ・ずれを、
    # 標準化後の単位に変換する。

    車輪速度尺度 = torch.tensor(
        1.0 / 統計量["x_std"][履歴長:],
        dtype=torch.float32,
        device=デバイス,
    )

    ノイズ標準偏差 = float(
        学習設定.get("vel_noise_std", 0.0)
    )

    ずれ標準偏差 = float(
        学習設定.get("vel_bias_std", 0.0)
    )

    モデル設定 = 設定["model"]

    MLP = アクチュエータMLP(
        学習入力.shape[1],
        モデル設定["hidden"],
        モデル設定["activation"],
    ).to(デバイス)

    # 自己回帰評価用のモデル。
    # MLPと重みを共有する。

    評価用モデル = 正規化内蔵アクチュエータネットワーク(
        MLP,
        統計量,
    ).to(デバイス)

    最適化器 = torch.optim.Adam(
        MLP.parameters(),
        lr=学習設定["lr"],
    )

    損失関数 = nn.MSELoss()

    モデル選択基準 = 学習設定.get("select_by", "val_loss")

    自己回帰評価間隔 = int(
        学習設定.get("rollout_eval_every", 5)
    )

    検証ログ一覧 = [
        load_log(ファイル, 設定)
        for ファイル in 設定["data"]["val_files"]
    ]

    最良スコア = np.inf
    最良モデル状態 = None
    待機回数 = 0

    サンプル数 = len(学習正解テンソル)

    for エポック in range(学習設定["max_epochs"]):

        MLP.train()

        シャッフルインデックス = torch.randperm(
            サンプル数,
            device=デバイス,
        )

        for 開始位置 in range(
            0,
            サンプル数,
            学習設定["batch_size"],
        ):

            バッチインデックス = シャッフルインデックス[
                開始位置:開始位置 + 学習設定["batch_size"]
            ]

            バッチ入力 = 学習入力テンソル[
                バッチインデックス
            ].clone()

            # 車輪速度の履歴にノイズとランダムなずれを加える。

            if ノイズ標準偏差 > 0 or ずれ標準偏差 > 0:

                ノイズ = (
                    torch.randn(
                        len(バッチインデックス),
                        履歴長,
                        device=デバイス,
                    )
                    * ノイズ標準偏差
                )

                ずれ = (
                    torch.randn(
                        len(バッチインデックス),
                        1,
                        device=デバイス,
                    )
                    * ずれ標準偏差
                )

                バッチ入力[:, 履歴長:] += (
                    ノイズ + ずれ
                ) * 車輪速度尺度

            最適化器.zero_grad()

            損失 = 損失関数(
                MLP(バッチ入力),
                学習正解テンソル[バッチインデックス],
            )

            損失.backward()
            最適化器.step()

        # ---------- 検証 ----------

        MLP.eval()

        with torch.no_grad():
            検証損失 = 損失関数(
                MLP(検証入力テンソル),
                検証正解テンソル,
            ).item()

        if モデル選択基準 == "rollout":

            if エポック % 自己回帰評価間隔 != 0:
                continue

            スコア = 平均自己回帰MAE(
                評価用モデル,
                検証ログ一覧,
                設定,
                デバイス,
            )

            表示メッセージ = (
                f"エポック {エポック:4d}  "
                f"検証MSE(標準化) {検証損失:.5f}  "
                f"自己回帰MAE {スコア:.4f}"
            )

            加算待機回数 = 自己回帰評価間隔

        else:

            スコア = 検証損失

            表示メッセージ = (
                f"エポック {エポック:4d}  "
                f"検証MSE(標準化) {検証損失:.5f}"
            )

            加算待機回数 = 1

        # ---------- 最良モデルの更新 ----------

        if スコア < 最良スコア - 1e-6:

            最良スコア = スコア
            待機回数 = 0

            最良モデル状態 = {
                名前: 値.clone()
                for 名前, 値 in MLP.state_dict().items()
            }

        else:

            待機回数 += 加算待機回数

        if (
            モデル選択基準 == "rollout"
            or エポック % 10 == 0
        ):

            print(
                f"{表示メッセージ}  "
                f"最良スコア {最良スコア:.5f}"
            )

        if 待機回数 >= 学習設定["early_stop_patience"]:

            print(f"早期終了: エポック {エポック}")
            break

    MLP.load_state_dict(最良モデル状態)

    return (
        正規化内蔵アクチュエータネットワーク(
            MLP.cpu(),
            統計量,
        ).eval(),
        統計量,
    )


# ---------- 評価・書き出し ----------


def 1ステップ評価(モデル, ファイル一覧, 設定):
    """
    1ステップ先の予測精度を評価する。
    """

    サンプリング周波数 = 設定["data"]["sample_rate_hz"]
    最大遅延ステップ数 = 設定["eval"]["max_lag_steps"]

    for ファイル in ファイル一覧:

        入力, 正解 = build_dataset(
            [ファイル],
            設定,
        )

        with torch.no_grad():

            予測 = モデル(
                torch.tensor(
                    入力,
                    dtype=torch.float32,
                )
            ).numpy()

        print(
            f"[1ステップ評価] {os.path.basename(ファイル)}: "
            f"{error_metrics(予測, 正解, サンプリング周波数, 最大遅延ステップ数)}"
        )


def 自己回帰評価(モデル, ファイル一覧, 設定):
    """
    予測値を履歴に戻して繰り返し予測する。

    シミュレーション内での誤差の累積を確認する。
    """

    サンプリング周波数 = 設定["data"]["sample_rate_hz"]
    最大遅延ステップ数 = 設定["eval"]["max_lag_steps"]

    for ファイル in ファイル一覧:

        指令値, 車輪速度 = load_log(
            ファイル,
            設定,
        )

        予測, 正解 = 自己回帰予測(
            モデル,
            指令値,
            車輪速度,
            設定,
        )

        print(
            f"[自己回帰評価] {os.path.basename(ファイル)}: "
            f"{error_metrics(予測, 正解, サンプリング周波数, 最大遅延ステップ数)}"
        )


def 書き出し(モデル, 統計量, 設定):
    """
    TorchScriptモデルと正規化統計量を書き出す。
    """

    出力設定 = 設定["output"]

    os.makedirs(
        出力設定["dir"],
        exist_ok=True,
    )

    入力次元 = 2 * 設定["history"]["length"]

    トレース済みモデル = torch.jit.trace(
        モデル,
        torch.zeros(1, 入力次元),
    )

    保存先 = os.path.join(
        出力設定["dir"],
        出力設定["torchscript_name"],
    )

    トレース済みモデル.save(保存先)

    with open(
        os.path.join(
            出力設定["dir"],
            出力設定["stats_name"],
        ),
        "w",
    ) as ファイル:

        yaml.safe_dump(
            {
                "x_mean": 統計量["x_mean"].tolist(),
                "x_std": 統計量["x_std"].tolist(),
                "y_mean": 統計量["y_mean"],
                "y_std": 統計量["y_std"],
                "input_layout": (
                    "[cmd(t), cmd(t-stride), ..., "
                    "vel(t), vel(t-stride), ...]"
                ),
                "history": 設定["history"],
            },
            ファイル,
        )

    print(f"保存完了: {保存先}")


# ---------- メイン処理 ----------


def メイン処理():
    引数解析器 = argparse.ArgumentParser()

    引数解析器.add_argument(
        "--config",
        default="config/actuator_net.yaml",
    )

    引数 = 引数解析器.parse_args()

    with open(引数.config) as ファイル:
        設定 = yaml.safe_load(ファイル)

    モデル, 統計量 = 学習(設定)

    1ステップ評価(
        モデル,
        設定["data"]["val_files"],
        設定,
    )

    自己回帰評価(
        モデル,
        設定["data"]["val_files"],
        設定,
    )

    書き出し(
        モデル,
        統計量,
        設定,
    )


if __name__ == "__main__":
    メイン処理() 