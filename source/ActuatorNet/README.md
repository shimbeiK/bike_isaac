# Actuator Net（バイク型ロボット用：後輪の角速度・前輪のステア角）

論文 *Heavy Metal Acrobatics: Learning Dynamic Control for Skid-Steer Loaders*（arXiv:2611.18365）の actuator model を、バイク型ロボット用にしたコードです。
アクチュエータごとに1つのモデルを作ります。どちらも「過去の指令と応答の履歴」から「0.02 s 先の応答」を予測する教師あり学習です。

| アクチュエータ | 指令 cmd | 応答 state（予測する量） | 設定ファイル |
|---|---|---|---|
| 後輪（速度制御） | 後輪の指令 [%] | 後輪の角速度 [rad/s] | `config/rear_wheel.yaml` |
| 前輪ステア（位置制御サーボ） | ステア角の指令 [rad] | ステア角の実測値 [rad] | `config/steering.yaml` |

---

## 1. ファイル構成

```
actuator_net/
├── README.md                  # この文書
├── config/
│   ├── rear_wheel.yaml        # 後輪モデルの設定（パラメータはすべてここ）
│   ├── steering.yaml          # ステアモデルの設定
│   └── demo_data.yaml         # デモデータ生成の設定
├── generate_demo_data.py      # デモ用の合成データを作る
├── check_dataset.py           # データ形式のチェック
├── dataset.py                 # CSV読み込み・履歴特徴量の作成・評価指標
├── train_actuator_net.py      # 学習・評価・TorchScript書き出し
├── data/                      # 学習・検証用CSV（50 Hz、等間隔）
│   └── raw/                   # 生ログ（加工前のまま保存）
└── models/                    # 学習結果の出力先（自動で作られる）
```

---

## 2. セットアップ

| 手順 | 内容 | 目安 |
|---|---|---|
| 1 | Python 3.10 以上を用意する | 約5分 |
| 2 | 仮想環境を作る: `python -m venv .venv && source .venv/bin/activate` | 約1分 |
| 3 | パッケージを入れる: `pip install torch numpy pandas pyyaml` | 約5分 |
| 4 | 動作確認: `python -c "import torch, numpy, pandas, yaml; print('ok')"` | 約1分 |

GPU は不要です（CPU で1モデル約5〜15分）。

---

## 3. デモデータで試す（実機データがない場合）

バイク型ロボットを真似た仮想アクチュエータで合成データを作ります。**実機データではないので、パイプラインの動作確認専用です。**

| 手順 | コマンド | 目安 |
|---|---|---|
| 1 | デモデータを作る: `python generate_demo_data.py --config config/demo_data.yaml` | 約30秒 |
| 2 | 形式チェック（後輪）: `python check_dataset.py --config config/rear_wheel.yaml` | 約10秒 |
| 3 | 形式チェック（ステア）: `python check_dataset.py --config config/steering.yaml` | 約10秒 |
| 4 | 学習（後輪）: `python train_actuator_net.py --config config/rear_wheel.yaml` | 約3〜5分 |
| 5 | 学習（ステア）: `python train_actuator_net.py --config config/steering.yaml` | 約3〜5分 |

- 仮想アクチュエータの特性（`config/demo_data.yaml`）
  - 後輪：遅れ 0.06 s、1次遅れ 0.15 s、不感帯 3%、最大 30 rad/s、静止摩擦、ノイズ 0.05 rad/s
  - ステア：遅れ 0.04 s、1次遅れ 0.06 s、最大 4 rad/s、角度制限 ±0.6 rad、ギアのがた 0.01 rad、ノイズ 0.002 rad
- 後輪とステアの指令は、同じ種類の信号を別々の乱数で作り、同時に動かしています。
- 確認済み：両方の設定で `check_dataset.py` が「すべてOK」。線形回帰でも学習できるデータになっていることを確認しました。
- 注意：`generate_demo_data.py` は `data/` の同名ファイルを上書きします。実機データは別のフォルダに置いてください。

---

## 4. データ収集（実機）

### 4.1 記録する信号

| 信号 | 単位 | ActuatorNet の入力に使うか | 用途 |
|---|---|---|---|
| 後輪の指令 | % | **使う**（後輪の cmd） | |
| 後輪の角速度（エンコーダ） | rad/s | **使う**（後輪の state） | |
| ステア角の指令 | rad | **使う**（ステアの cmd） | |
| ステア角の実測値（サーボの角度センサ） | rad | **使う**（ステアの state） | |
| IMU（ロール角・角速度など） | rad, rad/s | 使わない | 方策の観測。シミュレーションと実機の比較 |
| モーターの電流 | A | 使わない（記録はする） | 負荷で速度が落ちるかの確認。トルク出力のモデルにする場合の正解 |

IMU は車体の状態で、アクチュエータ自体の特性ではないので、ActuatorNet の入力には入れません（論文でも、IMU は方策の観測にだけ使っています）。電流とトルクは、4.2 の確認で「速度制御型」なら不要です。

### 4.2 最初に確かめること：負荷で応答が変わるか

同じ指令を、後輪を浮かせた状態と接地した状態で2回与え、後輪の角速度を比べます（論文 Fig. 5B と同じ実験）。

- **ほぼ同じ** → 速度制御型。このコードのまま（指令 → 角速度）で使えます。
- **接地すると明らかに遅くなる** → 負荷の影響が大きく、角速度だけでは予測できません。モデルの出力をトルクにする方法（論文の SMB と同じ）を検討します。そのときは、電流からトルクを求めます（τ = トルク定数 × 電流）。

ステアのサーボも同じように、前輪を浮かせた状態と接地した状態で比べます。

### 4.3 入力信号

論文の Table S.1 を目安にします。後輪とステアは同時に動かして構いません。

| 入力の種類 | 振幅 | その他の条件 | 時間（論文） | ファイル名の例 |
|---|---|---|---|---|
| 正弦波 | ±30%（10%刻み） | 0.2〜1.67 Hz | 20 分 | `train_sine.csv` |
| ランプ | ±70%（10%刻み） | 立ち上がり 0.5〜2.85 s | 25 分 | `train_ramp.csv` |
| ステップ | ±100%（5%刻み） | — | 27 分 | `train_step.csv` |
| ゼロ | 0% | — | 15 分 | `train_zero.csv` |
| バランス中 | — | 制御器が完成してから追加 | 20 分 | `train_balance.csv` |

ステアの振幅は、% の代わりに角度で決めます（例：100% → 0.5 rad）。検証用には、学習用と別の走行を記録します（例：`val_manual.csv`、`val_balance.csv`）。

---

## 5. データ形式

### 5.1 CSV の形式

```csv
t,rear_cmd,rear_vel,steer_cmd,steer_angle
0.00,0.0,0.000,0.00000,0.00000
0.02,10.0,0.000,0.05000,0.00012
0.04,10.0,0.412,0.05000,0.00850
```

| 列 | 単位 | 内容 |
|---|---|---|
| `t` | s | 時刻。0.02 s の等間隔 |
| `rear_cmd` | % | 後輪の指令（−100〜100） |
| `rear_vel` | rad/s | 後輪の角速度 |
| `steer_cmd` | rad | ステア角の指令（直進 = 0） |
| `steer_angle` | rad | ステア角の実測値（直進 = 0） |

列名は各設定ファイルの `data.columns`（`cmd` と `state`）で変えられます。IMU や電流の列が CSV に入っていても構いません（使われないだけです）。

### 5.2 守るルール

1. **50 Hz の等間隔にする**：指令と応答は同じ時計の時刻に合わせます。
2. **途切れたらファイルを分ける**：行が連続していることを前提に履歴を作るためです。
3. **単位をそろえる**：後輪は rad/s（rpm なら × 2π ÷ 60）、ステアは rad（度なら × π ÷ 180）。
4. **ステア角は「直進 = 0」で記録する**：シミュレーションの関節の 0 がずれている場合は、Isaac Lab 側の `joint_offset` で合わせます。
5. **学習用と検証用はファイル単位で分ける**。

### 5.3 学習サンプルの作られ方（`dataset.py`）

- 入力 X（60 個）: `[cmd(t), cmd(t−s), …, state(t), state(t−s), …]`（s = ストライド）
- 正解 y: `state(t+1)`（0.02 s 先）
- 後輪：30 点 × ストライド 3 = 1.8 s 分（論文と同じ）
- ステア：30 点 × ストライド 1 = 0.6 s 分（サーボは遅れが短いと想定。最大遅れより長くなるよう調整）

---

## 6. 実行手順（実機データ）

| 手順 | コマンド | 目安 |
|---|---|---|
| 1 | 2つの設定ファイルの `train_files` と `val_files` に自分の CSV を書く | 約2分 |
| 2 | 形式チェック: `python check_dataset.py --config config/rear_wheel.yaml`（ステアも同様） | 約1分 |
| 3 | 「すべてOK」が出るまで CSV を直す | 状況による |
| 4 | 学習: `python train_actuator_net.py --config config/rear_wheel.yaml` | 約5〜15分 |
| 5 | 学習: `python train_actuator_net.py --config config/steering.yaml` | 約5〜15分 |
| 6 | 表示された評価値を確認する（7章） | 約5分 |

出力されるファイル（`models/`）：

| ファイル | 内容 |
|---|---|
| `rear_wheel_actnet.pt` / `steering_actnet.pt` | 標準化込みの TorchScript モデル。生の値を入れると、state と同じ単位の予測を返す |
| `rear_wheel_actnet_stats.yaml` / `steering_actnet_stats.yaml` | 標準化の値、入力の並び、履歴の設定、使った列名、周期 |

---

## 7. 評価の見方

| 評価 | 内容 | 何がわかるか |
|---|---|---|
| `[1-step]` | 実測の履歴を使って 1 ステップ先を予測 | モデル単体の精度 |
| `[rollout]` | 予測値を履歴に戻しながらファイル全体を回す | シミュレーションに入れたときの誤差の累積 |

**`[rollout]` の値を最も重視します。** シミュレーションでは、予測値がそのまま次の入力履歴になるからです。

### 7.1 rollout 誤差の対策

デモデータ（ローダーを真似た旧版）での試行結果：

| 試したこと | 手動走行の rollout 平均絶対誤差 |
|---|---|
| 初期設定（lr 1e-3、検証損失で採用） | 0.130 rad/s |
| lr を 3e-4 に下げる | 0.871 rad/s（悪化） |
| lr 1e-3 ＋ 履歴ノイズ・ずれ ＋ rollout で採用 | 0.052 rad/s（改善） |

1. **履歴へのノイズとずれの追加**（`state_noise_std`, `state_bias_std`）：学習時に state の履歴へ、点ごとのノイズと、履歴全体に共通するずれを足します。正解はそのままなので、「履歴が少しずれていても正しい値へ戻る」ことを学びます。大きくしすぎると外乱への反応が鈍くなるので、後輪は 0.05 rad/s、ステアは 0.005 rad 程度から始めます。
2. **rollout 誤差でモデルを選ぶ**（`select_by: rollout`）。
3. **データを増やす**：rollout が悪かった種類の入力を追加で記録します。

---

## 8. パラメータ一覧（`rear_wheel.yaml` / `steering.yaml`）

| キー | 後輪 | ステア | 意味 |
|---|---|---|---|
| `data.columns.cmd` | rear_cmd | steer_cmd | 指令の列 |
| `data.columns.state` | rear_vel | steer_angle | 応答の列（予測する量） |
| `data.check.cmd_range` | [−100, 100] | [−1.0, 1.0] | 指令の範囲 |
| `data.check.max_abs_state` | 60.0 | 1.2 | 応答の上限（単位の間違いの発見用） |
| `history.length` | 30 | 30 | 履歴の点数 |
| `history.stride` | 3 | 1 | 何点おきに取るか |
| `history.predict_ahead` | 1 | 1 | 何ステップ先を予測するか |
| `model.hidden` | [32, 32, 32] | [32, 32, 32] | 隠れ層 |
| `train.lr` | 1.0e-3 | 1.0e-3 | 学習率 |
| `train.state_noise_std` | 0.03 | 0.003 | 履歴に足す独立ノイズ |
| `train.state_bias_std` | 0.05 | 0.005 | 履歴全体に足す共通のずれ |
| `train.select_by` | rollout | rollout | モデルの採用基準 |
| `output.torchscript_name` | rear_wheel_actnet.pt | steering_actnet.pt | 出力ファイル名 |

論文どおりの値：後輪の履歴（30 点・ストライド 3）、予測先（0.02 s）、構造（3×32・SoftSign）、MSE、Adam、早期停止。
独自に決めた値：ステアの履歴、ノイズ・ずれ、バッチサイズ、学習率、早期停止の待ち時間。

---

## 9. Isaac Lab への組み込み

別紙 `ACTUATOR_NET_INTEGRATION.md` を見てください。後輪は予測した角速度を速度目標に、ステアは予測した角度を位置目標にして、PhysX の implicit ドライブで追従させます。

---

## 10. 既知の制約

- 学習本体（`train_actuator_net.py`）は、作成環境に PyTorch がなかったため、構文チェックしかしていません。旧版（ローダー用）はユーザー環境で動作確認済みです。今回の変更は列名の一般化だけで、学習の処理は同じです。
- `select_by: rollout` では検証データをモデル選びに使うので、検証の数字はやや良く出ます。最終確認には、別のログを使うのが理想です。
- デモデータの仮想アクチュエータの特性は、すべて仮の値です。

## 参考資料

- 論文: https://arxiv.org/abs/2611.18365
- Hwangbo et al. 2019（actuator net の原典）: https://arxiv.org/abs/1901.08652
