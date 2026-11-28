# BikeIsaacEnv の ActuatorNet 対応（後輪の角速度・前輪のステア角）

バイク型ロボットの2つのアクチュエータを、学習済みの ActuatorNet で動かすための変更をまとめます。

| アクチュエータ | 関節 | 指令 | ActuatorNet の予測 | シミュレーションへの渡し方 |
|---|---|---|---|---|
| 後輪 | `back_tire_pitch` | 方策の出力 × 100 → [%] | 角速度 ω̂ [rad/s] | 速度目標（PhysX の速度ドライブ） |
| 前輪ステア | `fork_yaw` | 固定角、または方策の2つ目の出力 × 0.5 → [rad] | ステア角 θ̂ [rad] | 位置目標（PhysX の位置ドライブ） |

---

## 1. 処理の流れ

```mermaid
flowchart LR
  P["方策（PPO・50 Hz）"] -->|"出力1 × 100 → 指令 [%]"| R["後輪 ActuatorNet<br/>1.8 s の履歴 → ω̂"]
  P -->|"出力2 × 0.5 → 指令角 [rad]<br/>（action_space = 1 なら固定角）"| T["ステア ActuatorNet<br/>0.6 s の履歴 → θ̂"]
  R -->|"ω̂ [rad/s]"| D1["後輪の速度ドライブ"]
  T -->|"θ̂ [rad]"| D2["ステアの位置ドライブ"]
  D1 --> S["物理演算（100 Hz）"]
  D2 --> S
  S -->|"後輪の角速度を履歴に追加"| R
  S -->|"ステア角を履歴に追加"| T
  S -->|"IMU：ロール角・ロール角速度"| P
```

---

## 2. ファイル構成

```
（環境のフォルダ）/
├── bike_isaac_env.py              # 変更：2つの ActuatorNet で目標を作る
├── bike_isaac_env_cfg.py          # 変更：decimation、observation_space、設定ファイルの場所
├── actuator_net_driver.py         # 新規：ActuatorNet の読み込み・履歴の管理・推論（1アクチュエータに1つ）
├── config/
│   └── actuator_net_env.yaml      # 新規：後輪とステアのパラメータ
└── models/
    ├── rear_wheel_actnet.pt           # 後輪モデル（train_actuator_net.py で作成）
    ├── rear_wheel_actnet_stats.yaml
    ├── steering_actnet.pt             # ステアモデル
    └── steering_actnet_stats.yaml
```

---

## 3. 変更点

### 3.1 `bike_isaac_env.py`（変更箇所に `[ActuatorNet]` の印）

| 場所 | 変更内容 |
|---|---|
| `__init__` | yaml を読み、後輪用とステア用の `ActuatorNetDriver` を作る。それぞれ「物理演算の何ステップごとに回すか」を `sim.dt` から計算する |
| `_steer_cmd` | ステアの指令角を作る。`action_space` が 2 以上なら方策の2つ目の出力から、1 なら yaml の `fixed_cmd` から |
| `_apply_action` | 後輪：指令 [%] → ω̂ → 速度上限で切って速度目標。ステア：指令角 → θ̂ → 位置目標。どちらも ActuatorNet の周期ごとに予測し、その間は同じ目標を保つ。`enabled: false` なら従来の動作 |
| `_reset_idx` | リセットした環境の履歴を「静止状態がずっと続いていた」ものとして埋め直す（後輪：指令 0・現在の角速度、ステア：指令 = 現在の角度） |
| 型の警告対応 | Optional の属性はローカル変数に入れて確かめてから使う（Pylance の警告を出さない書き方） |

### 3.2 `bike_isaac_env_cfg.py`

| 項目 | 変更前 | 変更後 | 理由 |
|---|---|---|---|
| `decimation` | 1 | **2** | 方策を 50 Hz にして ActuatorNet と周期をそろえる |
| `observation_space` | 2 | **3** | `_get_observations` が3つを返すため（元からあった不一致） |
| `action_space` | 1 | 1（コメント追加） | 2 にすると、方策がステアも動かす |
| `actuator_net_cfg_path` | なし | **追加** | 設定 yaml の場所 |

**要確認（変更していません）**：`rew_scale_roll_angle = 1.0`（正の値）だと、傾くほど報酬が増えます。

### 3.3 `actuator_net_driver.py`（新規）

| メソッド | 内容 |
|---|---|
| `load_actuator_net_cfg` | yaml を読み、中身と yaml のフォルダを返す |
| `ActuatorNetDriver(name, cfg, ...)` | 1つのアクチュエータ分のモデルと、全環境分の指令・応答の履歴を GPU 上に用意する。学習時の周期と設定の周期が違えばエラーにする |
| `action_to_cmd` | 方策の出力（−1〜1）→ 指令（`cmd_scale` 倍、`±cmd_limit` で切る） |
| `step(cmd, state)` | 履歴を1つ進め、学習時と同じ並び `[cmd(t), …, state(t), …]` で次の state を予測する |
| `reset(ids, cmd, state)` | 指定した環境の履歴を、その指令と状態で埋める |

### 3.4 `config/actuator_net_env.yaml`（新規）

| キー | 後輪 | ステア | 意味 |
|---|---|---|---|
| `enabled` | true | true | false で従来の動作 |
| `model_path` / `stats_path` | rear_wheel_actnet.* | steering_actnet.* | 学習済みモデル（yaml からの相対パス） |
| `sample_rate_hz` | 50 | 50 | 学習データの周期 [Hz] |
| `cmd_scale` | 100.0 | 0.5 | 方策の出力 1.0 → 指令（% / rad） |
| `cmd_limit` | 100.0 | 0.6 | 指令の上限 |
| `fixed_cmd` | — | 1.0471976 | `action_space = 1` のときの固定の指令角（関節角で書く。従来の π/3） |
| `joint_offset` | — | 0.0 | 関節角 = 実機のステア角 + この値 |
| `sim_state_noise_std` | 0.0 | 0.0 | 履歴に入れる値に足すノイズ |

---

## 4. 実行手順

| 手順 | 内容 | 目安 |
|---|---|---|
| 1 | 3.1〜3.4 のファイルを環境のフォルダに置く | 約2分 |
| 2 | 学習済みの4ファイルを `models/` にコピーする | 約1分 |
| 3 | `BIKE_CFG` で後輪とステアのアクチュエータ設定を確認する（5章） | 約5分 |
| 4 | ステアの角度の基準を確認する（6章） | 約5分 |
| 5 | `debug: bool = True` にして、少ない環境数で起動する | 約3分 |
| 6 | 起動ログに `[ActuatorNet:rear_wheel] 有効` と `[ActuatorNet:steering] 有効` が出ることを確認する | 約1分 |
| 7 | デバッグ表示で、予測値（`predicted ω̂`, `predicted θ̂`）と実際の値（`actual rear vel`, `actual steer`）が近いか確認する | 約5分 |
| 8 | `debug: bool = False` に戻して、いつもの学習コマンドを実行する | — |

---

## 5. アクチュエータの設定（`BIKE_CFG`）

ActuatorNet の予測値をそのまま追従させるため、PhysX の implicit ドライブを使います。

```python
from isaaclab.actuators import ImplicitActuatorCfg

"back_tire_pitch": ImplicitActuatorCfg(
    joint_names_expr=["back_tire_pitch"],
    stiffness=0.0,          # 速度だけを追従（0 でないと位置にも引っ張られる）
    damping=...,            # 大きめ。実機ログと後輪速度が合うように調整
    effort_limit_sim=...,   # 後輪モーターの最大トルク
    velocity_limit_sim=..., # 後輪の最大角速度 [rad/s]（ω̂ はこの値で切られる）
),
"fork_yaw": ImplicitActuatorCfg(
    joint_names_expr=["fork_yaw"],
    stiffness=...,          # 大きめ。θ̂ に素早く追従させる（遅れは ActuatorNet 側で再現する）
    damping=...,            # 振動しない程度
    effort_limit_sim=...,   # サーボの最大トルク
),
```

調整方法：実機ログの指令をシミュレーションで再生し、後輪速度とステア角を実機と重ねて比べます。

---

## 6. ステア角の基準（`joint_offset`）

ステアモデルは「直進 = 0 rad」の実機データで学習します。シミュレーションの `fork_yaw` の 0 が直進でない場合は、`joint_offset` で合わせます。

- 関節角 = 実機のステア角 + `joint_offset`
- 例：シミュレーションで直進が π/3 なら、`joint_offset: 1.0471976`、`fixed_cmd: 1.0471976`（直進で固定）

従来のコードは `fork_yaw` を π/3（60°）に固定していました。これが「直進」なのか「60°切った状態」なのかで、設定が変わります。

---

## 7. ActuatorNet に入れる信号・入れない信号

| 信号 | ActuatorNet の入力 | 理由 |
|---|---|---|
| 指令（後輪・ステア） | 入れる | アクチュエータへの入力そのもの |
| 応答（後輪の角速度・ステア角） | 入れる | 遅れやヒステリシスを捉えるための履歴 |
| IMU | 入れない | 車体の状態で、アクチュエータの特性ではない。方策の観測に使う |
| モーターの電流・トルク | 入れない | 速度制御型なら不要。負荷で速度が落ちる場合だけ、トルク出力のモデルの正解として使う |

---

## 8. 注意点

- **ActuatorNet は自分の自転車のデータで学習し直す**：デモデータで作ったモデルは動作確認用です。
- **`action_space = 2` にする場合**：方策の観測にステアの行動も入れ、`observation_space` を増やすことを検討します。報酬にもステアの項が必要になる場合があります。
- **観測が足りない可能性**：遅れが入ると、ロール角・ロール角速度・前回の行動だけでは足りないことがあります。後輪速度やステア角を観測に加えることを検討します。
- **動作確認の範囲**：作成環境に Isaac Lab と PyTorch がなかったため、構文チェックと履歴の並びの確認しかしていません。初回は手順 5〜7 で確認してください。