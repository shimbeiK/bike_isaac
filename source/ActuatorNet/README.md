# Actuator Net（車輪速度予測モデル）

論文 *Heavy Metal Acrobatics: Learning Dynamic Control for Skid-Steer Loaders*（arXiv:2611.18365）の SSL 用 actuator model を再現するためのコードです。
過去 1.8 s 分の「指令と車輪速度の履歴」から、0.02 s 先の車輪角速度 [rad/s] を予測するモデルを、教師あり学習で作ります。

---

## 1. ファイル構成

```
actuator_net/
├── README.md                  # この文書
├── config/
│   ├── actuator_net.yaml      # パラメータはすべてここに書く
│   └── demo_data.yaml         # デモデータ生成の設定
├── scripts/
│   ├── generate_demo_data.py      # デモ用の合成データを作る
│   ├── check_dataset.py           # データ形式のチェック
│   ├── dataset.py                 # CSV読み込み・履歴特徴量の作成・評価指標
│   ├── train_actuator_net.py      # 学習・評価・TorchScript書き出し
├── data/                      # 学習・検証用CSV（50 Hz、等間隔）
│   └── raw/                   # CANの生ログ（加工前のまま保存）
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

GPU は不要です（CPU で約5〜15分で学習が終わる規模です）。

---

## 2.5 デモデータで試す（実機データがない場合）

公開されている実機データはありません（論文の Dryad データは図の描画用のみ）。
そこで、油圧駆動を真似た仮想アクチュエータで合成データを作るスクリプトを用意しています。**実機データではないので、パイプラインの動作確認専用です。**

| 手順 | コマンド | 目安 |
|---|---|---|
| 1 | デモデータを作る: `python generate_demo_data.py --config config/demo_data.yaml` | 約30秒 |
| 2 | 形式チェック: `python check_dataset.py --config config/actuator_net.yaml` | 約10秒 |
| 3 | 学習: `python train_actuator_net.py --config config/actuator_net.yaml` | 約2〜5分 |

- 作られるファイル: `data/train_{sine,ramp,step,zero,balance}.csv`, `data/val_{balance,manual}.csv`（`actuator_net.yaml` の初期設定と同じ名前）
- 仮想アクチュエータの特性（`config/demo_data.yaml` の `actuator`）: 遅れ 0.24 s、1次遅れ 0.41 s、不感帯 5%、最大 6 rad/s、ヒステリシス、左右差、ノイズ
- `duration_scale: 0.1` で論文の 1/10 の長さ（約11分）。`1.0` にすると論文と同じ約107分になります。
- 注意: `generate_demo_data.py` は `data/` の同名ファイルを上書きします。実機データは別のフォルダに置いてください。

---

## 3. データ収集（実機）

論文の Table S.1 を目安にします。指令は直進方向のジョイスティック指令 [%] です。

| 入力の種類 | 振幅 | その他の条件 | 時間（論文） | ファイル名の例 |
|---|---|---|---|---|
| 正弦波 | ±30%（10%刻み） | 0.2〜1.67 Hz | 20 分 | `train_sine.csv` |
| ランプ | ±70%（10%刻み） | 立ち上がり 0.5〜2.85 s | 25 分 | `train_ramp.csv` |
| ステップ | ±100%（5%刻み） | — | 27 分 | `train_step.csv` |
| ゼロ | 0% | — | 15 分 | `train_zero.csv` |
| バランス中 | — | 制御器が完成してから追加 | 20 分 | `train_balance.csv` |

検証用には、学習用と別の走行を記録します（例: 手動で前後走行 `val_manual.csv`、バランス中 `val_balance.csv`）。

**注意**
- 最初はバランス中のデータなしで学習を始めます。論文でも、バランス中のデータは制御器が成功した後に追加しています。
- 振幅は、実機で安全に出せる範囲から始めます。
- ファイルごとに、計測条件（アーム角度、路面、油温、日付）を `data/raw/` にメモしておきます。

---

## 4. データ形式

### 4.1 CSV の形式

```csv
t,cmd,wheel_vel_left,wheel_vel_right
0.00,0.0,0.000,0.000
0.02,10.0,0.000,0.001
0.04,10.0,0.012,0.010
```

| 列 | 単位 | 内容 |
|---|---|---|
| `t` | s | 時刻。0.02 s の等間隔 |
| `cmd` | % | ジョイスティック指令（−100〜100） |
| `wheel_vel_left` | rad/s | 左車輪の角速度 |
| `wheel_vel_right` | rad/s | 右車輪の角速度 |

列名は `config/actuator_net.yaml` の `data.columns` で変えられます。

### 4.2 守るルール

1. **50 Hz の等間隔にする**：CAN ログは周期がばらつくので、0.02 s 刻みにリサンプリングします。指令と車輪速度は同じ時計の時刻に合わせます。
2. **途切れたらファイルを分ける**：行が連続していることを前提に履歴を作るためです。
3. **単位は rad/s**：rpm の場合は `× 2π ÷ 60` で変換します。
4. **学習用と検証用はファイル単位で分ける**：同じ走行のデータを両方に入れないようにします。
5. **左右の車輪速度は平均して使う**：論文と同じく、目標値は左右の平均です。

### 4.3 学習サンプルの作られ方（`dataset.py`）

- 入力 X（60 個）: `[cmd(t), cmd(t−3), …, cmd(t−87), vel(t), vel(t−3), …, vel(t−87)]`
- 正解 y: `vel(t+1)`（0.02 s 先）
- 履歴は 30 点 × 3 ステップおき = 1.8 s 分です。
- 標準化（平均 0・分散 1）は、学習データだけから計算します。

---

## 5. 実行手順

| 手順 | コマンド | 目安 |
|---|---|---|
| 1 | `config/actuator_net.yaml` の `train_files` と `val_files` に自分の CSV を書く | 約2分 |
| 2 | 形式チェック: `python check_dataset.py --config config/actuator_net.yaml` | 約1分 |
| 3 | 「すべてOK」が出るまで CSV を直す | 状況による |
| 4 | 学習: `python train_actuator_net.py --config config/actuator_net.yaml` | 約5〜15分 |
| 5 | 表示された評価値を確認する（6章） | 約5分 |

### 5.1 `check_dataset.py` が確認すること

- 必要な列があるか、欠損値（NaN）がないか
- 時刻の間隔が 0.02 s か（途切れた行の番号も表示）
- `cmd` が −100〜100 に収まっているか
- 車輪速度が上限（初期値 20 rad/s）を超えていないか（単位の間違いの発見用）
- 履歴を作るのに十分な行数があるか

### 5.2 出力されるファイル

| ファイル | 内容 |
|---|---|
| `models/wheel_actnet.pt` | 標準化込みの TorchScript モデル。生の値（%, rad/s）を入れると rad/s を返す |
| `models/wheel_actnet_stats.yaml` | 標準化の平均・標準偏差、入力の並び、履歴の設定 |

---

## 6. 評価の見方

学習後、検証ファイルごとに 2 種類の評価が表示されます。

| 評価 | 内容 | 何がわかるか |
|---|---|---|
| `[1-step]` | 実測の履歴を使って 1 ステップ先を予測 | モデル単体の精度 |
| `[rollout]` | 予測値を履歴に戻しながらファイル全体を回す | シミュレーションに入れたときの誤差の累積 |

| 指標 | 意味 | 論文の検証データの値（Table S.2） |
|---|---|---|
| `mae` | 平均絶対誤差 [rad/s] | 約 0.084 |
| `std` | 誤差の標準偏差 [rad/s] | 約 0.12〜0.14 |
| `p95` | 誤差の 95 パーセンタイル [rad/s] | 約 0.24 |
| `lag_s` | 予測の遅れ [s]（正規化相互相関で推定） | 0.0〜−0.02 |

**判断の目安**
- **`[rollout]` の値を最も重視します。** シミュレーションでは、actuator net の予測値がそのまま次の入力履歴になるからです。
- `[1-step]` は良いのに `[rollout]` が大きく悪い場合 → 6.1 の対策を順に試します。

### 6.1 rollout 誤差の対策

1ステップの予測誤差（MSE）だけを最小にすると、rollout の安定性は保証されません。デモデータでの試行では、次のことが分かりました。

| 試したこと | val_manual の rollout 平均絶対誤差 |
|---|---|
| 初期設定（lr 1e-3、検証損失で採用） | 0.130 rad/s |
| lr を 3e-4 に下げる | 0.871 rad/s（悪化） |

学習率では解決しないため、次の対策を入れています（`config/actuator_net.yaml` の `train`）。

1. **履歴へのノイズとずれの追加**（`vel_noise_std`, `vel_bias_std`）：学習時に車輪速度の履歴へ、点ごとのノイズと、履歴全体に共通するずれを足します。正解は元の値のままにするので、モデルは「履歴が少しずれていても正しい値へ戻る」ことを学びます。
   - 注意：ずれを大きくしすぎると、指令から決まる速度へ強く引き戻すモデルになります。シミュレーションで外乱によって車輪速度が変わったときの反応が鈍くなるので、0.05 rad/s 程度から始めます。
2. **rollout 誤差でモデルを選ぶ**（`select_by: rollout`）：検証データの rollout 平均絶対誤差が最小のエポックを採用します。`rollout_eval_every` エポックごとに評価します。
3. **データを増やす**：デモデータなら `config/demo_data.yaml` の `duration_scale` を `1.0` にします。実機なら、rollout が悪かった種類の入力（例：高い速度でゆっくり変わる指令）を追加で記録します。

効果を比べるときは、1 と 2 を片方ずつ有効にして（`vel_noise_std: 0`, `vel_bias_std: 0` や `select_by: val_loss` に戻して）、rollout の値を比べます。
- `p95` が `mae` の 3 倍を大きく超える場合 → 外れ値が多い可能性があります。`nn.MSELoss()` を `nn.HuberLoss()` に変えることを検討します。
- `lag_s` が 0 から大きくずれる場合 → 履歴の長さ（`history.length`、`history.stride`）を見直します。

---

## 7. Isaac Lab への組み込み（方針）

推奨は「速度ドライブ（implicit）」方式です。

```
方策の出力 cmd[%]
  → 独自の ActionTerm の中で actuator net を実行（50 Hz）
  → 予測した車輪角速度 ω̂ [rad/s]
  → set_joint_velocity_target(ω̂)
  → PhysX の速度ドライブがトルクを計算（物理演算の各ステップ）
```

| 項目 | 設定 |
|---|---|
| アクチュエータ | `ImplicitActuatorCfg(stiffness=0.0, damping=大きな値)` |
| `effort_limit` | 実機の油圧で出せる最大トルク（不明なら大きめにして後で調整） |
| 参考にするコード | `isaaclab/envs/mdp/actions/joint_actions.py` の `JointVelocityAction` |
| 履歴に入れる車輪速度 | シミュレーション上の車輪速度 |

**やってはいけないこと**：車輪の速度を ω̂ で直接上書きすること。車体への反作用トルクが生じなくなり、ウィリー状態のバランスが物理的に成り立ちません。

**検証**：実機ログの `cmd` をシミュレーションで再生し、車輪速度を実機と重ねて比べます（論文の Fig. 5C と同じ方法）。平均絶対誤差が 0.08 rad/s 程度になるよう `damping` を調整します。

---

## 8. パラメータ一覧（`config/actuator_net.yaml`）

| キー | 初期値 | 意味 |
|---|---|---|
| `data.sample_rate_hz` | 50 | データの周期 [Hz] |
| `data.check.dt_tolerance` | 0.002 | 時刻間隔の許容誤差 [s] |
| `data.check.max_abs_wheel_vel` | 20.0 | 車輪速度の上限 [rad/s] |
| `history.length` | 30 | 履歴の点数 |
| `history.stride` | 3 | 何点おきに取るか |
| `history.predict_ahead` | 1 | 何ステップ先を予測するか |
| `model.hidden` | [32, 32, 32] | 隠れ層のユニット数 |
| `model.activation` | softsign | 活性化関数 |
| `train.batch_size` | 256 | ミニバッチの大きさ |
| `train.lr` | 1.0e-3 | 学習率 |
| `train.max_epochs` | 500 | 最大エポック数 |
| `train.early_stop_patience` | 30 | 採用基準の値が改善しないとき何エポックで止めるか |
| `train.vel_noise_std` | 0.03 | 車輪速度の履歴に足す独立ノイズ [rad/s]（0 で無効） |
| `train.vel_bias_std` | 0.05 | 履歴全体に足す共通のずれ [rad/s]（0 で無効） |
| `train.select_by` | rollout | `rollout`: rollout 誤差で採用 / `val_loss`: 検証損失で採用 |
| `train.rollout_eval_every` | 5 | rollout 評価の間隔 [エポック] |
| `eval.rollout_seconds` | null | 自己回帰評価の長さ [s]。null でファイル全体 |
| `eval.max_lag_steps` | 25 | 遅れ推定で探す最大ずれ [step] |

論文に書かれていて、このコードで論文と同じにしている値：履歴（30 点・ストライド 3・1.8 s）、予測先（0.02 s）、構造（3×32・SoftSign・線形出力）、損失（MSE）、最適化手法（Adam）、早期停止。
論文に書かれていないので、このコードで仮に決めた値：バッチサイズ、学習率、早期停止の待ちエポック数。

---

## 9. 既知の制約

- 学習本体（`train_actuator_net.py`）は、作成環境に PyTorch がなかったため、構文チェックしかしていません。初期版はユーザー環境で動作を確認済みです。6.1 の対策を入れた版は未実行です。
- `select_by: rollout` では検証データをモデル選びに使うので、検証の数字はやや良く出ます。最終確認には、学習にも選択にも使っていない別のログを使うのが理想です。
- ノイズとずれのパラメータ（`vel_noise_std`, `vel_bias_std`）と、ノイズを使ったバッチサイズ・学習率は、論文に書かれていない独自の追加です。
- `dataset.py` と `check_dataset.py` は、合成データで動作を確認済みです。
- 論文には PD ゲインと物理演算の時間刻みが書かれていないので、Isaac Lab 側の値は実機ログとの比較で決める必要があります。

## 参考資料

- 論文: https://arxiv.org/abs/2611.18365
- 論文のデータ（図の描画用のみ。actuator net の実装・学習データは含まれません）: https://doi.org/10.5061/dryad.d7wm37qhh
- Hwangbo et al. 2019（actuator net の原典）: https://arxiv.org/abs/1901.08652
- 油圧機械の actuator model の入出力設計: https://arxiv.org/abs/2307.09246