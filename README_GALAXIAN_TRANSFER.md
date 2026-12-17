# Space Invaders → Galaxian：物体チャネル CNN の固定 Critic 転移

1教師・3 Target seed の予備検証。主指標は独立した確率的評価の raw return の
0〜2,000,000 環境 step の正規化 AUC（台形積分 / 区間長）。
α=0.5 − α=0 を seed 内で取り、その平均と標本標準偏差を報告する。
学習時の得点やソースの成績で代用しない。

## 1. Linux 研究用PCで教師と観測を確認

以下はリポジトリ直下で Bash から実行する。パスは候補なので実在を確認する。
信頼できる自分の保存点だけを読み込む。

```bash
cd /home/yui-nagae/reserch/sourceobject/reinforce-lerning-reserch
source /home/yui-nagae/reserch/testproject/.venv/bin/activate
SRC="$PWD/object_channels_vs_pixels_14m/object_channels_256/seed_0"
find "$SRC" -maxdepth 1 -name '*.pt' -print
for p in "$SRC"/*.pt; do python ocatari_target_transfer.py --source-checkpoint "$p" --inspect-source; done
SOURCE_MODEL="$SRC/model.pt"
RESULTS="$PWD/../research-results"
python audit_galaxian_observations.py --steps 10000 --seed 0 --compare-vision --output-dir "$RESULTS/galaxian_audit"
```

- 確認対象は保存物自体の step、SHA-256、設定、入力仕様。優先する教師は seed 0 の
  14,000,000 step 最終モデル。未完なら評価履歴から推定せず、最新の正常な保存点を
  結果を見る前に固定し、SOURCE_MODEL を変更して本番と dry-run に
  `--allow-intermediate-source` を明示。元の実験ルートの experiment_plan.json が
  なければ source_code は null（出所を別途記録すること）。
- audit.json、boxes.csv、イベント別 PNG は同じフレームの RGB、RAM、任意の vision、
  実際に入力される最新5面を比較する。発射を含む行動をランダムに選択。
  出現数はフレームをまたぐ延べ数、画面外率の分母は当該カテゴリの矩形数。
  編隊は両方式で検出したフレームごとに、クリップ前の矩形中心 x の平均を比較。
  個体対応や正解ラベルではない。時間は描画とファイル出力を除く。
- **本番前に必ず画像で確認**。手元の OCAtari 2.2.1 では RAM の敵弾・急降下敵が欠落し、
  編隊が右にずれる。現在は RAM 限定。両条件に同じ欠落があっても性能解釈に制約がある。
  補完を検討する場合は、編隊を二重に追加せず位置修正または置換し、
  敵弾・急降下敵は同種の重複矩形を除去して補う。目視で誤検出・欠落、
  処理速度を検証し、別の抽出仕様・実験ルートで両条件を再実行する。自動切替はない。

## 2. 実験計画、短い試走、本番

```bash
OUT="$RESULTS/galaxian_channels_transfer_2m"
python run_galaxian_transfer.py --source-checkpoint "$SOURCE_MODEL" --gpus 0,1 --output-root "$OUT" --dry-run
python run_galaxian_transfer.py --source-checkpoint "$SOURCE_MODEL" --gpus 0,1 --seeds 0 --smoke --status-interval 5 --output-root "$RESULTS/galaxian_channels_smoke"
```

dry-run は計画を表示するだけ。試走は各4,096 step、評価は各1話、2,048 step 周期。
CPUでの直列試走は --gpus 0,1 を --cpu に置換する。試走の smoke_checks は本集計対象外。
試走後、初期ハッシュ一致、教師不変、updates.csv の信号、進捗、観測の制約を確認し、
RAMのみで実験を進めるか決定してから本番を開始する。

```bash
python run_galaxian_transfer.py --source-checkpoint "$SOURCE_MODEL" --gpus 0,1 --seeds 0 1 2 --alphas 0 0.5 --total-steps 2000000 --eval-interval 100000 --eval-episodes 10 --output-root "$OUT"
python compare_transfer_runs.py --root "$OUT" --policy stochastic
```

2 GPU では同じ seed の2条件が終了してから次の seed へ進む。全6 run。
各 run の学習率スケジュールは最初から200万 step。学習前、10万 step を超えた
最初の rollout 終了時、最終時に独立環境で評価（seed 100000〜100009）。
実際の step で集計し、同一 step の最終評価は二重計上しない。
再開は同じコマンドに --resume を付加。コード、教師、抽出仕様、条件を変更したら
別の空ディレクトリを使う。完了 run はスキップ。中断時は checkpoint_latest.pt が必要。
再開時に ALE の途中状態は復元されず環境は reset される。

## 3. 仕様と出力

- 自機、常時ゼロ、両陣営の弾、常時ゼロ、編隊と急降下敵の順。
  160×210 内に矩形をクリップ後、左上 floor・右下 ceil で84×84に二値化、同一面で和集合。
  4時点を古い順に連結 (20,84,84)。reset 時は最初の観測を4回複製。
  教師の object_channel_spec と Target の target_extraction_spec は別に保存する。
- Target は独立に初期化。学習報酬 r = raw × 0.1、γ = 0.99。
  教師の価値から δS = r + γ m VS(z′) − VS(z) を計算。
  Actor は (1−α) A_T + α δS を混合後に一度だけ標準化。Critic は Target の GAE return のみ。
  ライフ喪失（設定有効時）、ゲーム終了、時間制限は m=0。α=0 では教師推論なし。
- experiment_plan.json に教師とコードの識別情報、scheduler_status.json にジョブ状態、
  scheduler/alpha_*/seed_*/console.log に標準出力。alpha_*/seed_*/ 配下の
  config.json、transfer_metadata.json、progress.json、updates.csv、periodic_evaluation.csv、
  summary.json、model.pt、checkpoint_latest.pt を参照。GPU メモリは PyTorch の最大割当量。
- comparison/ に paired_metrics_stochastic.csv、comparison_stochastic.json、
  transfer_evaluation_stochastic.png（帯は seed 間 SEM）。elapsed_seconds は直近プロセスの
  学習・途中評価・最終評価、worker_wall_seconds は親が終了を確認したプロセスの累積実時間
  （起動・初期評価・保存を含む。強制中断時に計測できなかった時間は含まない）。
  境界は線形補間し外挿しない。
  差は報酬項を含む混合方式全体の効果。学習済み知識に帰属するには未学習教師や
  VS=0 の対照、画像入力との比較には同じ2条件の増分比較が別途必要。
