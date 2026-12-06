# Phase 0 実測

2026-12-06 JST、Ubuntu 26.04.1 LTS / WSL2、RTX 4090、NVIDIA-SMI ドライバー
615.78.05（KMD 617.42）、CUDA UMD 13.4、利用可能 GPU メモリ 23,028 MiB。
PyTorch 2.15.0+cu134、Transformers 5.17.0、Python 3.14.4。bitsandbytes は未導入。
[使用した依存関係のバージョン](../configs/phase0-requirements.txt)。

## WikiText-103 S1

`Qwen/Qwen3-0.6B-Base@da87bfb6`、`Salesforce/wikitext@b08601e0` の
`wikitext-103-raw-v1`、BF16、(C1=C2=R1=R2=2)、7/7/7/7、seed 0。
train の先頭 Parquet を記事にまとめ、EOS 区切りで系列長 2048 に詰めた。
バッチ 2、勾配累積 1、AdamW（LR 0.0002）、S1 の既存 mean-pooling 目的。
学習に使った 1,048,576 トークンはデータ順に一度ずつ消費した。
Validation の 262,016 ターゲットを、各系列の先頭を除外して全体の平均 NLL から評価した。

| 構成 | 平均 NLL | PPL |
|---|---:|---:|
| Stock Qwen3 Base | 2.5808 | 13.21 |
| PHOTON、移植直後 | 15.0014 | 3,273,643.76 |
| PHOTON、S1 の 256 更新後 | 7.6749 | 2,153.53 |

最終 PPL は Teacher の 163.06 倍。128 更新目の保存後、Trainer を再構築し
ローダー位置 `[1,128]` から再開した。学習ステップ合計 361.9 秒
（2,897.5 tok/s）、最初の 10 ステップを除いたステップ別中央値 6,263 tok/s。
同時に GPU テストも動作したため、専有時のスループットは要測定。
ピーク VRAM は 7.11 GiB allocated、8.52 GiB reserved。
Teacher の validation Forward は約 33,834 input tok/s（バッチ 1、系列長 2048、集計除外）。

| S1 Loss | 最初の 20 更新の平均 | 最後の 20 更新の平均 |
|---|---:|---:|
| enc1 | 0.47201 | 0.21887 |
| enc2 | 0.03159 | 0.01284 |
| dec2 | 0.41658 | 0.10518 |
| dec1 | 1.32545 | 0.34233 |

BF16/eager 同一精度の Bypass プローブでは最大絶対差 0、全位置 Top-1 一致率 100%。
Teacher の `The capital of France is` に対する Top-1 は ` Paris`（ID 12095、logit 21.0）。

## HierGen と RecGen

32 トークンの共通プロンプトから、同じ validation 続き 32 トークンに対する
次トークン logits を比較した。KL は HierGen から RecGen への forward KL。
自由生成も同じプロンプトから 32 トークンずつ実行した。

| プロンプト後の予測位置（0 始まり） | 平均 KL（nats） | Top-1 一致率 |
|---|---:|---:|
| 0–3 | 0.093 | 75.0% |
| 4–7 | 0.263 | 75.0% |
| 8–15 | 0.463 | 75.0% |
| 16–31 | 2.044 | 31.3% |
| 全体 | 1.182 | 53.1% |

この固定軌跡での PPL は HierGen 1,401.98、RecGen 4,832.50。自由生成は両経路で
反復と崩れを確認した。評価は validation の先頭系列 1 本の予備測定。
上位 Encoder は履歴再計算を使う。キャッシュのメモリ・速度は未測定。

## テスト

- OpenPHOTON 初回全件は 111 passed、1 failed、skip なし。FP32/BF16 の Golden と S1/S2/S3 の各 Loss Smoke は通過。S2 の warm-start テストは `/tmp` に Checkpoint を保存中に I/O エラーで失敗し、作業ドライブ上の一時ディレクトリで同じテストが通過した。
- RecGen prefill 修正後の RecGen・因果性は 8 passed。
- verify-photon upstream は 410 passed、4 skipped。skip は未導入の sentencepiece（1 件）と lm-eval（3 件）。

Phase 0 の残作業は勾配累積とトークン予算の検証、RecGen の潜在状態と時刻の照合、
独立参照との増分キャッシュ照合、S2/S3 の実データ実験。

全ステップの Loss・速度・VRAM と、同一軌跡の位置別メトリクスを保存した。
[S1 学習台帳](../results/phase0/wikitext-s1.jsonl) · [生成比較](../results/phase0/wikitext-generation.json)

## 再実行

`OpenPHOTON/` から実行する。上位ディレクトリの `.phase0/` は実行ログ、HF のキャッシュ、
学習済み Checkpoint の保存先。実験コードは `f97741a` に相当する作業ツリーで実行した
（実行開始時の JSONL には当時の HEAD と dirty フラグを記録）。

```bash
export HF_HOME="$(realpath ../.phase0/hf)"
hf download Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd
hf download Salesforce/wikitext --repo-type dataset --revision b08601e04326c79dfdd32d625aee71d232d685c3 \
  wikitext-103-raw-v1/train-00000-of-00002.parquet \
  wikitext-103-raw-v1/validation-00000-of-00001.parquet
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3
dataset="$HF_HOME/hub/datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1"
python -m scripts.phase0_wikitext "$dataset" ../.phase0/wikitext-s1-repeat
python -m scripts.phase0_generation ../.phase0/wikitext-s1-repeat/s1.pt ../.phase0/wikitext-s1-repeat/validation
python -m pytest tests -q -rs --basetemp=../.phase0/pytest-openphoton-repeat
```
