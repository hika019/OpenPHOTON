# Phase 0 上流実装監査

| 実装 | フォーク | Upstream 基準 | ライセンス |
|---|---|---|---|
| 主実装 | [hika019/OpenPHOTON](https://github.com/hika019/OpenPHOTON) | [30dd1651](https://github.com/nj-1015/OpenPHOTON/commit/30dd1651ff537374c841f1f5f6f902061d14d91c) | MIT（Jun） |
| 独立参照 | [hika019/verify-photon](https://github.com/hika019/verify-photon) | [fdcd225a](https://github.com/arumada-5u/verify-photon/commit/fdcd225a98d04b58d7f2802f790c1b44d7c84417) | MIT（verify-photon contributors） |

取得時に両フォークの main と各 upstream の基準コミットが一致した。Teacher と Tokenizer は
[Qwen/Qwen3-0.6B-Base の同一リビジョン](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd)。
基準のロード経路は `Qwen/Qwen3-0.6B` を指定していたため、変更後の結果は Base モデルでの再測定として扱う。
[富士通の発表](https://global.fujitsu/ja-JP/pr/news/2026/12/04-02)を背景資料とし、計算グラフの根拠は
[PHOTON 論文 v2](https://arxiv.org/html/2512.20687v2) とする。

## Forward と論文の対応

幅を `d`、入力を `[B,T]`、`M1 = T/C1`、`M2 = T/(C1*C2)` とする。圧縮 Forward は現在 `T % (C1*C2) == 0` を要求する。

| 論文 | OpenPHOTON | 時刻・勾配 |
|---|---|---|
| §2.1.1 式 (3)–(4) | `photon/model.py` の `h0 → chunk1 → enc1 → h1 → chunk2 → enc2 → h2` | `h0` は `[B,T,d]`、`h1` は `[B,M1,d]`、`a2=chunk2(h1)` と `h2` は `[B,M2,d]`。各 Encoder は自身の格子で絶対 RoPE と causal mask を使う。 |
| §2.1.2 式 (5)–(8) | `shift`、`conv2/conv1`、`pack`、`dec2/dec1`、`take_last_C` | 親の一つ前の状態から `R2/R1` 行を作る。先頭には学習可能な `z0` を使う。各 Decoder に `[B*M_l,R_l+C_l,d]` を渡し、ローカル causal mask とリセット RoPE を使う。子の出力が `h1_hat/h0_hat`。 |
| §2.2 式 (10) | 最終 RMSNorm と埋め込みに tied な LM head、S3 CE | logits の位置 `t` は `t+1` を予測。S3 CE は `logits[:,:-1]` と `tokens[:,1:]` を比較。KL は両モデルの同じ位置、全 vocabulary の FP32 forward KL に温度の二乗を掛ける。現行 packed loader は padding なし。 |
| §2.2 式 (11) | S2 の `rec_A`、S2/S3 の `rec_B` | `rec_A` は `h1_hat` と `h1.detach()` を比較。`rec_B` は Encoder の入力空間 `chunk2(h1_hat)` と出力空間 `h2.detach()` を比較している。Detach はターゲット枝に適用。予測枝から Encoder にも勾配が流れる。 |
| §2.3.2–2.3.3 式 (12)–(13)、Appendix A | `inference/recgen.py` | 観測済みプロンプトの `a2/h2` を prefill で保持。新規メタコンテキストで `chunk2(h1_hat)` を追加し、enc2 を履歴全体に再実行する。階層別 KV Cache の参照は verify-photon の `src/photon/_generation_cache.py` と `tests/test_cache_equivalence.py`。 |

`photon/surgery.py` は Qwen3 の 28 層を順番どおり 7/7/7/7 に分け、埋め込み、最終 RMSNorm、LM head、RoPE を引き継ぐ。Bypass は無圧縮の単一ストリームとして全層を動かす。
S1 は `harness/teacher.py` の凍結 Teacher から H0/H7/H14/H21 と最終 RMSNorm 前の H28 を取得する。
`train/s1_targets.py` は H7/H21 を `C1`、H14 を `C1*C2` で集約し、4 群を個別蒸留する。
S2 は合成 Forward の `h0_hat` と H28 を relative MSE で比較する。

## 確認した課題

- 式 (11) が直接要求するのは同レベルの出力同士の比較。verify-photon も各 level を同じレベルの再構成と比較する。OpenPHOTON の `rec_B` を Phase 0 の既存目的で維持し、次の対照では `chunk2(h1_hat)` と `a2` の比較を補助 Loss として独立に検証する。式 (13) の上位 Encoder 更新を揃えるには同じ入力 `a2` が必要になる。
- 旧 RecGen は正解トークンから得た観測済みトップストリームまで `chunk2(h1_hat)` で再構築していた。prefill は `a2/h2` を保持するよう修正し、回帰テストで Encoder の入出力と比較する。メタコンテキスト生成中は Dec2 が自身の潜在出力を次の入力にするため、学習時の Encoder 由来入力との時刻・表現の対応は引き続き検証が必要。
- S1/S2/S3 の CLI は予算計算に `grad_accum_steps` を掛ける。各 `train_step` は 1 microbatch で更新するため、現時点で整合する設定は `grad_accum_steps=1`。今回の S1 学習も 1 を使用。Checkpoint はモデル、Optimizer、ローダー位置と CPU RNG を保存する。周回数、CUDA RNG、Scheduler、実消費トークンの永続化と勾配累積は Phase 0 の残作業。
- OpenPHOTON の `kv_footprint` は理論上のエントリ数。現状の履歴再計算経路、実 KV バイト、総 VRAM、速度を別々に計測する必要がある。
