# Phase 1 短期蒸留比較

初回は実装とトークン台帳の確認を兼ね、各方式の合計を **524,288 トークン**に揃えた。
RTX 4090 1枚、BF16、系列長 2,048、実効バッチ 1、seed 0。
データ、Tokenizer、Teacher のリビジョンは [Phase 0](results.md) と同じ。
各方式は学習シャードの同じ先頭から開始し、段階をまたいでローダー位置を引き継ぐ。
A/B の内訳は S1 176,128、S2 174,080、S3 174,080 トークン。
Teacher の PPL は共通の validation 262,016 ターゲットで 13.21。

| 方式 | 目的と初期化 |
|---|---|
| A | 元の OpenPHOTON の S1 → S2 → S3。Teacher を Base リビジョンに固定した Phase 0 の実装を使用。 |
| B | A と同じ段階・係数。S2/S3 の `rec_B` を二つの Encoder 入力 `chunk2(h1_hat)` と `a2 = chunk2(h1)` の比較に変更。ターゲット側は detach。 |
| C | 移植直後からの forward KL のみ。 |
| D | 移植直後からの KL、CE、H28 の pre-norm relative MSE、式 (11) の token／bottleneck Cosine Distance。重みはそれぞれ 1.0、0.1、0.1、0.1。 |
| E | D と同じ構造・学習目的・重み。Qwen 由来の層と埋め込み等を Qwen3 の設定からランダム初期化。新規 Chunker と Converter の初期化は D と共通。 |

A と C は蒸留の順序・目的全体を比較する。A と B は `rec_B` の比較空間、D と E は
移植重みの効果に対応する。D と C の差には CE、Hidden、Recursive の複合効果が含まれる。
この初回は1 seed と英語 WikiText の比較。10M トークンでの共通比較と、50–100M トークンでの有力候補の評価は次の実験。

## 実測

| 方式 | 学習前 PPL | 最終 PPL | 学習ステップ合計（秒） | Peak allocated（GiB） |
|---|---:|---:|---:|---:|
| A | 3,273,643.76 | 463.10 | 110.2 | 12.74 |
| B | 3,273,643.76 | 519.44 | 111.7 | 12.74 |
| C | 3,273,643.76 | 427.14 | 113.9 | 11.61 |
| D | 3,273,643.76 | 564.69 | 121.8 | 11.62 |
| E | 184,245.83 | 1,992.17 | 122.6 | 11.62 |

5方式の学習トークン合計は2,621,440。記録した学習ステップ時間は評価・Checkpoint I/O を除く。
C がこの予算で最小の PPL（A より7.8%低い）。D と E を同じ学習目的で比較すると、
移植重みを使った D の最終 PPL は E の約28%だった。A/B の S1 の86更新で
各 Loss の値が一致し、S2/S3 の再構成ターゲット変更後は B の最終 PPL が A より高かった。

## 固定軌跡での HierGen と RecGen

同じ32トークンのプロンプトと、validation の正解続き32トークンを固定した。
2種類の PPL はこの1軌跡で集計し、同じプロンプトからの自由生成も保存した。

| 方式 | HierGen PPL | RecGen PPL | KL（HierGen → RecGen、nats） | Top-1 一致率 |
|---|---:|---:|---:|---:|
| A | 408.33 | 879.25 | 1.093 | 46.9% |
| B | 460.30 | 1,063.55 | 1.212 | 50.0% |
| C | 308.01 | 950.50 | 1.193 | 40.6% |
| D | 478.47 | 1,621.93 | 1.664 | 37.5% |
| E | 2,172.51 | 2,981.07 | 0.119 | 81.2% |

A と B の比較では、B の Top-1 一致は1位置多かった一方、KL と RecGen PPL は A が低かった。
短い固定軌跡では、C の検証 PPL の優位が RecGen PPL の優位につながらなかった。
次の共通予算では A と C を基準に、複数プロンプトで性能差を追う。

既存 S2/S3 Loss テスト14件と、新しい再構成比較の数値テスト3件が通過した。
[学習台帳と生成ログ](../results/phase1-524k) を参照。

## 再現

`OpenPHOTON/` で [Phase 0](results.md) のモデルをキャッシュし、train/validation シャードを作成してから実行する。

```bash
export HF_HUB_OFFLINE=1 HF_HOME="$(realpath ../.phase0/hf)" OMP_NUM_THREADS=3
for recipe in A B C D E; do
  python -m scripts.phase1_compare "$recipe" ../.phase0/wikitext-s1 "../.phase1/repeat-$recipe"
  python -m scripts.phase0_generation "../.phase1/repeat-$recipe/s3.pt" \
    ../.phase0/wikitext-s1/validation > "../.phase1/repeat-$recipe/generation.json"
done
```

1ステップは2,048トークン。約10Mトークンの比較には `--steps 4883`（10,000,384トークン）。
段階の終了時に Checkpoint、学習時は各更新の Loss・消費量・速度・VRAM を出力する。
