# SJW46 23°Cの揺らぎ周波数帯域比較

保存済み中心版のNo.01–07を使い、回転揺らぎの同じ時間帯を、高周波除去前後と低周波除去前後で見比べます。計算定義と解釈の限界は [ADR 0026](../adr/0026-fluctuation-frequency-comparison.md) を参照してください。

## 実行

クリーンなコミットの作業領域で、`<main-worktree>` を保存済み入力がある作業領域のパスに置き換えて実行します。出力先には今回の作業領域の `outputs/` 配下に新しいパスを指定します。

```bash
python scripts/compare_fluctuation_frequency.py \
  --input-dir "<main-worktree>/outputs/poster_fluctuation/3_Temperature_Control/23C/tables" \
  --config "<main-worktree>/data/SJW46_temp=23/config.ini" \
  --output outputs/sjw46_fluctuation_frequency/run01
```

CSVの `source_frame_1based`、`time_sec`、`orbit_omega_rad_s`、`sd_per_mean_0.5s` と、`config.ini` の `[Settings] FrameRate` を読みます。実行履歴に入力8ファイルのハッシュとコミットを保存します。[実行履歴の扱い](../development-environment.md)

## 出力と所見の記録

| 出力 | 内容 |
| --- | --- |
| `figures/No.XX.png` | 符号付き角速度、平均除去後の揺らぎ、FFT振幅、高周波除去後、低周波除去後の5段図。網掛けはFFT採用区間。 |
| `tables/No.XX_time_series.csv` | 元フレーム、時刻、角速度、平均を引く前後の揺らぎ、FFT区間フラグ、二つの再構成、中域のみ。 |
| `fft_intervals.csv` | 細胞ごとの元フレーム・時刻境界、点数、採用区間の平均、撮影周波数、周波数分解能、各帯域のビン数、境界ビンの有無と解析不能の理由。 |
| `quartile_contrasts.csv` | 元系列・両再構成・中域のみの高群と低群の点数、平均、平均差。空欄の理由も保存。 |
| `qualitative_notes.csv` | 細胞ごとの目視所見を記録する表。CLIは未確認の行を `pending_review` として用意。 |

②で目立つ大小の時間帯を選び、④と⑤それぞれで同じ元時刻の大小を確認します。所見は時間帯ごとに行を追加し、元の開始・終了時刻、大小、④⑤で残ったか、振幅や形の変化を記録します。端にだけ現れる特徴は図ごとに確認し、保留の理由と元時刻を記録します。FFT不能の行にはCLIが理由を記録します。

実測の図、表、所見、実行ログはローカルに保持します。再実行には別の出力先を指定します。
