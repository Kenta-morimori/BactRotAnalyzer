# 重要な解析判断（ADR）

手法、符号・時刻・単位、補完、主要指標、標準出力の互換性に関わる重要な変更は、実装と同時にADRへ記録する。
日常的な修正・作業ログ・レビュー受領記録はADRに含めない。

| ADR | 判断 |
|---|---|
| [0001](0001-observation-identity.md) | 元観測の保持、平滑化なし、CCW正、重心キャッシュの分離 |
| [0002](0002-local-conic-center-completion.md) | 局所楕円モデルによる中心推定と3点平均補完 |
| [0003](0003-repellent-output-contract.md) | フェーズ別出力、背景前後解析、再計算と再描画の分離 |
| [0004](0004-execution-provenance.md) | clean GitによるCLI実行、入力・ブランチ・環境を含むローカル実行履歴 |
| [0005](0005-image-input-settings.md) | config任意のTIFF/AVI入力、対話設定、外部背景とキャッシュ分離 |
| [0006](0006-provided-brightness-rise.md) | ユーザー作成Mean CSV、TIFF元観測との対応、従来の背景上昇点検出 |
| [0007](0007-default-image-settings.md) | データセット単位の既定JSON、保存入力源と省略時の互換性 |
| [0008](0008-batch-tiff-review.md) | 中央対象の自動候補、保存動画での一括承認と明示的な解析対象 |
| [0009](0009-sustained-background-rise.md) | 実時刻による頑健な持続上昇検出と画像承認・測定の互換移行 |
| [0024](0024-long-axis-fluctuation.md) | 長軸角の回転符号と、欠測・時刻を保持する揺らぎ解析 |
| [0025](0025-centered-orbit-timebase.md) | 中心相対座標と周回角速度のフレーム・時刻対応 |
| [0026](0026-fluctuation-frequency-comparison.md) | 採用区間を固定した揺らぎの周波数帯域比較 |

各ADRには状態、背景、決定、代替、影響・限界、検証方法を記載する。後日の方針変更は新ADRで置き換え、既存の判断を黙って書き換えない。
