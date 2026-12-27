# Research-SubspaceAD

- 背景・課題：外観検査の異常検知は、1品種あたり数百枚の良品画像を前提にしてきました。ライン立ち上げ時に集まる良品は数枚です。
- 手法・結果：凍結したDINOv2のパッチ特徴にPCAをかけ、良品の特徴からのずれを異常スコアにします。構成は凍結DINOv2とPCAの2つで、良品1枚でMVTec-ADの画像AUROC 97.1%です。
- 読者対象：良品画像が数枚の検査工程で、学習なしの異常検知を試したい方向けです。

- [調査ドキュメント](docs/SubspaceAD.md)

## ライセンス

| 対象 | ライセンス |
|---|---|
| コード | [Apache-2.0](LICENSE)。公開実装をもとにした部分の表示は [NOTICE](NOTICE) |
| `docs/images/real_bsdata_io.png` | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。写真の出典は [BSData](https://github.com/2Obe/BSData)（Schlagenhauf、Landwehr）。写真を切り出し、異常スコアの色を重ねた |

素材と重みの取得元は [Scripts/README.md](Scripts/README.md) にあります。
