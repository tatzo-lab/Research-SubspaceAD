# 良品1枚で外観検査するSubspaceAD

## 論文概要

| 項目 | 内容 |
|---|---|
| 論文 | SubspaceAD: Training-Free Few-Shot Anomaly Detection via Subspace Modeling |
| 著者所属 | Eindhoven University of Technology（AIMS Group, Department of Electrical Engineering） |
| 学会 | CVPR 2026（pp. 28557-28566） |
| リンク | https://openaccess.thecvf.com/content/CVPR2026/html/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.html |

SubspaceADの仕組みを解説し、公開実装をCPU環境で動かします。合成データと実写データで、OK/NG判定の精度を測定します。

### 3行まとめ

- **背景と課題：** 外観検査の異常検知は、1品種あたり数百枚の良品画像を前提にしてきました。ライン立ち上げ時に集まる良品は数枚です。
- **提案手法と成果：** 凍結したDINOv2のパッチ特徴にPCAをかけ、良品の特徴からのずれを異常スコアにします。構成は凍結DINOv2とPCAの2つで、良品1枚でMVTec-ADの画像AUROC 97.1%です。
- **対象読者：** 良品画像が数枚の検査工程で、学習なしの異常検知を試したい方向けです。

## 第1部：落合フォーマット

**技術名：** SubspaceADで、2026年2月に公開され、CVPR 2026に採択されました。良品が数枚の状況で、画像の異常とその位置を検出する手法です。

**何がすごいのか：** 凍結したDINOv2の特徴にPCAをかける構成で、1-shotの画像AUROCが比較対象を上回りました。

| 1-shotの画像AUROC | AnomalyDINO | SubspaceAD |
|---|---|---|
| MVTec-AD | 96.6 | 97.1 |
| VisA | 87.4 | 93.2 |

**技術のキモ：** 正常なパッチ特徴が低次元の部分空間に乗ると仮定し、その仮定をPCAで書き下しています。テスト画像の各パッチを良品の部分空間に射影し、部分空間から外れる成分の大きさ（二乗ノルム）を異常スコアにします。

**何に使えるのか：** 良品が数枚の立ち上げ期の外観検査、少量多品種のライン、試作品の検査に向きます。品種が変わるたびに、良品を数枚撮影して判定器を作り直します。

## 第2部：論文解説

### 背景

全ショット設定の異常検知は、1品種あたり数百枚の良品画像で学習します。新製品の立ち上げ時に集まる良品は数枚で、この条件を対象に少数ショット異常検知が研究されてきました。

### 目的

論文の問いは、基盤モデルの特徴を使うとき、複雑な構成が必要かどうかです。

### 既存技術

| 系統 | 手法 | 特徴 |
|---|---|---|
| メモリバンク系 | SPADE、PatchCore、AnomalyDINO | 学習なし。良品パッチを大量に保持して最近傍探索する |
| 再構成系 | FastRecon | 再構成を学習する |
| 視覚言語モデル系 | WinCLIP、PromptAD、IIPAD | 小さなひび割れのような、言葉で表しにくい欠陥を苦手とする（論文の指摘） |

### 提案技術

性能を変化させる要素は、使う層、主成分の数、画像スコアの集約の3つです。最終層を使うとVisAの画像AUROCが89.3%、寄与率を1.00にすると35〜46%程度に下がります。

```mermaid
flowchart LR
  A["良品 k枚<br>回転30通りでk×31枚"] --> B["凍結DINOv2-G 672px<br>ブロック22〜28を平均"]
  B --> C["PCA<br>累積寄与率99%まで"]
  C --> D["正常部分空間"]
  T["テスト画像"] --> B2["同じ特徴抽出"]
  B2 --> R["部分空間から外れる成分の大きさ<br>パッチの異常スコア"]
  D --> R
  R --> S["上位1%パッチの平均<br>画像スコア"]
  R --> M["バイリニア拡大とσ=4の平滑化<br>異常マップ"]
```

最終層は意味情報に偏り、表面の細かな違いが失われるため、中間層を使います。画像スコアは、最大値ではノイズ1点で変化し、全体平均では小さな欠陥が薄まるため、上位1%の平均です。transistorカテゴリは、向きそのものが特徴のため回転なしです。

### 実験

MVTec-AD（15カテゴリ）とVisAで、k∈{1,2,4}の5シードの平均と標準偏差を報告しています。ハードウェアはNVIDIA H100が1枚です。

| 設定 | SubspaceAD MVTec 画像AUROC | AnomalyDINO MVTec | SubspaceAD VisA 画像AUROC | AnomalyDINO VisA |
|---|---|---|---|---|
| 1-shot | 97.1 ± 0.9 | 96.6 | 93.2 ± 0.8 | 87.4 |
| 2-shot | 97.5 ± 0.7 | 96.9 | 93.8 ± 0.4 | 89.7 |
| 4-shot | 98.0 ± 0.4 | 97.7 | 94.7 ± 0.2 | 92.6 |

論文のアブストラクトは1-shotのMVTec画像AUROCを98.0%と書いていますが、本文の表ではこれは4-shotの値です。この記事の値は、本文の表と公式リポジトリのREADMEに従っています。

| Ablation | 結果 |
|---|---|
| 解像度 | 256pxから上げるほど向上し、448〜672pxで横ばい |
| 層の選び方 | 最終層を使うと、VisAの画像AUROCが89.3% |
| 寄与率のしきい値 | 0.95〜0.99で安定。1.00（全成分を残す）で画像AUROCが35〜46%程度 |
| DINOv2のサイズ | 大きいほど向上。DINOv3はDINOv2よりわずかに低い |

著者は、異常は良品での変化が小さい方向に現れると説明しています。

推論時間は、H100と672pxの条件で1枚あたり約300msです。

保存容量は、カテゴリあたり1MB未満です。

## 第3部：CPUで動かしてみた

公開実装とDINOv2の重み `facebook/dinov2-with-registers-*` は、どちらもApache License 2.0です。商用利用できます。

### 環境構築と実装

| 項目 | 内容 |
|---|---|
| PC | MacBook Pro |
| CPU / メモリ / GPU | Intel Core i5-8259U @ 2.30GHz 4コア / 16GB / 使わない（`torch.cuda.is_available()` は `False`） |
| OS / Python | macOS 15.7.7 / 3.12.4 |
| PyTorch / transformers | 2.2.2 / 4.49.0 |
| NumPy / scikit-learn / OpenCV / Pillow / Matplotlib | 1.26.4 / 1.5.2 / 4.9.0 / 11.0.0 / 3.9.2 |

PyPIで配布されているIntel Mac向けのPyTorchは2.2.2までです。このPyTorchはNumPy 1系を前提にし、transformers 5系では動かないため、ほかのパッケージも、PyTorch 2.2.2 で動くバージョンにしました。

```bash
# 1. 記事のコードと依存パッケージ
git clone https://github.com/tatzo-lab/Research-SubspaceAD.git
cd Research-SubspaceAD/Scripts
python3 -m venv .venv && source .venv/bin/activate
# Intel Mac用。Linuxでは requirements.txt を使う
pip install -r requirements-macos-intel.txt

# 2. 実写データ（BSData、CC BY-SA 4.0）
git clone --depth 1 https://github.com/2Obe/BSData.git ../upstream/BSData

# 3. 公式実装と結果を比べる（任意）
git clone https://github.com/CLendering/SubspaceAD.git ../upstream/SubspaceAD
pip install scipy==1.14.1 pandas==2.2.3 tqdm kornia==0.7.4 torchvision==0.17.2
# 公式実装は通常の手順で2か所停止する。diagnose.py が次の2つを当てて main.py を実行する。
#  - --layers の既定値 -12,...,-18 はDINOv2-G（40ブロック）前提で、baseでは IndexError。
#    baseの12ブロックに合わせてブロック番号を計算し直し、argparse が "-5" をオプション名と解釈するため --layers=-5,-4 の形で渡す
#  - main.py と配下で import の起点が違い、pip install -e . なしでは ModuleNotFoundError。PYTHONPATH=src を追加する
# NumPy 2系の環境では、削除された np.trapz の代わりに np.trapezoid も当てる
python3 diagnose.py --upstream ../upstream/SubspaceAD --run-upstream --image-res 448
```

`Backbone` でパッチ特徴を取り出し、良品の特徴から `fit_subspace` で部分空間を作ります。テスト画像は `judge` で良品の特徴からのずれを計算し、画像スコアとOK/NGを返します。

```python
import os

import numpy as np

from src.dataset.synthetic import build_split
from src.model.network import Backbone
from src.model.postprocess import pixel_map, topk_mean
from src.model.preprocess import rotation_bank
from src.schemas.common import InferParams

BSDATA = "../upstream/BSData"  # BSDataを置いた場所に合わせる


def tile_boxes(width, height, n_tiles):
    """帯状の画像を、短辺を一辺とする正方形タイルで覆う。"""
    side = height
    if n_tiles <= 1 or width <= side:
        return [(0, 0, min(width, side), side)]
    step = (width - side) / (n_tiles - 1)
    return [(int(round(i * step)), 0, int(round(i * step)) + side, side)
            for i in range(n_tiles)]


class SubspaceModel:
    """正常部分空間。平均・基底・固有値を持つ。"""

    def __init__(self, mu, components, eigvals):
        self.mu = mu
        self.components = components
        self.eigvals = eigvals

    @property
    def k(self):
        return int(self.components.shape[1])

    def residual(self, features):
        """各行から、その部分空間への射影までの二乗距離（論文の式6）。"""
        centered = features.astype(np.float64) - self.mu
        latent = centered @ self.components
        recon = latent @ self.components.T
        return np.sum((centered - recon) ** 2, axis=1)


def fit_subspace(features, pca_ev):
    """累積寄与率が pca_ev に届く最小本数の主成分を残す決定的なPCA（第2段階）。"""
    x = np.asarray(features, dtype=np.float64)
    mu = x.mean(axis=0)
    centered = x - mu
    cov = (centered.T @ centered) / max(1, centered.shape[0] - 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    evals = np.clip(evals, 0.0, None)
    cumulative = np.cumsum(evals) / evals.sum()
    k = min(int(np.searchsorted(cumulative, pca_ev) + 1), evals.shape[0])
    return SubspaceModel(mu=mu, components=evecs[:, :k], eigvals=evals[:k])


def extract(backbone, images):
    """画像ごとのパッチ特徴を縦に積む（第1段階：中間層の平均プーリング）。"""
    return np.concatenate(
        [backbone.patch_features([im])[0].reshape(-1, backbone.hidden_size).numpy()
         for im in images],
        axis=0,
    )


def judge(backbone, subspace, params, image, threshold=20.0):
    """パッチごとのずれから、画像スコア（上位1%の平均）・判定・異常マップを返す。"""
    grid = backbone.patch_features([image])[0].numpy()
    h, w, c = grid.shape
    patch_scores = subspace.residual(grid.reshape(-1, c)).reshape(h, w)
    score = topk_mean(patch_scores, params.top_percent)
    heatmap = pixel_map(patch_scores, params.image_res, params.blur_sigma)
    return score, ("NG" if score >= threshold else "OK"), heatmap


# DINOv2-base・448px。論文の40ブロック中22〜28番目と同じ割合の位置にある hidden_states の8と9を使う
params = InferParams(
    backbone="facebook/dinov2-with-registers-base",
    image_res=448,
    aug_count=30,
    pca_ev=0.99,
    seed=42,
)
backbone = Backbone(params)

# 合成データ：良品1枚に回転30通りをかけて部分空間を作る
split = build_split(res=448, seed=42)
feats = extract(backbone, rotation_bank(split["train_good"][:1], params))
subspace = fit_subspace(feats, params.pca_ev)
print(f"学習パッチ数 {feats.shape[0]} / 特徴次元 {feats.shape[1]} / 主成分数 {subspace.k}")
for name, image in (
    ("良品", split["test_good"][0]),
    ("傷", split["defects"]["scratch"][0][0]),
    ("打痕", split["defects"]["dent"][0][0]),
    ("異物", split["defects"]["contamination"][0][0]),
):
    score, verdict, _ = judge(backbone, subspace, params, image)
    print(f"{name}: score={score:.1f} -> {verdict}")

# 実写データ：良品4枚を3タイルずつに分けて部分空間を作り、タイルの最大スコアで判定する
if os.path.isdir(os.path.join(BSDATA, "data")):
    from src.dataset.loader import load_bsdata, load_image

    data = load_bsdata(BSDATA, n_ok=5, n_ng=1)
    tiles = [
        load_image(path).crop(box)
        for path in data["ok_paths"][:4]
        for box in tile_boxes(*load_image(path).size, 3)
    ]
    subspace = fit_subspace(extract(backbone, tiles), params.pca_ev)
    for label, path in (("OK", data["ok_paths"][4]), ("NG", data["ng_paths"][0])):
        image = load_image(path)
        best = max(judge(backbone, subspace, params, image.crop(box))[0]
                   for box in tile_boxes(image.width, image.height, 3))
        print(f"{label}: 3タイル中の最大スコア={best:.1f}")

# 学習パッチ数 31744 / 特徴次元 768 / 主成分数 479
# 良品: score=6.9 -> OK
# 傷: score=46.7 -> NG
# 打痕: score=63.7 -> NG
# 異物: score=64.6 -> NG
# OK: 3タイル中の最大スコア=6.7
# NG: 3タイル中の最大スコア=13.4
```

`Scripts/` をカレントディレクトリにして実行します。実写データの判定は、BSDataを置いたときに実行します。

### 動作実験

設定は、DINOv2-base with registers（86.6Mパラメータ）、入力448px、寄与率0.99です。論文のDINOv2-G・672pxより小さい設定です。論文はDINOv2-Gの40ブロック中22〜28番目を使います。12ブロックのbaseでは、同じ割合の位置にある `hidden_states` の8と9を使いました。

良品の枚数と回転の数は、実験ごとに変えています。

| 実験 | 良品の枚数 | 良品1枚あたりの回転 | 評価画像 |
|---|---|---|---|
| 合成データ | 1 | 30通り | 良品12枚、欠陥品18枚 |
| 実写データ（リサイズとタイル分割の比較） | 4 | 8通り | 良品60枚、欠陥品60枚 |
| 実写データ（良品の枚数の比較） | 1〜32 | なし、4通り | 良品40枚、欠陥品40枚 |

#### 合成データ

ブラシ目のある金属板を模した画像をスクリプトで生成し、傷・打痕・異物の欠陥を正解マスクつきで描き込みました。欠陥の面積は画像全体の0.02〜0.3%程度です。良品12枚と欠陥品18枚で評価し、公式実装にも同じデータをMVTec形式で渡しました。

| 指標 | この記事の実装 | 公式 `main.py` |
|---|---|---|
| 画像AUROC | 100.0 | 100.0 |
| 画像AUPR | 100.0 | 100.0 |
| 画素AUROC | 99.8 | 99.80 |
| AU-PRO | 測定対象外 | 99.04 |

| 種別 | 枚数 | スコア平均 | スコア最小 | スコア最大 | NG判定 |
|---|---|---|---|---|---|
| 良品 | 12 | 7.3 | 6.3 | 8.2 | 0/12 |
| 傷 | 6 | 44.5 | 40.7 | 50.3 | 6/6 |
| 打痕 | 6 | 63.9 | 60.7 | 66.0 | 6/6 |
| 異物 | 6 | 67.0 | 60.8 | 78.2 | 6/6 |

しきい値は、評価に使った良品12枚のスコアをもとに、良品を1枚もNGにしない値に決めました。このため、良品のNG判定は必ず0枚になります。欠陥品のスコアは最小でも40.7で、良品の最大値8.2と離れています。

![合成データでの入力と出力](images/demo_synthetic_io.png)

![合成データでの画像スコア分布](images/demo_synthetic_scores.png)

#### 実写データ（BSData）

ボールねじ軸の表面欠陥データセット（BSData）の実写画像1104枚のうち、394枚にピッティング（点状の腐食欠け）のアノテーションがあります。

1130×460の帯状の画像を正方形にリサイズすると横が4割に縮むため、正方形タイル3枚のスコアの最大値を取る条件も試しました。

ピッティングは、どちらの条件でも14pxのパッチ1個分の大きさです。

| 項目 | 合成データ | BSData |
|---|---|---|
| 照明 | 一様 | 照明ムラ、強いハイライト |
| 表面 | 筋目とセンサノイズ | 油や切り粉の付着 |
| 向き | 揃っている | 軸の向きにばらつき |
| 欠陥の面積（画像全体比） | 0.02〜0.3%程度 | 中央値0.022%、最大0.25% |
| 欠陥の外接矩形 | 打痕で35〜49px | 中央値14×13px。448pxへのリサイズで5.6×12.7px、タイル分割で13.6×12.7px |

良品4枚に回転8通りをかけて部分空間を作り、良品60枚と欠陥品60枚で評価しました。

| 条件 | 画像AUROC | 画素AUROC | F1最大の見逃し／過検出 | 過検出ゼロの再現率 |
|---|---|---|---|---|
| 全体リサイズ | 71.6 | 96.6 | 1／51 | 20.0% |
| タイル分割 | 73.9 | 97.8 | 5／41 | 5.0% |

欠陥の面積が0.02%程度のため、異常マップがほぼ全面で低い値を返すと画素AUROCは高くなります。OK/NG判定の精度は画像AUROCで判断します。

![実写データでの入力と出力](images/real_bsdata_io.png)

図の写真はBSData（Schlagenhauf、Landwehr、CC BY-SA 4.0）から切り出し、異常スコアの色を重ねました。この図もCC BY-SA 4.0で提供します。

| 行 | 画像 | 異常マップ |
|---|---|---|
| 1行目 | アノテーションありのタイルで、スコアが1位の例 | 正解マスクの白い点がピッティング。異常マップの最大値は左上の別の場所 |
| 2行目 | スコアが低かった欠陥の例 | 強いハイライトで表面が白飛びし、欠陥の領域が平坦に写っている |
| 3行目 | 良品ラベルで、スコアが1位の画像 | 溝に溜まった切り粉や汚れのスコアが高い |

手法は汚れを異常と判定し、ラベルは汚れを良品としています。

![実写データでの画像スコア分布](images/real_bsdata_scores.png)

次に、良品の枚数と回転拡張の有無を変えました。回転は4通り、評価は良品40枚と欠陥品40枚、全体リサイズの条件です。

| 良品枚数 k | 回転拡張 | 学習画像数 | 主成分数 | 画像AUROC | 最良F1 |
|---|---|---|---|---|---|
| 1 | なし | 1 | 375 | 65.8 | 0.672 |
| 1 | あり | 5 | 482 | 68.6 | 0.678 |
| 4 | なし | 4 | 487 | 59.5 | 0.678 |
| 4 | あり | 20 | 522 | 63.3 | 0.678 |
| 16 | なし | 16 | 528 | 70.4 | 0.708 |
| 16 | あり | 80 | 535 | 69.1 | 0.697 |
| 32 | なし | 32 | 542 | 73.6 | 0.716 |
| 32 | あり | 160 | 542 | 70.6 | 0.708 |

この表では、良品を1枚から4枚に増やすと画像AUROCが下がっています。良品の選び方の影響を見るため、32枚の良品を重ならない組に分け、回転なしで組ごとに測りました。1枚は4枚おきに8枚を選んでいます。

| 良品の枚数 k | 組の数 | 画像AUROCの平均 | 最小〜最大 |
|---|---|---|---|
| 1 | 8 | 65.9 | 59.6〜70.4 |
| 4 | 8 | 68.6 | 59.5〜72.1 |
| 16 | 2 | 72.6 | 70.4〜74.8 |
| 32 | 1 | 73.6 | 1組のみ |

平均は枚数とともに上がります。1つ前の表の4枚は、8組の中で最も低い組でした。1枚や4枚では、どの良品を選ぶかで画像AUROCが10ポイント以上変わります。

### メモリ

合成データの良品1枚と打痕1枚を、解像度とDINOv2のサイズを変えて処理しました。

![計測に使った入力と出力](images/benchmark_probe_io.png)

| DINOv2のモデル | パラメータ数 | 重みファイル | ピークRSS（308px） | 推論時間（308px） |
|---|---|---|---|---|
| DINOv2-small with registers | 22M | 88MB | 494MB | 164ms |
| DINOv2-base with registers | 87M | 346MB | 765MB | 448ms |
| DINOv2-large with registers | 304M | 1218MB | 1644MB | 1423ms |

公式実装は、注意行列も出力する設定（`output_attentions=True`）でDINOv2を実行します。ピークRSSは、同じモデルでこの設定だけを切り替え、順伝播1回で比べた値です。

| 条件 | `output_attentions` | ピークRSS | 推論時間 |
|---|---|---|---|
| 448px・base（この記事の実装） | False | 780MB | 1.03秒 |
| 448px・base（公式 `main.py` の設定） | True | 1403MB | 1.31秒 |
| 672px・DINOv2-G（論文の設定） | True | 注意行列が約19GB（計算値） | 測定対象外 |

### 推論速度

推論時間は、ウォームアップ1回のあと5回測定した中央値です。前の条件で確保したメモリが影響しないように、条件ごとにPythonを起動し直しました。入力はメモリの節と同じ2枚です。

| 入力解像度 | パッチ格子 | 主成分数 k | 推論時間 中央値 | 最小〜最大 | ピークRSS（推論） | 部分空間の構築時間 | ピークRSS（構築） |
|---|---|---|---|---|---|---|---|
| 224px | 16×16 | 471 | 263 ms | 259〜281 ms | 749 MB | 7 s | 914 MB |
| 308px | 22×22 | 482 | 477 ms | 462〜513 ms | 769 MB | 13 s | 1048 MB |
| 392px | 28×28 | 482 | 755 ms | 736〜803 ms | 800 MB | 22 s | 1225 MB |
| 448px | 32×32 | 479 | 1025 ms | 983〜1030 ms | 828 MB | 30 s | 1365 MB |
| 518px | 37×37 | 474 | 1419 ms | 1412〜1448 ms | 854 MB | 44 s | 1563 MB |

![解像度ごとの推論時間とピークメモリ](images/benchmark_latency.png)

同じ実行の5回の幅は、中央値の11%以内です。308px・baseを別の実行で測り直すと、436〜461msでした。

448pxのピークRSSは、推論が828MB、部分空間の構築が1365MBです。

### 考察

| 考察 | 根拠 |
|---|---|
| 良品1枚で合成欠陥を全数検出する | 欠陥18枚がNG、良品12枚がOK |
| 書き直した実装は公式と一致する | 画素AUROC 99.8と99.80 |
| 実写では汚れも異常と判定する | 画像AUROC 71.6〜73.9 |
| 良品を増やすと、平均では精度が上がる | 画像AUROCの平均は1枚65.9、4枚68.6、16枚72.6 |
| 良品が少ないと、選び方で精度が変わる | 4枚の8組で59.5〜72.1 |
| 4コアのノートPCで、1枚を約0.5秒で判定する | 308px・baseで477ms |

## まとめ

- **背景と課題：** 外観検査の異常検知は、1品種あたり数百枚の良品画像を前提にしてきました。ライン立ち上げ時に集まる良品は数枚です。
- **提案手法と成果：** 凍結したDINOv2のパッチ特徴にPCAをかけ、良品の特徴からのずれを異常スコアにします。構成は凍結DINOv2とPCAの2つで、良品1枚でMVTec-ADの画像AUROC 97.1%です。
- **対象読者：** 良品画像が数枚の検査工程で、学習なしの異常検知を試したい方向けです。

## 参考資料

- SubspaceAD（CVPR 2026、2026年6月） https://openaccess.thecvf.com/content/CVPR2026/html/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.html
- SubspaceAD（arXiv、2026年2月26日） https://arxiv.org/abs/2602.23013
- 公式実装 CLendering/SubspaceAD（Apache License 2.0） https://github.com/CLendering/SubspaceAD
- DINOv2 with registers（Meta、Apache License 2.0） https://huggingface.co/facebook/dinov2-with-registers-base
- BSData（Data in Brief 39、2021年12月、CC BY-SA 4.0） https://github.com/2Obe/BSData
