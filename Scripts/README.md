# Scripts

SubspaceAD（CVPR 2026）をCPUで動かす実験コードです。数値と考察は
[調査ドキュメント](../docs/SubspaceAD.md)の第3部にあります。

## 環境構築

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-api.txt   # API とテストを動かす場合
```

Intel Macでは、`requirements.txt`の代わりに`requirements-macos-intel.txt`を使います。
PyPIで配布されているIntel Mac向けのtorchが2.2.2までのため、ほかのパッケージも、torch 2.2.2 で動くバージョンにしています。
記事の数値は、この環境で測定したものです。

PyPIのLinux向けtorchはCUDA対応のホイールだけで、CPUで使う場合も`nvidia-*`系が約4GB入ります。
`download.pytorch.org`に到達できる環境では、次のコマンドでCPU専用ホイールを入れます。

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 公開実装と結果を比べる場合

`diagnose.py`は元リポジトリが必要です。

```bash
git clone https://github.com/CLendering/SubspaceAD.git ../upstream/SubspaceAD
pip install scipy pandas tqdm kornia kornia_rs   # 元実装が追加で import するもの
```

### 実データを使う場合

```bash
git clone https://github.com/2Obe/BSData.git ../upstream/BSData
```

## 実行方法

| 記事第3部の節 | スクリプト | コマンド |
|---|---|---|
| 動作実験（合成データ） | `demo.py` | `python3 demo.py --image-res 448` |
| メモリ、推論速度 | `benchmark.py` | `python3 benchmark.py --repeats 5` |
| 動作実験（実写データ） | `real_data.py` | `python3 real_data.py --bsdata ../upstream/BSData` |
| （結果の違いを調べる） | `diagnose.py` | 下の4つのモード |

- `demo.py`：合成した金属表面の良品1枚から部分空間を作り、傷・打痕・異物をOK/NG判定します。
- `benchmark.py`：解像度とDINOv2のサイズを変えて、推論時間とピークRSSを測定します。条件ごとに子プロセスを起動します。
- `real_data.py`：実写のボールねじ表面で、全体リサイズとタイル分割の2条件を比べます。
- `diagnose.py`：公式実装との違いや、良品の枚数による違いを調べます。4つのモードがあります。

```bash
# 公式実装と結果を比べる：合成データをMVTec形式で書き出して main.py を実行する
python3 diagnose.py --upstream ../upstream/SubspaceAD --run-upstream --image-res 448

# output_attentions=True で増えるメモリを測る
python3 diagnose.py --attention-cost --image-res 448

# 良品枚数と回転拡張の有無を変える（特徴抽出は1回だけで、部分空間だけ作り直す）
python3 diagnose.py --sweep-k --bsdata ../upstream/BSData     --aug-count 4 --n-ok 40 --n-ng 40 --k-values 1 4 16 32

# 良品の選び方による画像AUROCのばらつきを測る（--sweep-k が保存した特徴を使う）
python3 diagnose.py --subset-variance --aug-count 4
```

記事の動作実験（実写データ）にある、良品枚数と回転拡張の表は3つ目、良品の選び方の表は4つ目のモードの出力です。

各スクリプトは、記事に載せた画像を`../docs/images/`に、数値を`exp/`のJSONに保存します。

## API

```bash
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

| エンドポイント | 使うフォルダ | モデル | 説明 |
|---|---|---|---|
| `GET /health` | なし | 不要 | 読み込み状態、DINOv2のモデル名、スレッド数 |
| `POST /normalize` | `dataset` | 不要 | アップロード画像を正方形に整え PNG で返す |
| `POST /preprocess` | `model/preprocess` | 不要 | 回転拡張後の枚数を返す |
| `POST /fit` | `model/pipeline` | 要 | 良品画像から部分空間を作る |
| `POST /infer` | `model/pipeline` | 要 | OK/NG と画像スコアを返す |
| `POST /visualize` | `reporting` | 要 | 異常マップを `image/png` で返す |

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/fit -F "files=@good_001.png" -F "files=@good_002.png"
curl -s -X POST "localhost:8000/infer?threshold=20" -F "file=@test.png"
curl -s -X POST localhost:8000/visualize -F "file=@test.png" -o heatmap.png
```

画像を返すエンドポイントは`image/png`をそのまま返し、幅と高さを`X-Width` / `X-Height`ヘッダに入れます。
モデルはAPIの起動時に1回だけ読み込みます。テストでは、読み込み済みのモデルを`set_pipeline()`で渡せます。

環境変数で既定値を変えられます。

| 環境変数 | 内容 | 既定値 |
|---|---|---|
| `SUBSPACEAD_BACKBONE` | DINOv2のモデル | `facebook/dinov2-with-registers-base` |
| `SUBSPACEAD_RES` | 入力解像度 | 224 |
| `SUBSPACEAD_AUG` | 良品1枚あたりの回転拡張の数 | 30 |
| `SUBSPACEAD_THRESHOLD` | しきい値 | 20.0 |

異常スコアの絶対値はDINOv2のモデルと解像度で変化するため、しきい値は条件ごとに決めます。
`demo.py`と`real_data.py`は、過検出ゼロのしきい値とF1最大のしきい値を`exp/`のJSONに書き出します。

## src/ の構成

| フォルダ | ファイル | 使うフォルダ |
|---|---|---|
| `schemas/` | `common.py` / `experiment.py` / `contract.py` | なし |
| `dataset/` | `loader.py` / `synthetic.py` | `schemas` |
| `model/` | `network.py` / `preprocess.py` / `pipeline.py` / `postprocess.py` | `schemas` |
| `evaluation/` | `metrics.py` / `evaluator.py` | `schemas` |
| `reporting/` | `encode.py` / `figures.py` / `tables.py` | なし |
| `api/` | `app.py` / `deps.py` / `routers/` | 上記すべて |

別のモデルに差し替えるときは、`model/`と`api/deps.py`の`build_pipeline()`を書き換えます。
計測（ウォームアップ、繰り返し、ピークRSS）は`evaluation/evaluator.py`にまとめています。

## テスト

```bash
python3 -m pytest src/tests -q
```

## data/ と exp/

`data/`は、再現に生成器が必要な自作データ用です。合成データの画像は、
`src/dataset/synthetic.py`がシードから毎回生成します。`exp/`は生成物で、`.gitignore`の対象です。

## ライセンスと出典

- 手法と元実装：Lendering, Akdag, Bondarev, "SubspaceAD: Training-Free Few-Shot
  Anomaly Detection via Subspace Modeling", CVPR 2026。
  公開実装 https://github.com/CLendering/SubspaceAD はApache License 2.0。
  `src/model/`はこの実装に従って書き直したものです。
- DINOv2の重み：`facebook/dinov2-with-registers-*`（Meta、Apache License 2.0）。
- 実データ：Schlagenhauf, Landwehr, "Industrial machine tool component surface
  defect dataset"、https://github.com/2Obe/BSData 、CC BY-SA 4.0。
  画像はBSDataのリポジトリから取得します。記事の画像は、
  このデータを加工したものなので、CC BY-SA 4.0で提供します。
- 合成データ：`src/dataset/synthetic.py`が生成するもので、本リポジトリのコードと
  同じ扱いです。
