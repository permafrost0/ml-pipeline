# トラック配送遅延予測 - ML パイプライン

物流業界におけるトラック配送遅延を予測するエンドツーエンドの機械学習パイプラインです。

## プロジェクト概要

このプロジェクトは以下の3フェーズで構成される完全な ML パイプラインを実装しています：

1. **ETL フェーズ**: MySQL/PostgreSQL からデータを抽出し、特徴量を変換してローカルに保存
2. **学習フェーズ**: 複数のモデル（ロジスティック回帰・ランダムフォレスト・XGBoost）を学習し、実験結果をローカルで管理
3. **デプロイフェーズ**: リアルタイム予測用の Streamlit Web アプリケーション

**ライブデモ**: [https://ml-pipeline-cqfgrtvduftttgkdkagfr6.streamlit.app/](https://ml-pipeline-cqfgrtvduftttgkdkagfr6.streamlit.app/)

## プロジェクト構成

```
ML-Pipeline/
├── config/                 # 設定ファイル
│   ├── database_config.py  # データベース接続設定
│   └── model_config.py     # モデルパラメータ・特徴量定義
├── data/                   # データ保存先
│   ├── raw/               # 抽出済み生データ
│   └── processed/         # 加工済みデータ
├── pipeline/              # ETL パイプライン
│   ├── extract.py        # データ抽出
│   ├── transform.py      # 特徴量エンジニアリング
│   ├── load.py           # データ保存
│   └── etl.py            # パイプライン統括
├── models/               # ML モデル
│   ├── preprocessor.py   # 前処理クラス
│   ├── train.py          # モデル学習
│   └── predict.py        # 予測関数
├── artifacts/            # 保存済みモデル・前処理器
├── app/                  # Streamlit アプリケーション
│   └── streamlit_app.py
├── scripts/              # 実行スクリプト
│   ├── run_etl.py
│   ├── run_training.py
│   └── run_prediction.py
├── utils/                # ユーティリティ
│   ├── logger.py
│   └── helpers.py
└── notebooks/            # Jupyter ノートブック（参考）
```

## セットアップ

### 前提条件

- Python 3.8+
- PostgreSQL（ルートデータ用）
- MySQL（トラック・交通・ドライバーデータ用）

### インストール手順

1. **リポジトリのクローン**
   ```bash
   git clone <repository-url>
   cd ML-Pipeline
   ```

2. **仮想環境の作成**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows の場合: venv\Scripts\activate
   ```

3. **依存パッケージのインストール**
   ```bash
   pip install -r requirements.txt
   ```

4. **環境変数の設定**
   ```bash
   cp .env.example .env
   # .env にデータベース認証情報を記入
   ```

## 使い方

### 1. ETL パイプラインの実行

データベースからデータを抽出し、特徴量を変換してローカルに保存します：

```bash
# ETL パイプライン全体を実行（抽出・変換・ローカル保存）
python scripts/run_etl.py

# 生データも保存する場合
python scripts/run_etl.py --save-raw

# 出力パスとフォーマットを指定する場合
python scripts/run_etl.py --output data/processed/final.parquet --format parquet
```

### 2. モデルの学習

ローカルで実験管理しながら機械学習モデルを学習します：

```bash
# ランダムフォレストをデフォルトパラメータで学習
python scripts/run_training.py --model random_forest

# ランダムフォレストのハイパーパラメータ探索
python scripts/run_training.py --model random_forest --sweep

# ロジスティック回帰を学習
python scripts/run_training.py --model logistic

# XGBoost を学習
python scripts/run_training.py --model xgboost

# 全モデルを学習
python scripts/run_training.py --model all

# カスタムデータファイルを使用する場合
python scripts/run_training.py --model random_forest --data data/my_data.csv
```

学習結果は `artifacts/experiments/` に JSON ファイルとして保存されます。

### 3. 予測の実行

新しいデータに対して予測を行います：

```bash
# 新しいデータに対して予測
python scripts/run_prediction.py --input data/new_data.csv --output predictions.csv

# 閾値をカスタマイズ
python scripts/run_prediction.py --input data/new_data.csv --threshold 0.6

# モデルアーティファクトのディレクトリを指定
python scripts/run_prediction.py --input data/new_data.csv --artifacts-dir models/v2
```

### 4. Streamlit アプリの起動

Web アプリケーションを起動します：

```bash
streamlit run app/streamlit_app.py
```

ブラウザで http://localhost:8501 にアクセスしてください。

## 特徴量

### 入力特徴量（合計 33 個）

**数値特徴量（27 個）**：
- ルート天候：気温・風速・降水量・湿度・視界・気圧
- 出発地天候：気温・風速・降水量・湿度・視界・気圧
- 目的地天候：気温・風速・降水量・湿度・視界・気圧
- 交通：平均車両数・事故フラグ
- トラック：車齢・積載容量・燃費
- ドライバー：年齢・経験年数・評価・平均速度

**カテゴリ特徴量（6 個）**：
- ルート天候の説明（43 カテゴリ）
- 出発地天候の説明（14 カテゴリ）
- 目的地天候の説明（16 カテゴリ）
- 燃料タイプ（ディーゼル・ガソリン）
- ドライバーの性別（男性・女性・不明）
- 運転スタイル（積極的・保守的・不明）

### モデル性能

**最優秀モデル**: ランダムフォレスト分類器
- テスト精度：75%
- テスト F1 スコア：0.74（マクロ平均）
- ROC AUC：約 0.75

## 開発

### テストの実行

```bash
python -m pytest tests/
```

### コード構成

- **Config 層**: すべての設定を `config/` で一元管理
- **Pipeline 層**: ETL 処理を `pipeline/` で実装
- **Model 層**: ML 処理を `models/` で実装
- **Application 層**: Web アプリを `app/` で実装
- **Execution 層**: 実行スクリプトを `scripts/` で管理

### 新しいモデルの追加手順

1. `models/train.py` にモデル学習関数を追加
2. `config/model_config.py` にハイパーパラメータを追加
3. `scripts/run_training.py` にモデルオプションを追加

## データソース

- **PostgreSQL**: ルート詳細・ルート天候データ
- **MySQL**: トラック詳細・交通詳細・ドライバー詳細・都市天候・スケジュールデータ

## コントリビューション

1. リポジトリをフォーク
2. フィーチャーブランチを作成
3. 変更を加える
4. プルリクエストを送信

## ライセンス

本プロジェクトは教育目的で作成されています。

## 謝辞

- Web フレームワークとして [Streamlit](https://streamlit.io/) を使用
- 機械学習アルゴリズムとして [scikit-learn](https://scikit-learn.org/) を使用
- 勾配ブースティングの実装として [XGBoost](https://xgboost.readthedocs.io/) を使用

---

**詳細なアーキテクチャについては** [CLAUDE.md](../CLAUDE.md) を参照してください。
