<div align="center">

# ◆ SOVEREIGN STUDIO
### Local-First AI Content Engine — 全クリエイター必携の「主権」型コンテンツ量産スタジオ

**動画サーバー代 0円 / AI API課金 0円 / クラウド送信 0回。**
撮影した複数の動画を放り込み、一行の指示を書くだけで、
**本編動画・縦型ショート・SNS投稿画像・投稿文** を完全ローカルで一括量産する。

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](requirements.txt)
[![Offline First](https://img.shields.io/badge/cloud%20cost-%C2%A50-brightgreen)](#-acquirecom-バイヤー様向け--投資価値)

**[🌐 デモページ (GitHub Pages)](https://nagayu.github.io/sovereign-studio/)**

<img src="docs/screenshots/dashboard_ja.png" width="49%" alt="SovereignStudio dashboard — Japanese UI"> <img src="docs/screenshots/dashboard_en.png" width="49%" alt="SovereignStudio dashboard — English UI">

</div>

---

## 🎬 これは何か（クリエイター向け）

ドラッグ＆ドロップした複数のクリップを、あなたの言葉で編集ディレクションするだけ。

> 「面白い動画で **7〜10分** にまとめて、**ショート15秒**、**投稿用の画像2枚と文章** を考えてくれ」

> 🌐 **日本語 / English 両対応** — 画面右上の `JA / EN` トグルでUIを切替。
> 生成されるSNS文章・画像テロップ・タイトルも、プロンプトの言語を自動判定して
> 日英それぞれのコピーで出力します（明示指定も可）。

ボタンを1回押すと、ローカルマシンの中だけで次が走ります：

| ステージ | 内容 |
|---|---|
| **1. 結合** | 複数クリップを1本のマスタタイムラインへ |
| **2. 音声解析** | 音声を自動抽出し、発話タイムスタンプ（盛り上がり区間）を検出 |
| **3. AIブレイン** | 指示文を解釈し「編集構成台本／投稿文／画像プロンプト」をJSON生成 |
| **4. 本編レンダリング** | 盛り上がり区間を優先採用し、目標尺にカット結合 |
| **5. ショート生成** | ピーク区間を **縦型9:16** に自動センタークロップ |
| **6. 画像生成** | サムネ候補フレームを抽出し、**座布団付きテロップ**を自動合成（2枚） |
| **7. 投稿文生成** | タイトル・本文・ハッシュタグ・ショート用キャプションを生成 |

---

## ⚡ 起動手順（30秒）

### 最短（推奨）
```bash
cd sovereign-studio
bash run.sh          # 仮想環境作成 → 依存導入 → 起動
```
ブラウザで **http://127.0.0.1:8000** を開くだけ。

### 手動
```bash
cd sovereign-studio
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m app.main
```

### FFmpeg について（重要・でも手間なし）
本アプリは **`imageio-ffmpeg` が静的ffmpegバイナリを同梱**するため、
**システムへの ffmpeg 手動インストールは不要**です（`pip install` だけで完結）。

- システムに ffmpeg が既にある場合はそちらも自動で利用可能。
- 自前ビルドの ffmpeg を強制したい場合：環境変数 `IMAGEIO_FFMPEG_EXE=/path/to/ffmpeg`。

---

## 🧠 アーキテクチャ

```
sovereign-studio/
├─ app/
│  ├─ main.py            # FastAPI統括 / BackgroundTasks / ジョブ進捗 / ファイル配信
│  ├─ video_engine.py    # 結合・カット・音声抽出・VADセグメント化・縦型変換・フレーム抽出
│  ├─ image_engine.py    # Pillowによるテロップ(座布団)自動合成・投稿画像出力
│  ├─ ai_brain.py        # 指示文解析→編集構成台本/文章/画像プロンプトのJSON生成(LLMエミュ)
│  └─ templates/
│     └─ studio.html     # DaVinci/Premiere調ダーク編集UI(SPA / Tailwind CDN)
├─ requirements.txt
├─ run.sh
└─ README.md
```

### 重処理は必ず非同期
動画エンコードは重い。`POST /api/generate` は **即座に `job_id` を返し**、
実処理は **`BackgroundTasks`** で実行。フロントは `GET /api/jobs/{id}` を
ポーリングしてプログレスバーとライブログを更新します。
→ **Webサーバーがタイムアウト・フリーズすることはありません。**

### 設計の肝：差し替え可能なモジュール化
- **音声認識（ASR）**：既定は *モデルDL不要・完全オフライン* の
  「音声エネルギー(RMS)ベース発話区間検出（VAD的アプローチ）」。
  環境変数 `ASR_ENGINE=faster-whisper`（または `whisper`）を立て、対応ライブラリを
  入れれば **ローカルWhisperで実テキスト化** に切替（`video_engine._try_whisper`）。
- **LLM（編集ブレイン）**：既定はルールベースの `ai_brain`（完全スタンドアロン）。
  本番では **Ollama (Llama3等)** に差し替え可能な設計
  （プロンプト→構造化JSONの契約はそのまま）。

### 主なAPI
| Method | Path | 役割 |
|---|---|---|
| `GET`  | `/` | スタジオUI |
| `GET`  | `/api/health` | エンジン状態 |
| `POST` | `/api/upload` | 複数動画アップロード→メディアプール情報 |
| `POST` | `/api/generate` | 生成ジョブ起動（即`job_id`返却） |
| `GET`  | `/api/jobs/{id}` | 進捗・ログ・結果ポーリング |
| `GET`  | `/api/download/{id}/{kind}` | 成果物DL（main/short/imageN） |
| `GET`  | `/outputs/...` | 成果物の静的配信（プレビュー） |

---

## 💰 Acquire.com バイヤー様向け — 投資価値

**「毎月の動画サーバー代とAI課金が0円のまま、コンテンツを無限量産できる、全クリエイター必携のローカルファースト資産。」**

| 観点 | 従来のクラウドSaaS | SovereignStudio |
|---|---|---|
| **限界費用** | 動画分数・API呼び出しごとに課金（青天井） | **実質ゼロ**（ユーザーのCPUで完結） |
| **粗利構造** | 推論コストが利益を圧迫 | 推論コストを **エンドユーザー側に外部化** → 高粗利 |
| **データ主権** | 撮影素材を外部サーバーへ送信 | **一切外部送信なし**（機密・未公開素材も安全） |
| **オフライン** | ネット必須 | **完全オフライン稼働**（撮影現場・機内・僻地でも） |
| **規制/プライバシー** | GDPR等で素材越境リスク | ローカル完結で **コンプライアンス容易** |

### なぜ「資産」として強いか
1. **構造的に解約理由がない**：サーバー費が無いため、買い切り/低額サブスクでも黒字を維持でき、価格競争に強い。
2. **拡張の伸びしろが明確**：Whisper・Ollama・Stable Diffusion をローカルで差し込むだけで
   「実文字起こし」「本物のLLM編集」「画像生成」へ段階的にアップグレード可能（本体アーキは変更不要）。
3. **クリエイター経済の追い風**：量産需要は無限。限界費用ゼロは
   「1日100本投稿」級のヘビーユーザーほど価値が指数的に増す。
4. **クロスプラットフォーム**：純Python + ブラウザUI。Electron化でデスクトップアプリ配布も容易。

> **要するに**：クラウドAI動画ツールの「便利さ」を、**課金とデータ流出という二大コストを排除**したまま提供する。
> これは機能ではなく **構造的な競争優位** であり、買収後すぐにマージンへ直結します。

---

## 🔧 拡張ロードマップ（買収後すぐ着手可能）
- [ ] `ASR_ENGINE=faster-whisper` をデフォルト化（実発話の字幕焼き込み）
- [ ] `ai_brain` を Ollama 連携に切替（同一JSON契約のまま高度化）
- [ ] ローカル Stable Diffusion でサムネ背景を完全生成
- [ ] BGM自動付与 / 自動字幕（縦型ショート向け）
- [ ] Electron パッケージング（ワンクリックインストーラ配布）

---

<div align="center">
<sub>◆ SOVEREIGN STUDIO — Your studio. Your machine. Your data. Zero cloud.</sub>
</div>

## License

Proprietary — Copyright (c) 2026 Yuta Nagao, all rights reserved.
This repository is public for evaluation only; no licence to use, copy,
modify, or distribute is granted. The project is available for
acquisition or licensing — contact via
https://nagayu-portfolio.nagayu.workers.dev/en
