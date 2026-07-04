#!/usr/bin/env bash
# SovereignStudio — ワンコマンド起動スクリプト (macOS / Linux)
set -e
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "◆ 仮想環境を作成中..."
  python3 -m venv .venv
fi
source .venv/bin/activate

echo "◆ 依存をインストール中... (初回のみ ffmpeg バイナリ取得あり)"
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo "◆ SovereignStudio を起動します → http://127.0.0.1:8000"
python -m app.main
