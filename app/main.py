"""
SovereignStudio — main.py
==========================

FastAPI 製のローカル動画制作スタジオ・バックエンド。

統括する責務:
  - メディアのアップロード受領（複数動画）
  - 解析: 結合 → マスタ化 → 音声抽出 → セグメント化（AIブレインの入力作成）
  - 編集構成台本の生成（ai_brain）
  - 本編・ショートのレンダリング（video_engine）
  - 投稿画像の合成（image_engine）
  - SNS文章の生成（ai_brain）
  - 進捗のポーリング配信 / 成果物の配信

重要: 動画エンコードは重い。FastAPI 本体をブロックしないよう、
      すべての重処理は BackgroundTasks 上で実行し、フロントは job_id を
      ポーリングして進捗バーを更新する設計。
"""

from __future__ import annotations

import os
import shutil
import time
import uuid
import json
import threading
import traceback
from pathlib import Path
from typing import Dict, Any, List

from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, ai_brain, video_engine, image_engine


# ---------------------------------------------------------------------------
# パス構成
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
TEMPLATES_DIR = BASE_DIR / "templates"
WORKSPACE = PROJECT_DIR / "workspace"          # 一時/中間ファイル
OUTPUTS = PROJECT_DIR / "outputs"              # 最終成果物（配信対象）
UPLOADS = WORKSPACE / "uploads"

for d in (WORKSPACE, OUTPUTS, UPLOADS):
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# ジョブストア（スレッドセーフな簡易インメモリ）
# ---------------------------------------------------------------------------

class JobStore:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create(self, job_id: str, **fields):
        with self._lock:
            self._jobs[job_id] = {
                "id": job_id,
                "status": "queued",
                "progress": 0,
                "stage": "待機中",
                "logs": [],
                "result": None,
                "error": None,
                "created_at": time.time(),
                **fields,
            }

    def update(self, job_id: str, **fields):
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job.update(fields)

    def log(self, job_id: str, message: str, progress: int = None, stage: str = None):
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job["logs"].append({"t": round(time.time(), 2), "msg": message})
            if progress is not None:
                job["progress"] = max(0, min(100, progress))
            if stage is not None:
                job["stage"] = stage
        print(f"[job {job_id[:8]}] ({progress if progress is not None else '--'}%) {message}")

    def get(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None


JOBS = JobStore()
SESSIONS: Dict[str, Dict[str, Any]] = {}   # session_id -> {files:[...]}


# ---------------------------------------------------------------------------
# FastAPI
# ---------------------------------------------------------------------------

app = FastAPI(title="SovereignStudio", version=__version__)

# 成果物の静的配信（プレビュー/ダウンロード用）
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS)), name="outputs")


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = TEMPLATES_DIR / "studio.html"
    if not html_path.exists():
        return HTMLResponse("<h1>studio.html が見つかりません</h1>", status_code=500)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health():
    ff = video_engine.ensure_ffmpeg()
    return {
        "ok": True,
        "version": __version__,
        "ffmpeg": ff or "system-path",
        "asr_engine": os.environ.get("ASR_ENGINE", "energy"),
    }


@app.post("/api/upload")
async def upload(files: List[UploadFile] = File(...)):
    """複数動画を受領し、セッションに登録。メディアプール情報を返す。"""
    if not files:
        raise HTTPException(400, "ファイルがありません。")

    session_id = uuid.uuid4().hex
    sess_dir = UPLOADS / session_id
    sess_dir.mkdir(parents=True, exist_ok=True)

    saved: List[str] = []
    for f in files:
        safe = Path(f.filename).name
        dest = sess_dir / safe
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        saved.append(str(dest))

    # メディアプール表示用にプローブ（軽量）
    try:
        media = video_engine.probe_durations(saved)
    except Exception as e:
        media = [{"path": p, "name": Path(p).name, "error": str(e)} for p in saved]

    SESSIONS[session_id] = {"files": saved, "dir": str(sess_dir)}
    return {"session_id": session_id, "media": media}


@app.post("/api/generate")
def generate(background: BackgroundTasks,
             session_id: str = Form(...),
             prompt: str = Form(...),
             target_minutes: float = Form(None),
             make_short: bool = Form(True),
             make_images: bool = Form(True),
             make_subs: bool = Form(False),
             crf: int = Form(23),
             lang: str = Form("auto")):
    """生成ジョブを起動。即座に job_id を返し、重処理はバックグラウンドへ。"""
    session = SESSIONS.get(session_id)
    if not session or not session.get("files"):
        raise HTTPException(404, "セッションが見つかりません。先にアップロードしてください。")

    # スライダー指定があればプロンプトに補強（AIブレインが拾えるよう）。
    # 言語自動判定を歪めないよう、ヒント文は言語中立(数値+min)にする。
    eff_prompt = prompt or ""
    if target_minutes:
        eff_prompt += f"\n(target ~{target_minutes:.0f} min)"

    norm_lang = lang if lang in ("ja", "en") else None  # それ以外は自動判定
    safe_crf = max(16, min(int(crf), 32))                # 暴走防止のクランプ

    job_id = uuid.uuid4().hex
    JOBS.create(job_id, session_id=session_id, prompt=eff_prompt)

    background.add_task(_run_pipeline, job_id, session, eff_prompt,
                        target_minutes, bool(make_short), bool(make_images),
                        norm_lang, bool(make_subs), safe_crf)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "ジョブが見つかりません。")
    return JSONResponse(job)


@app.get("/api/download/{job_id}/{kind}")
def download(job_id: str, kind: str):
    """成果物を添付ダウンロード（kind: main / short / image1 ...）。"""
    job = JOBS.get(job_id)
    if not job or not job.get("result"):
        raise HTTPException(404, "成果物がまだありません。")
    result = job["result"]
    path = None
    if kind == "main":
        path = result.get("main_video", {}).get("abs")
    elif kind == "short":
        path = (result.get("short_video") or {}).get("abs")
    elif kind == "main_srt":
        path = ((result.get("main_video") or {}).get("srt") or {}).get("abs")
    elif kind == "short_srt":
        path = ((result.get("short_video") or {}).get("srt") or {}).get("abs")
    elif kind.startswith("image"):
        idx = int(kind.replace("image", "") or 1) - 1
        imgs = result.get("images", [])
        if 0 <= idx < len(imgs):
            path = imgs[idx].get("abs")
    if not path or not os.path.exists(path):
        raise HTTPException(404, "ファイルが見つかりません。")
    return FileResponse(path, filename=Path(path).name)


# ---------------------------------------------------------------------------
# パイプライン本体（バックグラウンド実行）
# ---------------------------------------------------------------------------

def _rel_url(abs_path: str) -> str:
    """OUTPUTS 配下の絶対パスを /outputs URL へ。"""
    rel = os.path.relpath(abs_path, OUTPUTS)
    return "/outputs/" + rel.replace(os.sep, "/")


def _run_pipeline(job_id: str, session: Dict[str, Any], prompt: str,
                  target_minutes: float, make_short: bool, make_images: bool,
                  lang: str = None, make_subs: bool = False, crf: int = 23):
    try:
        JOBS.update(job_id, status="running")
        files: List[str] = session["files"]
        out_dir = OUTPUTS / job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        work_dir = WORKSPACE / job_id
        work_dir.mkdir(parents=True, exist_ok=True)

        # 1) 結合 → マスタ -------------------------------------------------
        JOBS.log(job_id, f"{len(files)}本のクリップを結合してマスタを生成します", 5, "結合")
        master_path = str(work_dir / "master.mp4")
        master = video_engine.concatenate(
            files, master_path,
            progress=lambda m: JOBS.log(job_id, m, 12, "結合"))
        master_dur = master["duration"]
        JOBS.log(job_id, f"マスタ生成完了: {master_dur:.1f}秒 / {master['size']}", 20, "結合")

        # 2) 音声抽出 ------------------------------------------------------
        JOBS.log(job_id, "音声トラックを抽出中…", 25, "音声解析")
        wav_path = str(work_dir / "audio.wav")
        try:
            wav = video_engine.extract_audio_wav(master_path, wav_path)
        except Exception as e:
            wav = None
            JOBS.log(job_id, f"音声抽出に失敗（無音として継続）: {e}", 28, "音声解析")

        # 3) セグメント化（発話タイムスタンプ） -----------------------------
        JOBS.log(job_id, "音声を解析し発話セグメントを検出中…", 32, "音声解析")
        segments = video_engine.transcribe_segments(wav, master_dur)
        JOBS.log(job_id, f"{len(segments)} 個のセグメントを検出", 38, "音声解析")

        # 4) AIブレイン: 編集構成台本 -------------------------------------
        JOBS.log(job_id, "AIブレインが編集構成台本・文章・画像プロンプトを生成中…", 40, "AI構成")
        plan = ai_brain.build_edit_plan(prompt, segments, master_dur, lang=lang)
        for note in plan.notes:
            JOBS.log(job_id, "  ▸ " + note, None, "AI構成")

        # 4.5) 字幕（Whisper文字起こし → 出力タイムラインへ写像 → .srt） -----
        main_subs = short_subs = None
        srt_out = {}
        transcript = []
        if make_subs:
            JOBS.log(job_id, "Whisperで文字起こし中…（初回はモデルDLあり・以降オフライン）", 44, "字幕")
            transcript = video_engine.transcribe_full(
                wav, model_size="small",
                progress=lambda m: JOBS.log(job_id, m, 46, "字幕"))
            if transcript:
                JOBS.log(job_id, f"{len(transcript)} 行の字幕を認識", 48, "字幕")
                main_subs = video_engine.remap_transcript(transcript, plan.main_cuts)
                short_subs = video_engine.remap_transcript(transcript, [plan.short_cut])
                sp = video_engine.write_srt(main_subs, str(out_dir / "main_edit.srt"))
                if sp:
                    srt_out["main"] = {"abs": sp, "url": _rel_url(sp), "name": Path(sp).name}
                if make_short:
                    ss = video_engine.write_srt(short_subs, str(out_dir / "short.srt"))
                    if ss:
                        srt_out["short"] = {"abs": ss, "url": _rel_url(ss), "name": Path(ss).name}
            else:
                JOBS.log(job_id, "発話が検出できず字幕はスキップしました", 48, "字幕")

        # 5) 本編レンダリング（字幕焼き込み + CRF圧縮） --------------------
        JOBS.log(job_id, "本編動画をレンダリング中…（重処理）", 52, "本編レンダリング")
        main_out = str(out_dir / "main_edit.mp4")
        main_res = video_engine.render_cuts(
            master_path, plan.main_cuts, main_out, crf=crf, subtitles=main_subs,
            progress=lambda m: JOBS.log(job_id, m, 60, "本編レンダリング"))
        JOBS.log(job_id, f"本編完了: {main_res['duration']:.1f}秒", 66, "本編レンダリング")

        # 6) ショートレンダリング ------------------------------------------
        short_res = None
        if make_short:
            JOBS.log(job_id, "ショート動画(縦型15秒級)をレンダリング中…", 72, "ショート")
            short_out = str(out_dir / "short.mp4")
            short_res = video_engine.render_short(
                master_path, plan.short_cut, short_out, vertical=True,
                crf=crf, subtitles=short_subs,
                progress=lambda m: JOBS.log(job_id, m, 78, "ショート"))
            JOBS.log(job_id, f"ショート完了: {short_res['duration']:.1f}秒", 80, "ショート")

        # 7) フレーム抽出 + 画像合成 ---------------------------------------
        images_out: List[Dict[str, str]] = []
        if make_images:
            JOBS.log(job_id, "サムネ候補フレームを抽出中…", 84, "画像生成")
            frames = video_engine.extract_frames(
                master_path, plan.thumbnail_timestamps, str(work_dir / "frames"))
            JOBS.log(job_id, f"{len(frames)} フレーム抽出。テロップを合成中…", 88, "画像生成")
            img_paths = image_engine.generate_post_images(
                frames, plan.image_prompts, str(out_dir / "images"))
            for p in img_paths:
                images_out.append({"abs": p, "url": _rel_url(p), "name": Path(p).name})
            JOBS.log(job_id, f"投稿画像 {len(images_out)} 枚を生成", 94, "画像生成")

        # 8) 結果まとめ ----------------------------------------------------
        def _mb(p):
            try:
                return round(os.path.getsize(p) / (1024 * 1024), 2)
            except OSError:
                return None

        result = {
            "edit_plan": plan.to_dict(),
            "main_video": {
                "abs": main_out, "url": _rel_url(main_out),
                "duration": main_res["duration"], "name": Path(main_out).name,
                "size_mb": _mb(main_out), "srt": srt_out.get("main"),
            },
            "short_video": ({
                "abs": short_res["path"], "url": _rel_url(short_res["path"]),
                "duration": short_res["duration"], "name": Path(short_res["path"]).name,
                "size_mb": _mb(short_res["path"]), "srt": srt_out.get("short"),
            } if short_res else None),
            "images": images_out,
            "social_text": plan.social_text,
            "transcript": transcript,
            "crf": crf,
        }

        JOBS.update(job_id, status="done", result=result)
        JOBS.log(job_id, "✅ すべての成果物を生成しました。", 100, "完了")

    except Exception as e:
        tb = traceback.format_exc()
        JOBS.update(job_id, status="error", error=str(e))
        JOBS.log(job_id, f"❌ エラー: {e}", None, "エラー")
        print(tb)


# ---------------------------------------------------------------------------
# 直接起動: python -m app.main / python app/main.py
# ---------------------------------------------------------------------------

def run():
    import uvicorn
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"\n  ◆ SovereignStudio v{__version__}  →  http://{host}:{port}\n")
    uvicorn.run("app.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    run()
