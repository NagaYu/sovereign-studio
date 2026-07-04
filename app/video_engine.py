"""
[Local Video/Audio Processing Unit] 完全ローカル動画編集エンジン
==================================================================

外部サーバー通信ゼロで、以下をローカル完結で実行する:
  - 複数動画の結合（マスタタイムライン化）
  - 指定タイムスタンプでのカット / トリミング（本編・ショート）
  - 音声トラックの自動抽出（wav）
  - 音声のセグメンテーション（発話タイムスタンプの推定）
  - 任意秒のフレーム抽出（サムネ候補 → image_engine が利用）

依存:
  - moviepy（1.x / 2.x 両対応のシムを内蔵）
  - imageio-ffmpeg（静的ffmpegバイナリを同梱 → システムへのffmpegインストール不要）
  - numpy（音声エネルギー解析）

音声認識（ASR）はモジュール化してある:
  デフォルトは「音声エネルギーによる発話区間検出（VAD的アプローチ・完全ローカル/モデルDL不要）」。
  `transcribe_segments()` の中で、後から openai-whisper / faster-whisper / SpeechRecognition を
  差し込めるよう分岐ポイントを用意している。
"""

from __future__ import annotations

import os
import io
import re
import sys
import wave
import math
import contextlib
from pathlib import Path
from typing import List, Optional, Callable

from .ai_brain import Segment


@contextlib.contextmanager
def _quiet():
    """moviepy 2.1.x がクリップ生成時に標準出力へ吐く ffmpeg infos を抑制する。"""
    saved = sys.stdout
    sys.stdout = io.StringIO()
    try:
        yield
    finally:
        sys.stdout = saved


def _open(VideoFileClip, path: str):
    with _quiet():
        return VideoFileClip(path)


# ---------------------------------------------------------------------------
# ffmpeg バイナリの確保（システム未インストールでも動くように）
# ---------------------------------------------------------------------------

def ensure_ffmpeg() -> Optional[str]:
    """imageio-ffmpeg 同梱のffmpegを moviepy に使わせる。パスを返す。"""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        os.environ.setdefault("IMAGEIO_FFMPEG_EXE", exe)
        os.environ.setdefault("FFMPEG_BINARY", exe)
        return exe
    except Exception:
        return None  # システムのffmpegにフォールバック


# ---------------------------------------------------------------------------
# moviepy インポートシム（1.x / 2.x 差異の吸収）
# ---------------------------------------------------------------------------

def _import_moviepy():
    ensure_ffmpeg()
    try:
        # moviepy 2.x
        from moviepy import VideoFileClip, concatenate_videoclips  # type: ignore
        return VideoFileClip, concatenate_videoclips
    except Exception:
        # moviepy 1.x
        from moviepy.editor import VideoFileClip, concatenate_videoclips  # type: ignore
        return VideoFileClip, concatenate_videoclips


def _subclip(clip, start: float, end: float):
    """subclip/subclipped の名称差を吸収。"""
    if hasattr(clip, "subclipped"):      # moviepy 2.x
        return clip.subclipped(start, end)
    return clip.subclip(start, end)      # moviepy 1.x


def _with_fps(clip, fps: float):
    if hasattr(clip, "with_fps"):
        return clip.with_fps(fps)
    if hasattr(clip, "set_fps"):
        return clip.set_fps(fps)
    return clip


def _import_text_tools():
    """TextClip / CompositeVideoClip を 1.x / 2.x 両対応で取得。"""
    try:
        from moviepy import TextClip, CompositeVideoClip  # 2.x
        return TextClip, CompositeVideoClip
    except Exception:
        from moviepy.editor import TextClip, CompositeVideoClip  # 1.x
        return TextClip, CompositeVideoClip


def _with_start(c, t):
    return c.with_start(t) if hasattr(c, "with_start") else c.set_start(t)


def _with_duration(c, d):
    return c.with_duration(d) if hasattr(c, "with_duration") else c.set_duration(d)


def _with_position(c, p):
    return c.with_position(p) if hasattr(c, "with_position") else c.set_position(p)


# ---------------------------------------------------------------------------
# プローブ
# ---------------------------------------------------------------------------

def probe_durations(paths: List[str]) -> List[dict]:
    """各動画の尺・解像度を取得（メディアプール表示用）。"""
    VideoFileClip, _ = _import_moviepy()
    info = []
    for p in paths:
        try:
            with contextlib.closing(_open(VideoFileClip, p)) as c:
                info.append({
                    "path": p,
                    "name": Path(p).name,
                    "duration": round(float(c.duration), 2),
                    "size": list(c.size),
                    "fps": round(float(getattr(c, "fps", 0) or 0), 2),
                    "has_audio": c.audio is not None,
                })
        except Exception as e:
            info.append({"path": p, "name": Path(p).name, "error": str(e)})
    return info


# ---------------------------------------------------------------------------
# 結合（マスタタイムライン生成）
# ---------------------------------------------------------------------------

def concatenate(paths: List[str], out_path: str,
                progress: Optional[Callable[[str], None]] = None,
                target_fps: int = 30) -> dict:
    """
    複数動画を1本のマスタへ結合。解像度がばらついても compose で安全に連結。
    戻り値に最終マスタの尺・解像度を含む。
    """
    if not paths:
        raise ValueError("結合対象の動画がありません。")
    VideoFileClip, concatenate_videoclips = _import_moviepy()

    clips = []
    try:
        for i, p in enumerate(paths):
            if progress:
                progress(f"クリップ読み込み {i+1}/{len(paths)}: {Path(p).name}")
            clips.append(_open(VideoFileClip, p))

        if len(clips) == 1:
            master = clips[0]
        else:
            master = concatenate_videoclips(clips, method="compose")

        if progress:
            progress("マスタタイムラインをエンコード中…")

        # マスタは中間ファイル。後段で再カット/再エンコードするため
        # 世代劣化を抑える狙いで高品質(crf=18)で書き出す。
        _write_video(master, out_path, target_fps, crf=18)
        result = {
            "path": out_path,
            "duration": round(float(master.duration), 3),
            "size": list(master.size),
        }
        return result
    finally:
        for c in clips:
            with contextlib.suppress(Exception):
                c.close()


def _write_video(clip, out_path: str, fps: int, crf: int = 23,
                 codec: str = "libx264", preset: str = "medium"):
    """
    CRF(固定品質)ベースで圧縮しつつ書き出す。
      crf: 小さいほど高画質・大容量（H.264の実用域は18〜28）。既定23=バランス。
      codec: "libx264"(高互換) / "libx265"(高圧縮)。
      -pix_fmt yuv420p で全プレイヤー/SNS互換を担保。
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fps_val = float(getattr(clip, "fps", 0) or 0) or fps
    ff_params = ["-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    if codec == "libx265":
        ff_params += ["-tag:v", "hvc1"]  # Apple系での再生互換
    kwargs = dict(
        codec=codec,
        audio_codec="aac",
        audio_bitrate="128k",
        fps=fps_val,
        preset=preset,
        threads=os.cpu_count() or 2,
        ffmpeg_params=ff_params,
    )
    # moviepy 2.x は logger=None で進捗バー抑制可能
    try:
        clip.write_videofile(out_path, logger=None, **kwargs)
    except TypeError:
        # 古いmoviepyは verbose 引数
        clip.write_videofile(out_path, verbose=False, **kwargs)


# ---------------------------------------------------------------------------
# 字幕の焼き込み（moviepy 2.x の Pillow ベース TextClip / ImageMagick不要）
# ---------------------------------------------------------------------------

def _burn_subtitles(clip, subs: Optional[List[dict]], font_ratio: float = 0.045):
    """
    出力タイムライン基準の字幕 subs=[{start,end,text}] をクリップに焼き込む。
    フォントが見つからない / subs が空なら元クリップをそのまま返す。
    """
    if not subs:
        return clip
    try:
        from .image_engine import _find_font_path
    except Exception:
        return clip
    font = _find_font_path()
    if not font:
        return clip

    TextClip, CompositeVideoClip = _import_text_tools()
    W, H = clip.size
    fs = max(18, int(H * font_ratio))
    stroke = max(1, fs // 9)
    text_clips = []
    for s in subs:
        txt = (s.get("text") or "").strip()
        if not txt:
            continue
        try:  # moviepy 2.x
            tc = TextClip(text=txt, font=font, font_size=fs, color="white",
                          stroke_color="black", stroke_width=stroke,
                          method="caption", size=(int(W * 0.9), None),
                          text_align="center")
        except TypeError:  # moviepy 1.x
            tc = TextClip(txt, font=font, fontsize=fs, color="white",
                          stroke_color="black", stroke_width=stroke,
                          method="caption", size=(int(W * 0.9), None))
        dur = max(0.3, float(s["end"]) - float(s["start"]))
        # キャプション下端が画面下から約8%上に来るよう、行数に応じて上端yを決定
        th = getattr(tc, "h", None) or (tc.size[1] if getattr(tc, "size", None) else fs)
        y = max(int(H * 0.05), int(H * 0.92) - int(th))
        tc = _with_position(
            _with_duration(_with_start(tc, float(s["start"])), dur),
            ("center", y))
        text_clips.append(tc)

    if not text_clips:
        return clip
    return CompositeVideoClip([clip] + text_clips)


# ---------------------------------------------------------------------------
# 音声抽出
# ---------------------------------------------------------------------------

def extract_audio_wav(video_path: str, out_wav: str,
                      sample_rate: int = 16000) -> Optional[str]:
    """マスタ動画から16kHzモノラルwavを抽出。音声トラックが無ければ None。"""
    VideoFileClip, _ = _import_moviepy()
    os.makedirs(os.path.dirname(out_wav), exist_ok=True)
    with contextlib.closing(_open(VideoFileClip, video_path)) as c:
        if c.audio is None:
            return None
        audio = c.audio
        try:
            audio.write_audiofile(out_wav, fps=sample_rate, nbytes=2,
                                  codec="pcm_s16le", ffmpeg_params=["-ac", "1"],
                                  logger=None)
        except TypeError:
            audio.write_audiofile(out_wav, fps=sample_rate, nbytes=2,
                                  codec="pcm_s16le", ffmpeg_params=["-ac", "1"],
                                  verbose=False)
    return out_wav if os.path.exists(out_wav) else None


# ---------------------------------------------------------------------------
# Whisper による実テキスト文字起こし（字幕用）
#   - faster-whisper をローカルCPU(int8)で実行。外部APIなし・継続課金なし。
#   - モデルは初回のみダウンロード（以降オフライン）。プロセス内でキャッシュ。
# ---------------------------------------------------------------------------

_WHISPER_CACHE = {}  # model_size -> WhisperModel


def _get_whisper(model_size: str):
    if model_size in _WHISPER_CACHE:
        return _WHISPER_CACHE[model_size]
    from faster_whisper import WhisperModel
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    _WHISPER_CACHE[model_size] = model
    return model


def transcribe_full(wav_path: Optional[str],
                    model_size: str = "small",
                    progress: Optional[Callable[[str], None]] = None) -> List[dict]:
    """
    マスタ音声を文字起こしし、[{start, end, text}, ...]（マスタ時間軸）を返す。
    失敗・無音時は空リスト（パイプラインは字幕なしで継続）。
    """
    if not wav_path or not os.path.exists(wav_path):
        return []
    model_size = os.environ.get("WHISPER_MODEL", model_size)
    try:
        if progress:
            progress(f"Whisper({model_size}) をロード中…（初回はモデルDLあり）")
        model = _get_whisper(model_size)
    except Exception as e:
        if progress:
            progress(f"Whisper をロードできませんでした（字幕スキップ）: {e}")
        return []

    out: List[dict] = []
    try:
        try:
            segs, _info = model.transcribe(wav_path, vad_filter=True)
        except Exception:
            # onnxruntime 等が無くVADで失敗する場合はVADなしで再試行
            segs, _info = model.transcribe(wav_path, vad_filter=False)
        for s in segs:
            txt = (s.text or "").strip()
            if txt:
                out.extend(_split_cues({"start": float(s.start),
                                        "end": float(s.end), "text": txt}))
    except Exception as e:
        if progress:
            progress(f"文字起こしに失敗（字幕スキップ）: {e}")
        return []
    return out


def _split_cues(seg: dict, max_chars: int = 42, max_dur: float = 5.0) -> List[dict]:
    """長すぎる字幕キューを、読みやすい長さ（文/語/文字単位）に分割し時間を按分する。"""
    text = seg["text"].strip()
    s0, e0 = float(seg["start"]), float(seg["end"])
    if len(text) <= max_chars and (e0 - s0) <= max_dur:
        return [{"start": round(s0, 3), "end": round(e0, 3), "text": text}]

    # まず文末記号で分割（日英対応）
    sentences = [p.strip() for p in re.split(r"(?<=[.!?。！？])\s*", text) if p.strip()]
    chunks: List[str] = []
    for p in sentences:
        while len(p) > max_chars:
            cut = p.rfind(" ", 0, max_chars)   # 英語は語境界、無ければ(日本語)文字境界
            if cut <= 0:
                cut = max_chars
            chunks.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            chunks.append(p)
    if not chunks:
        return [{"start": round(s0, 3), "end": round(e0, 3), "text": text}]

    total = sum(len(c) for c in chunks) or 1
    out: List[dict] = []
    t = s0
    for c in chunks:
        d = (e0 - s0) * len(c) / total
        out.append({"start": round(t, 3), "end": round(t + d, 3), "text": c})
        t += d
    return out


def remap_transcript(transcript: List[dict], cuts: List[dict]) -> List[dict]:
    """
    マスタ時間軸の transcript を、採用カット(cuts)で構成される
    「出力動画の時間軸」へ写像する（カットで削除された区間ぶん詰める）。
    """
    out: List[dict] = []
    offset = 0.0
    for c in cuts:
        cs, ce = float(c["start"]), float(c["end"])
        for seg in transcript:
            os_ = max(seg["start"], cs)
            oe = min(seg["end"], ce)
            if oe - os_ > 0.05:
                out.append({
                    "start": round(offset + (os_ - cs), 3),
                    "end": round(offset + (oe - cs), 3),
                    "text": seg["text"],
                })
        offset += (ce - cs)
    out.sort(key=lambda x: x["start"])
    return out


def write_srt(subs: List[dict], path: str) -> Optional[str]:
    """字幕リストを .srt ファイルへ書き出す。"""
    if not subs:
        return None

    def ts(t: float) -> str:
        t = max(0.0, t)
        h = int(t // 3600); m = int((t % 3600) // 60)
        s = int(t % 60); ms = int(round((t - int(t)) * 1000))
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    lines: List[str] = []
    for i, s in enumerate(subs, 1):
        lines += [str(i), f"{ts(s['start'])} --> {ts(s['end'])}", s["text"].strip(), ""]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


# ---------------------------------------------------------------------------
# 音声解析 → 発話セグメント（VAD的アプローチ・完全ローカル）
# ---------------------------------------------------------------------------

def _read_wav_mono(path: str):
    import numpy as np
    with contextlib.closing(wave.open(path, "rb")) as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    dtype = {1: np.int8, 2: np.int16, 4: np.int32}.get(sampwidth, np.int16)
    data = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    # 正規化
    peak = float(np.max(np.abs(data))) or 1.0
    data /= peak
    return data, framerate


def transcribe_segments(wav_path: Optional[str],
                        master_duration: float,
                        hop_s: float = 0.05,
                        min_seg_s: float = 1.2,
                        max_gap_s: float = 0.4) -> List[Segment]:
    """
    発話区間をタイムスタンプ付きで返す（編集構成の基礎データ）。

    既定実装: 音声エネルギー(RMS)エンベロープを使った無音/発話の区間分割。
              モデルDL不要・完全オフライン。
    拡張ポイント: ASR_ENGINE=whisper 等を環境変数で受け、ここで実テキスト化に差し替え可能。
    """
    engine = os.environ.get("ASR_ENGINE", "energy").lower()

    if wav_path and os.path.exists(wav_path):
        if engine in ("whisper", "faster-whisper"):
            segs = _try_whisper(wav_path, engine)
            if segs:
                return segs
        try:
            return _energy_segments(wav_path, hop_s, min_seg_s, max_gap_s)
        except Exception:
            pass

    # 音声が取れない/解析失敗時は、尺を等分した擬似セグメントでフォールバック
    return _fallback_segments(master_duration)


def _energy_segments(wav_path: str, hop_s: float,
                     min_seg_s: float, max_gap_s: float) -> List[Segment]:
    import numpy as np
    data, sr = _read_wav_mono(wav_path)
    if data.size == 0:
        return []

    hop = max(1, int(sr * hop_s))
    n = data.size // hop
    if n == 0:
        return []
    frames = data[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-9)

    # 動的しきい値: 中央値 + 余裕。発話の有無を判定
    med = float(np.median(rms))
    mad = float(np.median(np.abs(rms - med))) + 1e-6
    thresh = med + 0.6 * mad * 1.4826  # ロバストなしきい値
    thresh = max(thresh, float(np.percentile(rms, 55)))

    active = rms >= thresh

    segments: List[Segment] = []
    i = 0
    max_gap_frames = int(max_gap_s / hop_s)
    while i < n:
        if active[i]:
            j = i
            gap = 0
            last_active = i
            while j < n:
                if active[j]:
                    last_active = j
                    gap = 0
                else:
                    gap += 1
                    if gap > max_gap_frames:
                        break
                j += 1
            start = i * hop_s
            end = (last_active + 1) * hop_s
            energy = float(np.mean(rms[i:last_active + 1]))
            if end - start >= min_seg_s:
                segments.append(Segment(
                    start=round(start, 3),
                    end=round(end, 3),
                    energy=round(energy, 6),
                    text=_label(start, end),
                ))
            i = j + 1
        else:
            i += 1

    if not segments:
        # 全体が均一だった場合は固定長窓で分割
        total = n * hop_s
        win = max(min_seg_s, 4.0)
        t = 0.0
        while t < total:
            e = min(total, t + win)
            s_idx = int(t / hop_s)
            e_idx = min(n, int(e / hop_s))
            energy = float(np.mean(rms[s_idx:e_idx])) if e_idx > s_idx else med
            segments.append(Segment(round(t, 3), round(e, 3), round(energy, 6), _label(t, e)))
            t = e
    return segments


def _try_whisper(wav_path: str, engine: str) -> Optional[List[Segment]]:
    """拡張用フック。ローカルWhisperが入っていれば実テキスト化。失敗時 None。"""
    try:
        if engine == "faster-whisper":
            from faster_whisper import WhisperModel  # type: ignore
            model = WhisperModel(os.environ.get("WHISPER_MODEL", "base"),
                                 device="cpu", compute_type="int8")
            segs, _ = model.transcribe(wav_path)
            out = []
            for s in segs:
                out.append(Segment(round(s.start, 3), round(s.end, 3),
                                   energy=1.0, text=s.text.strip()))
            return out or None
        else:
            import whisper  # type: ignore
            model = whisper.load_model(os.environ.get("WHISPER_MODEL", "base"))
            res = model.transcribe(wav_path)
            out = []
            for s in res.get("segments", []):
                out.append(Segment(round(s["start"], 3), round(s["end"], 3),
                                   energy=1.0, text=s["text"].strip()))
            return out or None
    except Exception:
        return None


def _label(start: float, end: float) -> str:
    def mmss(t):
        return f"{int(t//60):02d}:{int(t%60):02d}"
    return f"[発話 {mmss(start)}–{mmss(end)}]"


def _fallback_segments(master_duration: float) -> List[Segment]:
    segs: List[Segment] = []
    if master_duration <= 0:
        return segs
    win = max(4.0, master_duration / 12.0)
    t = 0.0
    idx = 0
    while t < master_duration:
        e = min(master_duration, t + win)
        # 中央付近を山なりに高エネルギーと仮定（自然な構成に寄せる）
        center = master_duration / 2.0
        energy = 1.0 - abs(((t + e) / 2.0) - center) / (center + 1e-6)
        segs.append(Segment(round(t, 3), round(e, 3),
                            round(0.3 + 0.7 * max(0.0, energy), 6), _label(t, e)))
        t = e
        idx += 1
    return segs


# ---------------------------------------------------------------------------
# レンダリング（本編 / ショート）
# ---------------------------------------------------------------------------

def render_cuts(master_path: str, cuts: List[dict], out_path: str,
                progress: Optional[Callable[[str], None]] = None,
                target_fps: int = 30, crf: int = 23,
                subtitles: Optional[List[dict]] = None) -> dict:
    """マスタから複数区間を切り出して連結→（任意で字幕焼き込み）→圧縮書き出し（本編用）。"""
    VideoFileClip, concatenate_videoclips = _import_moviepy()
    with contextlib.closing(_open(VideoFileClip, master_path)) as master:
        dur = float(master.duration)
        pieces = []
        try:
            for c in cuts:
                s = max(0.0, float(c["start"]))
                e = min(dur, float(c["end"]))
                if e - s < 0.05:
                    continue
                pieces.append(_subclip(master, s, e))
            if not pieces:
                pieces = [_subclip(master, 0.0, dur)]
            if progress:
                progress(f"本編 {len(pieces)} カットを結合中…")
            final = pieces[0] if len(pieces) == 1 else concatenate_videoclips(
                pieces, method="compose")
            if subtitles:
                if progress:
                    progress("本編に字幕を焼き込み中…")
                final = _burn_subtitles(final, subtitles)
            _write_video(final, out_path, target_fps, crf=crf)
            return {"path": out_path, "duration": round(float(final.duration), 3)}
        finally:
            for p in pieces:
                with contextlib.suppress(Exception):
                    p.close()


def render_short(master_path: str, cut: dict, out_path: str,
                 vertical: bool = True,
                 progress: Optional[Callable[[str], None]] = None,
                 target_fps: int = 30, crf: int = 23,
                 subtitles: Optional[List[dict]] = None) -> dict:
    """マスタから1区間を切り出し、縦型(9:16)化→（任意で字幕）→圧縮書き出し（ショート用）。"""
    VideoFileClip, _ = _import_moviepy()
    with contextlib.closing(_open(VideoFileClip, master_path)) as master:
        dur = float(master.duration)
        s = max(0.0, float(cut["start"]))
        e = min(dur, float(cut["end"]))
        if e - s < 0.05:
            e = min(dur, s + 15.0)
        clip = _subclip(master, s, e)
        try:
            if vertical:
                clip = _to_vertical(clip)
            if subtitles:
                # 縦型は字幕をやや大きめに
                clip = _burn_subtitles(clip, subtitles, font_ratio=0.04)
            if progress:
                progress("ショート(縦型)を書き出し中…")
            _write_video(clip, out_path, target_fps, crf=crf)
            return {"path": out_path, "duration": round(float(clip.duration), 3)}
        finally:
            with contextlib.suppress(Exception):
                clip.close()


def _to_vertical(clip, target=(1080, 1920)):
    """中央クロップ + リサイズで9:16へ。moviepy 1.x/2.x両対応。"""
    tw, th = target
    w, h = clip.size
    target_ratio = tw / th
    cur_ratio = w / h

    # まず目標比率に合わせて中央クロップ
    if cur_ratio > target_ratio:
        new_w = int(h * target_ratio)
        x1 = (w - new_w) // 2
        clip = _crop(clip, x1=x1, y1=0, x2=x1 + new_w, y2=h)
    else:
        new_h = int(w / target_ratio)
        y1 = (h - new_h) // 2
        clip = _crop(clip, x1=0, y1=y1, x2=w, y2=y1 + new_h)

    return _resize(clip, target)


def _crop(clip, x1, y1, x2, y2):
    try:
        from moviepy.video.fx.Crop import Crop  # moviepy 2.x
        return clip.with_effects([Crop(x1=x1, y1=y1, x2=x2, y2=y2)])
    except Exception:
        try:
            from moviepy.video.fx.all import crop  # moviepy 1.x
            return crop(clip, x1=x1, y1=y1, x2=x2, y2=y2)
        except Exception:
            return clip


def _resize(clip, size):
    try:
        if hasattr(clip, "resized"):     # moviepy 2.x
            return clip.resized(new_size=size)
        if hasattr(clip, "resize"):      # moviepy 1.x
            return clip.resize(newsize=size)
    except Exception:
        pass
    return clip


# ---------------------------------------------------------------------------
# フレーム抽出（image_engine が利用）
# ---------------------------------------------------------------------------

def extract_frames(master_path: str, timestamps: List[float], out_dir: str,
                   prefix: str = "frame") -> List[str]:
    """指定秒のフレームをPNGで保存し、パスのリストを返す。"""
    from PIL import Image
    VideoFileClip, _ = _import_moviepy()
    os.makedirs(out_dir, exist_ok=True)
    out_paths: List[str] = []
    with contextlib.closing(_open(VideoFileClip, master_path)) as c:
        dur = float(c.duration)
        for i, t in enumerate(timestamps):
            tt = min(max(0.0, float(t)), max(0.0, dur - 0.05))
            frame = c.get_frame(tt)  # numpy (H, W, 3) uint8
            img = Image.fromarray(frame)
            p = os.path.join(out_dir, f"{prefix}_{i}.png")
            img.save(p)
            out_paths.append(p)
    return out_paths
