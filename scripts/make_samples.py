"""テスト用の合成動画(音声付き)を生成する。実素材がなくても全パイプラインを検証可能。"""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.video_engine import ensure_ffmpeg
ensure_ffmpeg()
from moviepy import VideoClip, AudioArrayClip

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace", "samples")
os.makedirs(OUT, exist_ok=True)

def make(path, dur, color, freq_pattern, size=(640, 360), fps=24, sr=16000):
    w, h = size
    def frame(t):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :] = color
        # 動く帯（時刻で位置が変わる→フレーム抽出の差が出る）
        x = int((t / dur) * w) % w
        img[:, max(0, x-30):x+30] = (255, 255, 255)
        # 明るさを時間変調
        b = 0.5 + 0.5 * math.sin(t * 2)
        return (img * b).astype(np.uint8)
    clip = VideoClip(frame, duration=dur).with_fps(fps)

    # 音声: pattern[(start,end,amp)] の区間だけ音を鳴らす→VADが区間検出できる
    n = int(dur * sr)
    audio = np.zeros((n, 2), dtype=np.float32)
    tt = np.arange(n) / sr
    for (s, e, amp, f) in freq_pattern:
        mask = (tt >= s) & (tt < e)
        tone = amp * np.sin(2 * np.pi * f * tt) * (0.5 + 0.5*np.sin(2*np.pi*4*tt))
        audio[mask, 0] += tone[mask]
        audio[mask, 1] += tone[mask]
    aclip = AudioArrayClip(audio, fps=sr)
    clip = clip.with_audio(aclip)
    clip.write_videofile(path, codec="libx264", audio_codec="aac", fps=fps, logger=None)
    clip.close()
    print("wrote", path)

# クリップ1: 静か→盛り上がり
make(os.path.join(OUT, "clip1.mp4"), 8,
     (30, 40, 90),
     [(1, 2.5, 0.2, 220), (4, 7, 0.8, 440)])
# クリップ2: 盛り上がり→静か
make(os.path.join(OUT, "clip2.mp4"), 7,
     (90, 30, 50),
     [(0.5, 3.5, 0.9, 330), (5, 6, 0.3, 550)])

print("SAMPLES_DIR=" + OUT)
