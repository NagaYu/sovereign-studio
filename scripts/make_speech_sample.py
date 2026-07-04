"""macOSの`say`で生成した英語ナレーション付きの検証動画を作る（Whisper字幕テスト用）。"""
import os, sys, subprocess, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.video_engine import ensure_ffmpeg
ensure_ffmpeg()
from moviepy import VideoClip, AudioFileClip

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace", "samples")
os.makedirs(OUT, exist_ok=True)

TEXT = "Welcome to Sovereign Studio. This is a fully local video editing engine. It runs entirely offline with zero cloud cost."
aiff = os.path.join(OUT, "speech.aiff")
wav  = os.path.join(OUT, "speech.wav")
subprocess.run(["say", "-o", aiff, TEXT], check=True)
ff = ensure_ffmpeg()
subprocess.run([ff, "-y", "-i", aiff, "-ar", "16000", "-ac", "1", wav],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

aclip = AudioFileClip(wav)
dur = aclip.duration

def frame(t):
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[:, :] = (20, 30, 60)
    x = int((t / dur) * 640) % 640
    img[:, max(0, x-40):x+40] = (200, 60, 90)
    return img

clip = VideoClip(frame, duration=dur).with_fps(24).with_audio(aclip)
path = os.path.join(OUT, "speech_clip.mp4")
clip.write_videofile(path, codec="libx264", audio_codec="aac", fps=24, logger=None)
clip.close(); aclip.close()
print("wrote", path, "dur=%.1fs" % dur)
