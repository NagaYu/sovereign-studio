"""エンジン3種を直接叩いてフルパイプラインを検証(HTTP抜き)。"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import video_engine as ve, ai_brain, image_engine as ie

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(ROOT, "workspace", "samples")
WORK = os.path.join(ROOT, "workspace", "test")
OUT = os.path.join(ROOT, "outputs", "test")
os.makedirs(WORK, exist_ok=True); os.makedirs(OUT, exist_ok=True)

files = [os.path.join(SAMPLES, "clip1.mp4"), os.path.join(SAMPLES, "clip2.mp4")]
prompt = "面白い動画で7〜10分にまとめて、ショート動画15秒、投稿用の画像2枚と文章を考えてくれ"

print("\n[1] probe"); print(json.dumps(ve.probe_durations(files), ensure_ascii=False, indent=1))

print("\n[2] concatenate")
master = ve.concatenate(files, os.path.join(WORK, "master.mp4"), progress=print)
print(master)

print("\n[3] extract audio")
wav = ve.extract_audio_wav(master["path"], os.path.join(WORK, "audio.wav"))
print("wav:", wav)

print("\n[4] segments")
segs = ve.transcribe_segments(wav, master["duration"])
for s in segs: print(f"  {s.start:6.2f}-{s.end:6.2f} e={s.energy:.4f} {s.text}")

print("\n[5] edit plan")
plan = ai_brain.build_edit_plan(prompt, segs, master["duration"])
print(json.dumps(plan.to_dict(), ensure_ascii=False, indent=1))

print("\n[6] render main")
main = ve.render_cuts(master["path"], plan.main_cuts, os.path.join(OUT, "main_edit.mp4"), progress=print)
print(main)

print("\n[7] render short")
short = ve.render_short(master["path"], plan.short_cut, os.path.join(OUT, "short.mp4"), progress=print)
print(short)

print("\n[8] frames + images")
frames = ve.extract_frames(master["path"], plan.thumbnail_timestamps, os.path.join(WORK, "frames"))
print("frames:", frames)
imgs = ie.generate_post_images(frames, plan.image_prompts, os.path.join(OUT, "images"))
print("images:", imgs)

print("\n=== ASSERTIONS ===")
assert os.path.exists(main["path"]) and os.path.getsize(main["path"]) > 0, "main missing"
assert os.path.exists(short["path"]) and os.path.getsize(short["path"]) > 0, "short missing"
assert len(imgs) == 2 and all(os.path.exists(p) for p in imgs), "images missing"
assert abs(short["duration"] - 15.0) < 2.0, f"short dur off: {short['duration']}"
assert plan.social_text["title"], "no title"
print("ALL OK ✅  main=%.1fs short=%.1fs images=%d" % (main["duration"], short["duration"], len(imgs)))
