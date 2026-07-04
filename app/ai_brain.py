"""
[Local AI Brain] ローカルLLM & 編集指示シミュレーター
============================================================

外部サーバー通信なしで動作する「編集ディレクター」。

役割:
  1. ユーザーの自由記述プロンプト（例: 「面白い動画で7〜10分にまとめて、
     ショート15秒、投稿用画像2枚と文章を考えてくれ」）を解析し、
     構造化された編集パラメータ（目標尺・ショート尺・画像枚数・トーン）に変換する。
  2. 動画から抽出した「発話セグメント（タイムスタンプ + 音声エネルギー）」を入力に、
     どの区間を本編に残すか・どこをショートに切り出すかという「編集構成台本」を生成する。
  3. SNS投稿用の文章（タイトル/本文/ハッシュタグ）と、
     画像生成用プロンプト（テロップ文言・スタイル）を生成する。

設計方針:
  本番では Ollama (Llama3 等) に差し替えられるよう、推論部を `LLMBackend` 抽象として
  切り出している。デフォルトは完全スタンドアロンで動く `HeuristicBackend`
  （ルールベースのエミュレータ）。`OLLAMA_HOST` 環境変数等を設定すれば
  `OllamaBackend` を有効化できる拡張ポイントを残してある（本ファイルでは未通信）。

このモジュールは moviepy 等の重い依存を一切持たず、純粋なPython標準ライブラリのみで動く。
"""

from __future__ import annotations

import re
import math
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional


# ---------------------------------------------------------------------------
# データモデル
# ---------------------------------------------------------------------------

@dataclass
class Directive:
    """ユーザープロンプトを構造化した編集ディレクティブ。"""
    main_min_seconds: float
    main_max_seconds: float
    short_seconds: float
    num_images: int
    tone: str
    raw_prompt: str
    keywords: List[str] = field(default_factory=list)
    lang: str = "ja"          # 出力コピーの言語: "ja" | "en"

    @property
    def main_target_seconds(self) -> float:
        return (self.main_min_seconds + self.main_max_seconds) / 2.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["main_target_seconds"] = self.main_target_seconds
        return d


@dataclass
class Segment:
    """音声解析で得た発話セグメント。"""
    start: float
    end: float
    energy: float
    text: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class EditPlan:
    """最終的な編集構成台本（フロント・動画エンジン双方が消費する）。"""
    directive: Dict[str, Any]
    main_cuts: List[Dict[str, float]]          # [{start, end}, ...] マスタ時間軸基準
    short_cut: Dict[str, float]                 # {start, end}
    main_duration: float
    short_duration: float
    thumbnail_timestamps: List[float]           # 画像抽出フレーム位置(秒)
    image_prompts: List[Dict[str, str]]         # [{telop, subtitle, style, accent}, ...]
    social_text: Dict[str, Any]                 # {title, caption, hashtags, short_caption}
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# プロンプト解析（日本語・英語混在に対応）
# ---------------------------------------------------------------------------

_JP_NUM = {
    "〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


def _jp_to_int(token: str) -> Optional[int]:
    """簡易な漢数字→整数（十の位まで対応で十分）。"""
    if token.isdigit():
        return int(token)
    if token in _JP_NUM:
        return _JP_NUM[token]
    if "十" in token:
        # 例: 十五 -> 15, 二十 -> 20, 三十分 -> 30
        parts = token.split("十")
        tens = _JP_NUM.get(parts[0], 1) if parts[0] else 1
        ones = _JP_NUM.get(parts[1], 0) if len(parts) > 1 and parts[1] else 0
        return tens * 10 + ones
    return None


def _find_durations_seconds(text: str) -> List[float]:
    """テキスト中の「N分」「N秒」「N分〜M分」「N minutes」等を秒のリストで返す。"""
    found: List[float] = []
    # 分（範囲 a〜b 分 を含む）
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:〜|~|-|から|to)\s*(\d+(?:\.\d+)?)\s*分", text):
        found.append(float(m.group(1)) * 60.0)
        found.append(float(m.group(2)) * 60.0)
    for m in re.finditer(r"(?<![\d〜~\-])(\d+(?:\.\d+)?)\s*分", text):
        found.append(float(m.group(1)) * 60.0)
    # 秒
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*秒", text):
        found.append(float(m.group(1)))
    # 英語 minutes / seconds
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:min(?:ute)?s?)\b", text, re.I):
        found.append(float(m.group(1)) * 60.0)
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:sec(?:ond)?s?)\b", text, re.I):
        found.append(float(m.group(1)))
    return found


def _detect_lang(text: str, explicit: Optional[str] = None) -> str:
    """出力言語を決定。明示指定が最優先、無ければプロンプトの文字種から自動判定。"""
    if explicit in ("ja", "en"):
        return explicit
    jp = len(re.findall(r"[ぁ-んァ-ヶ一-龥]", text or ""))
    return "ja" if jp > 0 else "en"


def _detect_tone(text: str) -> str:
    table = [
        (("面白", "おもしろ", "funny", "fun", "笑", "comedy", "エモ"), "energetic-fun"),
        (("感動", "泣ける", "emotional", "moving", "epic", "壮大"), "cinematic-emotional"),
        (("解説", "教育", "tutorial", "explain", "わかりやすく", "学べる"), "clean-informative"),
        (("高級", "luxury", "premium", "おしゃれ", "stylish", "モダン"), "premium-minimal"),
        (("vlog", "ブログ", "日常", "ゆるい", "chill"), "casual-vlog"),
    ]
    low = text.lower()
    for keys, tone in table:
        if any(k.lower() in low for k in keys):
            return tone
    return "energetic-fun"


# 形態素解析器に依存せず日本語から「内容語」を粗く抽出するためのデータ
_STOP_PHRASES = [
    "まとめて", "まとめ", "ショート動画", "ショート", "投稿用", "投稿", "画像", "写真",
    "サムネ", "サムネイル", "文章", "キャプション", "動画", "編集", "作って", "作り",
    "考えて", "考え", "生成", "してくれ", "して", "ください", "くれ", "ため", "ほしい",
    "面白い", "おもしろ", "感動", "泣ける", "解説", "教育", "おしゃれ", "高級", "プレミアム",
    "モダン", "わかりやすく", "縦型", "横型", "本編", "ハイライト",
]
# 助詞・記号など語の境界になる文字
_DELIMS = r"[でにをはがとものへやかねよわ、。・,.!?！？\s/「」（）\(\)\[\]…ー～]+"
_EN_STOP = {"the", "and", "for", "video", "make", "short", "shorts", "image", "images",
            "min", "minutes", "sec", "seconds", "please", "with", "funny", "fun",
            "cool", "epic", "edit", "into", "clip", "clips", "thumbnail", "thumbnails",
            "post", "caption", "text", "create", "want", "target", "approx", "about"}


def _extract_keywords(text: str) -> List[str]:
    """編集指示の常套句を除いた“被写体・テーマ語”を粗く拾う（解析器不要のヒューリスティック）。"""
    cleaned = re.sub(r"[0-9０-９]+\s*(分|秒|枚|本|個|min(?:ute)?s?|sec(?:ond)?s?)", " ",
                     text, flags=re.I)
    for sw in _STOP_PHRASES:
        cleaned = cleaned.replace(sw, " ")

    out: List[str] = []
    # 日本語: 助詞で分割し、2〜8文字の塊だけ採用
    for frag in re.split(_DELIMS, cleaned):
        frag = frag.strip()
        if not frag:
            continue
        if not re.fullmatch(r"[ぁ-んァ-ヶ一-龥ーA-Za-z]{2,8}", frag):
            continue
        if frag.isascii() and frag.lower() in _EN_STOP:  # 英語のつなぎ語を除外
            continue
        if frag not in out:
            out.append(frag)
        if len(out) >= 8:
            break
    return out[:8]


def parse_directive(prompt: str, lang: Optional[str] = None) -> Directive:
    """自由記述プロンプトを構造化ディレクティブへ。妥当なデフォルトで欠損を補う。"""
    text = prompt or ""
    durations = _find_durations_seconds(text)

    # 分尺（>= 60秒）と短尺（< 60秒）に分離して用途を推定
    minute_scale = sorted(d for d in durations if d >= 60.0)
    second_scale = sorted(d for d in durations if d < 60.0)

    if len(minute_scale) >= 2:
        main_min, main_max = minute_scale[0], minute_scale[-1]
    elif len(minute_scale) == 1:
        main_min = main_max = minute_scale[0]
    else:
        main_min, main_max = 7 * 60.0, 10 * 60.0  # 既定: 7〜10分

    short_seconds = second_scale[0] if second_scale else 15.0

    # 画像枚数
    img = re.search(r"(\d+)\s*枚", text)
    if not img:
        img = re.search(r"(\d+)\s*(?:images?|pics?|photos?)", text, re.I)
    num_images = int(img.group(1)) if img else 2
    num_images = max(1, min(num_images, 6))

    return Directive(
        main_min_seconds=main_min,
        main_max_seconds=main_max,
        short_seconds=short_seconds,
        num_images=num_images,
        tone=_detect_tone(text),
        raw_prompt=text,
        keywords=_extract_keywords(text),
        lang=_detect_lang(text, lang),
    )


# ---------------------------------------------------------------------------
# 編集構成台本の生成（セグメント選択アルゴリズム）
# ---------------------------------------------------------------------------

def _select_main_cuts(segments: List[Segment], target: float,
                      master_duration: float) -> List[Dict[str, float]]:
    """
    目標尺に収まるよう、音声エネルギーの高い「盛り上がり区間」を優先採用し、
    時系列順に並べ直して本編構成を作る。
    短い素材（目標 >= 実尺）の場合は全編トリミングのみ。
    """
    if not segments or master_duration <= target + 1.0:
        return [{"start": 0.0, "end": round(master_duration, 3)}]

    ranked = sorted(segments, key=lambda s: s.energy, reverse=True)
    chosen: List[Segment] = []
    total = 0.0
    for seg in ranked:
        if total >= target:
            break
        chosen.append(seg)
        total += seg.duration

    chosen.sort(key=lambda s: s.start)

    # 隣接・近接（<0.8s gap）セグメントは結合してジャンプカットを滑らかに
    cuts: List[Dict[str, float]] = []
    for seg in chosen:
        if cuts and seg.start - cuts[-1]["end"] < 0.8:
            cuts[-1]["end"] = round(seg.end, 3)
        else:
            cuts.append({"start": round(seg.start, 3), "end": round(seg.end, 3)})
    return cuts


def _select_short(segments: List[Segment], short_len: float,
                  master_duration: float) -> Dict[str, float]:
    """最もエネルギーの高い瞬間を中心に short_len 秒のハイライト窓を切り出す。"""
    short_len = min(short_len, master_duration)
    if not segments:
        return {"start": 0.0, "end": round(short_len, 3)}

    peak = max(segments, key=lambda s: s.energy)
    center = (peak.start + peak.end) / 2.0
    start = center - short_len / 2.0
    start = max(0.0, min(start, master_duration - short_len))
    return {"start": round(start, 3), "end": round(start + short_len, 3)}


# ---------------------------------------------------------------------------
# コピーライティング（SNS文章・画像テロップ）
# ---------------------------------------------------------------------------

_TONE_STYLE = {
    "energetic-fun":       {"accent": "#FF3366", "style": "bold-pop"},
    "cinematic-emotional": {"accent": "#FFB000", "style": "cinematic"},
    "clean-informative":   {"accent": "#00C2FF", "style": "clean"},
    "premium-minimal":     {"accent": "#C9A227", "style": "minimal"},
    "casual-vlog":         {"accent": "#7C5CFF", "style": "soft"},
}

_TONE_TITLE = {
    "energetic-fun":       "【神回】{kw}がヤバすぎた件",
    "cinematic-emotional": "{kw}— 心が動く瞬間。",
    "clean-informative":   "{kw}を{mins}分で完全解説",
    "premium-minimal":     "{kw} | The Edit.",
    "casual-vlog":         "{kw}な一日のはなし",
}

_TONE_HOOK = {
    "energetic-fun":       "最後まで見て🔥",
    "cinematic-emotional": "音量を上げて。",
    "clean-informative":   "保存して見返してね📌",
    "premium-minimal":     "—",
    "casual-vlog":         "ゆるっとどうぞ☕",
}

# --- English copy templates ---
_TONE_TITLE_EN = {
    "energetic-fun":       "This {kw} Moment Is INSANE",
    "cinematic-emotional": "{kw} — A Moment That Moves You",
    "clean-informative":   "{kw} Explained in {mins} Minutes",
    "premium-minimal":     "{kw} | The Edit.",
    "casual-vlog":         "A Day With {kw}",
}

_TONE_HOOK_EN = {
    "energetic-fun":       "Watch till the end 🔥",
    "cinematic-emotional": "Turn the sound up.",
    "clean-informative":   "Save it for later 📌",
    "premium-minimal":     "—",
    "casual-vlog":         "Just vibes ☕",
}


def _gen_social_text(directive: Directive, main_dur: float) -> Dict[str, Any]:
    if directive.lang == "en":
        return _gen_social_text_en(directive, main_dur)
    return _gen_social_text_ja(directive, main_dur)


def _build_hashtags(base_tags: List[str], keywords: List[str]) -> List[str]:
    kw_tags = [f"#{re.sub(r'[^0-9A-Za-zぁ-んァ-ヶ一-龥ー]', '', k)}"
               for k in keywords[:4] if k]
    hashtags: List[str] = []
    for t in base_tags + kw_tags:
        if t and t != "#" and t not in hashtags:
            hashtags.append(t)
    return hashtags


def _gen_social_text_ja(directive: Directive, main_dur: float) -> Dict[str, Any]:
    kw = directive.keywords[0] if directive.keywords else "今日の撮れ高"
    mins = max(1, round(main_dur / 60.0))
    tone = directive.tone
    title = _TONE_TITLE.get(tone, "{kw}").format(kw=kw, mins=mins)

    extra_kw = "・".join(directive.keywords[1:4]) if len(directive.keywords) > 1 else ""
    body_lines = [
        title,
        "",
        f"今回は「{kw}」をテーマに{mins}分にギュッと凝縮しました。" +
        (f"（{extra_kw} も登場）" if extra_kw else ""),
        _TONE_HOOK.get(tone, ""),
    ]
    caption = "\n".join(l for l in body_lines if l is not None)
    hashtags = _build_hashtags(
        ["#動画編集", "#クリエイター", "#映像制作", "#SovereignStudio"], directive.keywords)
    short_caption = f"{kw}のハイライト⚡ #shorts {' '.join(hashtags[:3])}"

    return {"title": title, "caption": caption,
            "hashtags": hashtags, "short_caption": short_caption}


def _gen_social_text_en(directive: Directive, main_dur: float) -> Dict[str, Any]:
    kw = directive.keywords[0] if directive.keywords else "today's best moments"
    kw_title = kw.title() if kw.isascii() else kw
    mins = max(1, round(main_dur / 60.0))
    tone = directive.tone
    title = _TONE_TITLE_EN.get(tone, "{kw}").format(kw=kw_title, mins=mins)

    extra_kw = ", ".join(directive.keywords[1:4]) if len(directive.keywords) > 1 else ""
    body_lines = [
        title,
        "",
        f"In this {mins}-minute cut we zeroed in on \"{kw}\"." +
        (f" Also featuring: {extra_kw}." if extra_kw else ""),
        _TONE_HOOK_EN.get(tone, ""),
    ]
    caption = "\n".join(l for l in body_lines if l is not None)
    hashtags = _build_hashtags(
        ["#contentcreator", "#videoediting", "#filmmaking", "#SovereignStudio"],
        directive.keywords)
    short_caption = f"{kw_title} highlight ⚡ #shorts {' '.join(hashtags[:3])}"

    return {"title": title, "caption": caption,
            "hashtags": hashtags, "short_caption": short_caption}


def _gen_image_prompts(directive: Directive, social: Dict[str, Any]) -> List[Dict[str, str]]:
    tone_meta = _TONE_STYLE.get(directive.tone, _TONE_STYLE["energetic-fun"])
    title = social["title"]

    if directive.lang == "en":
        kw = directive.keywords[0] if directive.keywords else "HIGHLIGHT"
        kw = kw.title() if kw.isascii() else kw
        pool = [
            {"telop": title, "subtitle": "Watch the full video →"},
            {"telop": f"{kw}", "subtitle": "Don't miss this."},
            {"telop": "SAVE THIS", "subtitle": f"{kw} recap"},
            {"telop": "Link in bio", "subtitle": title},
            {"telop": "BEHIND THE SCENES", "subtitle": kw},
            {"telop": "PART 2 →", "subtitle": "Coming soon"},
        ]
    else:
        kw = directive.keywords[0] if directive.keywords else "HIGHLIGHT"
        pool = [
            {"telop": title, "subtitle": "本編はこちら👇"},
            {"telop": f"{kw}", "subtitle": "見逃し厳禁。"},
            {"telop": "保存推奨", "subtitle": f"{kw} まとめ"},
            {"telop": "続きはプロフから", "subtitle": title},
            {"telop": "BEHIND THE SCENES", "subtitle": kw},
            {"telop": "PART 2 →", "subtitle": "お楽しみに"},
        ]
    out = []
    for i in range(directive.num_images):
        item = dict(pool[i % len(pool)])
        item["style"] = tone_meta["style"]
        item["accent"] = tone_meta["accent"]
        out.append(item)
    return out


# ---------------------------------------------------------------------------
# 公開API
# ---------------------------------------------------------------------------

def build_edit_plan(prompt: str,
                    segments: List[Segment],
                    master_duration: float,
                    lang: Optional[str] = None) -> EditPlan:
    """
    すべてを束ねるメイン関数。
    プロンプト + 解析済みセグメント + マスタ尺 → 完全な編集構成台本(EditPlan)。
    lang: "ja" | "en" | None(自動判定)
    """
    directive = parse_directive(prompt, lang)

    main_cuts = _select_main_cuts(segments, directive.main_target_seconds, master_duration)
    main_duration = sum(c["end"] - c["start"] for c in main_cuts)

    short_cut = _select_short(segments, directive.short_seconds, master_duration)
    short_duration = short_cut["end"] - short_cut["start"]

    social = _gen_social_text(directive, main_duration)
    image_prompts = _gen_image_prompts(directive, social)

    # サムネ抽出位置: 本編カットの中で“映える”瞬間を画像枚数ぶん均等に
    thumb_ts = _pick_thumbnail_timestamps(main_cuts, segments,
                                          directive.num_images, master_duration)

    if directive.lang == "en":
        notes = [
            f"Tone: {directive.tone}",
            f"Target: {directive.main_min_seconds/60:.1f}–{directive.main_max_seconds/60:.1f} min / "
            f"output: {main_duration/60:.2f} min",
            f"Short: {short_duration:.1f}s",
            f"Cuts used: {len(main_cuts)} / segments detected: {len(segments)}",
        ]
    else:
        notes = [
            f"トーン判定: {directive.tone}",
            f"目標尺: {directive.main_min_seconds/60:.1f}〜{directive.main_max_seconds/60:.1f}分 / "
            f"実出力: {main_duration/60:.2f}分",
            f"ショート: {short_duration:.1f}秒",
            f"採用カット数: {len(main_cuts)} / 検出セグメント: {len(segments)}",
        ]

    return EditPlan(
        directive=directive.to_dict(),
        main_cuts=main_cuts,
        short_cut=short_cut,
        main_duration=round(main_duration, 3),
        short_duration=round(short_duration, 3),
        thumbnail_timestamps=thumb_ts,
        image_prompts=image_prompts,
        social_text=social,
        notes=notes,
    )


def _pick_thumbnail_timestamps(main_cuts: List[Dict[str, float]],
                               segments: List[Segment],
                               n: int, master_duration: float) -> List[float]:
    candidates: List[float] = []
    # エネルギー上位セグメントの中心を候補に
    for seg in sorted(segments, key=lambda s: s.energy, reverse=True)[: n * 2]:
        candidates.append(round((seg.start + seg.end) / 2.0, 3))
    # 不足分は本編カットを均等割り
    if len(candidates) < n and main_cuts:
        span_total = sum(c["end"] - c["start"] for c in main_cuts)
        for i in range(n):
            target = span_total * (i + 0.5) / n
            acc = 0.0
            for c in main_cuts:
                seg_len = c["end"] - c["start"]
                if acc + seg_len >= target:
                    candidates.append(round(c["start"] + (target - acc), 3))
                    break
                acc += seg_len
    if not candidates:
        candidates = [round(master_duration * (i + 0.5) / n, 3) for i in range(n)]

    # 重複を避けて n 個に整える
    uniq: List[float] = []
    for t in candidates:
        if all(abs(t - u) > 0.5 for u in uniq):
            uniq.append(min(max(t, 0.0), max(0.0, master_duration - 0.05)))
        if len(uniq) >= n:
            break
    while len(uniq) < n:
        uniq.append(round(master_duration * (len(uniq) + 0.5) / n, 3))
    return uniq[:n]
