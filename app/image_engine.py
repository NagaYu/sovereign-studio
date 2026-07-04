"""
[Local Image Asset Generator] 投稿用画像のローカル生成
========================================================

Pillow (PIL) のみで、動画フレーム(サムネ候補)に
  - 目を引くテロップ（座布団＝塗りつぶし背景付きの文字）
  - 枠線・ビネット・アクセントバー
  - 透かしロゴ（SOVEREIGN STUDIO）
を合成し、SNS投稿用画像をローカルに出力する。

完全オフライン。外部フォントが無くてもPIL同梱フォントにフォールバックするが、
日本語テロップを綺麗に出すため、OSにある日本語フォントを自動探索する。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont, ImageFilter


# ---------------------------------------------------------------------------
# フォント探索（日本語対応を優先）
# ---------------------------------------------------------------------------

_FONT_CANDIDATES = [
    # macOS
    "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W8.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    # Windows
    "C:/Windows/Fonts/meiryob.ttc",
    "C:/Windows/Fonts/meiryo.ttc",
    "C:/Windows/Fonts/YuGothB.ttc",
    "C:/Windows/Fonts/msgothic.ttc",
    "C:/Windows/Fonts/arialbd.ttf",
    # Linux
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def _find_font_path() -> Optional[str]:
    env = os.environ.get("STUDIO_FONT")
    if env and os.path.exists(env):
        return env
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    path = _find_font_path()
    if path:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            pass
    # 最終フォールバック（英数字のみ綺麗）
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size=size)
    except Exception:
        return ImageFont.load_default()


# ---------------------------------------------------------------------------
# ユーティリティ
# ---------------------------------------------------------------------------

def _hex_to_rgb(h: str, default=(255, 51, 102)) -> Tuple[int, int, int]:
    h = (h or "").lstrip("#")
    if len(h) == 6:
        try:
            return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore
        except ValueError:
            return default
    return default


def _fit_cover(img: Image.Image, size: Tuple[int, int]) -> Image.Image:
    """指定サイズを覆うように中央クロップ（CSS object-fit: cover 相当）。"""
    tw, th = size
    w, h = img.size
    scale = max(tw / w, th / h)
    nw, nh = int(w * scale + 0.5), int(h * scale + 0.5)
    img = img.resize((nw, nh), Image.LANCZOS)
    x = (nw - tw) // 2
    y = (nh - th) // 2
    return img.crop((x, y, x + tw, y + th))


def _wrap_text(draw, text, font, max_width) -> List[str]:
    """日本語(文字単位)/英語(単語単位)を混在で折り返す。"""
    if not text:
        return []

    def width(s):
        bbox = draw.textbbox((0, 0), s, font=font)
        return bbox[2] - bbox[0]

    lines: List[str] = []
    # 空白で割れる言語は単語優先、割れない場合は文字送り
    if " " in text:
        words = text.split(" ")
        cur = ""
        for w in words:
            trial = (cur + " " + w).strip()
            if width(trial) <= max_width or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
    else:
        cur = ""
        for ch in text:
            if width(cur + ch) <= max_width or not cur:
                cur += ch
            else:
                lines.append(cur)
                cur = ch
        if cur:
            lines.append(cur)
    return lines


def _text_size(draw, text, font):
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


import re as _re
_EMOJI_RE = _re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF"
    "\U00002190-\U000021FF\U00002B00-\U00002BFF\U0000FE00-\U0000FE0F\U0000200D]+")


def _sanitize_telop(text: str) -> str:
    """画像へ焼き込むテキストから、フォント未収録の絵文字/記号(豆腐化)を除去。"""
    return _EMOJI_RE.sub("", text or "").strip()


# ---------------------------------------------------------------------------
# メイン: テロップ合成
# ---------------------------------------------------------------------------

def compose_thumbnail(frame_path: str, out_path: str, spec: Dict[str, str],
                      size: Tuple[int, int] = (1080, 1350)) -> str:
    """
    1枚の投稿画像を生成。
    spec: {telop, subtitle, style, accent}
      - telop:    主テロップ（座布団付き大文字）
      - subtitle: 補助テロップ（下部）
      - style:    bold-pop / cinematic / clean / minimal / soft
      - accent:   アクセントカラー(#RRGGBB)
    """
    W, H = size
    accent = _hex_to_rgb(spec.get("accent", "#FF3366"))
    style = spec.get("style", "bold-pop")

    base = Image.open(frame_path).convert("RGB")
    base = _fit_cover(base, size)

    # --- 雰囲気づくり（スタイル別の下地処理） ---
    base = _apply_style_grade(base, style)

    canvas = base.convert("RGBA")
    overlay = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # 上下グラデーション（文字可読性確保の定番）
    _draw_vertical_scrim(overlay, size, top_alpha=120, bottom_alpha=200)

    # アクセントバー（左端）
    if style in ("bold-pop", "clean", "cinematic"):
        draw.rectangle([0, 0, 14, H], fill=accent + (255,))

    # --- 主テロップ（座布団付き） ---
    telop = _sanitize_telop(spec.get("telop"))
    margin = int(W * 0.07)
    max_text_w = W - margin * 2

    font_size = int(H * 0.085)
    font = _load_font(font_size)
    lines = _wrap_text(draw, telop, font, max_text_w)
    # 行数が多すぎる場合はフォント縮小
    while len(lines) > 3 and font_size > int(H * 0.05):
        font_size = int(font_size * 0.9)
        font = _load_font(font_size)
        lines = _wrap_text(draw, telop, font, max_text_w)

    line_h = int(font_size * 1.18)
    block_h = line_h * len(lines)
    # 主テロップは下から1/3あたりに配置
    y = int(H * 0.62) if subtitle_present(spec) else int(H * 0.68)
    y = min(y, H - block_h - int(H * 0.12))

    pad_x, pad_y = int(font_size * 0.32), int(font_size * 0.18)
    for ln in lines:
        tw, th = _text_size(draw, ln, font)
        # 座布団（半透明黒 + 下にアクセント影）
        box = [margin - pad_x, y - pad_y, margin + tw + pad_x, y + line_h - pad_y]
        _rounded_rect(draw, box, radius=int(font_size * 0.18),
                      fill=(10, 12, 16, 210))
        # アクセントの細い下線
        draw.rectangle([box[0], box[3] - 6, box[2], box[3]], fill=accent + (255,))
        # 文字（白・軽い影）
        draw.text((margin + 2, y + 2), ln, font=font, fill=(0, 0, 0, 160))
        draw.text((margin, y), ln, font=font, fill=(255, 255, 255, 255))
        y += line_h

    # --- 補助テロップ（小さめ・アクセント座布団） ---
    sub = _sanitize_telop(spec.get("subtitle"))
    if sub:
        sfont = _load_font(int(H * 0.038))
        sw, sh = _text_size(draw, sub, sfont)
        sy = y + int(H * 0.015)
        sbox = [margin - int(sh * 0.3), sy - int(sh * 0.25),
                margin + sw + int(sh * 0.3), sy + sh + int(sh * 0.25)]
        _rounded_rect(draw, sbox, radius=int(sh * 0.35), fill=accent + (235,))
        draw.text((margin, sy), sub, font=sfont, fill=(255, 255, 255, 255))

    # --- 枠線 ---
    bw = 10
    draw.rectangle([bw // 2, bw // 2, W - bw // 2, H - bw // 2],
                   outline=(255, 255, 255, 40), width=bw)

    # --- 透かしロゴ ---
    _draw_watermark(draw, size, accent)

    out = Image.alpha_composite(canvas, overlay).convert("RGB")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out.save(out_path, quality=95)
    return out_path


def subtitle_present(spec: Dict[str, str]) -> bool:
    return bool((spec.get("subtitle") or "").strip())


# ---------------------------------------------------------------------------
# 描画ヘルパ
# ---------------------------------------------------------------------------

def _rounded_rect(draw, box, radius, fill):
    try:
        draw.rounded_rectangle(box, radius=radius, fill=fill)
    except Exception:
        draw.rectangle(box, fill=fill)


def _draw_vertical_scrim(overlay, size, top_alpha, bottom_alpha):
    W, H = size
    grad = Image.new("L", (1, H), 0)
    for yy in range(H):
        # 上部と下部を暗く、中央は明るく
        t = yy / H
        top = max(0.0, 1.0 - t / 0.35) * top_alpha
        bot = max(0.0, (t - 0.5) / 0.5) * bottom_alpha
        grad.putpixel((0, yy), int(min(255, top + bot)))
    grad = grad.resize((W, H))
    black = Image.new("RGBA", size, (0, 0, 0, 255))
    black.putalpha(grad)
    overlay.alpha_composite(black)


def _draw_watermark(draw, size, accent):
    W, H = size
    f = _load_font(int(H * 0.022))
    text = "◆ SOVEREIGN STUDIO"
    tw, th = _text_size(draw, text, f)
    x, yy = W - tw - int(W * 0.04), int(H * 0.035)
    draw.text((x, yy), text, font=f, fill=(255, 255, 255, 180))


def _apply_style_grade(img: Image.Image, style: str) -> Image.Image:
    from PIL import ImageEnhance
    if style == "cinematic":
        img = ImageEnhance.Color(img).enhance(0.85)
        img = ImageEnhance.Contrast(img).enhance(1.12)
        img = _tint(img, (255, 176, 0), 0.06)
    elif style == "minimal":
        img = ImageEnhance.Color(img).enhance(0.6)
        img = ImageEnhance.Brightness(img).enhance(1.02)
    elif style == "clean":
        img = ImageEnhance.Contrast(img).enhance(1.06)
        img = ImageEnhance.Sharpness(img).enhance(1.15)
    elif style == "soft":
        img = img.filter(ImageFilter.GaussianBlur(0.6))
        img = ImageEnhance.Color(img).enhance(1.1)
    else:  # bold-pop
        img = ImageEnhance.Color(img).enhance(1.25)
        img = ImageEnhance.Contrast(img).enhance(1.15)
    return img


def _tint(img: Image.Image, color, strength):
    layer = Image.new("RGB", img.size, color)
    return Image.blend(img, layer, strength)


# ---------------------------------------------------------------------------
# 公開API: 複数枚をまとめて生成
# ---------------------------------------------------------------------------

def generate_post_images(frame_paths: List[str], specs: List[Dict[str, str]],
                         out_dir: str) -> List[str]:
    """
    フレーム群 × テロップ仕様 → 投稿用画像群。
    フレーム数とspec数が食い違っても安全に巡回利用する。
    """
    os.makedirs(out_dir, exist_ok=True)
    if not frame_paths:
        return []
    outputs: List[str] = []
    for i, spec in enumerate(specs):
        frame = frame_paths[i % len(frame_paths)]
        out_path = os.path.join(out_dir, f"post_{i+1}.jpg")
        try:
            compose_thumbnail(frame, out_path, spec)
            outputs.append(out_path)
        except Exception as e:
            # 1枚失敗しても全体は止めない
            print(f"[image_engine] post_{i+1} 生成失敗: {e}")
    return outputs
