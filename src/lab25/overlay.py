"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = map(float, box)
    return [
        max(0, min(img_w, int(round(x1 * img_w / 1000.0)))),
        max(0, min(img_h, int(round(y1 * img_h / 1000.0)))),
        max(0, min(img_w, int(round(x2 * img_w / 1000.0)))),
        max(0, min(img_h, int(round(y2 * img_h / 1000.0)))),
    ]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)
    lw = max(3, int(round(max(w, h) * 0.004)))
    font_size = max(14, int(round(max(w, h) * 0.018)))
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        font = ImageFont.load_default()

    def _draw_box(box, color, label, offset_x: int = 0):
        if not box or len(box) != 4:
            return
        px1, py1, px2, py2 = norm1000_to_pixels(box, w, h)
        rx1 = max(0, min(w - 1, px1))
        ry1 = max(0, min(h - 1, py1))
        rx2 = max(rx1 + 1, min(w - 1, px2))
        ry2 = max(ry1 + 1, min(h - 1, py2))
        draw.rectangle([rx1, ry1, rx2, ry2], outline=color, width=lw)
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = max(3, lw // 2)
        lx = min(max(0, rx1 + offset_x), max(0, w - tw - 2 * pad - 1))
        ly = ry1 - th - 2 * pad if ry1 >= th + 2 * pad + 2 else min(ry1 + lw, max(0, h - th - 2 * pad - 1))
        draw.rectangle([lx, ly, lx + tw + 2 * pad, ly + th + 2 * pad], fill=color)
        draw.text((lx + pad, ly + pad - tb[1]), label, fill=(255, 255, 255), font=font)

    _draw_box(gold_box, GOLD_COLOR, "GOLD")
    pred_offset = 0
    if gold_box and pred_box:
        gx1, gy1 = norm1000_to_pixels(gold_box, w, h)[:2]
        px1, py1 = norm1000_to_pixels(pred_box, w, h)[:2]
        if abs(gx1 - px1) < font_size * 4 and abs(gy1 - py1) < font_size * 2:
            pred_offset = font_size * 4
    _draw_box(pred_box, PRED_COLOR, "PRED", offset_x=pred_offset)

    if caption:
        tb = draw.textbbox((0, 0), caption, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = max(4, lw)
        draw.rectangle([0, 0, min(w - 1, tw + 2 * pad), min(h - 1, th + 2 * pad)], fill=(0, 0, 0))
        draw.text((pad, pad - tb[1]), caption, fill=(255, 255, 255), font=font)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="PNG")
    return out_path
