"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = map(float, box)
    px1 = max(0, min(img_w, int(round(x1 * img_w / 1000.0))))
    py1 = max(0, min(img_h, int(round(y1 * img_h / 1000.0))))
    px2 = max(0, min(img_w, int(round(x2 * img_w / 1000.0))))
    py2 = max(0, min(img_h, int(round(y2 * img_h / 1000.0))))
    return [min(px1, px2), min(py1, py2), max(px1, px2), max(py1, py2)]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as raw_im:
        im = ImageOps.exif_transpose(raw_im).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)
    lw = max(3, min(w, h) // 150)
    font = ImageFont.load_default(size=max(12, min(w, h) // 28))

    for box, color, label in ((gold_box, GOLD_COLOR, "GOLD"), (pred_box, PRED_COLOR, "PRED")):
        if not box:
            continue
        x1, y1, x2, y2 = norm1000_to_pixels(box, w, h)
        rx2, ry2 = min(w - 1, x2), min(h - 1, y2)
        rx1, ry1 = min(x1, rx2), min(y1, ry2)
        draw.rectangle([rx1, ry1, rx2, ry2], outline=color, width=lw)

        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = 3
        tx = rx1
        ty = max(0, ry1 - th - 2 * pad) if label == "GOLD" else min(max(0, h - th - 2 * pad), ry1 + lw)
        if tx + tw + 2 * pad > w:
            tx = max(0, w - tw - 2 * pad)
        draw.rectangle([tx, ty, tx + tw + 2 * pad, ty + th + 2 * pad], fill=color)
        draw.text((tx + pad - tb[0], ty + pad - tb[1]), label, fill=(255, 255, 255), font=font)

    if caption:
        cb = draw.textbbox((0, 0), caption, font=font)
        cw, ch = cb[2] - cb[0], cb[3] - cb[1]
        pad = 4
        draw.rectangle([0, 0, min(w, cw + 2 * pad), min(h, ch + 2 * pad)], fill=(0, 0, 0))
        draw.text((pad - cb[0], pad - cb[1]), caption, fill=(255, 255, 255), font=font)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_p, format="PNG")
    return out_p
