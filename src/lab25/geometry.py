"""Hình học box & thống kê. Hệ chuẩn duy nhất: [xmin, ymin, xmax, ymax] trong 0–1000."""
from __future__ import annotations

import math

from .constants import ABSTAIN_REASONS, BOX_AREA_MAX, BOX_AREA_MIN, DECISIONS


def _is_finite_num(v) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def iou(box_a, box_b) -> float:
    """IoU của 2 box [xmin, ymin, xmax, ymax] (cùng hệ toạ độ).

    - Trả 0.0 nếu một trong hai box là None / rỗng / suy biến (diện tích 0).
    - Kết quả nằm trong [0, 1].
    """
    if (not isinstance(box_a, (list, tuple)) or len(box_a) != 4
            or not isinstance(box_b, (list, tuple)) or len(box_b) != 4):
        return 0.0
    if not all(_is_finite_num(v) for v in box_a) or not all(_is_finite_num(v) for v in box_b):
        return 0.0
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        return 0.0
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    if union <= 0.0:
        return 0.0
    return min(1.0, max(0.0, inter / union))


def box_area_ratio(box) -> float:
    """Tỉ lệ diện tích box (0–1000) so với toàn ảnh."""
    x1, y1, x2, y2 = map(float, box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / 1_000_000.0


def box_errors(box) -> list[str]:
    """Danh sách lỗi của một box chuẩn 0–1000 (rỗng = hợp lệ).

    Quy tắc (theo đề, Bước 5 – quy tắc 2):
      * đúng 4 số (int/float, không phải bool, không NaN)
      * 0 <= xmin < xmax <= 1000 và 0 <= ymin < ymax <= 1000
      * BOX_AREA_MIN < area_ratio < BOX_AREA_MAX
    """
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return ["box must be a list/tuple of 4 numbers"]
    if not all(_is_finite_num(v) for v in box):
        return ["box elements must be finite numbers (not bool/NaN)"]
    xmin, ymin, xmax, ymax = map(float, box)
    errors = []
    if not (0.0 <= xmin <= 1000.0 and 0.0 <= ymin <= 1000.0 and 0.0 <= xmax <= 1000.0 and 0.0 <= ymax <= 1000.0):
        errors.append("coordinates must be within [0, 1000]")
    if not (xmin < xmax and ymin < ymax):
        errors.append("require xmin < xmax and ymin < ymax")
    area = box_area_ratio(box)
    if not (BOX_AREA_MIN < area < BOX_AREA_MAX):
        errors.append(f"area_ratio {area:.6f} must satisfy {BOX_AREA_MIN} < area < {BOX_AREA_MAX}")
    return errors


def prediction_errors(pred: dict) -> list[str]:
    """Kiểm tra schema + nhất quán abstain/box của 1 dòng prediction (rỗng = hợp lệ).

    Quy tắc 1: abstain == True  -> decision == "ABSTAIN", abstain_reason ∈ ABSTAIN_REASONS,
                                   box_norm1000 là None hoặc [].
    Quy tắc 2: abstain == False -> decision ∈ {APPROVE, REJECT}, abstain_reason là None,
                                   box_norm1000 hợp lệ theo box_errors().
    Cũng yêu cầu: image_id (str), category (str), latency_ms > 0, model_name (str).
    """
    if not isinstance(pred, dict):
        return ["prediction must be a dict"]
    errors = []
    for k in ("image_id", "category", "model_name"):
        if not isinstance(pred.get(k), str) or not pred[k].strip():
            errors.append(f"{k} must be a non-empty string")
    lat = pred.get("latency_ms")
    if not _is_finite_num(lat) or float(lat) <= 0.0:
        errors.append("latency_ms must be > 0")
    abstain = pred.get("abstain")
    if not isinstance(abstain, bool):
        errors.append("abstain must be bool")
    elif abstain is True:
        if pred.get("decision") != "ABSTAIN":
            errors.append("abstain=True requires decision == 'ABSTAIN'")
        if pred.get("abstain_reason") not in ABSTAIN_REASONS:
            errors.append(f"abstain=True requires abstain_reason in {ABSTAIN_REASONS}")
        box = pred.get("box_norm1000")
        if box is not None and box != []:
            errors.append("abstain=True requires box_norm1000 to be None or []")
    else:
        if pred.get("decision") not in ("APPROVE", "REJECT"):
            errors.append("abstain=False requires decision in ('APPROVE', 'REJECT')")
        if pred.get("abstain_reason") is not None:
            errors.append("abstain=False requires abstain_reason to be None")
        errors.extend(box_errors(pred.get("box_norm1000")))
    return errors


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson score cho tỉ lệ k/n. n == 0 -> (0.0, 1.0)."""
    if n == 0:
        return (0.0, 1.0)
    if n < 0 or k < 0 or k > n:
        raise ValueError("Require 0 <= k <= n")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))
