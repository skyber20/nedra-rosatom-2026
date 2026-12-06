"""Verify two easily confused pairs against complete printed marks in the native layer."""

from functools import lru_cache
from math import ceil, floor

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from .interval_crops import contact_y
from .legend_reference import DEFAULT_CATALOG, read_catalog


BASALTS = ("P1_01", "P1_02")
SANDS = ("P1_09", "P1_10")


def _dot_field(points, other_marks):
    """Estimate the horizontal repeat from separate, similarly sized dots on one flank."""
    if len(points) < 6:
        return None
    points = np.asarray(points)
    sizes, counts = np.unique(points[:, 2], return_counts=True)
    near_size = (sizes[None, :] >= .72 * sizes[:, None]) & (sizes[None, :] <= 1.28 * sizes[:, None])
    dominant_area = sizes[np.argmax(near_size @ counts)]
    dots = points[(points[:, 2] >= .72 * dominant_area) & (points[:, 2] <= 1.28 * dominant_area)]
    if len(dots) < 6:
        return None
    xy = dots[:, :2]
    neighbors = cKDTree(xy).query(xy, k=min(18, len(xy)))[1]
    dx, dy = np.abs(xy[neighbors] - xy[:, None]).transpose(2, 0, 1)
    same_row = (dy <= np.maximum(1.5, .20 * dx)) & (dx >= 8) & (dx <= 110)
    nearest = np.where(same_row, dx, np.inf).min(axis=1)
    finite = nearest[np.isfinite(nearest)]
    if len(finite) < 6:
        return None
    pitch = float(np.median(finite))
    consistent = np.abs(nearest - pitch) <= max(1.75, .10 * pitch)
    if consistent.sum() < max(6, .7 * len(dots)):
        return None
    return {"count": int(consistent.sum()), "pitch": pitch,
            "area": float(np.median(dots[consistent, 2])), "other_marks": other_marks}


def _corner(comp, ink, margin, x, y, w, h, area):
    # Both basalt symbols have a top bar and a left downstroke. The pore, if present,
    # is a separate closed loop below the right end of the bar.
    if not (8 <= w <= 75 and 13 <= h <= 110 and .49 <= w / h <= .89 and .032 < area / (w*h) < .36):
        return None
    bar, stem = max(2, round(h*.15)), max(2, round(w*.2))
    if (comp[:bar].any(0).mean() < .90 or comp[:, :stem].any(1).mean() < .90
            or comp[bar:, stem:].sum() > .065 * area):
        return None
    x0, x1 = x + round(.48*w), x + ceil(1.11*w)
    y0, y1 = y + round(.55*h), y + ceil(1.04*h)
    if x1 > ink.shape[1] or y1 > ink.shape[0] or not margin[y0:y1, x0:x1].all():
        return None
    roi = ink[y0:y1, x0:x1]
    if not roi.any():
        return "empty"
    contours, hierarchy = cv2.findContours(roi, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for i, contour in enumerate(contours):
        if hierarchy[0, i, 2] < 0:
            continue
        u, v, width, height = cv2.boundingRect(contour)
        if (.17*w <= width <= .62*w and .13*h <= height <= .45*h and .68 < width/height < 1.46
                and .66 <= (x0 + u + width/2 - x)/w <= 1.03 and .70 <= (y0 + v + height/2 - y)/h <= 1.01):
            return "pore"
    return "obscured"


def _marks(rgb, inside, shaft):
    chroma = np.ptp(rgb, axis=2)
    ink = ((rgb.max(2) <= 170) & (chroma < 56) & inside).astype("uint8")
    margin = cv2.erode((inside & (chroma < 72)).astype("uint8"), np.ones((3, 3), np.uint8),
                       borderType=cv2.BORDER_CONSTANT, borderValue=0)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(ink, connectivity=8)
    corners, dots, other = [], [[], []], [0, 0]
    for i, ((x, y, w, h, area), (cx, cy)) in enumerate(zip(stats[1:].tolist(), centers[1:].tolist()), 1):
        if area < 2 or w > 115 or h > 125:
            continue
        comp = labels[y:y+h, x:x+w] == i
        if not margin[y:y+h, x:x+w][comp].all():
            continue
        side = int(cx >= shaft)
        if 2 <= max(w, h) <= 15 and .58 <= w/h <= 1.68 and area >= .5*w*h:
            dots[side].append((cx, cy, area))
        elif max(w, h) >= 7:
            other[side] += 1
        kind = _corner(comp, ink, margin, x, y, w, h, area)
        if kind is not None:
            corners.append((w, h, side, kind))
    return corners, [_dot_field(flank, count) for flank, count in zip(dots, other)]


def interval_marks(image, part, well, interval, tracks):
    """Follow both contacts to each side, stopping at a trace gap or the next well's midpoint."""
    from experiments.well_contacts.extract import axis_x

    a, b, c, d = part["source_bbox_px"]
    ox, oy = part["image_origin_px"]
    (xt, yt), (xb, yb) = (interval[k]["source_px"] for k in ("top", "bottom"))
    if yb - yt < 6:
        return None
    left = max(a, ceil(min(xt, xb) - 320))
    right = min(c, floor(max(xt, xb) + 321))
    for key, axis in part.get("sampling_axes", ()):
        if key == well["id"]:
            continue
        neighbors = [a + float(axis_x(axis, y-b)) for y in (yt, (yt+yb)/2, yb)]
        if max(neighbors) < min(xt, xb):
            left = max(left, ceil((max(neighbors) + max(xt, xb))/2))
        elif min(neighbors) > max(xt, xb):
            right = min(right, floor((min(neighbors) + min(xt, xb))/2))
        else:
            return None
    if right-left < 22:
        return None
    xs = np.arange(left, right)
    span = np.ones(len(xs), dtype=bool)
    for key in ("top", "bottom"):
        point = interval[key]
        if "slope" in point:
            continue
        index = point.get("track")
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(tracks) or len(tracks[index]) < 2:
            return None
        track = tracks[index]
        span &= (xs >= a + track[0, 0] - 1) & (xs <= a + track[-1, 0] + 1)
    roof, upper = contact_y(interval["top"], xs, tracks, (a, b))
    base, lower = contact_y(interval["bottom"], xs, tracks, (a, b))
    supported = span & upper & lower & (base-roof > 5)
    x0, x1 = sorted((round(xt)-left, round(xb)-left))
    if x0 < 0 or x1 >= len(xs) or not supported[x0:x1+1].all():
        return None
    gaps = np.flatnonzero(~supported)
    if (gaps < x0).any():
        supported[:gaps[gaps < x0][-1]+1] = False
    if (gaps > x1).any():
        supported[gaps[gaps > x1][0]:] = False
    mid = (yt+yb)/2
    top = max(b, floor(roof[supported].min()), floor(mid-260))
    bottom = min(d, ceil(base[supported].max()), ceil(mid+260))
    if bottom-top < 6:
        return None
    ys = np.arange(top, bottom)[:, None]
    shaft = xt + (xb-xt) * np.clip((ys-yt)/(yb-yt), 0, 1)
    inside = supported & (ys >= roof+2) & (ys <= base-2) & (np.abs(xs-shaft) >= 13)
    if inside.sum() < 60:
        return None
    patch = image.crop((left-a+ox, top-b+oy, right-a+ox, bottom-b+oy)).convert("RGB")
    return _marks(np.asarray(patch), inside, (xt+xb)/2-left)


@lru_cache(maxsize=1)
def _reference():
    catalog = read_catalog(DEFAULT_CATALOG)
    codes = [row["code"] for row in catalog["legend"]]
    with Image.open(DEFAULT_CATALOG.parent / catalog["swatches"]["image"]) as atlas:
        corners, dots = {}, {}
        for code in (*BASALTS, *SANDS):
            i = codes.index(code)
            x, y = 272*(i % 4), 105*(i // 4)
            rgb = np.asarray(atlas.crop((x+4, y+24, x+268, y+101)).convert("RGB"))
            marks, flanks = _marks(rgb, np.ones(rgb.shape[:2], dtype=bool), rgb.shape[1])
            if code in BASALTS:
                corners[code] = [mark[:2] for mark in marks]
            else:
                dots[code] = flanks[0]
    dimensions = np.median(corners[BASALTS[0]] + corners[BASALTS[1]], axis=0)
    return dimensions, dots


def set_printed_symbols(measurements):
    """Calibrate print size within one panel and bind verified evidence to each interval."""
    if not measurements:
        return
    dimensions, dot_reference = _reference()
    sizes = [corner[:2] for _, (corners, _) in measurements for corner in corners]
    scale = None
    if len(sizes) >= 3:
        ratios = np.asarray(sizes) / dimensions
        median = float(np.median(ratios))
        if (np.max(np.abs(ratios/median - 1), axis=1) <= .17).sum() >= max(3, .65*len(sizes)):
            scale = median
    for interval, (corners, dots) in measurements:
        interval.pop("printed_symbol", None)
        kinds = {m[3] for m in corners}
        code = None
        if len(corners) >= 2 and kinds == {"pore"}:
            code = BASALTS[1]
        elif len(corners) >= 3 and kinds == {"empty"} and min(m[0] for m in corners) >= 14:
            code = BASALTS[0]
        if code:
            interval["printed_symbol"] = {"code": code, "count": len(corners), "flanks": len({m[2] for m in corners})}
            continue
        if scale is None or any(f is None for f in dots) or min(f["other_marks"] for f in dots) > 0:
            continue
        for code, ref in dot_reference.items():
            if ref is None:
                continue
            pitch, area = ref["pitch"]*scale, ref["area"]*scale**2
            if all(abs(f["pitch"]-pitch) <= max(1.75, .04*pitch) and .72*area <= f["area"] <= 1.35*area for f in dots):
                interval["printed_symbol"] = {"code": code, "pitch_px": [round(f["pitch"], 2) for f in dots],
                                              "reference_pitch_px": round(pitch, 2),
                                              "count": sum(f["count"] for f in dots), "flanks": 2}


def verify_labels(wells, labels):
    evidence = {i["id"]: i["printed_symbol"] for w in wells for i in w["intervals"] if "printed_symbol" in i}
    for row in labels:
        checked = evidence.get(row["interval_id"])
        if not checked or row.get("mixed_lithology") or row.get("geometry_review") or row.get("provider_error"):
            continue
        original, candidate = row["code"], checked["code"]
        if original == candidate:
            continue
        if candidate in BASALTS:
            if original not in BASALTS and checked["flanks"] != 2:
                continue
            feature = "верхние уголки с замкнутой порой" if candidate == BASALTS[1] else "верхние уголки с чистым полем под перекладиной"
            reason = f"На исходном растре видны {feature}. Найдено целых знаков — {checked['count']}."
        elif candidate in SANDS and original in SANDS:
            left, right = checked["pitch_px"]
            reason = (f"Шаг повторения точек слева {left:g} и справа {right:g} пикс. "
                      f"У образца с учётом масштаба печати {checked['reference_pitch_px']:g} пикс.")
        else:
            continue
        row.update(code=candidate, evidence=reason, lithology_source="printed_symbol_check",
                   vlm_original_code=original, vlm_original_evidence=row["evidence"])
