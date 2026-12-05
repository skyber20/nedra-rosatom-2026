"""Read numerical observations only when their printed positions support that role."""

import re

import numpy as np
from PIL import Image

from .layout import clamp
from .shaft_end import Head, find_toe, _trace


NUMBER = re.compile(r"[−-]?\d{1,4}(?:[.,]\d{1,2})?")


def _near_numbers(ocr, image, box, zoom=2):
    _, words = ocr.read(image, box, lang="eng", psm=11, zoom=zoom)
    results = []
    for w in words:
        text = w.text.strip("()[]|°мm ")
        if w.confidence >= 50 and NUMBER.fullmatch(text):
            value = float(text.replace(",", ".").replace("−", "-"))
            results.append((value, w))
    return results


def read_marks(image, panel, head, scale, ocr):
    x, y = head.x, head.y
    h = max(6, min(43, round(head.size)))
    a, b, c, d = panel.box
    # Restrict the search to this part, above the separately detected plan.
    # Candidates are ranked by coverage and holes. A lower-ranking horizontal
    # lithological contact by itself is insufficient evidence of a separate plan.
    plans = []
    for candidate in panel.plans[:1]:
        z = candidate.get("y_px")
        spans = candidate.get("x_intervals_px", [])
        if z and z > y+6*h and any(l <= x <= r for l,r in spans):
            if sum(r-l for l,r in spans) > .42*(c-a):
                # If the actual shaft continues through the rule, it is not its plan.
                probe = image.crop(clamp((x-h,z+2,x+h+1,z+2*h+2),image.size)).convert("L")
                ink = np.asarray(probe) < 152
                if ink.size and ink.mean(0).max() < .72:
                    plans.append(z)
        elif "bbox_px" in candidate and candidate["bbox_px"][1] > y + 4*h:
            plans.append(candidate["bbox_px"][1])
    bottom = min([d, *plans])
    left = max(a, x - max(160, round((bottom - y) * 0.25)))
    right = min(c, x + max(160, round((bottom - y) * 0.25)) + 1)
    if bottom <= y + 4 * h or right <= left:
        return {}
    paper = np.asarray(image.crop((left, y, right, bottom)).convert("L"))
    toe = find_toe(paper, Head(x - left, 0, h, 0.0, 1.0))
    if toe is None:
        # A thick collar marker can be much wider than the shaft and its cap.
        for marker in dict.fromkeys(max(5, round(h*f)) for f in (.80, .64, .5)):
            other = find_toe(paper, Head(x-left, 0, marker, 0., 1.))
            if other is None or not scale:
                continue
            tx, ty = other[0]+left, other[1]+y
            box = clamp((tx-5*h,ty,tx+5*h,ty+3.5*h), image.size)
            if any(v > 0 and abs(v-(ty-y)*scale) <= max(1.0, .035*v)
                   for v,_ in _near_numbers(ocr,image,box)):
                toe = other
                break
    estimated = False
    if toe is None:
        axis = _trace(paper, Head(x - left, 0, h, 0.0, 1.0))
        if len(axis) < 4 or not scale:
            return {}
        endx, endy = axis[-1]
        tx, ty = round(endx) + left, round(endy) + y
        scan = clamp((tx - 5 * h, ty - 3 * h, tx + 5 * h, ty + 5 * h), image.size)
        near = [
            (abs(v / scale - (ty - y)), v)
            for v, _ in _near_numbers(ocr, image, scan)
            if v > 0 and abs(v / scale - (ty - y)) <= 2.2 * h
        ]
        if not near:
            # A limit on deeper candidate contacts does not assert a measured toe.
            return {"collar_px": [x,y], "method": "shaft_support_limit",
                    "geometry_limit_y_px": min(bottom-1, ty+2*h)} if endy > 8*h else {}
        depth = min(near)[1]
        ty = round(y + depth / scale)
        estimated = True
    else:
        tx, ty = toe[0] + left, toe[1] + y
    if not y + 2 * h < ty < bottom:
        return {}
    evidence = {"collar_px": [x, y], "toe_px": [tx, ty], "method": "bilateral_cap_and_shaft_gap"}
    if estimated:
        evidence.update(printed_depth_m=depth, method="shaft_end_and_printed_depth")
    box = clamp((tx - 4.5 * h, ty - 0.15 * h, tx + 4.5 * h, ty + 3.1 * h), image.size)
    options = []
    for value, word in _near_numbers(ocr, image, box):
        if value <= 0 or (scale and abs(value - (ty - y) * scale) > max(2.5, 0.09 * value)):
            continue
        options.append((abs(word.cx - tx) / h + abs(word.box[1] - ty - 0.3 * h) / h, value))
    if options:
        options.sort()
        evidence["printed_depth_m"] = options[0][1]
    # Water markers are blue and proximal to their printed numerical depth.
    if scale and ty > y + 3 * h:
        xa = max(a, min(x, tx) - 6 * h)
        xb = min(c, max(x, tx) + 6 * h)
        rgb = np.asarray(image.crop((xa, y, xb, ty)).convert("RGB")).astype(np.int16)
        blue = (
            (rgb[:, :, 2] - rgb[:, :, 0] > 55)
            & (rgb[:, :, 1] - rgb[:, :, 0] > 18)
            & (rgb[:, :, 0] < 180)
        )
        count = blue.sum(axis=1)
        active = np.flatnonzero(count >= max(5, h * 0.65))
        runs = np.split(active, np.flatnonzero(np.diff(active) > h) + 1)
        choices = []
        for group in sorted((g for g in runs if len(g)), key=lambda g: -int(count[g].max()))[:3]:
            yy = int(group[count[group].argmax()]) + y
            xx = x + (tx - x) * (yy - y) / (ty - y)
            box = clamp((xx - 5 * h, yy - 3.5 * h, xx + 5 * h, yy + h), image.size)
            piece = np.asarray(image.crop(box).convert("RGB")).astype(np.int16)
            pigment = (piece[:, :, 2] - piece[:, :, 0] > 35) & (piece[:, :, 0] < 205)
            clean = Image.fromarray(np.where(pigment, 0, 255).astype(np.uint8))
            for value, word in _near_numbers(ocr, clean, (0, 0, *clean.size), zoom=3):
                delta = abs(value - (yy - y) * scale)
                if value >= 0 and delta <= max(1.0, 2 * h * scale) and value <= (ty - y) * scale:
                    choices.append((delta, value))
        if choices:
            evidence["water_depth_m"] = min(choices)[1]
    return evidence
