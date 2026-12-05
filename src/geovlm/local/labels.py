"""Find the printed identity, collar elevation and depth around a shaft."""
from dataclasses import asdict
from math import ceil, hypot

import cv2
import numpy as np
from PIL import Image

from .ocr import Reader, read_crop
from .shaft import Head


def _bounds(image, box):
    a, b, c, d = (round(v) for v in box)
    return max(0, a), max(0, b), min(image.width, c), min(image.height, d)


def header(image, head: Head, reader: Reader):
    x, y, h = head.x, head.y, head.height
    box = _bounds(image, (x-4*h, y-7.5*h, x+4*h, y-1.08*h))
    if box[3] <= box[1]:
        return None
    words = read_crop(image.crop(box), box[:2], reader)
    numbers = [w for w in words if w.value is not None and abs(w.center[0]-x) < 2.5*h]
    pairs = []
    for label in numbers:
        lx, ly = label.center
        if not label.text.isascii() or not label.text.isdigit():
            continue
        for elevation in numbers:
            ex, ey = elevation.center
            if 0.45*h < ey-ly < 3.1*h:
                cost = abs(lx-x) + abs(ex-x) + abs(lx-ex) + 0.15*(2*y-ly-ey)
                pairs.append((cost, label, elevation))
    return min(pairs, key=lambda p: p[0])[1:] if pairs else None


def _depth_ink(crop, h):
    """Keep character strokes and their punctuation while peeling off thin hatching."""
    rgb = np.asarray(crop.convert("RGB"))
    light = rgb.max(axis=2)
    ink = ((light < 210) & (light-rgb.min(axis=2) < 62)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    radius = max(1.05, 0.077*h)
    core = cv2.distanceTransform(ink, cv2.DIST_L2, 5) >= radius
    r = ceil(radius)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))
    recovered = cv2.dilate(core.astype(np.uint8), kernel) & ink
    rows = np.zeros_like(ink)
    retain = np.zeros(len(stats), dtype=bool)
    # Restore a whole glyph if its thin ends connect to a thick core. For a glyph
    # touching a long ruling keep only the neighbourhood of its thick strokes.
    for label in np.unique(labels[core]):
        x, y, w, height, _ = stats[label]
        if 0.45*h <= height <= 2*h and 0.08*h <= w <= 1.65*h:
            retain[label] = True
            dx, dy = round(1.35*h), max(2, round(0.20*h))
            rows[max(0, y-dy):y+height+dy, max(0, x-dx):x+w+dx] = 1
    if not retain.any():
        return Image.fromarray(light)
    # Decimal points are small standalone components on the same baseline.
    w, height = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    dots = (w < 0.34*h) & (height < 0.34*h) & (w >= 0.45*height) & (height >= 0.45*w)
    keep = rows & (recovered | (retain | dots)[labels])
    return Image.fromarray(np.where(keep, light, 255).astype(np.uint8))


def _nearest_depth(words, toe, h):
    x, y = toe
    ranked = []
    for word in words:
        if word.value is None or word.value <= 0:
            continue
        cx, cy = word.center
        distance = hypot((cx-x)/h, (cy-y)/h-1.4)
        ranked.append((distance, word))
    ranked.sort(key=lambda pair: pair[0])
    if not ranked:
        return None
    if len(ranked) > 1 and ranked[1][0]-ranked[0][0] < 0.35 and ranked[1][1].value != ranked[0][1].value:
        return None
    return ranked[0][1]


def _digit_runs(cleaned, h):
    """Find groups of similarly sized characters sharing a baseline, plus decimal points."""
    ink = (np.asarray(cleaned) < 210).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    boxes = sorted((tuple(map(int, row[:4])) for row in stats[1:]))
    rows = []
    for x, y, w, height in boxes:
        if not (0.55*h <= height <= 2*h and 0.12*height <= w <= 1.15*height):
            continue
        matches = []
        for row in rows:
            px, py, pw, ph = row[-1]
            gap = x - (px+pw)
            if (-0.12*height <= gap <= 0.85*height and abs(height-ph) <= 0.22*height
                    and abs(y+height-py-ph) <= 0.20*height):
                matches.append((abs(gap), row))
        if matches:
            min(matches, key=lambda match: match[0])[1].append((x, y, w, height))
        else:
            rows.append([(x, y, w, height)])
    for row in rows:
        if len(row) < 2:
            continue
        left, top = row[0][0], min(y for _, y, _, _ in row)
        right, bottom = max(x+w for x, _, w, _ in row), max(y+ht for _, y, _, ht in row)
        height = bottom-top
        gaps = [(a[0]+a[2], b[0]) for a, b in zip(row, row[1:])]
        dots = sum(0 < w <= 0.30*height and 0.48*w <= ht <= min(2*w, 0.30*height)
                   and abs(y+ht-bottom) <= 0.18*height and any(a <= x+w/2 <= b for a, b in gaps)
                   for x, y, w, ht in boxes)
        if dots <= 1:
            yield (left, top, right, bottom), len(row), dots


def depth_label(image, toe, h, reader: Reader):
    x, y = toe
    box = _bounds(image, (x-6.5*h, y+0.14*h, x+6.5*h, y+3.6*h))
    original = image.crop(box)
    if not original.width or not original.height:
        return None, "depth_unreadable", {}
    cleaned = _depth_ink(original, h)
    raw = _nearest_depth(read_crop(original, box[:2], reader), toe, h)
    clean = _nearest_depth(read_crop(cleaned, box[:2], reader), toe, h)
    readings = {key: asdict(word) for key, word in (("original", raw), ("cleaned", clean)) if word}
    if raw and clean and raw.value == clean.value:
        return raw, None, readings
    # Long hatches can look like extra digits or signs. Use the character baseline
    # to select a crop, then require a transcription supported by two views.
    accepted = []
    for index, (region, digits, dots) in enumerate(_digit_runs(cleaned, h)):
        origin = box[0]+region[0], box[1]+region[1]
        votes = []
        for name, patch in (("original", original), ("cleaned", cleaned)):
            words = read_crop(patch.crop(region), origin, reader, padding=max(2, round(0.35*h)))
            word = _nearest_depth(words, toe, h)
            if word is None:
                continue
            readings[f"glyphs_{index}_{name}"] = asdict(word)
            if sum(c.isdigit() for c in word.text) == digits and sum(c in ".," for c in word.text) == dots:
                votes.append(word)
        supported = {}
        for word in votes:
            nearby = [v for v in (raw, clean) if v and hypot(v.center[0]-word.center[0], v.center[1]-word.center[1]) < h]
            if sum(v.value == word.value for v in [*votes, *nearby]) >= 2:
                supported[word.value] = word
        if len(supported) == 1:
            accepted.extend(supported.values())
    winner = _nearest_depth(accepted, toe, h)
    return winner, None if winner else ("depth_unconfirmed" if readings else "depth_unreadable"), readings
