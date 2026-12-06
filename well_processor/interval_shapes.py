"""Native printed marks and contact geometry shared by interval samplers."""

from math import ceil, floor

import cv2
import numpy as np


def printed_ink(rgb):
    high = rgb.max(axis=2)
    background = cv2.dilate(high, np.ones((9, 5), np.uint8))
    return ((high < 200) & (high - rgb.min(axis=2) < 60) & (background - high >= 25)).astype(np.uint8)


def logging_regions(rgb, xmin, ymin, own_x, direction):
    """Find vertical, coloured logging strokes near the shaft, retaining the native RGB for the model."""
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    background = cv2.dilate(low, np.ones((7, 13), np.uint8))
    near = abs(np.arange(xmin, xmin + rgb.shape[1])[None, :] - own_x[:, None]) <= 125
    strong = (high - low >= 55) & (low < 155) & (background - low >= 35) & near
    ink = ((high - low >= 35) & (low < 178) & (background - low >= 25) & near).astype(np.uint8)
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    regions = []
    for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if h < 12 or h < 0.65 * w or w < 3 or area > 0.65 * w * h:
            continue
        at = np.s_[y : y + h, x : x + w]
        if np.count_nonzero(strong[at] & (labels[at] == label)) < max(5, h // 3):
            continue
        # A black companion curve often runs between the coloured curve and
        # the shaft. Bound both at these rows, with space for a second pen.
        l, r = (xmin, xmin + x + w + 16) if direction > 0 else (xmin + x - 16, xmin + rgb.shape[1])
        regions.append((l, ymin + y - 8, r, ymin + y + h + 8))
    return regions


def keep_outside_logs(box, glyph, regions):
    l, t, r, b = box
    for left, top, right, bottom in regions:
        if r <= left or l >= right or b <= top or t >= bottom:
            continue
        if glyph[2] + 2 <= left:
            r = min(r, left)
        elif glyph[0] - 2 >= right:
            l = max(l, right)
        elif glyph[3] + 2 <= top:
            b = min(b, top)
        elif glyph[1] - 2 >= bottom:
            t = max(t, bottom)
        else:
            return None
    return l, t, r, b


def glyphs(ink):
    """Keep the original bounding box of each whole neutral-ink mark."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    boxes, vectors = [], []
    for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if (
            area < 3
            or max(w, h) < 3
            or w > 104
            or h > 70
            or x == 0
            or y == 0
            or x + w == ink.shape[1]
            or y + h == ink.shape[0]
        ):
            continue
        scale = 16 / max(w, h)
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        mark = (labels[y : y + h, x : x + w] == label).astype(np.float32)
        icon = np.zeros((20, 20), np.float32)
        px, py = (20 - sw) // 2, (20 - sh) // 2
        icon[py : py + sh, px : px + sw] = cv2.resize(mark, (sw, sh), interpolation=cv2.INTER_AREA)
        icon = cv2.GaussianBlur(icon, (3, 3), 0.65).ravel()
        # A three-pixel-high scaled arrow and a straight dash can have similar
        # thumbnails. Preserve the aspect ratio measured before downsampling.
        vectors.append(np.append(icon / max(np.linalg.norm(icon), 1e-8), np.log2(w / h)))
        boxes.append((x, y, x + w, y + h))
    return boxes, np.asarray(vectors, np.float32).reshape(-1, 401)


def glyph_agreement(features, reference):
    if not len(reference):
        return np.zeros(len(features))
    shapes = np.einsum("ij,kj->ik", features[:, :-1], reference[:, :-1])
    aspect = np.abs(features[:, -1, None] - reference[:, -1])
    shapes *= np.exp(-0.4 * np.maximum(0, aspect - 0.75) ** 2)
    return shapes.max(axis=1)


def gallery_glyphs(collage, codes):
    if collage.size != (1088, 105 * ((len(codes) + 3) // 4)):
        raise ValueError("Unexpected legend card layout")
    sets = []
    for i in range(len(codes)):
        x, y = 272 * (i % 4), 105 * (i // 4)
        body = np.asarray(collage.crop((x + 2, y + 22, x + 270, y + 104)).convert("RGB"))
        sets.append(glyphs(printed_ink(body))[1])
    return np.unique(np.concatenate(sets), axis=0)


def stroke_evidence(ink, centres, xindices, y0, radius, tolerance, *, roof, min_length):
    """Follow a single unbroken stroke from the near end; stop at gaps, branches or thick junctions."""
    offsets = np.arange(-radius, radius + 1)[:, None]
    centres = np.rint(centres).astype(int)
    rows = centres[None, :] - y0 + offsets
    valid = (rows >= 0) & (rows < ink.shape[0])
    strip = (ink[rows.clip(0, ink.shape[0] - 1), xindices[None, :]] & valid).astype(np.uint8)
    _, labels = cv2.connectedComponents(strip, connectivity=8)
    possibilities = []
    for label in np.unique(labels[:, 0]):
        if not label:
            continue
        mask = labels == label
        lo = mask.argmax(0)
        hi = len(mask) - 1 - mask[::-1].argmax(0)
        unbroken = (lo > 0) & (hi < len(mask) - 1) & (hi - lo < 4) & (mask.sum(0) == hi - lo + 1)
        # A printed T pointing OUT of the layer can thicken an otherwise continuous
        # edge by a column or two. Require ink on its inner edge and clear shoulders.
        bad = np.flatnonzero(~unbroken)
        inner = centres + (hi if roof else lo) - radius
        for group in np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1):
            if not 0 < len(group) <= 3:
                continue
            left, right = group[0] - 1, group[-1] + 1
            if (
                left < 14
                or right + 5 >= len(centres)
                or not (unbroken[left - 5 : left + 1].all() and unbroken[right : right + 6].all())
            ):
                continue
            straight = np.interp(group, (left, right), inner[[left, right]])
            if mask[:, group].any(0).all() and np.all(abs(inner[group] - straight) <= 1):
                unbroken[group] = True
        stops = np.flatnonzero(~unbroken)
        end = int(stops[0]) if len(stops) else len(centres)
        seed = min(14, end)
        if end < min_length or np.max(abs((lo[:seed] + hi[:seed]) * 0.5 - radius)) > tolerance:
            continue
        possibilities.append((centres[:end] + lo[:end] - radius, centres[:end] + hi[:end] - radius))
    return (possibilities[0] if len(possibilities) == 1 else None), len(possibilities) > 1


def follow_stroke(ink, centres, xindices, y0, radius, tolerance, *, roof):
    line, _ = stroke_evidence(ink, centres, xindices, y0, radius, tolerance, roof=roof, min_length=40)
    return line


def inside_rectangle(box, xs, upper, lower):
    """The whole rectangle, at every integer column, must fit between both ink strokes."""
    gx, gy, gr, gb = box
    lo, hi = gx - 2 - xs[0], gr + 2 - xs[0]
    if lo < 0 or hi > len(xs):
        return None
    # Find the connected horizontal span around this mark that leaves clearance
    # above and below it. A thin wedge may support just a small, off-centre view.
    fits = (np.ceil(upper) + 4 <= gy) & (np.floor(lower) - 3 >= gb)
    if not fits[lo:hi].all():
        return None
    bad_left = np.flatnonzero(~fits[:lo])
    bad_right = np.flatnonzero(~fits[hi:])
    first = int(xs[0]) + (bad_left[-1] + 1 if len(bad_left) else 0)
    limit = int(xs[0]) + (hi + bad_right[0] if len(bad_right) else len(xs))
    width = min(176, limit - first)
    if width < hi - lo:
        return None
    x = int(np.clip((gx + gr - width) // 2, first, limit - width))
    span = slice(x - xs[0], x - xs[0] + width)
    top, bottom = ceil(upper[span].max()) + 2, floor(lower[span].min()) - 1
    height = min(76, bottom - top)
    y = int(np.clip((gy + gb - height) // 2, top, bottom - height))
    return (x, y, int(x + width), y + height)


def first_internal_contact(tracks, excluded, origin, xs, upper, lower):
    """Limit travel at an independent trace well inside the interval over a sustained span."""
    direction = 1 if xs[0] < xs[-1] else -1
    left, right = min(xs[0], xs[-1]), max(xs[0], xs[-1])
    stop = len(xs)
    for index, track in enumerate(tracks):
        if index in excluded or len(track) < 2:
            continue
        x = track[:, 0]
        start, end = x.searchsorted([left - origin[0], right - origin[0] + 1])
        segment = track[start:end]
        if len(segment) < 2 or segment[-1, 0] - segment[0, 0] < 24:
            continue
        pos = (np.rint(segment[:, 0]).astype(int) + origin[0] - xs[0]) * direction
        y = segment[:, 1] + origin[1]
        covered = (pos >= 0) & (pos < len(xs))
        y, pos = y[covered], pos[covered]
        internal = pos[(y > upper[pos] + 6) & (y < lower[pos] - 6)]
        for group in np.split(internal, np.flatnonzero(abs(np.diff(internal)) > 6) + 1):
            if len(group) and abs(group[-1] - group[0]) >= 24:
                stop = min(stop, int(min(group[0], group[-1])))
    return stop
