"""Read numeric observations anchored to a known borehole in the native drawing."""

import re
from itertools import chain, pairwise

import numpy as np
from PIL import Image
from scipy.ndimage import binary_opening, find_objects, label

from experiments.well_contacts.extract import axis_x

from .layout import runs
from .recognition import well_labels


def confirmed_plan_y(image, geometry, wells, ocr):
    """A long line alone is ambiguous; require repeated well IDs and azimuth labels."""
    source_top = geometry["source_bbox_px"][1]
    numbers = {str(w["id"]) for w in wells if w["id"]}
    for candidate in sorted(geometry.get("plan_candidates", []), key=lambda p: p["y_px"], reverse=True):
        y = candidate["y_px"]-source_top
        if not 50 < y < image.height:
            continue
        text, words = ocr.read(image, (0, max(0,y-75), image.width, min(image.height,y+30)), max_side=3000)
        observed = {w.text.strip(".,()") for w in words}
        if len(observed & numbers) >= 2 and re.search(r"(?:аз|az)[.,\s]*\d", text, re.I):
            return {"y_source_px": candidate["y_px"], "method": "baseline_with_well_ids_and_azimuths",
                    "matching_well_ids": sorted(observed & numbers)}
    return None


_DEPTH = re.compile(r"\d{1,3}[.,]\d{1,2}")


def _on_trace(mask, flank):
    x, y = flank
    return mask[y[:, None] + (-1, 0, 1), x[:, None]].any(axis=1)


def _follows_ink(flanks, ink, neutral):
    return all(len(x) >= 6 and _on_trace(ink, (x, y)).mean() >= .85
               and _on_trace(neutral, (x, y)).mean() <= .12 for x, y in flanks)


def _tinted_band(upper, lower, red, tint):
    xu, yu = upper
    xl, yl = lower
    x, a, b = np.intersect1d(xu, xl, return_indices=True)
    yu, yl = yu[a], yl[b]
    span = (yl - yu >= 2) & (yl - yu <= 32)
    span &= _on_trace(red, (x, yu)) & _on_trace(red, (x, yl))
    if span.sum() < 8:
        return False
    return np.mean([tint[top+1:bottom, col].mean() for col, top, bottom in
                    zip(x[span], yu[span], yl[span], strict=True)]) >= .8


def technical_contacts(image, candidates, tracks, water_y):
    """Verify water markers and ore overprints on U-Net traces in native part pixels."""
    ordered = sorted((c for c in candidates if c.get("track") is not None),
                     key=lambda c: c["point_in_part_px"][1])
    if not ordered:
        return {}
    centers = [round(c["point_in_part_px"][0]) for c in ordered]
    left, right = max(0, min(centers)-65), min(image.width, max(centers)+66)
    rgb = np.asarray(image.crop((left, 0, right, image.height)).convert("RGB"), dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    neutral = (rgb.max(axis=2) < 155) & (np.ptp(rgb, axis=2) < 24)
    blue = (b - r > 35) & (g - r > 16) & (b > 70)
    red = (r - g > 45) & (r - b > 38)
    tint = (r - g > 12) & (r - b > 10)

    trace_flanks, red_edges, rejected = {}, set(), {}
    for center, candidate in zip(centers, ordered, strict=True):
        track = candidate["track"]
        x, y = np.rint(tracks[track][:, :2]).astype(int).T
        inside = (1 <= y) & (y < image.height - 1) & (left <= x) & (x < right)
        flanks = []
        for side in (-1, 1):
            delta = side * (x - center)
            mask = inside & (15 <= delta) & (delta <= 65)
            flanks.append((x[mask] - left, y[mask]))
        trace_flanks[track] = flanks
        if water_y is not None and abs(candidate["point_in_part_px"][1] - water_y) <= 1.5:
            if _follows_ink(flanks, blue, neutral):
                rejected[track] = "verified_water_line"
        if _follows_ink(flanks, red, neutral):
            red_edges.add(track)

    for upper, lower in pairwise(ordered):
        a, b = upper["track"], lower["track"]
        if not red_edges.intersection((a, b)):
            continue
        if any(_tinted_band(first, second, red, tint) for first, second in
               zip(trace_flanks[a], trace_flanks[b], strict=True)):
            for track in red_edges.intersection((a, b)):
                rejected[track] = "verified_ore_overprint"
    return rejected


def collar_elevation(image, axis, identifier, ocr):
    if not identifier:
        return None
    x, y = round(axis["x"]), round(axis["top"])
    box = (max(0, x - 80), max(0, y - 145), min(image.width, x + 80), y - 16)
    if box[3] <= box[1]:
        return None
    for psm in (6, 11):
        _, words = ocr.read(image, box, lang="eng", psm=psm, zoom=2)
        for number, upper, lower in well_labels(words):
            if (number.casefold() == str(identifier).casefold() and lower.confidence >= 55
                    and abs(upper.cx - x) <= 25 and abs(lower.cx - x) <= 32):
                return {"elevation_m": float(lower.text.strip("()[]|").replace(",", ".").replace("−", "-")),
                        "label_bbox_px": list(lower.box)}
    return None


def toe_marker(image, axis, ocr, prior_scale=None, *, allow_geometry=False):
    """Find a terminal shaft cap, then independently read its printed depth."""
    first = round(axis["top"]) + 47
    last = image.height - 32
    if first >= last:
        return None
    xx = np.asarray(axis_x(axis, np.arange(image.height))).round().astype(int)
    x0, x1 = max(0, int(xx.min()) - 24), min(image.width, int(xx.max()) + 25)
    gray = np.asarray(image.crop((x0, 0, x1, image.height)).convert("L"))
    dark = gray < 165
    cap_ink = gray < 235  # End caps can be much lighter than the shaft itself.
    hits = []
    for row in range(first, last):
        x = int(xx[row]) - x0
        left, right = max(0, x - 22), min(dark.shape[1], x + 23)
        for span in chain(runs(np.flatnonzero(dark[row, left:right])),
                          runs(np.flatnonzero(cap_ink[row, left:right]))):
            if not 9 <= len(span) <= 38:
                continue
            start, end = left + int(span[0]), left + int(span[-1])
            midpoint = (start + end) / 2
            if abs(midpoint - x) > 8:
                continue
            lo, hi = max(start + 3, x - 6), min(end - 2, x + 7)
            if lo >= hi:
                continue
            above = dark[row-29:row-3, lo:hi].mean(0)
            below = dark[row+3:row+28, lo:hi].mean(0)
            shoulder = int(np.argmax(above - below))
            strength = float(above[shoulder] - below[shoulder])
            if above[shoulder] >= .65 and strength >= .38:
                score = strength + .004*len(span) - .014*abs(midpoint - x)
                hits.append((score, row, x0 + lo + shoulder))
    cap_rows = set()
    valid = []
    terminal = []
    for score, y, x in sorted(hits, reverse=True):
        if any(abs(y - row) <= 7 for row in cap_rows):
            continue
        cap_rows.add(y)
        if _shaft_continues(dark, xx-x0, x-x0, y):
            continue
        if len(terminal) >= 5:
            break
        terminal.append((score, y, x))
        depth = _toe_depth(image, x, y, ocr, allow_wide=prior_scale is not None)
        if depth is None:
            continue
        candidate_scale = depth / (y - axis["top"])
        if prior_scale is not None and abs(candidate_scale / prior_scale - 1) > .08:
            continue
        valid.append((score, {"source_px": [x, y], "depth_m": depth}))
    if valid and not (len(valid) > 1 and valid[0][0] - valid[1][0] < .12):
        return {**valid[0][1], "method": "cap_and_printed_depth"}
    if allow_geometry and terminal and terminal[0][0] >= .72:
        score, y, x = terminal[0]
        alternatives = [(cy, cx) for s, cy, cx in terminal if score-s < .12]
        if all(abs(cy-y) <= 12 and abs(cx-x) <= 6 for cy, cx in alternatives):
            return {"source_px": [x, y], "depth_m": None, "method": "terminal_cap",
                    "position_range_y_px": [min(cy for cy, _ in alternatives), max(cy for cy, _ in alternatives)]}
    return None


def _shaft_continues(dark, axis_xs, x, y):
    """Reject a cap candidate when a sustained shaft is still visible below it.

    Digit strokes under a true cap are shorter than the supported shaft segment;
    inspect both the supplied axis and the local cap column to tolerate drift.
    """
    ys = np.arange(y+3, min(y+103, len(dark)))
    if len(ys) < 20:
        return True
    for xs in (axis_xs[ys], np.full(len(ys), x)):
        columns = np.clip(xs[:, None] + np.arange(-1, 2), 0, dark.shape[1]-1)
        support = dark[ys[:, None], columns].any(axis=1)
        if np.convolve(support.astype(float), np.ones(20)/20, mode="valid").max() > .82:
            return True
    return False


def _toe_depth(image, x, y, ocr, *, allow_wide=False):
    # The first digit row can start only 4–7 pixels below the cap. Starting
    # 8–14 pixels lower cuts digit tops; a tall crop also includes hatch marks.
    for half_width, lower in ((20, 24), (26, 28), (32, 30)):
        region = (max(0, x-half_width), y+2, min(image.width, x+half_width+1),
                  min(image.height, y+lower))
        _, words = ocr.read(image, region, lang="eng", psm=7, zoom=3,
                            whitelist="0123456789.,")
        numbers = [w for w in words if _DEPTH.fullmatch(w.text) and w.confidence >= 85
                   and abs(w.cx-x) <= 23]
        if len(numbers) == 1:
            value = float(numbers[0].text.replace(",", "."))
            if value > 0:
                return value
    for half_width, upper, lower in ((32, 10, 62), (29, 8, 57), (26, 14, 46)):
        region = (max(0, x - half_width), y + upper, min(image.width, x + half_width + 1),
                  min(image.height, y + lower))
        mask = np.asarray(image.crop(region).convert("L")) < 170
        glyphs = binary_opening(mask, structure=np.ones((2, 2)))
        clean = Image.fromarray(np.where(glyphs, 0, 255).astype(np.uint8))
        _, words = ocr.read(clean, (0, 0, clean.width, clean.height), lang="eng",
                            psm=7, zoom=2.5, whitelist="0123456789.,")
        numbers = [w for w in words if _DEPTH.fullmatch(w.text) and w.confidence >= 65
                   and abs(w.cx + region[0] - x) <= 23]
        if len(numbers) == 1:
            value = float(numbers[0].text.replace(",", "."))
            if value > 0:
                return value
    # Downsampled scans can have one-pixel digit strokes removed by the opening above.
    raw_values = []
    for half_width, upper, lower in ((23, 6, 42), (26, 9, 42), (32, 10, 61)):
        region = (max(0, x - half_width), y + upper, min(image.width, x + half_width + 1),
                  min(image.height, y + lower))
        _, words = ocr.read(image, region, lang="eng", psm=7, zoom=2.5, whitelist="0123456789.,")
        numbers = [w for w in words if _DEPTH.fullmatch(w.text) and w.confidence >= 80 and abs(w.cx - x) <= 21]
        if len(numbers) == 1:
            raw_values.append(float(numbers[0].text.replace(",", ".")))
    for value in raw_values:
        if value > 0 and raw_values.count(value) >= 2:
            return value
    # Labels can be displaced from a crowded shaft. Require agreement across
    # crop sizes and OCR segmentation modes before using lower-confidence text.
    displaced = []
    for offset in (-14, 14):
        for half_width, psm in ((23, 7), (23, 8), (27, 11)):
            region = (max(0, x+offset-half_width), y+2,
                      min(image.width, x+offset+half_width+1), min(image.height, y+30))
            _, words = ocr.read(image, region, lang="eng", psm=psm, zoom=4, whitelist="0123456789.,")
            numbers = [w for w in words if _DEPTH.fullmatch(w.text) and w.confidence >= 50
                       and abs(w.cx-x) <= 23]
            if len(numbers) == 1:
                displaced.append((float(numbers[0].text.replace(",", ".")), numbers[0].confidence))
    for value, confidence in displaced:
        votes = [c for v, c in displaced if v == value]
        if value > 0 and len(votes) >= 3 and max(votes) >= 70:
            return value
    if allow_wide:
        # A large number can extend past both edges of the usual crop. Exclude
        # the cap and the next line of text, then check the depth against scale.
        region = (max(0, x-46), y+12, min(image.width, x+47), min(image.height, y+62))
        _, words = ocr.read(image, region, lang="eng", psm=7, zoom=2.5,
                            whitelist="0123456789.,")
        numbers = [float(w.text.replace(",", ".")) for w in words
                   if _DEPTH.fullmatch(w.text) and w.confidence >= 90 and abs(w.cx-x) <= 23]
        if len(numbers) == 1 and numbers[0] > 0:
            return numbers[0]
    return None


def water_marker(image, axis, lower, ocr, prior_scale=None):
    """A numeric label over a printed blue rule that reaches the shaft."""
    x, collar = round(axis["x"]), round(axis["top"])
    offset_x, offset_y = max(0, x - 45), max(0, collar - 28)
    bounds = (offset_x, offset_y, min(image.width, x + 168), min(image.height, lower))
    if bounds[3] - offset_y < 20:
        return None
    rgb = np.asarray(image.crop(bounds).convert("RGB"), dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    blue = (b - r > 35) & (g - r > 16) & (b > 70)
    xs = np.asarray(axis_x(axis, offset_y + np.arange(len(blue)))) - offset_x
    possible = np.flatnonzero(blue.sum(axis=1) >= 24)
    markers = {}
    for group in runs(possible):
        spans = []
        for row in group:
            y = offset_y + int(row)
            for segment in runs(np.flatnonzero(blue[row])):
                if (len(segment) >= 24 and y >= collar + 5 and
                        segment[0] - 7 <= xs[row] <= segment[-1] + 3):
                    spans.append((len(segment), int(row), int(segment[0]), int(segment[-1])))
        if spans:
            _, row, left, right = max(spans)
            markers[row] = (left, right)
    for row, left, right in _curved_water_lines(blue, xs, collar + 5 - offset_y):
        if not any(abs(row - existing) <= 4 for existing in markers):
            markers[row] = (left, right)
    monochrome = Image.fromarray(np.where(blue, 0, 255).astype(np.uint8))
    choices = []
    for row, (left, right) in sorted(markers.items()):
        x = round(xs[row])
        above = (max(0, min(left - 22, x - 34)), max(0, row - 93),
                 min(monochrome.width, max(right + 36, x + 144)), row - 8)
        y = offset_y + row
        annotation = _water_depth(monochrome, blue, above, y - axis["top"], prior_scale, ocr)
        if annotation is None:
            continue
        depth, bbox = annotation
        choices.append({"source_px": [float(axis_x(axis, y)), y], "depth_m": depth,
                        "label_bbox_px": [coord + (offset_x if i % 2 == 0 else offset_y)
                                          for i, coord in enumerate(bbox)]})
    # Accept repeated rows at the same mark, but keep ambiguous water levels for review.
    if choices and len({m["depth_m"] for m in choices}) == 1 and choices[-1]["source_px"][1] - choices[0]["source_px"][1] <= 5:
        return choices[0]
    return None


def _curved_water_lines(blue, xs, first):
    hits = []
    for y in range(max(8, first), len(blue) - 7):
        x = round(xs[y])
        if not blue[y, max(0, x-3):x+4].any():
            continue
        start, end = max(0, x-32), min(blue.shape[1], x+67)
        if blue[y-7:y+8, start:end].any(axis=0).sum() >= 29:
            hits.append(y)
    for group in runs(hits):
        if 1 <= len(group) <= 12:
            y = int(round((group[0] + group[-1])/2))
            x = round(xs[y])
            yield y, max(0, x - 12), min(blue.shape[1], x + 108)


def _water_depth(monochrome, blue, box, delta_y, scale, ocr):
    left, top, right, bottom = box
    if right <= left or bottom <= top:
        return None
    crop = blue[top:bottom, left:right].copy()
    components, _ = label(crop, structure=np.ones((3, 3), dtype=int))
    digits = []
    for component, boundary in enumerate(find_objects(components), 1):
        sy, sx = boundary
        height, width = sy.stop - sy.start, sx.stop - sx.start
        if width >= 29 or height > 38:
            crop[boundary] &= components[boundary] != component
        elif 9 <= height <= 34 and 2 <= width <= 24:
            digits.append((sx.start, sy.start, sx.stop, sy.stop))
    clean = Image.fromarray(np.where(crop, 0, 255).astype(np.uint8))
    numeric_rows = set()
    for _, y0, _, y1 in digits:
        aligned = [d for d in digits if abs(d[1] - y0) <= 5 and abs(d[3] - y1) <= 5]
        x1, x2 = min(d[0] for d in aligned), max(d[2] for d in aligned)
        if len(aligned) >= 2 and x2 - x1 <= 72:
            numeric_rows.add((max(0, x1-4), max(0, y0-4), min(clean.width, x2+4), min(clean.height, y1+5)))
    views = [(clean, row, left, top, 7) for row in sorted(numeric_rows)]
    views.extend(((monochrome, box, 0, 0, 11), (clean, (0, 0, clean.width, clean.height), left, top, 11)))
    for source, bounds, ox, oy, psm in views:
        _, words = ocr.read(source, bounds, lang="eng", psm=psm, zoom=2.5, whitelist="0123456789.,")
        matches = []
        for word in words:
            if not _DEPTH.fullmatch(word.text) or word.confidence < 60:
                continue
            depth = float(word.text.replace(",", "."))
            if depth <= 0 or scale and abs(depth / scale - delta_y) > max(12, .12 * delta_y):
                continue
            matches.append((depth, [v + (ox if i % 2 == 0 else oy) for i, v in enumerate(word.box)]))
        if len(matches) == 1:
            return matches[0]
    return None
