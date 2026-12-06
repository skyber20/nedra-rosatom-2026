"""Detect the red uranium legend class and intersect it with saved well axes."""

from math import ceil

import numpy as np
from PIL import Image
from scipy import ndimage

from experiments.well_contacts.extract import axis_x


AREA, TRACE = 1, 2
CONTEXT = 64
NEAR = 12
MARK = slice(CONTEXT - 16, CONTEXT + 24)


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.pad(mask, 1).astype(np.int8)))
    return zip(edges[::2], edges[1::2])


def _red_ink(image):
    """Use the pilot palette in bounded bands at the original resolution."""
    ink = np.empty((image.height, image.width), dtype=bool)
    for top in range(0, image.height, 256):
        bottom = min(top + 256, image.height)
        band = image.crop((0, top, image.width, bottom))
        h, s, v = np.moveaxis(np.asarray(band.convert("HSV")), 2, 0)
        ink[top:bottom] = ((h <= 11) | (h >= 245)) & (s >= 60) & (v >= 65)
    return ink


def _horizontal_close(mask, width):
    dilated = ndimage.maximum_filter1d(mask, width, axis=1, mode="constant", cval=0)
    return ndimage.minimum_filter1d(dilated, width, axis=1, mode="constant", cval=1)


def _enclosed_tint(edges, tint):
    inside = ndimage.binary_fill_holes(edges) & ~edges
    labels, count = ndimage.label(inside)
    size = np.bincount(labels.ravel(), minlength=count + 1)
    tinted = np.bincount(labels[tint], minlength=count + 1)
    keep = tinted >= .25 * size
    keep[0] = False
    return keep[labels]


def _trace_areas(ink, tint):
    edges = _horizontal_close(ink, 5)
    enclosed = _enclosed_tint(edges, tint)
    candidate = np.zeros_like(ink)
    for x, column in enumerate(edges.T):
        crossings = list(_runs(column))
        for (top, inner_top), (inner_bottom, bottom) in zip(crossings, crossings[1:]):
            gap = slice(inner_top, inner_bottom)
            if enclosed[gap, x].any() or tint[gap, x].mean() >= .67:
                candidate[top:bottom, x] = True

    labels, count = ndimage.label(candidate, structure=np.ones((3, 3), dtype=bool))
    keep = np.zeros(count + 1, dtype=bool)
    for i, (_, xs) in enumerate(ndimage.find_objects(labels), 1):
        keep[i] = xs.stop - xs.start >= 12
    area = keep[labels]
    # Carry an area through a shaft stripe only where red ink is visible.
    area |= _horizontal_close(area, 29) & ink
    return area


def detect_zones(image):
    """Return the pilot's area/trace map and its raw red ink mask."""
    ink = _red_ink(image)
    rows = np.flatnonzero(ink.any(axis=1))
    zones = np.zeros(ink.shape, dtype=np.uint8)
    if not len(rows):
        return zones, ink
    columns = np.flatnonzero(ink.any(axis=0))
    x0, y0 = max(0, columns[0] - 5), max(0, rows[0] - 5)
    x1, y1 = min(image.width, columns[-1] + 6), min(image.height, rows[-1] + 6)
    h, s, v = np.moveaxis(np.asarray(image.crop((x0, y0, x1, y1)).convert("HSV")), 2, 0)
    tint = ((h <= 23) | (h >= 242)) & (s >= 12) & (s < 110) & (v >= 118)
    red = ink[y0:y1, x0:x1]
    areas = _trace_areas(red, tint)
    zones[y0:y1, x0:x1] = np.where(areas, AREA, np.where(red, TRACE, 0))
    return zones, ink


def _stroke_score(gray, ys, xs):
    xs = np.rint(xs).astype(int)
    valid = (xs > 1) & (xs < gray.shape[1] - 2)
    if valid.sum() < 100:
        return -np.inf
    x, y = xs[valid], ys[valid]
    ink = np.minimum.reduce((gray[y, x], gray[y, x - 1], gray[y, x + 1]))
    return float((255 - ink).mean() + 35*(ink < 110).mean())


def _straight_axis(gray, x, top):
    """The near-vertical shaft fit used in the red-zone pilot."""
    start = top + max(10, round(len(gray)*.003))
    ys = np.arange(start, len(gray), 3)
    if len(ys) < 100:
        return None

    def best(slopes, offsets):
        return max((_stroke_score(gray, ys, x + offset + slope*(ys-start)), slope, offset)
                   for slope in slopes for offset in offsets)

    score, slope, offset = best(np.arange(-.025, .03001, .0005), range(-10, 11))
    if not np.isfinite(score):
        return None
    score, slope, offset = best(np.arange(slope-.001, slope+.00101, .0001), range(offset-2, offset+3))
    return {"start": start, "x_at_start": x+offset, "slope": float(slope)}


def _line_x(line, rows):
    return line["x_at_start"] + line["slope"]*(rows-line["start"])


def _fit_limit(gray, line):
    """Find a quiet gap for refitting, independently of the borehole bottom."""
    rows = np.arange(len(gray))
    radius = max(100, min(230, gray.shape[1]//12))
    offsets = np.arange(-radius, radius+1, 2)
    xs = np.rint(_line_x(line, rows)).astype(int)[:, None] + offsets
    valid = (xs >= 0) & (xs < gray.shape[1]) & (np.abs(offsets) > 9)
    density = (valid & (gray[rows[:, None], xs.clip(0, gray.shape[1]-1)] < 150)).mean(axis=1)
    blank = np.convolve(density, np.ones(41)/41, mode="same") < .0025
    start = min(len(gray), line["start"]+250)
    for a, b in _runs(blank[start:]):
        if b-a >= 80:
            return max(start, start+int(a)-8)
    return len(gray)


def _ore_axis(gray, axis, last):
    """Prefer the long dark shaft when a local trace has wandered from it."""
    if gray is None:
        return axis, "develop_axis"
    gray = gray[:last]
    top = round(axis["top"])
    x = float(axis_x(axis, axis["top"]))
    line = _straight_axis(gray, x, top)
    if line is None:
        return axis, "develop_axis"
    limit = _fit_limit(gray, line)
    if top + 320 <= limit < last:
        line = _straight_axis(gray[:limit], x, top) or line
    else:
        limit = last
    rows = np.arange(line["start"], limit, 3)
    if _stroke_score(gray, rows, _line_x(line, rows)) <= _stroke_score(gray, rows, axis_x(axis, rows)):
        return axis, "develop_axis"
    end = max(axis["top"] + 1, last - 1)
    points = [[float(_line_x(line, y)), y] for y in (axis["top"], end)]
    return {**axis, "points": points,
            "supported_windows_y_part_px": [[int(axis["top"]), limit]]}, "near_vertical_dark_stroke_fit"


def _well_rows(zones, ink, gray, axis, first, last):
    rows = np.arange(first, last)
    xs = np.rint(axis_x(axis, rows)).astype(int)
    columns = xs[:, None] + np.arange(-CONTEXT, CONTEXT + 1)
    valid = (columns >= 0) & (columns < zones.shape[1])
    columns = columns.clip(0, zones.shape[1] - 1)
    sample = np.where(valid, zones[rows[:, None], columns], 0)
    traces = np.any(sample[:, CONTEXT-4:CONTEXT+5] == TRACE, axis=1)
    area = sample == AREA
    centre = area[:, CONTEXT]
    hit = centre.copy()
    red = ink[rows[:, None], columns[:, MARK]] & valid[:, MARK]
    if gray is not None:
        left, right = area[:, :CONTEXT], area[:, CONTEXT+1:]
        both_sides = (left.sum(axis=1) >= 2) & (right.sum(axis=1) >= 2)
        both_near = (left[:, -NEAR:].sum(axis=1) >= 2) & (right[:, :NEAR].sum(axis=1) >= 2)
        dark = (gray[rows[:, None], columns[:, MARK]] < 125) & valid[:, MARK]
        axis_ink = dark[:, 14:19].any(axis=1)
        red_count = red.sum(axis=1)
        hit |= (both_near & axis_ink) | (both_sides & (red_count >= 4))
        left_continues = (left[:-2] & left[1:-1] & left[2:]).any(axis=1)
        right_continues = (right[:-2] & right[1:-1] & right[2:]).any(axis=1)
        hit[1:-1] |= (hit[:-2] & hit[2:] & left_continues & right_continues
                      & (red_count[1:-1] > 0) & (dark[1:-1].sum(axis=1) >= 4))
    traces &= ~ndimage.maximum_filter1d(hit, 7, mode="constant", cval=0)
    return hit, centre, red, traces


def _well_mark(red, span, bars, intervals):
    a, b = span
    matches = []
    for c, d in bars:
        overlap = max(0, min(b, d) - max(a, c))
        if overlap / (max(b, d) - min(a, c)) < .5:
            continue
        if any(end - start >= 3 for start, end in _runs(red[c:d].mean(axis=0) >= .65)):
            matches.append((c, d))
    if len(matches) != 1:
        return None, "ambiguous_marks" if matches else "no_corresponding_mark"
    c, d = matches[0]
    if any(other != span and max(c, other[0]) < min(d, other[1]) for other in intervals):
        return (c, d), "mark_overlaps_another_interval"
    if max(abs(a-c), abs(b-d)) > max(5, .25*(b-a)):
        return (c, d), "outline_mark_disagree"
    return (c, d), "mark_confirmed"


def _well_intervals(zones, ink, gray, part, well, axis):
    sx, sy, _, _ = part["source_bbox_px"]
    ox, oy = part["image_origin_px"]
    first = ceil(axis["top"])
    last = min(len(zones), ceil(axis["bottom"]) + 1)
    if well["toe"] is not None:
        last = min(last, ceil(well["toe"]["source_px"][1] - sy))
    if last <= first or not zones[first:last].any():
        return [], []
    axis, axis_method = _ore_axis(gray, axis, last)
    hit, centre, red, traces = _well_rows(zones, ink, gray, axis, first, last)
    intervals = [(int(a), int(b)) for a, b in _runs(hit)]
    bars = list(_runs(red.sum(axis=1) >= 4))
    supported = np.zeros(len(hit), dtype=bool)
    for lo, hi in axis.get("supported_windows_y_part_px", []):
        supported[max(0, lo-first):max(0, hi-first)] = True
    vertical = well["vertical_metres_per_pixel"]
    collar = well["collar"]["source_px"][1]

    def point(y, x0, y0):
        return [round(float(axis_x(axis, y))) + x0, y + y0]

    result = []
    for a, b in intervals:
        mark, evidence = _well_mark(red, (a, b), bars, intervals)
        top, bottom = a+first, b+first
        result.append({
            "source_top_px": point(top, sx, sy), "source_bottom_px": point(bottom, sx, sy),
            "section_top_px": point(top, ox, oy), "section_bottom_px": point(bottom, ox, oy),
            "vertical_thickness_px": b-a,
            "from_m": None if vertical is None else (top+sy-collar) * vertical,
            "to_m": None if vertical is None else (bottom+sy-collar) * vertical,
            "direct_mask_rows": int(centre[a:b].sum()),
            "axis_supported": bool(supported[a:b].all()), "axis_method": axis_method,
            "mark_evidence": evidence,
            "mark_source_y_px": [int(y)+first+sy for y in mark] if mark else None,
        })
    return result, [[int(a)+first+sy, int(b)+first+sy] for a, b in _runs(traces)]


def add_red_ore(extraction, root, sections, traced_sections, request):
    """Attach separately stored masks and traceable intervals to a develop request."""
    from .contacts import part_box

    request["red_ore_legend"] = {"class": "red", "cutoff_percent": .01, "inclusive": True,
                                "source": "project_uranium_legend", "bottom_is_exclusive": True}
    parts = {p["id"]: p for p in request["parts"]}
    wells = {w["id"]: w for w in request["wells"]}
    for index, (section, traced) in enumerate(zip(sections, traced_sections, strict=True), 1):
        with Image.open(extraction / section["image"]) as image:
            for trace_part in traced["parts"]:
                number = trace_part["part"]
                part = parts[f"{section['id']}:p{number}"]
                with image.crop(part_box(part, image.size)).convert("RGB") as local:
                    zones, ink = detect_zones(local)
                    area = zones == AREA
                    count = int(area.sum())
                    mask = None
                    if count:
                        mask = f"ore/section-{index:02}-part-{number:02}.png"
                        (root / "ore").mkdir(exist_ok=True)
                        Image.fromarray(area).save(root / mask)
                    part["red_ore"] = {"mask": mask, "area_pixels": count, "coordinate_space": "part_px"}
                    gray = np.asarray(local).max(axis=2) if count and trace_part["wells"] else None
                    for trace in trace_part["wells"]:
                        well = wells[f"{part['id']}:w{trace['well_index']:03}"]
                        intervals, traces = _well_intervals(zones, ink, gray, part, well, trace["axis_in_part_px"])
                        well["red_ore_intervals"] = intervals
                        well["unpaired_red_traces_source_y_px"] = traces
