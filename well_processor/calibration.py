"""Distances in metres per native pixel, with the physical references used on each axis."""

from math import isfinite
import re

import numpy as np

from .layout import clamp, runs, tile_ranges
from .recognition import printed_collar_elevation


_HORIZON = re.compile(r"[гr][оo][рp][.,:]?([-−+]?\d{1,5}(?:[.,]\d{1,2})?)[мm][.]?", re.I)
_TICK = re.compile(r"(\d{1,6}(?:[.,]\d{1,3})?)(км|km|м|m)?", re.I)


def _text_lines(words):
    lines = {}
    for word in words:
        lines.setdefault(word.line_key, []).append(word)
    return [sorted(line, key=lambda w: w.box[0]) for line in lines.values()]


def _marked_level(image, words, side, panel_box):
    a, b = words[0].box[:2]
    c = words[-1].box[2]
    d = max(w.box[3] for w in words)
    h = max(w.height for w in words)
    l, t, r, z = panel_box
    bounds = clamp((max(l, a-(1.3 if side == "right" else 0)*h), max(t, d-.12*h),
                    min(r, c+(1.3 if side == "left" else 0)*h), min(z, d+1.3*h)), image.size)
    ink = np.asarray(image.crop(bounds).convert("L")) < 210
    rows = np.flatnonzero(ink.mean(1) >= .82)
    if not len(rows):
        return None
    # Locate the horizontal rule itself. The printed text can sit several pixels above it.
    band = runs(rows)[0]
    return float(bounds[1]+(band[0]+band[-1])/2)


def elevation_marks(image, panel_box, ocr):
    a, b, c, d = panel_box
    width = min(c-a, 1100, max(140, round(.17*(c-a))))
    marks = []
    for side, start in (("left", a), ("right", c-width)):
        for top, bottom in tile_ranges(b, d, 1200, 90):
            _, words = ocr.read(image, (start, top, start+width, bottom), zoom=1.25, max_side=1800)
            for line in _text_lines(words):
                for i, first in enumerate(line):
                    if not re.match(r"[гr][оo][рp]", first.text, re.I):
                        continue
                    for end in range(i+1, min(i+5, len(line))+1):
                        group = line[i:end]
                        match = _HORIZON.fullmatch("".join(w.text for w in group))
                        if not match:
                            continue
                        level = float(match[1].replace(",", ".").replace("−", "-"))
                        y = _marked_level(image, group, side, panel_box)
                        if y is not None and not any(abs(y-v["y_px"]) <= 3 and v["elevation_m"] == level for v in marks):
                            marks.append({"elevation_m": level, "y_px": y})
                        break
        if len({v["elevation_m"] for v in marks}) >= 2 or width == c-a:
            break
    return sorted(marks, key=lambda v: v["y_px"])


def _vertical_rate(marks):
    """Check consistency within one continuous part. Each part can have its own origin."""
    if len(marks) < 2:
        return None, False
    rates = []
    for upper, lower in zip(marks, marks[1:]):
        dy = lower["y_px"]-upper["y_px"]
        dz = upper["elevation_m"]-lower["elevation_m"]
        if dy < 8 or dz <= 0:
            return None, True
        rates.append(dz/dy)
    if max(rates) > 1.035*min(rates):
        return None, True
    return ((marks[0]["elevation_m"]-marks[-1]["elevation_m"]) /
            (marks[-1]["y_px"]-marks[0]["y_px"])), False


def _scale_from_collars(mark, heads):
    """Estimate metres per pixel independently from several mouths on this panel."""
    measurements = {}
    for head in heads:
        z = printed_collar_elevation(head)
        if z is None or head.similarity is None or head.label[2].confidence < 60:
            continue
        dy = mark["y_px"] - head.y
        if abs(dy) < 80:
            continue
        well_id = head.label[0]
        # A duplicated ID cannot corroborate another observation.
        if well_id in measurements:
            measurements[well_id] = None
        else:
            measurements[well_id] = (dy, z - mark["elevation_m"])
    points = {k: v for k, v in measurements.items() if v is not None}
    if len(points) < 3:
        return None
    rate = float(np.median([dz / dy for dy, dz in points.values()]))
    if rate <= 0:
        return None
    inliers = {k: (dy, dz) for k, (dy, dz) in points.items()
               if abs(dz / rate - dy) <= max(5, .012 * abs(dy))}
    if len(inliers) < max(3, .75 * len(points)) or np.ptp([dy for dy, _ in inliers.values()]) < 20:
        return None
    rate = float(np.median([dz / dy for dy, dz in inliers.values()]))
    return {"metres_per_pixel": rate, "well_ids": sorted(inliers)}


def part_vertical_reference(calibration, part, multipart=False):
    entry = next((e for e in calibration["elevation_marks_in_source"] if e["part"] == part), {})
    rate, conflict = _vertical_rate(entry.get("marks", []))
    if rate is not None:
        return rate, "part_elevation_lines"
    if entry.get("collar_scale"):
        return entry["collar_scale"]["metres_per_pixel"], "part_horizon_and_collars"
    if conflict or multipart:
        return None, None
    return calibration["metres_per_pixel"]["vertical"], calibration["sources"]["vertical"]


def _tick_positions(image, ticks, unit):
    heights = [word.height for word, _ in ticks]
    h = max(4, int(np.median(heights)))
    centers = np.array([word.cx for word, _ in ticks])
    values = np.array([v for _, v in ticks])*unit
    gap = np.diff(centers).min()
    if gap < .9*h or np.any(np.diff(values) <= 0):
        return None
    radius = min(.34*gap, 1.1*h)
    bottom = max(w.box[3] for w, _ in ticks)
    box = clamp((centers[0]-radius-3, bottom-.12*h, centers[-1]+radius+4, bottom+2*h), image.size)
    ink = np.asarray(image.crop(box).convert("L")) < 160
    height = max(3, round(.28*h))
    for y in range(min(round(1.25*h), len(ink)-height)):
        vertical = ink[y:y+height].mean(0) >= .85
        peaks = np.array([box[0]+(g[0]+g[-1])/2 for g in runs(np.flatnonzero(vertical))
                          if len(g) <= max(3, .28*h)])
        if not len(peaks):
            continue
        xs = [peaks[np.argmin(abs(peaks-u))] for u in centers]
        if any(abs(x-u) > radius for x, u in zip(xs, centers)) or np.any(np.diff(xs) <= 0):
            continue
        l, r = round(xs[0]-box[0]), round(xs[-1]-box[0])
        below = ink[y+height:, l:r]
        if not below.size or below.mean(1).max() < .85:
            continue
        rate = (values[-1]-values[0])/(xs[-1]-xs[0])
        error_px = abs((values-values[0])/rate-(np.array(xs)-xs[0]))
        if error_px.max() <= max(2, .035*gap):
            return {"metres_per_pixel": float(rate), "ticks": [
                {"distance_m": float(v), "x_px": float(x)} for x, v in zip(xs, values)]}
    return None


def ruler_from_words(image, words):
    for line in _text_lines(words):
        ticks, units = [], set()
        for word in line:
            token = word.text.strip().casefold()
            tick = _TICK.fullmatch(token)
            if tick:
                ticks.append((word, float(tick[1].replace(",", "."))))
                token = tick[2]
            if token in ("м", "m", "км", "km"):
                units.add(1000 if token in ("км", "km") else 1)
        if len(ticks) >= 3 and len(units) == 1:
            ruler = _tick_positions(image, ticks, units.pop())
            if ruler:
                return ruler
    return None


def stamp_ruler(image, stamp_box, ocr):
    a, b, c, d = stamp_box
    box = clamp((a, b+.63*(d-b), a+.60*(c-a), d), image.size)
    _, words = ocr.read(image, box, zoom=1.5, max_side=2100, psm=6)
    return ruler_from_words(image, words)


def section_pixel_scale(image, source, group, scales, scale_sources, ocr, *, sole_section=False):
    pitch = source.get("pixel_pitch_mm") or {}
    nominal = {}
    for axis in ("horizontal", "vertical"):
        mm = pitch.get(axis)
        nominal[axis] = mm*scales[axis]/1000 if mm and isfinite(mm) and mm > 0 and scales[axis] else None
    values = nominal.copy()
    method = "image_density_and_printed_scale" if source["method"] == "native_image" else "pdf_size_and_printed_scale"
    methods = {axis: method if v else None for axis, v in values.items()}
    context = source["evidence"]
    ruler = None
    matches_stamp = (scale_sources["horizontal"] == "sheet_stamp" or
                     bool(scales["horizontal"] and scales["horizontal"] == context["sheet_scales"]["horizontal"]))
    sole_unlabelled_axis = (sole_section and len(group) == 1 and scales["horizontal"] is None and
                            "conflicting_panel_scales" not in getattr(group[0], "warnings", ()))
    if (matches_stamp or sole_unlabelled_axis) and context.get("scale_bar"):
        ruler = dict(context["scale_bar"], location="sheet_stamp")
    local_rulers = [dict(p.scale_bar, location="section", part=i) for i, p in enumerate(group, 1)
                    if getattr(p, "scale_bar", None)]
    flags = []
    if local_rulers:
        rates = [bar["metres_per_pixel"] for bar in local_rulers]
        if max(rates) > 1.035*min(rates):
            ruler = None
            values["horizontal"], methods["horizontal"] = None, None
            flags.append("inconsistent_section_scale_bars")
        else:
            ruler = max(local_rulers, key=lambda bar: len(bar["ticks"]))
    if ruler:
        values["horizontal"] = ruler["metres_per_pixel"]
        methods["horizontal"] = "scale_bar"
    marks_by_part, rates = [], []
    inconsistent = False
    for i, panel in enumerate(group, 1):
        marks = elevation_marks(image, panel.box, ocr)
        if marks:
            entry = {"part": i, "marks": marks}
            marks_by_part.append(entry)
            if len(marks) == 1 and (nominal["vertical"] is None or scales["vertical"] == 1):
                estimate = _scale_from_collars(marks[0], panel.heads)
                if estimate:
                    entry["collar_scale"] = estimate
        rate, conflict = _vertical_rate(marks)
        inconsistent |= conflict
        if rate:
            rates.append(rate)
    if inconsistent or rates and max(rates) > 1.035*min(rates):
        values["vertical"], methods["vertical"] = None, None
        flags.append("inconsistent_elevation_marks")
    elif rates:
        values["vertical"], methods["vertical"] = float(np.median(rates)), "elevation_marks"
    elif len(group) == 1 and marks_by_part and "collar_scale" in marks_by_part[0]:
        values["vertical"] = marks_by_part[0]["collar_scale"]["metres_per_pixel"]
        methods["vertical"] = "part_horizon_and_collars"
    for axis in values:
        if values[axis] is None:
            flags.append(axis+"_pixel_scale_unknown")
        elif nominal[axis] and abs(values[axis]/nominal[axis]-1) > .035:
            flags.append(axis+"_reference_differs_from_printed_scale")
    return {"metres_per_pixel": values, "sources": methods, "nominal_metres_per_pixel": nominal,
            "elevation_marks_in_source": marks_by_part, "scale_bar": ruler, "warnings": flags}


def collar_elevation_check(calibration, part, mouth_y, printed_elevation, *, multipart=False):
    rate, _ = part_vertical_reference(calibration, part, multipart)
    if rate is None or printed_elevation is None:
        return None
    for entry in calibration["elevation_marks_in_source"]:
        if entry["part"] == part and entry["marks"]:
            mark = min(entry["marks"], key=lambda m: abs(m["y_px"]-mouth_y))
            at_mouth = mark["elevation_m"] + (mark["y_px"]-mouth_y)*rate
            return {"part": part, "reference": mark, "at_detected_mouth_m": at_mouth,
                    "minus_printed_m": at_mouth-printed_elevation}
    return None
