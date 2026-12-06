"""Find an additional native patch using continuous printed contacts and complete legend glyphs."""

from dataclasses import dataclass
from math import ceil, floor

import numpy as np

from experiments.well_contacts.extract import axis_x
from well_processor.interval_crops import contact_y
from well_processor.interval_shapes import (
    first_internal_contact,
    follow_stroke,
    gallery_glyphs,
    glyph_agreement,
    glyphs,
    inside_rectangle,
    printed_ink,
)


@dataclass
class Selection:
    box: tuple
    glyph: tuple
    score: float
    xs: np.ndarray
    upper: np.ndarray
    lower: np.ndarray


def extra_patch(image, part, well, interval, tracks, gallery):
    """Return one candidate for an empty batch cell, retaining all original well and contact coordinates."""
    old = interval.get("adaptive_texture_boxes_px", [])
    ends = [interval[key] for key in ("top", "bottom")]
    indices = [p.get("track") for p in ends]
    if (
        len(old) >= 2
        or not len(gallery)
        or tracks is None
        or any(t is None or t < 0 or t >= len(tracks) or not len(tracks[t]) for t in indices)
        or indices[0] == indices[1]
    ):
        return None
    a, b, c, d = part["source_bbox_px"]
    ox, oy = part["image_origin_px"]
    dx, dy = ox - a, oy - b
    xy = np.array([p["source_px"] for p in ends])
    thickness = xy[1, 1] - xy[0, 1]
    if thickness <= 0:
        return None
    axes = dict(part["sampling_axes"])
    own = axes[well["id"]]
    previous = np.empty((0, 401), np.float32)
    if old:
        l, t, r, h = old[0]
        previous = glyphs(
            printed_ink(np.asarray(image.crop((l + dx, t + dy, r + dx, h + dy)).convert("RGB")))
        )[1]
    radius = min(12, max(2, int(thickness // 3)))
    tolerance = min(5, max(1, thickness * 0.15))
    best = None
    for direction in (-1, 1):
        start = floor(xy[:, 0].min()) - 13 if direction < 0 else ceil(xy[:, 0].max()) + 13
        stop = max(a, start - 305) if direction < 0 else min(c - 1, start + 305)
        xs = np.arange(start, stop + direction, direction)
        if start < a or start >= c or len(xs) < 40:
            continue
        at_shaft = floor(xy[:, 0].min()) if direction < 0 else ceil(xy[:, 0].max())
        approach = np.arange(at_shaft, start + direction, direction)
        near_roof, known_roof = contact_y(ends[0], approach, tracks, (a, b))
        near_base, known_base = contact_y(ends[1], approach, tracks, (a, b))
        if not (known_roof & known_base & (near_base > near_roof)).all():
            continue
        roof, roof_known = contact_y(ends[0], xs, tracks, (a, b))
        base, base_known = contact_y(ends[1], xs, tracks, (a, b))
        if not (roof_known[:14] & base_known[:14]).all():
            continue
        y0, y1 = max(b, floor(min(roof.min(), base.min())) - radius - 2), min(
            d, ceil(max(roof.max(), base.max())) + radius + 3
        )
        if y1 <= y0:
            continue
        # Test each native row in this working strip, including sloping shafts and lateral dip.
        ys = np.arange(y0, y1) - b
        xown = axis_x(own, ys) + a
        edge = xown + direction * 8
        far = c - 1 if direction > 0 else a
        for key, axis in axes.items():
            if key == well["id"]:
                continue
            peer = axis_x(axis, ys) + a
            if np.all(direction * (peer - xown) > 0):
                mid = (peer + xown) * 0.5
                far = min(far, floor(mid.min())) if direction > 0 else max(far, ceil(mid.max()))
            elif np.any(direction * (peer - xown) >= 0):
                far = start - direction
                break
        xs = xs[xs <= far] if direction > 0 else xs[xs >= far]
        if len(xs) < 40 or np.any(direction * (start - edge) < 0):
            continue
        xmin, xmax = int(xs.min()), int(xs.max())
        rgb = np.asarray(image.crop((xmin + dx, y0 + dy, xmax + 1 + dx, y1 + dy)).convert("RGB"))
        ink = printed_ink(rgb)
        roof, base = roof[: len(xs)], base[: len(xs)]
        upper = follow_stroke(ink, roof, xs - xmin, y0, radius, tolerance, roof=True)
        lower = follow_stroke(ink, base, xs - xmin, y0, radius, tolerance, roof=False)
        if upper is None or lower is None:
            continue
        n = min(len(upper[1]), len(lower[0]))
        up = np.where(roof_known[:n], np.maximum(upper[1][:n], roof[:n]), upper[1][:n])
        down = np.where(base_known[:n], np.minimum(lower[0][:n], base[:n]), lower[0][:n])
        # A pinch-out ends the interval; a wider band beyond it could be another layer.
        pins = np.flatnonzero(down - up <= 1)
        n = int(pins[0]) if len(pins) else n
        if n < 40:
            continue
        n = first_internal_contact(tracks, indices, (a, b), xs[:n], up[:n], down[:n])
        if n < 40:
            continue
        xs, up, down = xs[:n][::direction], up[:n][::direction], down[:n][::direction]
        boxes, features = glyphs(ink)
        if not len(boxes):
            continue
        agreement = glyph_agreement(features, gallery)
        seen = glyph_agreement(features, previous)
        for (x0, t, x1, h), match, old_match in zip(boxes, agreement, seen):
            glyph = (x0 + xmin, t + y0, x1 + xmin, h + y0)
            if (
                match < 0.82
                or match - old_match < 0.12
                or glyph[0] < xs[0]
                or glyph[2] > xs[-1] + 1
                or (
                    old
                    and glyph[0] < old[0][2]
                    and glyph[2] > old[0][0]
                    and glyph[1] < old[0][3]
                    and glyph[3] > old[0][1]
                )
            ):
                continue
            box = inside_rectangle(glyph, xs, up, down)
            if box:
                score = float(match - old_match + 0.001 * min(40, max(x1 - x0, h - t)))
                if best is None or score > best.score:
                    best = Selection(box, glyph, score, xs, up, down)
    return best
