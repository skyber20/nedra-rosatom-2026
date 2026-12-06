"""Find blue water rules at the borehole shaft in native pixels."""

from math import ceil, floor

import numpy as np
from scipy import ndimage

from experiments.well_contacts.extract import axis_x

from .layout import runs


_REACH = 4
_BAND = 7
_HALF_WIDTH = 64
_MIN_LINE_WIDTH = 24
_MIN_LINE_ASPECT = 4
_MAX_CROSSING_HEIGHT = 12


def nominal_scale_conflicts(rate, method, collar_y, collar_elevation, marks):
    """Compare a nominal scale with the closest printed elevation in the same part."""
    if (method not in {"pdf_size_and_printed_scale", "image_density_and_printed_scale"}
            or rate is None or collar_elevation is None or not marks):
        return False
    mark = min(marks, key=lambda mark: abs(mark["y_px"] - collar_y))
    expected_rise = collar_elevation - mark["elevation_m"]
    projected_rise = (mark["y_px"] - collar_y) * rate
    # Allow for pixels of placement error and the same relative tolerance as a reviewed toe.
    return abs(expected_rise - projected_rise) > max(6 * rate, .08 * abs(expected_rise))


def water_line_crossings(image, part, axis, collar_y, toe_y=None):
    """Return original raster coordinates of horizontal blue rules reaching the shaft."""
    sx, sy, right, bottom = part["source_bbox_px"]
    ox, oy = part["image_origin_px"]
    first = max(0, floor(collar_y - sy) + 1)
    last = bottom - sy if toe_y is None else min(bottom - sy, ceil(toe_y - sy))
    if "points" in axis:
        if len(axis["points"]) < 2:
            return []
        first = max(first, ceil(axis["points"][0][1]))
        last = min(last, floor(axis["points"][-1][1]) + 1)
    if first >= last:
        return []

    xs = axis_x(axis, np.arange(first, last))
    left = max(0, floor(float(xs.min())) - _HALF_WIDTH)
    end = min(right - sx, ceil(float(xs.max())) + _HALF_WIDTH + 1)
    with image.crop((ox + left, oy + first, ox + end, oy + last)).convert("RGB") as strip:
        r, g, b = np.moveaxis(np.asarray(strip, dtype=np.int16), 2, 0)
    blue = (b - r > 35) & (g - r > 16) & (b >= g) & (b > 70)
    components, count = ndimage.label(blue, structure=np.ones((3, 3), dtype=bool))
    if not count:
        return []

    hits = []
    for row in np.flatnonzero(blue.any(axis=1)):
        x = round(xs[row]) - left
        nearby = components[row, max(0, x - _REACH):x + _REACH + 1]
        for component in np.unique(nearby[nearby > 0]):
            line = components[max(0, row - _BAND):row + _BAND + 1,
                              max(0, x - _HALF_WIDTH):x + _HALF_WIDTH + 1] == component
            width = line.any(axis=0).sum()
            # Compare width with mean stroke thickness to reject filled arrowheads.
            if width >= _MIN_LINE_WIDTH and width**2 >= _MIN_LINE_ASPECT * line.sum():
                hits.append(int(row))
                break

    points = []
    for rows in runs(hits):
        if len(rows) <= _MAX_CROSSING_HEIGHT:
            row = int(rows[len(rows) // 2])
            points.append([float(xs[row]) + sx, row + first + sy])
    return points
