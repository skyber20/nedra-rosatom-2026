"""Shared point extraction for both model families, with no true contact hints."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks

from experiments.georas2vec.pixel_refinement import refine_contact


def axis_x(shaft, ys):
    if "points" in shaft:
        path = np.asarray(shaft["points"], dtype=float)
        if len(path) < 2 or not np.isfinite(path).all() or np.any(np.diff(path[:, 1]) <= 0):
            raise ValueError("Shaft points must have finite, strictly increasing y")
        return np.interp(ys, path[:, 1], path[:, 0])
    return np.full(np.asarray(ys).shape, shaft["x"], dtype=float)


def candidates(probability, shaft, threshold):
    probability = np.asarray(probability)
    if probability.ndim != 2 or not np.isfinite(probability).all():
        raise ValueError("Finite 2D probability map required")
    h, w = probability.shape
    xs = axis_x(shaft, np.arange(h))
    if np.any((xs < 0) | (xs >= w)) or not 0 <= threshold <= 1:
        raise ValueError("Axis or threshold outside image/range")
    ys = np.arange(h)
    # No resize, distance-based NMS, or broad closing that could erase thin layers.
    profile = map_coordinates(probability, [ys, xs], order=1, mode="nearest")
    profile = gaussian_filter1d(profile, .45, mode="nearest")
    peaks, properties = find_peaks(profile, height=threshold, prominence=.02)
    out = []
    for y, confidence in zip(peaks, properties["peak_heights"]):
        if not shaft["top"] < y < shaft["bottom"]:
            continue
        a, b, c = profile[y-1:y+2]
        denom = a-2*b+c
        delta = float(np.clip(.5*(a-c)/denom, -.5, .5)) if abs(denom) > 1e-8 else 0.
        out.append({"y_px": float(y+delta), "score": float(confidence), "status": "coarse"})
    return out


def refine_candidates(rgb, shaft, points):
    result = []
    axis = {"x_by_y": axis_x(shaft, np.arange(rgb.shape[0]))}
    for i, point in enumerate(points):
        # Prevent a candidate jumping across a neighbouring proposal. Preserve
        # both on failure, rather than merging a potentially real thin layer.
        separation = min((abs(point["y_px"]-other["y_px"]) for j, other in enumerate(points) if j != i), default=100)
        radius = min(6., separation*.45)
        if radius < 1.:
            refined = {"status": "rejected", "reason": "close_candidates_keep_separate"}
        else:
            refined = refine_contact(rgb, axis, point["y_px"], search_radius=radius,
                                     sample_radius=48, exclude_radius=8)
        accepted = refined["status"] == "refined"
        if accepted and not shaft["top"] < refined["point_px"][1] < shaft["bottom"]:
            refined = {"status": "rejected", "reason": "outside_supplied_shaft_range"}
            accepted = False
        result.append(dict(point, y_px=refined["point_px"][1] if accepted else point["y_px"],
                           status="refined" if accepted else "coarse_retained",
                           refinement=refined))
    return result
