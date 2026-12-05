"""Localise an already proposed contact on native pixels; not a layer classifier.

Coordinates refer to pixel centres. A floating-point coordinate is an estimate
of a stroke centre, not a claim of subpixel geological or metric accuracy.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates, maximum_filter1d, median_filter


def ink_image(rgb):
    return 1.0 - np.asarray(rgb, dtype=np.float64).max(axis=2) / 255.0


def runs(mask):
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    return zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))


def refine_shaft(rgb, mouth_x, start_y, end_y, radius=9):
    """Median vertical profiles suppress horizontal contacts and nearby curves."""
    ink = ink_image(rgb)
    height, width = ink.shape
    first, last = max(0, round(start_y)), min(height, round(end_y))
    left, right = max(0, round(mouth_x) - radius), min(width, round(mouth_x) + radius + 1)
    if last - first < 32 or right - left < 8:
        raise ValueError("Insufficient visible shaft for centreline refinement")
    profiles = median_filter(ink[first:last, left:right], size=(31, 1), mode="nearest")
    found_y, found_x, widths = [], [], []
    for i, profile in enumerate(profiles):
        background = np.quantile(profile, .15)
        contrast = np.maximum(0, profile - background)
        peak = float(contrast.max())
        if peak < .35:
            continue
        choices = []
        for a, b in runs(contrast >= max(.25, peak * .5)):
            if b - a > 7:
                continue
            lo, hi = max(0, a - 1), min(len(profile), b + 1)
            weights = contrast[lo:hi]
            centre = float(np.average(np.arange(left + lo, left + hi), weights=weights))
            choices.append((abs(centre - mouth_x), centre, float(weights.sum() / peak)))
        if choices:
            _, centre, stroke_width = min(choices)
            found_y.append(first + i)
            found_x.append(centre)
            widths.append(stroke_width)
    if len(found_y) < .6 * (last - first):
        raise ValueError("Shaft centreline is not supported over enough rows")
    ys = np.arange(height)
    xs = np.interp(ys, found_y, found_x)
    xs = gaussian_filter1d(median_filter(xs, size=15, mode="nearest"), sigma=3, mode="nearest")
    return {
        "x_by_y": xs,
        "visible_range_y": [first, last - 1],
        "supported_row_fraction": len(found_y) / (last - first),
        "median_stroke_width_px": float(np.median(widths)),
        "uncertainty_calibrated": False,
    }


def robust_polynomial(x, y, degree=2):
    matrix = np.stack([x ** power for power in range(degree + 1)], axis=1)
    weights = np.ones(len(x))
    coefficients = np.linalg.lstsq(matrix, y, rcond=None)[0]
    for _ in range(8):
        residuals = y - matrix @ coefficients
        scale = max(.18, 1.4826 * np.median(np.abs(residuals - np.median(residuals))))
        weights = np.minimum(1, 1.5 * scale / np.maximum(np.abs(residuals), 1e-9))
        coefficients = np.linalg.lstsq(matrix * np.sqrt(weights[:, None]), y * np.sqrt(weights), rcond=None)[0]
    return coefficients, y - matrix @ coefficients


def refine_contact(rgb, shaft, seed_y, search_radius=6, sample_radius=64, exclude_radius=10):
    """Fit a local stroke centre on both sides of the well; leave gaps unresolved.

    The semantic identity of the supplied candidate remains unverified. This
    local model supports gently sloping contacts represented as y(x).
    """
    ink = ink_image(rgb)
    height, width = ink.shape
    axis = shaft["x_by_y"]
    x0 = float(np.interp(seed_y, np.arange(height), axis))
    columns = np.arange(max(1, int(np.ceil(x0 - sample_radius))),
                        min(width - 1, int(np.floor(x0 + sample_radius)) + 1))
    columns = columns[np.abs(columns - x0) >= exclude_radius]
    dx = columns - x0
    left = dx < 0
    if left.sum() < 15 or (~left).sum() < 15:
        return {"status": "rejected", "reason": "insufficient_context_on_both_sides"}
    if seed_y < search_radius + 28 or seed_y >= height - search_radius - 28:
        return {"status": "rejected", "reason": "candidate_too_close_to_image_edge"}
    expanded = maximum_filter1d(ink, size=3, axis=0, mode="nearest")
    best = None
    for slope in np.linspace(-.4, .4, 81):
        centres = seed_y + np.arange(-search_radius, search_radius + .25, .5)
        rows = centres[:, None] + slope * dx[None, :]
        values = map_coordinates(expanded, [rows, np.broadcast_to(columns, rows.shape)], order=1, mode="constant", cval=0)
        lscore, rscore = values[:, left].mean(axis=1), values[:, ~left].mean(axis=1)
        # A small locality prior keeps a nearby hatch from replacing the proposal.
        scores = .5 * (lscore + rscore) + .35 * np.minimum(lscore, rscore) - .004 * (centres - seed_y) ** 2
        i = int(scores.argmax())
        if best is None or scores[i] > best[0]:
            best = (float(scores[i]), float(centres[i]), float(slope))
    _, coarse_y, coarse_slope = best
    samples_x, samples_y, widths = [], [], []
    for column, offset in zip(columns, dx):
        predicted = coarse_y + coarse_slope * offset
        centre = int(round(predicted))
        rows = np.arange(max(0, centre - 5), min(height, centre + 6))
        profile = ink[rows, column]
        background = np.quantile(profile, .15)
        contrast = np.maximum(0, profile - background)
        peak = float(contrast.max())
        if peak < .3:
            continue
        choices = []
        for a, b in runs(contrast >= max(.18, peak * .5)):
            if b - a > 7 or a == 0 or b == len(rows):
                continue
            lo, hi = max(0, a - 1), min(len(rows), b + 1)
            weights = contrast[lo:hi]
            point = float(np.average(rows[lo:hi], weights=weights))
            if abs(point - predicted) <= 3:
                choices.append((abs(point - predicted), point, float(weights.sum() / peak)))
        if choices:
            _, point, stroke_width = min(choices)
            samples_x.append(float(offset))
            samples_y.append(point)
            widths.append(stroke_width)
    sx, sy = np.asarray(samples_x), np.asarray(samples_y)
    if len(sx) < 24 or (sx < 0).sum() < 10 or (sx > 0).sum() < 10:
        return {"status": "rejected", "reason": "insufficient_stroke_samples"}
    coefficients, residuals = robust_polynomial(sx, sy)
    inliers = np.abs(residuals) <= 1.25
    support_left = float(((sx < 0) & inliers).sum() / left.sum())
    support_right = float(((sx > 0) & inliers).sum() / (~left).sum())
    result = {
        "seed_y_px": float(seed_y), "local_origin_x_px": x0,
        "boundary_coefficients_y": coefficients.tolist(),
        "model": "y=c0+c1*(x-origin_x)+c2*(x-origin_x)^2",
        "side_support_fraction": [support_left, support_right],
        "median_stroke_width_px": float(np.median(widths)),
        "median_fit_residual_px": float(np.median(np.abs(residuals))),
        "samples_px": [[float(x + x0), float(y)] for x, y, ok in zip(sx, sy, inliers) if ok],
        "uncertainty_calibrated": False, "geological_identity_verified": False,
    }
    if min(support_left, support_right) < .5 or np.median(np.abs(residuals)) > .65:
        return dict(result, status="rejected", reason="stroke_is_not_consistent_on_both_sides")
    y = float(coefficients[0])
    for _ in range(6):
        x = float(np.interp(y, np.arange(height), axis))
        delta = x - x0
        y = float(coefficients[0] + coefficients[1] * delta + coefficients[2] * delta * delta)
    if abs(y - seed_y) > search_radius:
        return dict(result, status="rejected", reason="refinement_outside_search_radius")
    return dict(result, status="refined", point_px=[x, y], nearest_pixel=[int(round(x)), int(round(y))])
