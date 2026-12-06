"""Native-pixel, top-down search for bilateral straight-stroke candidates.

No learned weights or true contact locations are used. A geometric candidate
may still be a hatch, ruler or annotation; this is not a lithology classifier.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from experiments.georas2vec.pixel_refinement import robust_polynomial, runs
from experiments.well_contacts.extract import axis_x


@dataclass(frozen=True)
class ScanSettings:
    side_radius_px: int = 96
    exclude_shaft_px: int = 10
    max_abs_slope: float = .75
    seed_score: float = .22
    seed_prominence: float = .025
    min_stroke_contrast: float = .20
    min_side_support: float = .65
    max_blank_run_px: int = 16
    max_side_slope_difference: float = .20

    def __post_init__(self):
        if not 1 <= self.exclude_shaft_px < self.side_radius_px:
            raise ValueError("Require 1 <= shaft exclusion < side radius")
        if not np.isfinite(self.max_abs_slope) or self.max_abs_slope <= 0:
            raise ValueError("Positive finite slope bound required")
        if not all(0 < v <= 1 for v in (self.seed_score, self.seed_prominence,
                                       self.min_stroke_contrast, self.min_side_support)):
            raise ValueError("Scores and contrasts must be in (0, 1]")


def scan_seeds(rgb, shaft, settings=ScanSettings()):
    """Sample each native row; retain local maxima without distance-based NMS."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Native uint8 RGB image required")
    height, width = rgb.shape[:2]
    if not 0 <= shaft["top"] < shaft["bottom"] < height:
        raise ValueError("Shaft bounds must be inside the image")
    ys = np.arange(int(np.floor(shaft["top"])) + 1, int(np.ceil(shaft["bottom"])))
    centers = axis_x(shaft, ys)
    if np.any((centers < 0) | (centers >= width)):
        raise ValueError("Shaft leaves its source image")
    ink = 1. - rgb.max(axis=2).astype(np.float32) / 255.
    # Mild antialiasing is for proposal scoring only. Fitting uses native ink.
    proposal_ink = gaussian_filter1d(ink, .45, axis=0)
    offsets = np.r_[np.arange(-settings.side_radius_px, -settings.exclude_shaft_px + 1),
                    np.arange(settings.exclude_shaft_px, settings.side_radius_px + 1)]
    left = offsets < 0
    xx = np.rint(centers[:, None]).astype(int) + offsets
    dx = xx - centers[:, None]
    horizontal_valid = (xx >= 0) & (xx < width)
    # Missing context remains unsupported; the denominator is the full flank.
    xx_clip = xx.clip(0, width - 1)
    best = np.zeros(len(ys), np.float32)
    slopes = np.zeros(len(ys), np.float32)
    steps = max(1, int(np.ceil(settings.max_abs_slope * settings.side_radius_px)))
    for slope in np.linspace(-settings.max_abs_slope, settings.max_abs_slope, 2*steps+1):
        yy = ys[:, None] + np.rint(slope * dx).astype(int)
        valid = horizontal_valid & (yy >= 0) & (yy < height)
        values = proposal_ink[yy.clip(0, height-1), xx_clip] * valid
        lscore, rscore = values[:, left].mean(axis=1), values[:, ~left].mean(axis=1)
        score = .7 * np.minimum(lscore, rscore) + .15 * (lscore + rscore)
        better = score > best
        best[better], slopes[better] = score[better], slope
    peaks, _ = find_peaks(np.r_[0., best, 0.], height=settings.seed_score,
                         prominence=settings.seed_prominence)
    return [{"seed_y_px": int(ys[i-1]), "slope": float(slopes[i-1]),
             "score": float(best[i-1])} for i in peaks if 0 < i <= len(ys)]


def _samples(ink, x0, y0, slope, epsilon, settings):
    height, width = ink.shape
    columns = np.arange(max(0, int(np.ceil(x0-settings.side_radius_px))),
                        min(width, int(np.floor(x0+settings.side_radius_px))+1))
    columns = columns[np.abs(columns-x0) >= settings.exclude_shaft_px]
    found = []
    for x in columns:
        predicted = y0 + slope * (x-x0)
        middle = round(predicted)
        rows = np.arange(max(0, middle-int(np.ceil(epsilon))-6),
                         min(height, middle+int(np.ceil(epsilon))+7))
        if len(rows) < 3:
            continue
        profile = ink[rows, x]
        background = np.quantile(profile, .15)
        contrast = np.maximum(0., profile-background)
        peak = float(contrast.max())
        if peak < settings.min_stroke_contrast:
            continue
        choices = []
        for a, b in runs(contrast >= max(settings.min_stroke_contrast, .5*peak)):
            if a == 0 or b == len(rows) or b-a > 9:
                continue
            # Keep adjacent native strokes separate, including a 3 px layer.
            center = float(np.average(rows[a:b], weights=contrast[a:b]))
            if abs(center-predicted) <= epsilon+.75:
                choices.append((abs(center-predicted), center))
        if choices:
            _, center = min(choices)
            found.append([float(x), center])
    return np.asarray(found, float).reshape(-1, 2)


def _flank_evidence(samples, x0, y0, slope, epsilon, settings):
    inliers = np.abs(samples[:, 1] - (y0+slope*(samples[:, 0]-x0))) <= epsilon
    accepted = samples[inliers]
    support, gaps, side_models = [], [], []
    for sign in (-1, 1):
        columns = np.arange(int(np.ceil(x0-settings.side_radius_px)),
                            int(np.floor(x0-settings.exclude_shaft_px))+1) if sign < 0 else np.arange(
                                int(np.ceil(x0+settings.exclude_shaft_px)),
                                int(np.floor(x0+settings.side_radius_px))+1)
        side = accepted[(accepted[:, 0]-x0)*sign > 0]
        mask = np.isin(columns, side[:, 0])
        support.append(float(mask.mean()) if len(mask) else 0.)
        gaps.append(int(max((b-a for a, b in runs(~mask)), default=0)))
        side_models.append(robust_polynomial(side[:, 0]-x0, side[:, 1], degree=1)[0]
                           if len(side) >= 8 else None)
    return accepted, support, gaps, side_models


def refine_seed(rgb, shaft, seed, epsilon, settings=ScanSettings()):
    """Fit native stroke centres, then require support on both sides."""
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Epsilon must be a positive finite native-pixel tolerance")
    ink = 1. - np.asarray(rgb).max(axis=2).astype(np.float32) / 255.
    origin = float(axis_x(shaft, seed["seed_y_px"]))
    y0, slope = float(seed["seed_y_px"]), seed["slope"]
    samples = np.empty((0, 2))
    for _ in range(3):
        samples = _samples(ink, origin, y0, slope, epsilon, settings)
        if len(samples) < 16:
            return dict(seed, status="rejected", reason="insufficient_native_stroke")
        coef, _ = robust_polynomial(samples[:, 0]-origin, samples[:, 1], degree=1)
        y0, slope = map(float, coef)
    samples, support, gaps, sides = _flank_evidence(samples, origin, y0, slope, epsilon, settings)
    record = dict(seed, epsilon_px=float(epsilon), line_origin_x_px=origin,
                  line_y_at_origin_px=y0, slope_dy_dx=slope,
                  side_support=support, max_blank_run_px=gaps,
                  samples_px=samples.tolist(), geological_identity_verified=False,
                  uncertainty_calibrated=False)
    if min(support) < settings.min_side_support or max(gaps) > settings.max_blank_run_px:
        return dict(record, status="rejected", reason="insufficient_bilateral_continuity")
    disagreement = abs(float(sides[0][0]-sides[1][0]))
    record["side_extrapolation_difference_px"] = disagreement
    if (disagreement > 2*epsilon or abs(sides[0][1]-sides[1][1]) > settings.max_side_slope_difference
            or abs(slope) > settings.max_abs_slope):
        return dict(record, status="rejected", reason="two_sides_do_not_agree")
    y = y0
    for _ in range(8):
        x = float(axis_x(shaft, y))
        y = y0+slope*(x-origin)
    if not shaft["top"] < y < shaft["bottom"] or abs(y-seed["seed_y_px"]) > epsilon+1:
        return dict(record, status="rejected", reason="intersection_outside_local_search")
    residual = samples[:, 1] - (y0+slope*(samples[:, 0]-origin))
    return dict(record, status="candidate", point_px=[float(axis_x(shaft, y)), float(y)],
                median_residual_px=float(np.median(np.abs(residual))))


def detect(rgb, shaft, epsilon=2., settings=ScanSettings(), *, seeds=None):
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Epsilon must be positive and finite")
    seeds = scan_seeds(rgb, shaft, settings) if seeds is None else seeds
    candidates, rejected = [], []
    for seed in seeds:
        result = refine_seed(rgb, shaft, seed, epsilon, settings)
        (candidates if result["status"] == "candidate" else rejected).append(result)
    # Suppress only hypotheses observing the SAME sampled native stroke, never
    # merely close Y coordinates. Different boundaries of a thin layer survive.
    retained = []
    for candidate in sorted(candidates, key=lambda p: p["score"], reverse=True):
        samples = {x: y for x, y in candidate["samples_px"]}
        duplicate = False
        for other in retained:
            common = [(samples[x], y) for x, y in other["samples_px"] if x in samples]
            same = sum(abs(a-b) < .5 for a, b in common)
            if same >= .8*min(len(samples), len(other["samples_px"])):
                duplicate = True
                break
        if duplicate:
            rejected.append(dict(candidate, status="rejected", reason="same_native_stroke_samples"))
        else:
            retained.append(candidate)
    return {"settings": asdict(settings), "epsilon_px": epsilon,
            "candidates": sorted(retained, key=lambda p: p["point_px"][1]), "rejected": rejected,
            "seed_count": len(seeds), "weights": None, "geological_identity_verified": False}
