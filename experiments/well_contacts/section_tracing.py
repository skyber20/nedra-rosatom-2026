"""Trace a ContactNet map in part-local native pixels before consulting any wells."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.georas2vec.pixel_refinement import ink_image, robust_polynomial, runs
from experiments.well_contacts.contact_review import review_crossings
from experiments.well_contacts.extract import axis_x
from experiments.well_contacts.trace_map import ridge_crossings, trace_ridges


@dataclass(frozen=True)
class TraceSettings:
    step: int = 2
    ordinary_gap: int = 6
    bridge_gap: int = 36
    ink_bridge_gap: int = 112
    max_blank_px: int = 32
    min_span: int = 24
    flank_radius: int = 48
    threshold: float = .8


def trace_fragments(probability, settings):
    return trace_ridges(probability, step=settings.step, max_gap=settings.ordinary_gap,
                        min_span=settings.min_span, min_peak=settings.threshold * .5)


def _end_slope(track, end):
    samples = track[-8:] if end else track[:8]
    dx, dy = np.diff(samples[:, :2], axis=0).T
    return float(np.median(dy / dx))


def _ink_between(rgb, end, start, max_blank):
    """Require visible shoulders of the same stroke on either side of a bounded dropout."""
    x0, y0 = end[:2]
    x1, y1 = start[:2]
    xs = np.arange(int(x0), int(x1)+1, 2)
    ys = np.rint(y0 + (xs-x0)*(y1-y0)/(x1-x0)).astype(int)
    if ys.min() < 7 or ys.max()+7 >= rgb.shape[0]:
        return False
    # Use the lightest channel to reject saturated colours. The nearby paper may
    # be grey, so require contrast across the stroke as well as a dark centre.
    rows = ys + np.array([-7, -5, -2, -1, 0, 1, 2, 5, 7])[:, None]
    grey = rgb[rows, xs].max(axis=-1).astype(np.int16)
    centre = grey[2:7].min(axis=0)
    backdrop = grey[[0, 1, 7, 8]].max(axis=0)
    visible = (centre < 185) & (backdrop-centre >= 38)
    longest_blank = max((2*(b-a) for a, b in runs(~visible)), default=0)
    edge = max(3, len(xs)//4)
    return (longest_blank <= max_blank and visible.mean() >= .45 and
            min(visible[:edge].mean(), visible[-edge:].mean()) >= .4)


def join_fragments(tracks, settings, rgb=None):
    """Keep measured vertices. A long edge records interpolation between two endpoints.

    Both ends must prefer each other with a clear margin. Wider gaps also
    require native stroke evidence between the end observations.
    """
    if len(tracks) < 2:
        return list(tracks)
    left_x = np.array([t[0, 0] for t in tracks])
    order = np.argsort(left_x)
    starts = left_x[order]
    incoming, outgoing = {}, {}
    start_slopes = [_end_slope(t, False) for t in tracks]
    for i, track in enumerate(tracks):
        x, y = track[-1, :2]
        slope = _end_slope(track, True)
        lo = np.searchsorted(starts, x, side="right")
        max_distance = settings.ink_bridge_gap if rgb is not None else settings.bridge_gap
        hi = np.searchsorted(starts, x + max_distance, side="right")
        for j in order[lo:hi]:
            gap = left_x[j] - x
            if gap <= settings.ordinary_gap:
                continue
            delta = tracks[j][0, 1] - y
            error = max(abs(delta - slope * gap), abs(delta - start_slopes[j] * gap))
            if abs(start_slopes[j] - slope) > .25 or error > 2 + .04 * gap:
                continue
            if gap > settings.bridge_gap and not _ink_between(rgb, track[-1], tracks[j][0], settings.max_blank_px):
                continue
            outgoing.setdefault(i, []).append((error, j))
            incoming.setdefault(j, []).append((error, i))

    def clear_choice(options):
        options = sorted(options)
        if len(options) == 1 or options[1][0] - options[0][0] > 1.:
            return options[0][1]
        return None

    links = {}
    for i, options in outgoing.items():
        j = clear_choice(options)
        if j is not None and clear_choice(incoming[j]) == i:
            links[i] = j
    successors = set(links.values())
    result = []
    for i, track in enumerate(tracks):
        if i in successors:
            continue
        chain = [track]
        while i in links:
            i = links[i]
            chain.append(tracks[i])
        result.append(np.concatenate(chain) if len(chain) > 1 else track)
    return result


def _gap_at(track, x):
    xs = track[:, 0]
    i = int(np.searchsorted(xs, x))
    if i == 0 or i == len(xs) or abs(xs[i] - x) < 1e-7 or abs(xs[i-1] - x) < 1e-7:
        return 0.
    return float(xs[i] - xs[i-1])


def _crossings(tracks, shaft, settings):
    points = []
    for hit in ridge_crossings(tracks, shaft, support_radius=max(settings.ink_bridge_gap, settings.flank_radius)):
        track = tracks[hit["track"]]
        x = float(axis_x(shaft, hit["y_px"]))
        gap = _gap_at(track, x)
        edge = int(np.searchsorted(track[:, 0], x))
        left_x, right_x = (track[edge-1, 0], track[edge, 0]) if gap > settings.step else (x, x)
        lo, hi = np.searchsorted(track[:, 0], [left_x-settings.flank_radius, right_x+settings.flank_radius+1e-6])
        nearby = track[lo:hi]
        # Read signal on both flanks. A dropout on the well itself is allowed.
        left = nearby[nearby[:, 0] < x-2, 2]
        right = nearby[nearby[:, 0] > x+2, 2]
        if min(len(left), len(right)) < 3:
            continue
        scores = [float(np.quantile(side, .65)) for side in (left, right)]
        if min(scores) < settings.threshold:
            continue
        points.append(dict(hit, score=min(scores), flank_scores=scores, trace_gap_px=gap,
                           trace_evidence="interpolated_gap" if gap > settings.step else "sampled_ridge",
                           coarse_y_px=hit["y_px"]))
    return points


def _stroke_center(column, expected, radius):
    centre = round(expected)
    lo, hi = max(0, centre-7), min(len(column), centre+8)
    if hi-lo < 6:
        return None
    profile = column[lo:hi]
    contrast = np.maximum(0., profile - np.quantile(profile, .15))
    peak = float(contrast.max())
    if peak < .24:
        return None
    choices = []
    for a, b in runs(contrast >= max(.12, peak * .45)):
        if a == 0 or b == len(profile) or b-a > 9:
            continue
        y = float(np.average(np.arange(a+lo, b+lo), weights=contrast[a:b]))
        if abs(y-expected) <= radius:
            choices.append((abs(y-expected), y))
    choices.sort()
    if not choices or len(choices) > 1 and choices[1][0]-choices[0][0] < .3:
        return None
    return choices[0][1]


def _refine(ink, shaft, track, point, radius, settings):
    """Fit native stroke centres sampled along the actual curved trace on both flanks."""
    y0 = point["y_px"]
    x0 = float(axis_x(shaft, y0))
    samples, offsets = [], np.arange(8, settings.flank_radius+1, 2)
    xs = track[:, 0]
    for delta in np.r_[-offsets, offsets]:
        x = round(x0) + int(delta)
        if not (0 <= x < ink.shape[1] and xs[0] <= x <= xs[-1]):
            continue
        y = _stroke_center(ink[:, x], float(np.interp(x, xs, track[:, 1])), radius)
        if y is not None:
            samples.append((x-x0, y))
    if len(samples) < 12:
        return {"status": "rejected", "reason": "too_few_ink_samples"}
    all_dx, all_ys = np.asarray(samples).T
    evidence = {}
    # A single quadratic over the widest window can cut across a sharp bend.
    # Prefer nearer observations when both flanks support their own fit.
    for span in (settings.flank_radius//2, settings.flank_radius):
        inside = abs(all_dx) <= span + .5
        dx, ys = all_dx[inside], all_ys[inside]
        if min((dx < 0).sum(), (dx > 0).sum()) < 6:
            continue
        coeff, residual = robust_polynomial(dx, ys)
        good = abs(residual) <= 1.25
        support = [float(np.sum(good & side) / np.sum(offsets <= span)) for side in (dx < 0, dx > 0)]
        evidence = {"side_support_fraction": support, "median_fit_residual_px": float(np.median(abs(residual))),
                    "boundary_coefficients_y": coeff.tolist(), "local_origin_x_px": x0, "fit_radius_px": span}
        if min(support) >= .5 and evidence["median_fit_residual_px"] <= .7:
            break
    else:
        return dict(evidence, status="rejected", reason="inconsistent_ink_on_flanks")
    y = y0
    for _ in range(8):
        dx0 = float(axis_x(shaft, y)) - x0
        next_y = float(coeff[0] + dx0*(coeff[1] + coeff[2]*dx0))
        if abs(next_y - y) < .001:
            y = next_y
            break
        y = next_y
    else:
        return dict(evidence, status="rejected", reason="unstable_shaft_intersection")
    if abs(y-y0) > radius or not shaft["top"] < y < shaft["bottom"]:
        return dict(evidence, status="rejected", reason="outside_local_search")
    return dict(evidence, status="refined", point_px=[float(axis_x(shaft, y)), y])


def well_crossings(rgb, tracks, shaft, settings, *, elevation_marks=()):
    """Intersect in part coordinates. Use an explicit native strip for pixel refinement."""
    hits = _crossings(tracks, shaft, settings)
    knots = shaft.get("points", [[shaft["x"], shaft["top"]], [shaft["x"], shaft["bottom"]]])
    axis_values = np.asarray(knots)[:, 0]
    margin = settings.flank_radius + 3
    left = max(0, int(np.floor(axis_values.min()))-margin)
    right = min(rgb.shape[1], int(np.ceil(axis_values.max()))+margin+1)
    strip = rgb[:, left:right]
    ink = ink_image(strip)
    local_axis = dict(shaft, x=shaft["x"]-left, points=[[x-left, y] for x, y in knots])
    paths = {i: tracks[i] - [left, 0, 0] for i in {p["track"] for p in hits}}
    refined = []
    for i, hit in enumerate(hits):
        # Neighbours bound the adjustment, even for a two-pixel lens.
        neighbours = hits[max(0, i-1):i] + hits[i+1:i+2]
        separation = min((abs(p["y_px"]-hit["y_px"]) for p in neighbours), default=100.)
        radius = min(3.5, .45 * separation)
        fit = _refine(ink, local_axis, paths[hit["track"]], hit, radius, settings)
        y = fit["point_px"][1] if fit["status"] == "refined" else hit["y_px"]
        refined.append(dict(hit, y_px=y, status="refined" if fit["status"] == "refined" else "coarse_retained",
                            refinement=fit))
    result = review_crossings(strip, local_axis, paths, refined, elevation_marks=elevation_marks)
    result["raw_crossings"] = refined
    result["native_strip_bbox_part_px"] = [left, 0, right, rgb.shape[0]]
    return result
