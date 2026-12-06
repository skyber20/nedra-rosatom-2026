"""Check close crossings against physical strokes on the native raster."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.georas2vec.pixel_refinement import ink_image, refine_contact, runs
from experiments.well_contacts.extract import axis_x


@dataclass(frozen=True)
class ReviewSettings:
    nearby_px: float = 6.0
    start_flank_px: int = 8
    end_flank_px: int = 36
    sample_step_px: int = 2
    max_sample_gap_px: float = 6.0
    min_shared_per_flank: int = 6
    min_shared_fraction: float = .75
    max_distinct_per_flank: int = 1
    elevation_tolerance_px: float = 2.0
    local_fit_pair_distance_px: float = 3.0


def _observed_y(track, x, max_gap):
    i = int(np.searchsorted(track[:, 0], x))
    if i < len(track) and track[i, 0] == x:
        return float(track[i, 1])
    if 0 < i < len(track) and track[i, 0] - track[i-1, 0] <= max_gap:
        (x0, y0), (x1, y1) = track[i-1:i+1, :2]
        return float(y0 + (y1-y0)*(x-x0)/(x1-x0))
    return None


def _native_bands(column, y1, y2):
    lo = max(0, int(np.floor(min(y1, y2))) - 5)
    hi = min(len(column), int(np.ceil(max(y1, y2))) + 6)
    if hi-lo < 7:
        return []
    profile = column[lo:hi]
    contrast = np.maximum(0., profile - np.quantile(profile, .15))
    peak = float(contrast.max())
    if peak < .24:
        return []
    result = []
    for a, b in runs(contrast >= max(.12, peak*.45)):
        if a == 0 or b == len(profile) or b-a > 9:
            continue
        c = float(np.average(np.arange(lo+a, lo+b), weights=contrast[a:b]))
        result.append((lo+a, lo+b-1, c))
    return result


def _nearest_band(bands, y):
    candidates = [(abs(y-c), i) for i, (a, b, c) in enumerate(bands) if a-1.0 <= y <= b+1.0]
    candidates.sort()
    if not candidates or len(candidates) > 1 and candidates[1][0]-candidates[0][0] < .22:
        return None
    return candidates[0][1]


def _compare_flanks(ink, x0, y1_at, y2_at, settings):
    sides, total_error = [], [0., 0.]
    for direction in (-1, 1):
        side = {"shared": 0, "distinct": 0, "unknown": 0}
        for d in range(settings.start_flank_px, settings.end_flank_px+1, settings.sample_step_px):
            x = round(x0) + direction*d
            y1, y2 = y1_at(x), y2_at(x)
            if not 0 <= x < ink.shape[1] or y1 is None or y2 is None:
                side["unknown"] += 1
                continue
            bands = _native_bands(ink[:, x], y1, y2)
            a, b = _nearest_band(bands, y1), _nearest_band(bands, y2)
            if a is None or b is None:
                side["unknown"] += 1
            elif a == b:
                side["shared"] += 1
                centre = bands[a][2]
                total_error[0] += abs(y1-centre)
                total_error[1] += abs(y2-centre)
            else:
                side["distinct"] += 1
        sides.append(side)
    shared = sum(s["shared"] for s in sides)
    same_stroke = all(s["shared"] >= settings.min_shared_per_flank and
                      s["shared"] >= settings.min_shared_fraction*sum(s.values()) and
                      s["distinct"] <= settings.max_distinct_per_flank for s in sides)
    return {"left": sides[0], "right": sides[1], "same_stroke": same_stroke,
            "mean_distance_to_shared_centre_px": [v/shared for v in total_error] if shared else None}


def _fit_trajectory(refinement):
    coeff = refinement.get("boundary_coefficients_y")
    support = refinement.get("side_support_fraction", [0., 0.])
    if coeff is None or min(support) < .6 or refinement.get("median_fit_residual_px", np.inf) > .65:
        return None
    origin = refinement["local_origin_x_px"]
    a, b, c = coeff
    return lambda x: a + (x-origin)*(b + c*(x-origin))


def _no_repeated_separation(proof, settings):
    return all(proof[side]["distinct"] <= settings.max_distinct_per_flank for side in ("left", "right"))


def review_crossings(rgb, shaft, tracks, points, *, elevation_marks=(), settings=ReviewSettings()):
    """Review candidates in strip-local coordinates; retain every rejected record.

    A short Y distance only selects pairs to inspect. Suppression requires
    both flanks of the two tracks to identify the same single ink band. A
    labelled reference rule must pass that same check against its horizontal
    line; an overlapping geological interpretation is left for review.
    """
    ink = ink_image(rgb)
    ordered = sorted(enumerate(points), key=lambda item: item[1]["y_px"])
    x_by_point = axis_x(shaft, [p["y_px"] for p in points])
    fits = {}

    def trajectory(index):
        path = tracks[points[index]["track"]]
        return lambda x: _observed_y(path, x, settings.max_sample_gap_px)

    def local_fit(index):
        if index not in fits:
            point = points[index]
            fit = _fit_trajectory(point.get("refinement", {}))
            if fit is None:
                evidence = refine_contact(rgb, {"x_by_y": axis_x(shaft, np.arange(ink.shape[0]))}, point["y_px"],
                                          search_radius=2.75, sample_radius=settings.end_flank_px,
                                          exclude_radius=settings.start_flank_px)
                fit = _fit_trajectory(evidence)
            fits[index] = fit
        return fits[index]

    pairs = {}
    for i, (a, first) in enumerate(ordered):
        for b, second in ordered[i+1:]:
            if second["y_px"]-first["y_px"] > settings.nearby_px:
                break
            x0 = (x_by_point[a]+x_by_point[b])/2
            proof = _compare_flanks(ink, x0, trajectory(a), trajectory(b), settings)
            if (not proof["same_stroke"] and _no_repeated_separation(proof, settings) and
                    second["y_px"]-first["y_px"] <= settings.local_fit_pair_distance_px):
                afit, bfit = local_fit(a), local_fit(b)
                if afit is not None and bfit is not None:
                    ay, by = afit(x0), bfit(x0)
                    centre = (ay+by)/2
                    # A third stroke outside the two proposals cannot settle their identity.
                    if abs(ay-by) <= .65 and first["y_px"]-.5 <= centre <= second["y_px"]+.5:
                        fitted = _compare_flanks(ink, x0, afit, bfit, settings)
                        if fitted["same_stroke"]:
                            proof = {**fitted, "method": "coincident_native_fits", "track_evidence": proof,
                                     "shared_centre_near_axis_px": centre}
            pairs[tuple(sorted((a,b)))] = {"first": a, "second": b, **proof}

    groups = []
    for index, _ in ordered:
        group = next((g for g in groups if all(pairs.get(tuple(sorted((index, other))), {}).get("same_stroke")
                                               for other in g)), None)
        if group is None:
            groups.append([index])
        else:
            group.append(index)

    kept, review = [], []
    for group in groups:
        def rank(index):
            residuals = []
            for other in group:
                if other == index:
                    continue
                proof = pairs[tuple(sorted((index, other)))]
                if "shared_centre_near_axis_px" in proof:
                    residuals.append(abs(points[index]["y_px"]-proof["shared_centre_near_axis_px"]))
                else:
                    residuals.append(proof["mean_distance_to_shared_centre_px"][0 if proof["first"]==index else 1])
            return (float(np.mean(residuals)) if residuals else 0.,
                    points[index].get("status") != "refined", -points[index]["score"])

        winner = min(group, key=rank)
        point = points[winner]
        for index in group:
            if index != winner:
                review.append({"point": points[index], "reason": "same_native_stroke", "kept_point_index": winner,
                               "evidence": pairs[tuple(sorted((index, winner)))]})

        conflicts = sorted((m for m in elevation_marks if abs(point["y_px"]-m["y_px"]) <= settings.elevation_tolerance_px),
                           key=lambda m: abs(point["y_px"]-m["y_px"]))
        for mark in conflicts:
            proof = _compare_flanks(ink, x_by_point[winner], trajectory(winner), lambda x: mark["y_px"], settings)
            if not proof["same_stroke"] and _no_repeated_separation(proof, settings):
                fit = local_fit(winner)
                if fit is not None and abs(fit(x_by_point[winner])-mark["y_px"]) <= settings.elevation_tolerance_px:
                    fitted = _compare_flanks(ink, x_by_point[winner], fit, lambda x: mark["y_px"], settings)
                    if fitted["same_stroke"]:
                        proof = {**fitted, "method": "native_fit_on_labelled_rule", "track_evidence": proof}
            if proof["same_stroke"]:
                review.append({"point": point, "reason": "overlaps_labelled_elevation_rule", "mark": mark, "evidence": proof})
                break
        else:
            kept.append(point)
    return {"candidates": sorted(kept, key=lambda p: p["y_px"]), "review": review,
            "nearby_pair_evidence": list(pairs.values())}
