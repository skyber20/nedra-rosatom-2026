"""Trace contact-score ridges across a native raster before looking up wells."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def trace_ridges(probability, *, step=2, max_gap=12, min_span=12, min_peak=.1):
    """Link distinct peaks with a short gap budget and a local slope prior.

    Columns have one-to-one associations. An absent ridge can resume, but
    separate tracks do not share observations or merge by proximity.
    """
    height, width = probability.shape
    xs = sorted(set(range(0, width, step)) | {width - 1})
    profiles = gaussian_filter1d(probability[:, xs], .45, axis=0, mode="nearest")
    active, finished = [], []
    for x, profile in zip(xs, profiles.T):
        peaks, properties = find_peaks(profile, height=min_peak, prominence=.02)
        a, b, c = profile[peaks-1], profile[peaks], profile[peaks+1]
        curvature = a - 2*b + c
        offsets = np.divide(.5*(a-c), curvature, out=np.zeros_like(b), where=np.abs(curvature)>1e-8)
        ys = peaks + np.clip(offsets, -.5, .5)
        retained = []
        links = []
        for track in active:
            last_x, last_y, _ = track[-1]
            dx = x - last_x
            if dx > max_gap:
                finished.append(track)
                continue
            index = len(retained)
            retained.append(track)
            old_x, old_y, _ = track[max(0, len(track)-5)]
            slope = (last_y - old_y)/(last_x - old_x) if old_x < last_x else 0.
            expected = last_y + dx*np.clip(slope, -2., 2.)
            tolerance = 1.5 + .5*dx
            lo, hi = np.searchsorted(ys, (expected-tolerance, expected+tolerance))
            for peak in range(lo, hi):
                move = abs(ys[peak] - last_y)
                if move <= 2*dx + 1:
                    error = abs(ys[peak] - expected) + .12*move + .08*dx
                    links.append((error, index, peak))
        linked_tracks, linked_peaks = set(), set()
        current = list(zip([x]*len(ys), ys, properties["peak_heights"]))
        for _, index, peak in sorted(links):
            if index not in linked_tracks and peak not in linked_peaks:
                retained[index].append(current[peak])
                linked_tracks.add(index)
                linked_peaks.add(peak)
        active = retained + [[point] for i, point in enumerate(current) if i not in linked_peaks]
    return [np.asarray(t, dtype=np.float64) for t in finished + active if t[-1][0]-t[0][0] >= min_span]


def ridge_crossings(tracks, shaft, *, support_radius=12):
    """Intersect polylines, including a shaft with monotone, piecewise-linear y."""
    top, bottom = shaft["top"], shaft["bottom"]
    axis = np.asarray(shaft.get("points", [[shaft["x"], top], [shaft["x"], bottom]]), dtype=float)
    axis_x, axis_y = axis.T
    x_min, x_max = axis_x.min(), axis_x.max()
    result = []
    for index, track in enumerate(tracks):
        xs = track[:, 0]
        if xs[0] >= x_max or xs[-1] <= x_min:
            # No extrapolation or crossing at an unsupported open end.
            continue
        first = max(0, np.searchsorted(xs, x_min, side="left")-1)
        last = min(len(xs)-1, np.searchsorted(xs, x_max, side="right"))
        hits = []
        for i in range(first, last):
            x0, y0, _ = track[i]
            x1, y1, _ = track[i+1]
            if max(y0, y1) <= top or min(y0, y1) >= bottom:
                continue
            dx, dy = x1-x0, y1-y0
            if dy:
                lo = np.searchsorted(axis_y, min(y0, y1), side="right")
                hi = np.searchsorted(axis_y, max(y0, y1), side="left")
                breaks = np.sort(np.r_[0., (axis_y[lo:hi]-y0)/dy, 1.])
            else:
                breaks = np.array([0., 1.])
            ys = y0 + breaks*dy
            offset = x0 + breaks*dx - np.interp(ys, axis_y, axis_x)
            for a, b, oa, ob in zip(breaks[:-1], breaks[1:], offset[:-1], offset[1:]):
                if oa == ob or oa*ob > 0:
                    continue
                t = a - oa*(b-a)/(ob-oa)
                x, y = x0 + t*dx, y0 + t*dy
                if not top < y < bottom or not xs[0] < x < xs[-1]:
                    continue
                if any(abs(y-other["y_px"]) < 1e-7 for other in hits):
                    continue
                local = track[np.abs(xs-x) <= support_radius, 2]
                # x is bracketed by two observations at most max_gap apart.
                hits.append({"y_px": float(y), "score": float(local.mean()),
                             "status": "trace_intersection", "track": index,
                             "span_px": float(xs[-1]-xs[0]), "trace_gap_px": float(dx)})
        result.extend(hits)
    return sorted(result, key=lambda p: p["y_px"])
