"""Identify a U-Net crossing that follows the printed ground line through a wellhead."""

import numpy as np


def repeated_surface_track(image, part, well, trace, tracks):
    if tracks is None or well.get("triangle_similarity") is None:
        return None
    mx, my = well["mouth_px"]
    near = [p for p in trace["candidates"] if 0 < p["point_in_source_px"][1] - my <= 3]
    if len(near) != 1:
        return None
    point = near[0]
    index = point.get("track")
    if index is None or not 0 <= index < len(tracks) or len(tracks[index]) < 2:
        return None
    left, top, right, bottom = part["source_bbox_px"]
    if mx - 44 < left or mx + 44 >= right or my - 16 < top or my + 16 >= bottom:
        return None
    ox, oy = part["image_origin_px"]
    x, y = mx - left + ox, my - top + oy
    rgb = np.asarray(image.crop((x - 44, y - 16, x + 45, y + 17)).convert("RGB"))
    high = rgb.max(axis=2)
    ink = (high < 185) & (high - rgb.min(axis=2) < 60)
    tx, ty = tracks[index][:, 0] + left - mx, tracks[index][:, 1] + top - my
    crossing_y = point["point_in_source_px"][1] - my
    supported = False
    for direction in (-1, 1):
        samples = []
        for dx in direction * np.arange(12, 45, 2):
            radius = 5 + abs(dx) // 5
            ys = np.flatnonzero(ink[16 - radius:17 + radius, 44 + dx]) - radius
            # Two distinct runs can be a real thin bed, including one that opens on one side.
            if 0 < len(ys) <= 4 and ys[-1] - ys[0] == len(ys) - 1 and max(abs(ys)) < radius:
                samples.append((dx, (ys[0] + ys[-1]) / 2))
        if len(samples) < 13:
            return None
        dxs, heights = np.array(samples).T
        slope, intercept = np.polyfit(dxs, heights, 1)
        if (abs(intercept) > 3 or abs(intercept - crossing_y) > 1.5
                or np.quantile(abs(slope * dxs + intercept - heights), .9) > 1.25):
            return None
        # A trace may stop at the dark shaft. Use only its actually sampled columns.
        pos = np.searchsorted(tx, dxs).clip(0, len(tx) - 1)
        near_trace = np.minimum(abs(tx[pos] - dxs), abs(tx[np.maximum(pos - 1, 0)] - dxs)) <= 3
        if np.count_nonzero(near_trace) >= 8:
            if np.mean(abs(np.interp(dxs[near_trace], tx, ty) - heights[near_trace]) <= 1.75) < .85:
                return None
            supported = True
    return index if supported else None
