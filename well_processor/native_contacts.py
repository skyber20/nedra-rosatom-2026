"""Recover a contact only when the original raster carries a continuous line on both flanks."""

import cv2
import numpy as np
from experiments.well_contacts.extract import axis_x


def bilateral_contacts(image, part, trace, mouth, evidence):
    a, b, c, d = part["source_bbox_px"]
    ox, oy = part["image_origin_px"]
    axis = trace["axis_in_part_px"]
    known = [row["point_in_source_px"][1] for row in trace["candidates"]]
    toe = evidence.get("toe_px")
    limit = min(d, evidence.get("geometry_limit_y_px") or d,
                toe[1] if toe else max(known, default=mouth[1]))
    ys = np.arange(int(np.ceil(mouth[1]+4)), int(limit)-3)
    if not len(ys):
        return []
    knots = np.asarray(axis["points"])
    xs = np.interp(ys-b, knots[:, 1], knots[:, 0]).round().astype(int)+a
    offsets = np.r_[np.arange(-67, -8, 3), np.arange(10, 69, 3)]
    xlo, xhi = max(a, int(xs.min())-68), min(c, int(xs.max())+70)
    ylo, yhi = max(b, int(ys[0])-56), min(d, int(ys[-1])+57)
    rgb = np.asarray(image.crop((xlo-a+ox, ylo-b+oy, xhi-a+ox, yhi-b+oy)).convert("RGB"))
    high = rgb.max(2)
    ink = ((high < 155) & (high-rgb.min(2) < 38)).astype(np.uint8)
    ink = cv2.dilate(ink, np.ones((3, 1), np.uint8))
    sample_x = xs[:, None]+offsets-xlo
    valid_x = (sample_x >= 0) & (sample_x < ink.shape[1])
    sample_x = sample_x.clip(0, ink.shape[1]-1)
    score = np.zeros(len(ys))
    slopes = np.zeros(len(ys))
    for slope in np.linspace(-.75, .75, 41):
        sample_y = ys[:, None] + np.rint(offsets*slope).astype(int) - ylo
        valid = valid_x & (sample_y >= 0) & (sample_y < ink.shape[0])
        hits = ink[sample_y.clip(0, ink.shape[0]-1), sample_x] * valid
        # Each half-flank has to carry ink. Short dashes or isolated symbols do not suffice.
        fractions = hits.reshape(len(ys), 4, -1).mean(2)
        quality = np.where(fractions.min(1) >= .7, hits.mean(1), 0)
        better = quality > score
        slopes[better] = slope
        score[better] = quality[better]
    datums = [m["y_px"] for m in part["scale"]["elevation_marks"]]
    accepted = []
    groups = np.flatnonzero(np.diff(np.r_[False, score >= .90, False]))
    for lo, hi in zip(groups[::2], groups[1::2]):
        strongest = np.flatnonzero(score[lo:hi] == score[lo:hi].max())
        index = lo+strongest[len(strongest)//2]
        y, slope = int(ys[index]), float(slopes[index])
        if any(abs(y-v) <= 5 for v in known) or (abs(slope) < .075 and any(abs(y-v) <= 5 for v in datums)):
            continue
        x = float(axis_x(axis, y-b))+a
        accepted.append({"point_in_source_px": [x, y], "position_status": "native_bilateral",
                         "slope": slope, "score": float(score[index])})
        known.append(y)
    return accepted
