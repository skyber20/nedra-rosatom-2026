import cv2
import numpy as np
from PIL import Image

from .raster import Axis, neutral_ink, strip_box


def detect_contacts(image: Image.Image, axis: Axis, filtered=True) -> list[dict]:
    """Trace shallow continuous strokes towards the axis from both sides."""
    offsets = np.arange(12, 76, 2) if filtered else np.arange(14, 97, 2)
    slopes = np.arange(-24, 25) / 32 if filtered else np.arange(-12, 13) / 16
    left, top, right, bottom = strip_box(image, axis, int(offsets[-1]) + 3, 76)
    ink = neutral_ink(image.crop((left, top, right, bottom)))
    ink = np.minimum(ink.astype(np.float32) / 110.0, 1.0)
    signal = 0.55 * ink + 0.45 * cv2.dilate(ink, np.ones((3, 1), np.uint8))
    ys = np.arange(axis.collar[1] + 3, axis.toe[1] - 2)
    if not len(ys):
        return []
    centers = np.rint(axis.x(ys)).astype(int) - left
    flanks = []
    for sign in (-1, 1):
        dx = sign * offsets
        x = centers[:, None] + dx
        along_slope = []
        for slope in slopes:
            y = ys[:, None] - top + np.rint(dx * slope).astype(int)
            valid = (x >= 0) & (x < signal.shape[1]) & (y >= 0) & (y < signal.shape[0])
            votes = signal[y.clip(0, signal.shape[0] - 1), x.clip(0, signal.shape[1] - 1)]
            votes = votes * valid
            if filtered:
                # Each quarter of a flank must carry the line, including the part near the well.
                segments = votes.reshape(len(ys), 4, -1).mean(axis=2)
                along_slope.append(0.65 * segments.min(axis=1) + 0.35 * segments.mean(axis=1))
            else:
                along_slope.append(votes.mean(axis=1))
        scores = np.asarray(along_slope)
        flanks.append(scores if filtered else scores.max(axis=0))
    support = 0.60 * np.minimum(*flanks) + 0.40 * np.maximum(*flanks)
    if filtered:
        # A trace must approach the axis with a compatible slope on both sides.
        support = support.max(axis=0)
    peaks_left = support >= np.r_[-1.0, support[:-1]]
    peaks_right = support > np.r_[support[1:], -1.0]
    candidates = np.flatnonzero((support >= 0.34) & peaks_left & peaks_right)
    peaks = []
    for i in sorted(candidates, key=lambda idx: -support[idx]):
        if all(abs(i - j) > 3 for j in peaks):
            peaks.append(int(i))
    return [dict(y=int(ys[i]), elevation_m=axis.elevation(int(ys[i])),
                 support=round(float(support[i]), 4)) for i in sorted(peaks)]
