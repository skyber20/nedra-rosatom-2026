"""Locate the two graphical anchors of a near-vertical borehole."""
from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np


@dataclass(frozen=True)
class Head:
    x: int
    y: int
    height: int
    slope: float
    support: float


def _triangle(contour):
    _, _, width, height = cv2.boundingRect(contour)
    if height < 4 or not 0.35 * height <= width <= 1.65 * height:
        return None
    vertices = cv2.approxPolyDP(contour, 0.065 * cv2.arcLength(contour, True), True)
    if len(vertices) != 3:
        return None
    tip, base_a, base_b = sorted(vertices[:, 0].tolist(), key=lambda p: p[1])
    center = (base_a[0] + base_b[0]) / 2
    if abs(base_a[1] - base_b[1]) > 0.24 * height or abs(tip[0] - center) > 0.30 * width:
        return None
    return round(center), max(base_a[1], base_b[1]), height


def find_heads(gray: np.ndarray) -> list[Head]:
    candidates = []
    height, width = gray.shape
    slopes = sorted(np.linspace(-0.16, 0.16, 9), key=abs)
    for level in (185, 225):
        ink = (gray < level).astype(np.uint8)
        contours, hierarchy = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        for contour, family in zip(contours, hierarchy[0]):
            if family[3] < 0:
                continue
            mark = _triangle(contour)
            if mark is None:
                continue
            x, y, h = mark
            dy = np.arange(3, min(6*h, height-y), 2)
            if h > 0.06 * min(height, width) or len(dy) < h:
                continue
            radius = max(1, round(0.075 * h))
            offsets = np.arange(-radius, radius+1)
            best, direction = 0.0, 0.0
            for slope in slopes:
                xx = x + np.rint(slope * dy).astype(int)[:, None] + offsets
                score = ink[(y+dy)[:, None], xx.clip(0, width-1)].max(axis=1).mean()
                if score > best:
                    best, direction = float(score), float(slope)
            if best >= 0.80:
                candidates.append(Head(x, y, h, direction, best))
    heads = []
    for hit in sorted(candidates, key=lambda a: (-a.support, -a.height)):
        if all(hypot(hit.x-a.x, hit.y-a.y) > max(4, 0.55*max(hit.height, a.height)) for a in heads):
            heads.append(hit)
    return sorted(heads, key=lambda a: (a.y, a.x))


def collar_point(gray, head):
    """The axis starts at the ink of the triangle base, just outside its white hole."""
    h, x, y = head.height, head.x, head.y
    arm = np.arange(max(1, round(0.10*h)), max(2, round(0.26*h))+1)
    xx = (x + np.concatenate((-arm, arm))).clip(0, gray.shape[1]-1)
    ys = np.arange(max(0, y-round(0.13*h)), min(gray.shape[0], y+round(0.18*h)+1))
    dark = 255.0-gray[ys[:, None], xx].mean(axis=1)
    if not dark.max():
        return x, y
    peak = dark >= 0.85*dark.max()
    return x, round(float(np.average(ys[peak], weights=dark[peak])))


def _fit(points, initial):
    if len(points) < 3:
        x, y = points[0]
        return x, y, initial
    vx, vy, x, y = cv2.fitLine(np.asarray(points[-12:], np.float32), cv2.DIST_HUBER,
                               0, 0.01, 0.01).ravel()
    slope = float(np.clip(vx / vy, -0.25, 0.25)) if abs(vy) > 0.01 else initial
    return float(x), float(y), slope


def _trace(paper, head):
    """Track a narrow persistent stroke one marker-height at a time."""
    h = head.height
    height, width = paper.shape
    points = [(head.x, head.y)]
    radius = max(2, round(0.36*h))
    offsets = np.arange(-radius, radius+1)
    for top in range(head.y+1, height, h):
        _, last_y = points[-1]
        if top-last_y > 2.6*h:
            break
        ys = np.arange(top, min(top+h, height))
        fit_x, fit_y, slope = _fit(points, head.slope)
        centers = fit_x + slope*(ys-fit_y)
        xx = np.rint(centers).astype(int)[:, None] + offsets
        light = paper[ys[:, None], xx.clip(0, width-1)]
        darkness = np.where((xx >= 0) & (xx < width), np.clip((238.0-light)/115, 0, 1), 0)
        # A horizontal contact occupies only a few rows of this vertical window.
        score = 0.5 * darkness.mean(axis=0) + 0.5 * np.median(darkness, axis=0)
        choice = int(np.argmax(score - 0.17 * abs(offsets) / radius))
        if score[choice] >= 0.35:
            points.append((float(centers.mean()+offsets[choice]), float(ys.mean())))
    return np.asarray(points, dtype=float)


def find_toe(paper: np.ndarray, head: Head) -> tuple[int, int] | None:
    """Require a bilateral cap, shaft above it and a gap in its continuation below."""
    h = head.height
    height, width = paper.shape
    path = _trace(paper, head)
    if len(path) < 3:
        return None
    end_y = path[-1, 1]
    ys = np.arange(max(head.y+2*h, round(end_y-5*h)), min(height-h, round(end_y+3*h)))
    if not len(ys):
        return None
    _, _, last_slope = _fit(path, head.slope)

    def center(y):
        x = np.interp(y, path[:, 1], path[:, 0])
        return np.rint(x + last_slope*np.maximum(y-end_y, 0)).astype(int)

    xs = center(ys)
    arm = np.arange(max(2, round(0.29*h)), max(3, round(0.60*h))+1)
    room = (xs >= arm[-1]) & (xs+arm[-1] < width)
    flank = []
    for sign in (-1, 1):
        xx = xs[:, None] + sign*arm
        flank.append(1 - paper[ys[:, None], xx.clip(0, width-1)].mean(axis=1)/255)
    cap = np.minimum(*flank)
    far = np.arange(h, round(1.7*h)+1)
    outside = np.concatenate((-far, far))
    surroundings = paper[ys[:, None], (xs[:, None]+outside).clip(0, width-1)].mean(axis=1)/255

    def vertical_support(dy):
        yy = ys[:, None] + dy
        xx = center(yy)
        radius = max(1, round(0.10*h))
        around = (xx[:, :, None] + np.arange(-radius, radius+1)).clip(0, width-1)
        line = paper[yy[:, :, None], around].min(axis=2)
        return line < 208

    above = vertical_support(-np.arange(max(2, round(0.5*h)), round(1.5*h)+1)).mean(axis=1)
    below = vertical_support(np.arange(max(2, round(0.15*h)), h+1))
    # A printed digit or a hatch may resume directly below a real gap.
    windows = np.lib.stride_tricks.sliding_window_view(below, max(2, round(0.24*h)), axis=1)
    gap = 1 - windows.mean(axis=2).min(axis=1)
    valid = room & (cap >= 0.22) & (above >= 0.65) & (gap >= 0.8)
    if not valid.any():
        return None
    support = np.where(valid, cap * above * (0.6*gap + 0.4*(1-below.mean(axis=1))) * surroundings, 0.0)
    best = int(support.argmax())
    if support[best] == 0:
        return None
    # Use the middle of a thick cap; the darkest row alone can be either edge.
    peak = (abs(ys-ys[best]) <= max(1, round(0.13*h))) & (support >= 0.75*support[best])
    y = round(float(np.average(ys[peak], weights=support[peak])))
    return int(center(y)), y
