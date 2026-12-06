"""Bounded lateral searches for the two native lithology samples of one well interval."""

from dataclasses import dataclass, field
from enum import Enum
from io import BytesIO
from math import ceil, floor

import numpy as np
from PIL import Image

from experiments.well_contacts.extract import axis_x
from .interval_crops import contact_y
from .interval_shapes import (
    first_internal_contact,
    gallery_glyphs,
    glyph_agreement,
    glyphs,
    inside_rectangle,
    keep_outside_logs,
    logging_regions,
    printed_ink,
    stroke_evidence,
)

VERSION = "bounded-contacts-v1"
MAX_COLUMNS = 305
SHAFT_MARGIN = 13
MIN_GALLERY_MATCH = 0.82


class State(str, Enum):
    LEFT = "scan_left"
    RIGHT = "scan_right"
    SELECT = "select"
    READY = "ready"
    EMPTY = "no_readable_patch"


def request_gallery(directory, legend):
    """Use exactly the symbols on the gallery sent to the visual reader. Custom legends can use repeated texture."""
    from .legend_reference import SERIES_CATALOGS
    from .records import read_json
    from .visual_reader import id_legend

    catalog = SERIES_CATALOGS.get((legend.get("source_sha256"), legend.get("page")))
    if not catalog or (
        legend.get("swatches")
        and legend["swatches"]["sha256"] != read_json(catalog)["swatches"]["sha256"]
    ):
        return None
    data, codes = id_legend(directory, legend)
    with Image.open(BytesIO(data)) as card:
        return gallery_glyphs(card, codes)


@dataclass
class Patch:
    box: tuple
    glyph: tuple
    score: float
    features: np.ndarray
    roof_max: float
    base_min: float
    side: str

    def record(self):
        return dict(
            box=list(self.box),
            glyph=list(self.glyph),
            side=self.side,
            roof_max=self.roof_max,
            base_min=self.base_min,
        )


@dataclass
class Scan:
    side: str
    stop: str = "column_limit"
    searched: int = 0
    reachable: int = 0
    logging_bands: int = 0
    logging_marks_rejected: int = 0
    sources: list = field(default_factory=list)
    patches: list = field(default_factory=list)

    def record(self):
        return dict(
            stop=self.stop,
            searched_columns=self.searched,
            reachable_columns=self.reachable,
            contacts=self.sources,
            candidates=len(self.patches),
            logging_bands=self.logging_bands,
            logging_marks_rejected=self.logging_marks_rejected,
        )


def _predicted(endpoint, track_index, tracks, xs, origin):
    if track_index is None:
        return np.full(len(xs), endpoint["source_px"][1]), np.zeros(len(xs), bool)
    return contact_y(endpoint, xs, tracks, origin)


def _edge(ink, guide, known, columns, top, radius, tolerance, *, roof, anchored):
    """Only printed continuous ink can extend beyond the end of a sampled U-Net contact."""
    native, ambiguous = stroke_evidence(
        ink, guide, columns, top, radius, tolerance, roof=roof, min_length=8
    )
    if ambiguous:
        return np.empty(0), "ambiguous"
    if native is not None and anchored:
        inner = native[1 if roof else 0]
        size = len(inner)
        clamp = np.maximum if roof else np.minimum
        edge = np.where(known[:size], clamp(inner, guide[:size]), inner)
        return edge, "printed"
    if not anchored or not known[0]:
        return np.empty(0), "unresolved"
    # Dashed contacts often have no single continuous ink component. Accept a
    # sampled U-Net trace only while both measured samples and local ink support it.
    rows = np.rint(guide).astype(int)[None, :] - top + np.arange(-3, 4)[:, None]
    valid = (rows >= 0) & (rows < ink.shape[0])
    visible = (ink[rows.clip(0, ink.shape[0] - 1), columns] & valid).any(axis=0)
    unsupported = np.flatnonzero(~known)
    size = int(unsupported[0]) if len(unsupported) else len(guide)
    if len(visible) >= 6:
        gaps = np.flatnonzero(~np.lib.stride_tricks.sliding_window_view(visible, 6).any(axis=1))
        if len(gaps):
            size = min(size, int(gaps[0]))
    return guide[:size], "sampled"


def _candidate_windows(ink, xmin, ymin, xs, upper, lower, gallery, side, logs):
    boxes, features = glyphs(ink)
    if not boxes:
        return [], 0
    native = np.asarray(boxes) + np.array([xmin, ymin, xmin, ymin])
    inside_x = (native[:, 0] >= xs[0]) & (native[:, 2] <= xs[-1] + 1)
    if not inside_x.any():
        return [], 0
    native, features = native[inside_x], features[inside_x]
    known_gallery = gallery is not None and len(gallery) > 0
    matches = glyph_agreement(features, gallery) if known_gallery else np.ones(len(native))
    eligible = matches >= MIN_GALLERY_MATCH
    native, features, matches = native[eligible], features[eligible], matches[eligible]
    windows = {}
    rejected = 0
    for i, shape in enumerate(native):
        mark = tuple(map(int, shape))
        box = inside_rectangle(mark, xs, upper, lower)
        if box and logs:
            box = keep_outside_logs(box, mark, logs)
            if box is None:
                rejected += 1
        if box is None or box in windows:
            continue
        x, y, right, bottom = box
        contained = (
            (native[:, 0] > x) & (native[:, 1] > y) & (native[:, 2] < right) & (native[:, 3] < bottom)
        )
        evidence = features[contained]
        if not known_gallery:
            # With no indexed legend, require a repeated form inside this rectangle.
            if np.count_nonzero(glyph_agreement(evidence, features[i : i + 1]) >= 0.9) < 2:
                continue
        span = slice(x - xs[0], right - xs[0])
        score = (
            float(matches[i])
            + 0.025 * min(len(evidence), 12)
            + 0.002 * min(40, max(mark[2] - mark[0], mark[3] - mark[1]))
        )
        windows[box] = Patch(
            box, mark, score, evidence, float(upper[span].max()), float(lower[span].min()), side
        )
    return list(windows.values()), rejected


def _side(image, part, well, ends, tracks, indices, gallery, direction):
    side = "left" if direction < 0 else "right"
    scan = Scan(side)
    left, top, right, bottom = part["source_bbox_px"]
    ox, oy = part["image_origin_px"]
    xy = np.array([e["source_px"] for e in ends])
    thickness = xy[1, 1] - xy[0, 1]
    if thickness <= 0 or (indices[0] is not None and indices[0] == indices[1]):
        scan.stop = "pinchout"
        return scan
    axis_edge = floor(min(xy[:, 0])) if direction < 0 else ceil(max(xy[:, 0]))
    start = axis_edge + direction * SHAFT_MARGIN
    panel_limit = left if direction < 0 else right - 1
    count = min(MAX_COLUMNS, direction * (panel_limit - start) + 1)
    if count < MAX_COLUMNS:
        scan.stop = "panel_edge"
    if count < 8:
        return scan
    xs = start + direction * np.arange(count)
    # Include the approach from the marked well. Decline an unsupported jump over a tip.
    approach = axis_edge + direction * np.arange(SHAFT_MARGIN + 1)
    predictions = [_predicted(e, i, tracks, xs, (left, top)) for e, i in zip(ends, indices)]
    near = [_predicted(e, i, tracks, approach, (left, top)) for e, i in zip(ends, indices)]
    if np.any(near[0][0] >= near[1][0]):
        scan.stop = "pinchout"
        return scan
    radius = min(12, max(2, int(thickness // 3)))
    tolerance = min(5, max(1, thickness * 0.15))
    guides = [p[0] for p in predictions]
    y0 = max(top, floor(min(g.min() for g in guides)) - radius - 2)
    y1 = min(bottom, ceil(max(g.max() for g in guides)) + radius + 3)
    if y0 >= y1:
        scan.stop = "panel_edge"
        return scan
    ys = np.arange(y0, y1) - top
    axes = dict(part["sampling_axes"])
    own = axis_x(axes[well["id"]], ys) + left
    if np.any(direction * (start - own) < 8):
        scan.stop = "shaft_clearance"
        return scan
    for key, axis in axes.items():
        if key == well["id"]:
            continue
        peer = axis_x(axis, ys) + left
        separation = direction * (peer - own)
        if np.all(separation < 0):
            continue
        if np.any(separation <= 0):
            scan.stop = "crossing_shafts"
            return scan
        middle = (own + peer) * 0.5
        limit = ceil(middle.max()) if direction < 0 else floor(middle.min())
        available = max(0, direction * (limit - start) + 1)
        if available < count:
            count, scan.stop = available, "neighbor_midpoint"
    scan.searched = count
    if count < 8:
        return scan
    xs = xs[:count]
    xmin, xmax = int(xs.min()), int(xs.max())
    pixels = image.crop((xmin - left + ox, y0 - top + oy, xmax + 1 - left + ox, y1 - top + oy)).convert(
        "RGB"
    )
    rgb = np.asarray(pixels)
    ink = printed_ink(rgb)
    edges = []
    for index, ((guide, known), tracked) in enumerate(zip(predictions, indices)):
        if tracked is not None:
            anchored = bool(near[index][1].all())
        else:
            # A collar or toe is a point, not a horizontal geologic contact.
            # Require visible ink back towards the well before using a native continuation.
            anchor_x = axis_edge + direction * np.arange(3, SHAFT_MARGIN + 1)
            center = round(ends[index]["source_px"][1])
            l, r = int(anchor_x.min()), int(anchor_x.max()) + 1
            at, ab = max(top, center - 2), min(bottom, center + 3)
            anchored = False
            if at < ab and l >= left and r <= right:
                near_ink = image.crop(
                    (l - left + ox, at - top + oy, r - left + ox, ab - top + oy)
                ).convert("RGB")
                anchored = bool(printed_ink(np.asarray(near_ink)).any(axis=0).all())
        edge, source = _edge(
            ink,
            guide[:count],
            known[:count],
            xs - xmin,
            y0,
            radius,
            tolerance,
            roof=index == 0,
            anchored=anchored,
        )
        edges.append(edge)
        scan.sources.append(source)
    reachable = min(map(len, edges))
    if reachable < count:
        scan.stop = "ambiguous_contact" if "ambiguous" in scan.sources else "contact_lost"
    upper, lower = (edge[:reachable] for edge in edges)
    tips = np.flatnonzero(lower - upper <= 1)
    if len(tips):
        reachable, scan.stop = int(tips[0]), "pinchout"
    if reachable >= 8:
        inside = first_internal_contact(
            tracks, indices, (left, top), xs[:reachable], upper[:reachable], lower[:reachable]
        )
        if inside < reachable:
            reachable, scan.stop = inside, "internal_contact"
    scan.reachable = reachable
    if reachable >= 8:
        ascending = slice(None, None, direction)
        logs = logging_regions(rgb, xmin, y0, own, direction)
        scan.logging_bands = len(logs)
        scan.patches, scan.logging_marks_rejected = _candidate_windows(
            ink,
            xmin,
            y0,
            xs[:reachable][ascending],
            upper[:reachable][ascending],
            lower[:reachable][ascending],
            gallery,
            side,
            logs,
        )
    return scan


def _best_pair(candidates):
    if not candidates:
        return []
    primary = max(candidates, key=lambda p: p.score)
    second, best = None, 0.0
    for candidate in candidates:
        if candidate is primary:
            continue
        # A second box must contain visible evidence missing from the first one.
        l, t, r, b = primary.box
        x, y, right, bottom = candidate.glyph
        if l <= x and t <= y and right <= r and bottom <= b:
            continue
        novelty = float(1 - glyph_agreement(candidate.features, primary.features).min())
        if novelty >= 0.12 and candidate.score + novelty > best:
            second, best = candidate, candidate.score + novelty
    return [primary] if second is None else [primary, second]


def select_interval(image, part, well, interval, tracks, gallery):
    """LEFT -> RIGHT -> SELECT -> READY or EMPTY; no backward transition or model call."""
    ends = [interval["top"], interval["bottom"]]
    tracks = [] if tracks is None else tracks
    indices = [p.get("track") for p in ends]
    indices = [
        i if i is not None and 0 <= i < len(tracks) and len(tracks[i]) else None for i in indices
    ]
    scans = {}
    for state, direction in ((State.LEFT, -1), (State.RIGHT, 1)):
        scans[state] = _side(image, part, well, ends, tracks, indices, gallery, direction)
    patches = _best_pair(scans[State.LEFT].patches + scans[State.RIGHT].patches)
    final = State.READY if patches else State.EMPTY
    return patches, {
        "version": VERSION,
        "state": final.value,
        "states": [s.value for s in (State.LEFT, State.RIGHT, State.SELECT, final)],
        "sides": {s.side: s.record() for s in scans.values()},
        "patches": [p.record() for p in patches],
    }
