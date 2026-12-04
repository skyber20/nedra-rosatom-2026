from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .raster import Axis, neutral_ink, strip_box


@dataclass
class Symbols:
    boxes: np.ndarray
    shapes: np.ndarray
    sizes: np.ndarray


def symbols(ink, origin=(0, 0), keep_edges=False, annotation_mask=None):
    """Compare individual strokes independently of hatch spacing and position."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats((ink >= 25).astype(np.uint8))
    boxes, shapes, sizes = [], [], []
    for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        on_edge = x == 0 or y == 0 or x + w == ink.shape[1] or y + h == ink.shape[0]
        if area < 2 or w > 105 or h > 75 or (on_edge and not keep_edges):
            continue
        glyph = (labels[y:y+h, x:x+w] == label).astype(np.float32)
        if annotation_mask is not None and np.any(annotation_mask[y:y+h, x:x+w] & (glyph > 0)):
            continue
        ratio = 20 / max(w, h)
        sw, sh = max(1, round(w * ratio)), max(1, round(h * ratio))
        glyph = cv2.resize(glyph, (sw, sh), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((24, 24), np.float32)
        px, py = (24 - sw) // 2, (24 - sh) // 2
        canvas[py:py+sh, px:px+sw] = glyph
        shape = cv2.GaussianBlur(canvas, (3, 3), 0.75).ravel()
        shapes.append(shape / max(np.linalg.norm(shape), 1e-8))
        boxes.append([x + origin[0], y + origin[1], x + w + origin[0], y + h + origin[1]])
        sizes.append(max(w, h))
    return Symbols(np.array(boxes, int).reshape(-1, 4), np.array(shapes, np.float32).reshape(-1, 576),
                   np.array(sizes, np.float32))


@dataclass
class Swatch:
    title: str
    base: str
    details: list
    box: list
    strokes: Symbols


def gallery(image, spec):
    samples = []
    for title, base, details, box in spec["rocks"]:
        ink = neutral_ink(image.crop(box))
        strokes = symbols(ink)
        if not len(strokes.boxes):
            strokes = symbols(ink, keep_edges=True)
        if not len(strokes.boxes):
            raise ValueError(f"No sample strokes in {title}")
        samples.append(Swatch(title, base, details, box, strokes))
    return samples


def crop_boxes(axis, top, bottom, size):
    """Several native-resolution crops on each side, all inside the given y interval."""
    inner = min(7, int((bottom - top) * 0.14))
    lo, hi = int(np.ceil(top)) + inner, int(np.ceil(bottom)) - inner
    if hi <= lo:
        return []
    h = min(76, hi - lo)
    starts = sorted({lo, (lo + hi - h) // 2, hi - h})
    boxes = []
    for y in starts:
        x = round(axis.x(y + h / 2))
        for a, b in [(-205, -95), (-126, -15), (26, 137), (100, 211)]:
            box = [max(0, x + a), max(0, y), min(size[0], x + b), min(size[1], y + h)]
            if box[2] > box[0] and box[3] > box[1]:
                boxes.append(box)
    return boxes


def _marker_hits(ink, template, offset):
    """Multiscale normalized correlation, with suppression across scales."""
    hits = []
    for scale in (0.7, 1.0, 1.4, 1.9, 2.5):
        w, h = [max(2, round(v * scale)) for v in template.shape[::-1]]
        if w > ink.shape[1] or h > ink.shape[0]:
            continue
        sample = cv2.resize(template, (w, h), interpolation=cv2.INTER_LINEAR)
        if sample.std() < 1:
            continue
        scores = cv2.matchTemplate(ink, sample, cv2.TM_CCOEFF_NORMED)
        maxima = cv2.dilate(scores, np.ones((5, 9), np.uint8))
        yy, xx = np.where((scores >= 0.72) & (scores == maxima))
        for y, x in zip(yy.tolist(), xx.tolist()):
            hits.append((float(scores[y, x]), x + offset[0] + w//2, y + offset[1] + h//2, w, h))
    picked = []
    for hit in sorted(hits, reverse=True):
        _, x, y, w, _ = hit
        if all(abs(y - v[2]) > 3 or abs(x - v[1]) > min(w, v[3]) / 2 for v in picked):
            picked.append(hit)
    return picked


class WellTextures:
    def __init__(self, image: Image.Image, axis: Axis, samples, legend: Image.Image, markers, filtered):
        self.axis, self.size, self.samples = axis, image.size, samples
        bounds = strip_box(image, axis, 218, 8)
        strip = image.crop(bounds)
        ink = neutral_ink(strip)
        annotation_mask = None
        if filtered:
            rgb = np.asarray(strip)
            chroma = rgb.max(axis=2) - rgb.min(axis=2)
            # A local excess of color marks a colored stroke even on uniformly tinted paper.
            excess = cv2.subtract(chroma, cv2.medianBlur(chroma, 15))
            annotation_mask = cv2.dilate((excess > 22).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        self.glyphs = symbols(ink, bounds[:2], annotation_mask=annotation_mask)
        self.affinities = []
        # Cache pairwise similarities once. An interval selects glyphs from these matrices.
        for sample in samples:
            proto = sample.strokes
            shape = np.einsum("if,jf->ij", self.glyphs.shapes, proto.shapes)
            ratio = np.log2(self.glyphs.sizes[:, None] / proto.sizes[None, :])
            # Ignore a common rendering-scale change, penalize implausible size changes.
            outside = np.maximum(0, np.maximum(-0.55 - ratio, ratio - 1.40))
            self.affinities.append(shape * np.exp(-0.8 * outside**2))
        marker_ink = np.where(annotation_mask, 0, ink).astype(np.uint8) if filtered else ink
        self.markers = [(m, _marker_hits(marker_ink, neutral_ink(legend.crop(m["box"])), bounds[:2]))
                        for m in markers]

    def _details(self, sample, boxes):
        details = set(sample.details)
        evidence = []
        for marker, hits in self.markers:
            if "bases" in marker and sample.base not in marker["bases"]:
                continue
            local = []
            for hit in hits:
                _, x, y, w, h = hit
                if any(a <= x-w//2 and x-w//2+w <= c and b <= y-h//2 and y-h//2+h <= d
                       for a, b, c, d in boxes):
                    local.append(hit)
            if marker.get("aligned_dashes"):
                local = self._aligned_dashes(local)
            if local:
                details.add(marker["id"])
                score, x, y, _, _ = max(local)
                evidence.append({"id": marker["id"], "xy": [x, y], "ncc": round(score, 4)})
        return sorted(details), evidence

    def _aligned_dashes(self, hits):
        # Two correlation peaks on the same continuous contact are not two dashes.
        a, b, c, d = self.glyphs.boxes.T
        widths, heights = c - a, d - b
        dashes = {}
        for hit in hits:
            _, x, y, w, _ = hit
            possible = ((a <= x) & (x < c) & (b-1 <= y) & (y < d+1) &
                        (widths >= w*0.55) & (widths <= w*1.9) & (widths >= 7*heights))
            for idx in np.flatnonzero(possible):
                if idx not in dashes or hit[0] > dashes[idx][0]:
                    dashes[idx] = hit
        return [v for v in dashes.values() if any(abs(v[2]-u[2]) <= 2 and
                max(v[3], u[3]) < abs(v[1]-u[1]) < 4*max(v[3], u[3]) for u in dashes.values())]

    def classify(self, top, bottom):
        boxes = crop_boxes(self.axis, top, bottom, self.size)
        coords = self.glyphs.boxes
        selected = np.zeros(len(coords), bool)
        crops = []
        for a, b, c, d in boxes:
            inside = ((coords[:, 0] >= a) & (coords[:, 1] >= b) &
                      (coords[:, 2] <= c) & (coords[:, 3] <= d))
            selected |= inside
            crops.append({"box": [a, b, c, d], "symbols": int(inside.sum())})
        ranked = []
        if selected.any():
            for index, affinity in enumerate(self.affinities):
                matches = affinity[selected]
                # Fit both ways: observed marks need an explanation and a complex swatch needs evidence.
                precision = matches.max(axis=1).mean()
                recall = matches.max(axis=0).mean()
                score = 2 * precision * recall / max(precision + recall, 1e-8)
                ranked.append((float(score), index))
        candidates = []
        for score, index in sorted(ranked, key=lambda pair: -pair[0])[:2]:
            sample = self.samples[index]
            details, evidence = self._details(sample, boxes)
            candidates.append({"title": sample.title, "base": sample.base, "details": details,
                               "similarity": round(score, 5), "legend_box": sample.box,
                               "marker_hits": evidence})
        return {"top_y": top, "bottom_y": bottom, "crops": crops, "symbols": int(selected.sum()),
                "candidates": candidates}
