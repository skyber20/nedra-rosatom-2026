"""Признаки чертежа и привязка распознанных надписей к стволам."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image

from find_wellheads import detect, downward_collars
from .recognition import is_elevation, well_identifier, well_labels


@dataclass
class Head:
    x: int
    y: int
    size: int
    similarity: float | None = None
    label: tuple | None = None
    triangle_orientation: str | None = None


def runs(indices, gap=1):
    return [g for g in np.split(indices, np.where(np.diff(indices) > gap)[0] + 1) if len(g)]


def clamp(box, size):
    x0, y0, x1, y1 = map(round, box)
    w, h = size
    return (max(0, min(w-1, x0)), max(0, min(h-1, y0)),
            min(w, max(min(w-1, x0)+1, x1, 1)), min(h, max(min(h-1, y0)+1, y1, 1)))


class Drawing:
    def __init__(self, source):
        self.size = source.size
        preview = source.convert("L")
        preview.thumbnail((1800, 1600))
        self.gray = np.asarray(preview)
        self.sx, self.sy = source.width / preview.width, source.height / preview.height
        # Keep thin, pale plan baselines that area resampling can turn almost white.
        gray = np.asarray(source.convert("L"))
        yi = np.floor(np.arange(preview.height)*self.sy).astype(int)
        xi = np.floor(np.arange(preview.width)*self.sx).astype(int)
        pooled = np.minimum.reduceat(np.minimum.reduceat(gray, yi, axis=0), xi, axis=1)
        self.plan_ink = pooled < 180
        ink = self.gray < 135
        h, w = ink.shape
        xs = np.flatnonzero(ink.sum(0) > max(4, .055*h))
        ys = np.flatnonzero(ink.sum(1) > max(4, .065*w))
        self.bounds = (0, 0, w-1, h-1)
        if len(xs) and len(ys) and xs[-1]-xs[0] > .18*w and ys[-1]-ys[0] > .18*h:
            self.bounds = tuple(map(int, (xs[0], ys[0], xs[-1], ys[-1])))
        # A vector PDF can leave wide blank margins. One strong vertical in a
        # title block must not make us discard lighter geology elsewhere.
        px = np.flatnonzero(self.plan_ink.sum(0) > max(3, .012*h))
        py = np.flatnonzero(self.plan_ink.sum(1) > max(3, .012*w))
        if len(px) and len(py):
            a, b, c, d = self.bounds
            self.bounds = (min(a, int(px[0])), min(b, int(py[0])),
                           max(c, int(px[-1])), max(d, int(py[-1])))
        visible = pooled < 222
        px, py = np.flatnonzero(visible.sum(0) >= 2), np.flatnonzero(visible.sum(1) >= 2)
        if len(px) and len(py):
            a, b, c, d = self.bounds
            self.bounds = (min(a, int(px[0])), min(b, int(py[0])),
                           max(c, int(px[-1])), max(d, int(py[-1])))
        x0, y0, x1, y1 = self.bounds
        self.frame = self.native((x0-4, y0-4, x1+5, y1+5))
        fw, fh = x1-x0, y1-y0
        # The left wall of the stamp reaches the bottom frame, unlike adjacent assay tables.
        band = self.plan_ink[int(y0+.82*fh):max(int(y0+.82*fh)+1, y1-2)]
        foot = self.plan_ink[max(y0, y1-max(6, round(.03*fh))):max(y0+1, y1-2)]
        near_bottom = foot.mean(0) > .83 if len(foot) else np.zeros(w, dtype=bool)
        borders = np.flatnonzero(near_bottom & (band.mean(0) > .5))
        borders = borders[(borders > x0+.37*fw) & (borders < x1-.05*fw)]
        left = int(borders[0]) if len(borders) else int(x0+.60*fw)
        column = self.plan_ink[:, max(0, left-2):left+3].any(1)
        top = y1-4
        while top > y0 and column[top]:
            top -= 1
        wall = .06*fh < y1-top < .48*fh
        if not wall:
            top = int(y0+.68*fh)
        self.stamp_grid = (max(0, left-2), max(0, top-2), min(w, x1+1), min(h, y1+1))
        grid = self.plan_ink[max(0, top):y1+1, left:x1+1]
        rules = runs(np.flatnonzero(grid.mean(1) > .78), 2) if grid.size else []
        self.has_stamp = bool(len(borders) and wall and len(rules) >= 3)
        self.stamp = self.native((left-8, top-12, x1+5, y1+5))

    def native(self, box):
        x0, y0, x1, y1 = box
        return clamp((x0*self.sx, y0*self.sy, x1*self.sx, y1*self.sy), self.size)

    def plan_candidates(self, heads, box=None):
        """Ищем тонкие горизонтали с пустым полем сверху и снизу в нижней части листа."""
        x0, y0, x1, y1 = self.bounds
        if box is not None:
            x0, y0 = max(x0, round(box[0]/self.sx)), max(y0, round(box[1]/self.sy))
            x1, y1 = min(x1, round(box[2]/self.sx)), min(y1, round(box[3]/self.sy))
        fw, fh = x1-x0, y1-y0
        if min(fw, fh) < 30:
            return []
        xs = [p.x / self.sx for p in heads]
        top = max(int(y0+.42*fh), round(max((p.y for p in heads), default=0)/self.sy)+5)
        ink = self.plan_ink
        scored = []
        for y in range(max(5, top), min(y1-5, ink.shape[0]-6)):
            row = ink[y, x0+4:x1-3]
            margin = ink[[y-5, y-3, y+3, y+5], x0+4:x1-3]
            groups = runs(np.flatnonzero(row), max(3, round(.006*fw)))
            segments = []
            for group in groups:
                a, b = int(group[0]), int(group[-1])+1
                if b-a < .12*fw or len(group)/(b-a) < .67 or margin[:, a:b].mean() > .15:
                    continue
                if self.has_stamp and y*self.sy > self.stamp[1] and (x0+4+a)*self.sx >= self.stamp[0]-.015*fw*self.sx:
                    continue
                segments.append((x0+4+a, x0+4+b))
            if not segments:
                continue
            hits = sum(any(a-.015*fw <= x <= b+.015*fw for a, b in segments) for x in xs)
            if xs and not hits:
                continue
            coverage = sum(b-a for a, b in segments)/fw
            score = hits/max(1, len(xs)) + .75*coverage + .22*(y-y0)/fh
            scored.append((score, y, segments))
        result = []
        for _, y, segments in sorted(scored, reverse=True):
            if any(abs(y*self.sy-r["y_px"]) < max(12, .035*fh*self.sy) for r in result):
                continue
            bounds = [[round(a*self.sx), round(b*self.sx)] for a, b in segments]
            result.append({"y_px": round(y*self.sy), "x_intervals_px": bounds,
                           "gaps_px": [[a[1], b[0]] for a, b in zip(bounds, bounds[1:])
                                       if b[0]-a[1] > .025*fw*self.sx]})
            if len(result) == 3:
                break
        return result


def tile_ranges(start, end, length, overlap):
    current = start
    while current < end:
        yield current, min(end, current + length)
        if current + length >= end:
            break
        current = min(current + length - overlap, end - length)


def geometric_heads(source, frame):
    x0, y0, x1, y1 = frame
    crop = source.crop(frame).convert("L")
    scale = min(2.5, max(1., 3300/max(crop.size)))
    if scale > 1:
        crop = crop.resize((round(crop.width*scale), round(crop.height*scale)), Image.Resampling.BILINEAR)
        # После уменьшения скана тонкие оси становятся светло-серыми.
        # Усиливаем их только на поисковой копии, оставляя белый фон белым.
        crop = crop.point([max(0, round(255-(255-value)*1.5)) for value in range(256)])
    result = []
    for p in detect(crop):
        box = p["triangle_bbox_px"]
        result.append(Head(x0+round(p["x_px"]/scale), y0+round(p["y_px"]/scale),
                           max(3, round((box[3]-box[1])/scale)), float(p["similarity"]),
                           triangle_orientation=p["triangle_orientation"]))
    return result


def surface_rows(heads, height):
    rows = []
    for p in sorted(heads, key=lambda h: h.y):
        if not rows or p.y-rows[-1][-1].y > max(6*p.size, .12*height):
            rows.append([])
        rows[-1].append(p)
    return rows


def underlined_label(source, anchor, ocr):
    """Use either readable row to locate a printed underline and reread the two-line header."""
    h = anchor.height
    x = anchor.cx
    if h < 5:
        return None
    lower = is_elevation(anchor)
    near = anchor.box[1]-.45*h if lower else anchor.box[3]+.10*h
    bounds = clamp((x-3.7*h, near-.45*h, x+3.7*h, near+.35*h), source.size)
    ink = np.asarray(source.crop(bounds).convert("L")) < 160
    lines = []
    for dy, row in enumerate(ink):
        for part in runs(np.flatnonzero(row)):
            left, right = bounds[0]+int(part[0]), bounds[0]+int(part[-1])+1
            center = (left+right)/2
            if 1.35*h <= right-left <= 6.5*h and abs(center-x) < .60*h:
                baseline = bounds[1]+dy
                lines.append((abs(center-x)+abs(baseline-near), left, baseline, right))
    if not lines:
        return None
    _, left, baseline, right = min(lines)
    candidates = []
    if lower:
        box = clamp((left-.34*h, baseline-1.42*h, right+.34*h, baseline), source.size)
        for zoom in (1, 1.5):
            _, words = ocr.read(source, box, psm=7, zoom=zoom)
            for pair in well_labels([*words, anchor]):
                if pair[2] == anchor:
                    if pair[1].confidence >= 80:
                        return pair
                    candidates.append(pair)
    # Reading both rows preserves descenders in letter prefixes and separates
    # an elevation from the collar symbol that block OCR can join to its digits.
    center = (left+right)/2
    box = clamp((center-4*h, baseline-1.65*h, center+4*h, baseline+2.1*h), source.size)
    _, words = ocr.read(source, box, psm=6, zoom=1.5)
    candidates.extend(well_labels(words))
    confident = [v for v in candidates if min(v[1].confidence, v[2].confidence) >= 52]
    if candidates and not confident:
        evidence = {(v[0].casefold(), v[2].text.replace(",", ".")) for v in candidates}
        _, words = ocr.read(source, box, psm=11, zoom=2)
        confident = [v for v in well_labels(words) if (v[0].casefold(), v[2].text.replace(",", ".")) in evidence
                     and min(v[1].confidence, v[2].confidence) >= 52]
    return max(confident, key=lambda v: min(v[1].confidence, v[2].confidence), default=None)


def same_word(word, others):
    return any(abs(word.cx-v.cx) < .6*word.height and abs(word.box[1]-v.box[1]) < .5*word.height
               for v in others)


def header_evidence(source, frame, heads, ocr):
    x0, y0, x1, y1 = frame
    height = y1-y0
    # A steep or disconnected surface can expose only a subset of the downward
    # signs. Preserve the sheet-wide label search on these drawings.
    rows = surface_rows(heads, height) if any(p.triangle_orientation != "down" for p in heads) else []
    if rows:
        bands = []
        for row in rows:
            symbol = np.median([p.size for p in row])
            bands.append((max(y0, round(row[0].y - max(12*symbol, height*.038))),
                          min(y1, round(row[-1].y + max(2*symbol, height*.006)))))
    else:
        bands = [(y0, y1)]
    word_pairs, anchors = [], []
    tile_width = max(220, min(1550, round((x1-x0)*.65)))

    def read_tiles(boxes, **options):
        if callable(getattr(type(ocr), "read_many", None)):
            return ocr.read_many(source, boxes, **options)
        return [ocr.read(source, box, **options) for box in boxes]

    for a, b in bands:
        boxes = [(xa, ya, xb, yb) for ya, yb in tile_ranges(a, b, 880, 140)
                 for xa, xb in tile_ranges(x0, x1, tile_width, max(40, tile_width//8))]
        for (xa, ya, xb, yb), (_, words) in zip(boxes, read_tiles(boxes, zoom=2), strict=True):
            # At an interior tile edge OCR can confidently read only the last
            # digits of a number. An overlapping tile contains the full word.
            whole_words = [word for word in words
                           if (xa == x0 or word.box[0] > xa+2)
                           and (xb == x1 or word.box[2] < xb-2)
                           and (ya == a or word.box[1] > ya+2)
                           and (yb == b or word.box[3] < yb-2)]
            word_pairs.extend(well_labels(whole_words))
            anchors.extend(word for word in whole_words if word.confidence >= 75
                           and (is_elevation(word) or well_identifier(word)))
    # Search all rows even where the geometry pass found no triangles.
    if rows:
        boxes = [(xa, ya, xb, yb) for ya, yb in tile_ranges(y0, y1, 1500, 170)
                 for xa, xb in tile_ranges(x0, x1, 2250, 200)]
        for _, wide in read_tiles(boxes, max_side=1550):
            for pair in well_labels(wide):
                if min(pair[1].confidence, pair[2].confidence) >= 55:
                    word_pairs.append(pair)
    seen = {True: [], False: []}
    for _, upper, lower in word_pairs:
        if min(upper.confidence, lower.confidence) >= 80:
            seen[False].append(upper)
            seen[True].append(lower)
    for word in sorted(anchors, key=lambda word: -word.confidence):
        role = is_elevation(word)
        if same_word(word, seen[role]):
            continue
        seen[role].append(word)
        recovered = underlined_label(source, word, ocr)
        if recovered:
            word_pairs.append(recovered)
            seen[False].append(recovered[1])
            seen[True].append(recovered[2])
    return word_pairs


@lru_cache(maxsize=1)
def _header_templates():
    from find_wellheads import triangle_templates
    return tuple(triangle_templates())


def nearby_stem(source, label):
    _, top, lower = label
    if min(top.confidence, lower.confidence) < 52:
        return None
    h = max(5, top.height, lower.height)
    x, y = lower.cx, lower.box[3]
    context = clamp((x-4.5*h, y-.2*h, x+4.5*h, y+9*h), source.size)
    gray = np.asarray(source.crop(context).convert("L"))
    center = x-context[0]
    box = clamp((center-2.4*h, y-context[1], center+2.4*h, y-context[1]+4.5*h), (gray.shape[1], gray.shape[0]))
    matches = [m for m, _ in downward_collars(gray, box) if abs(m.x_px-center) <= 1.25*h]
    if matches:
        match = min(matches, key=lambda m: (abs(m.x_px-center)/h + .15*m.bbox_px[1]/h, -m.similarity))
        return Head(context[0]+match.x_px, context[1]+match.base_y_px, match.bbox_px[3]-match.bbox_px[1],
                    match.similarity, label, "down")
    box = clamp((x-2.4*h, y, x+2.4*h, y+7*h), source.size)
    native = np.asarray(source.crop(box).convert("L"))
    ink = native < 165
    # A dashed borehole may have no continuous dark run underneath the label.
    # Anchor its axis to the printed triangle and check support across several dashes.
    hits = []
    try:
        import cv2
    except ImportError:
        templates = ()
    else:
        templates = _header_templates()
    native_float = native.astype(np.float32)
    for template in templates:
        th, tw = template.shape
        if th > native.shape[0] or tw > native.shape[1]:
            continue
        scores = cv2.matchTemplate(native_float, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (ix,iy) = cv2.minMaxLoc(scores)
        xx, yy = ix+tw//2, iy+th
        below = ink[yy:min(len(ink), yy+3*h), max(0,xx-2):xx+3]
        if (score >= .77 and abs(xx+box[0]-x) <= 1.65*h and len(below) >= h
                and below.any(1).mean() >= .52):
            hits.append((score, xx, yy, th))
    if hits:
        score, xx, yy, th = max(hits)
        return Head(box[0]+xx,box[1]+yy,th,score,label)
    length = max(10, round(1.8*h))
    if ink.shape[0] <= length:
        return None
    sums = np.pad(ink.cumsum(0, dtype=np.int32), ((1, 0), (0, 0)))
    ys, xs = np.where(sums[length:] - sums[:-length] >= .96*length)
    if not len(xs):
        return None
    rank = np.abs(xs + box[0] - x)/h + .32*ys/h
    best = rank.argmin()
    return Head(int(box[0]+xs[best]), int(box[1]+ys[best]), h, label=label)


def match_headers(source, heads, labels, ocr):
    for p in heads:
        if any(min(a.confidence, b.confidence) >= 80 and abs(p.x-b.cx) < 2.5*max(a.height,b.height) and
               -b.height*.5 < p.y-b.box[3] < 5*b.height for _,a,b in labels):
            continue
        box = clamp((p.x-9*p.size, p.y-13*p.size, p.x+9*p.size, p.y+1), source.size)
        _, words = ocr.read(source, box, psm=6, zoom=1.5)
        labels.extend(well_labels(words))
    unique = []
    for label in sorted(labels, key=lambda v: -min(v[1].confidence, v[2].confidence)):
        _, a, _ = label
        if not any(abs(a.cx-u[1].cx) < a.height*.75 and abs(a.box[1]-u[1].box[1]) < a.height*.65
                   for u in unique):
            unique.append(label)
    edges = []
    for i, p in enumerate(heads):
        for j, (_, a, b) in enumerate(unique):
            h = max(a.height, b.height, 1)
            dx, dy = abs(p.x-b.cx)/h, (p.y-b.box[3])/h
            if dx <= 3.0 and -.6 <= dy <= 5.0:
                edges.append((dx + .32*abs(dy-1.25), i, j))
    used = set()
    for _, i, j in sorted(edges):
        if heads[i].label is None and j not in used:
            heads[i].label = unique[j]
            used.add(j)
    for j, label in enumerate(unique):
        if j in used:
            continue
        head = nearby_stem(source, label)
        if head and not any(abs(p.x-head.x) < .8*head.size and abs(p.y-head.y) < 3*head.size for p in heads):
            heads.append(head)
    # Only reopen missing or unusually short IDs. A complete shorter well number
    # is retained unless a longer local reading corroborates its suffix.
    lengths = [len(p.label[0]) for p in heads if p.label and p.label[0].isdigit()]
    typical = int(np.median(lengths)) if lengths else 0
    for p in heads:
        old = p.label[0] if p.label else None
        if old and (not old.isdigit() or len(old) >= typical):
            continue
        taken = {q.label[0] for q in heads if q is not p and q.label and abs(q.x-p.x)<7*p.size
                 and abs(q.y-p.y)<5*p.size}
        h = p.size
        box = clamp((p.x-5*h,p.y-10*h,p.x+5*h,p.y+1),source.size)
        readings = {}
        for psm in (11,6):
            _, words = ocr.read(source,box,lang="eng",psm=psm,zoom=2)
            possible = []
            for entry in well_labels(words):
                ident, upper, lower = entry
                if ident in taken or (old and len(ident)<=len(old)):
                    continue
                dx, dy = abs(lower.cx-p.x)/h, (p.y-lower.box[3])/h
                if upper.confidence >= 66 and lower.confidence >= 50 and dx <= 2.4 and -.35 <= dy <= 5:
                    if old and not ident.endswith(old):
                        # A single recognised interior digit needs agreement of two
                        # block-segmentation modes on the full ID and the elevation.
                        signature = (ident, lower.text.replace(",", "."))
                        observations = readings.setdefault(signature, set())
                        observations.add(psm)
                        if len(old)>2 or old not in ident or len(observations)<2:
                            continue
                    possible.append((dx+.16*abs(dy-1.6), entry))
            if possible:
                p.label = min(possible,key=lambda v:v[0])[1]
                break
    return sorted(heads, key=lambda p: (p.x, p.y))
