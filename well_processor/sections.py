"""Пространственная разбивка листа. Геометрия вычисляется на маске, координаты — в исходнике."""

from dataclasses import dataclass, field
import re

import numpy as np

from .calibration import ruler_from_words
from .layout import surface_rows, tile_ranges
from .recognition import line_ids, read_scales


@dataclass
class Panel:
    core: tuple
    heads: list = field(default_factory=list)
    box: tuple | None = None
    title: str = ""
    title_box: tuple | None = None
    heading_top: int | None = None
    top: int = 0
    line_ids: list = field(default_factory=list)
    scales: dict = field(default_factory=dict)
    scale_box: tuple | None = None
    scale_text: str = ""
    plans: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    scale_bar: dict | None = None


def union(boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def intervals(mask):
    changes = np.diff(np.r_[False, mask, False].view(np.int8))
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))


def neighborhood(mask, radius, axis, *, every=False):
    if radius <= 0:
        return mask
    view = np.swapaxes(mask, 0, axis)
    padded = np.pad(view, ((radius+1, radius), (0, 0)))
    sums = padded.cumsum(axis=0, dtype=np.int32)
    n = 2*radius+1
    counts = sums[n:] - sums[:-n]
    return np.swapaxes(counts == n if every else counts > 0, 0, axis)


def close_gaps(mask, radius, axis):
    return neighborhood(neighborhood(mask, radius, axis), radius, axis, every=True)


def components(mask):
    """Связные компоненты через смежные горизонтальные интервалы."""
    parent, boxes, areas = [], [], []

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    previous = []
    for y, row in enumerate(mask):
        current = []
        j = 0
        for left, right in intervals(row):
            l, r = int(left), int(right)
            while j < len(previous) and previous[j][1] < l:
                j += 1
            neighbours = set()
            k = j
            while k < len(previous) and previous[k][0] <= r:
                neighbours.add(root(previous[k][2]))
                k += 1
            if neighbours:
                index = min(neighbours)
                b = boxes[index]
                for other in neighbours - {index}:
                    parent[other] = index
                    b = union([b, boxes[other]])
                    areas[index] += areas[other]
                boxes[index] = (min(b[0], l), b[1], max(b[2], r), y+1)
                areas[index] += r-l
            else:
                index = len(parent)
                parent.append(index)
                boxes.append((l, y, r, y+1))
                areas.append(r-l)
            current.append((l, r, index))
        previous = current
    return [(b, areas[i]) for i, b in enumerate(boxes) if parent[i] == i]


def content_mask(drawing):
    x0, y0, x1, y1 = drawing.bounds
    w, h = x1-x0, y1-y0
    mask = drawing.plan_ink.copy()
    edge = max(2, round(min(w, h)*.005))
    for y, start, stop in ((y0, 0, y0+edge), (y1, y1-edge+1, mask.shape[0])):
        band = mask[max(0, y-edge):y+edge+1, x0:x1+1]
        if band.size and band.mean(1).max() > .63:
            mask[start:stop] = False
    for x, start, stop in ((x0, 0, x0+edge), (x1, x1-edge+1, mask.shape[1])):
        band = mask[y0:y1+1, max(0, x-edge):x+edge+1]
        if band.size and band.mean(0).max() > .63:
            mask[:, start:stop] = False
    if drawing.has_stamp:
        a, b, c, d = drawing.stamp_grid
        mask[b:d, a:c] = False
    for a, b, c, d in getattr(drawing, "shared_note_boxes", ()):
        mask[max(0, int(b/drawing.sy)-2):int(d/drawing.sy)+3,
             max(0, int(a/drawing.sx)-2):int(c/drawing.sx)+3] = False
    return mask


def legend_key_in_body(image, drawing, ocr):
    """Recognise a separate symbol key when its title block has no readable title."""
    x0, y0, x1, y1 = drawing.bounds
    w, h = x1-x0, y1-y0
    mask = content_mask(drawing)
    # Profiles that share a sheet with a legend still have to be exported.
    if any(any(r-l > .20*w for l, r in intervals(row)) for row in mask):
        return None
    swatches = []
    for (a, b, c, d), _ in components(mask):
        if not (.018*w <= c-a <= .10*w and .009*h <= d-b <= .07*h):
            continue
        patch = mask[b:d, a:c]
        borders = (patch[:2].mean(1).max(), patch[-2:].mean(1).max(),
                   patch[:, :2].mean(0).max(), patch[:, -2:].mean(0).max())
        if min(borders) >= .72:
            swatches.append((a, b))
    columns = []
    for a, b in sorted(swatches):
        if not columns or a-columns[-1][0][0] > max(3, .004*w):
            columns.append([])
        columns[-1].append((a, b))
    starts = [col[0][0] for col in columns if len(col) >= 5 and np.ptp([b for _, b in col]) > .25*h]
    if len(starts) < 2 or max(starts)-min(starts) < .18*w:
        return None
    heading = re.compile(r"^(?:(?:прочие|основные|принятые)\s+)?"
                         r"(?:условные\s+(?:обозначения|знаки)|легенда)[ .]*$", re.I)
    for a, c in ((.62, 1), (.31, .70), (0, .39)):
        box = drawing.native((x0+a*w, y0, x0+c*w, y0+.16*h))
        text, _ = ocr.read(image, box, zoom=1.3, max_side=2500)
        for row in text.splitlines():
            if heading.fullmatch(row.strip()):
                return {"text": row.strip(), "search_bbox_px": box}
    return None


def body_boxes(mask, w, h):
    # Lithological boundaries produce stacks of wide strokes. Captions and
    # an isolated plan baseline have a very different vertical extent.
    smooth = close_gaps(neighborhood(mask, 2, 0), max(2, round(.002*w)), 1)
    structural = np.zeros_like(mask)
    for y, row in enumerate(smooth):
        for a, b in intervals(row):
            if b-a >= max(22, .038*w):
                structural[y, a:b] = True
    structural = close_gaps(structural, max(3, round(.012*h)), 0)
    return [box for box, area in components(structural)
            if box[2]-box[0] >= max(24, .046*w) and box[3]-box[1] >= max(10, .03*h)
            and area >= .0014*w*h]


def overlap(a, b):
    return max(0, min(a[1], b[1])-max(a[0], b[0]))


def horizontal_overlap(a, b):
    return overlap((a[0], a[2]), (b[0], b[2])) / max(1, min(a[2]-a[0], b[2]-b[0]))


def _crosses_gutter(ink, gutter, y0, y1, width, *, separation=0):
    l, r = gutter
    flank = max(5, round(.042*width))
    if l < flank or r+flank > ink.shape[1] or y1 <= y0:
        return False
    sample = ink[y0:y1]
    bridge = sample[:, l:r].mean(1) > .78
    left = sample[:, l-flank:l].mean(1) > .75
    right = sample[:, r:r+flank].mean(1) > .75
    rows = np.flatnonzero(bridge & left & right)
    return bool(rows.size and rows[-1] - rows[0] >= separation)


def _panels_from_heads(drawing, mask, heads, bodies):
    x0, y0, x1, y1 = drawing.bounds
    w, h = x1-x0, y1-y0
    rows = surface_rows(heads, h*drawing.sy)
    panels = []
    for index, row in enumerate(rows):
        row = sorted(row, key=lambda p: p.x)
        top = round(min(p.y for p in row)/drawing.sy)
        base = round(max(p.y for p in row)/drawing.sy)
        next_top = round(min(p.y for p in rows[index+1])/drawing.sy) if index+1 < len(rows) else y1
        bottom = min(next_top, max(base+2, round(base+.145*h)))
        band = mask[max(y0, top-2):max(top+1, bottom)]
        counts = band.sum(0)
        quiet = counts <= max(2, .025*len(band))
        cuts = [(0, x0)]
        for j, (a, b) in enumerate(zip(row, row[1:]), 1):
            left, right = round(a.x/drawing.sx), round(b.x/drawing.sx)
            gaps = [(int(i+left), int(k+left)) for i, k in intervals(quiet[left:right])
                    if k-i >= max(5, .012*w)]
            if not gaps:
                continue
            l, r = max(gaps, key=lambda pair: pair[1]-pair[0])
            connected_body = any(bx0 <= left+.014*w and bx1 >= right-.014*w
                                 and top-.045*h <= by0 < bottom and by1 > top
                                 for bx0, by0, bx1, by1 in bodies)
            # A common plan or survey rule below the geology can join independent frames.
            # Look for separated geological bodies at the elevation of the collars.
            region = mask[top:min(next_top, round(base + .20*h))]
            flank = max(8, round(.045*w))
            bridges = intervals(region[:, l:r].mean(1) > .24) if region.size else []
            separate = (r-l >= .04*w and l >= flank and r+flank < mask.shape[1]
                        and len(bridges) <= 1 and sum(b-a for a,b in bridges) <= 3
                        and region[:,l-flank:l].mean() > .008 and region[:,r:r+flank].mean() > .008)
            if separate and _crosses_gutter(mask, (l,r), top, min(y1,next_top), w, separation=round(.06*h)):
                # Multiple shared elevation rules connect two fragments of one profile.
                separate = False
            if not separate and (connected_body or _crosses_gutter(mask, (l, r), top, min(y1, next_top), w)):
                continue
            cuts.append((j, (l+r)//2))
        cuts.append((len(row), x1))
        # Extend from the outer wells to the full plotted surface and scales.
        active = close_gaps((counts > max(1, .012*len(band)))[None, :], max(3, round(.012*w)), 1)[0]
        islands = intervals(active)
        for (start, l), (stop, r) in zip(cuts, cuts[1:]):
            group = row[start:stop]
            u, v = group[0].x/drawing.sx, group[-1].x/drawing.sx
            occupied = [(max(l, a), min(r, b)) for a, b in islands
                        if a < r and b > l and b >= u-.025*w and a <= v+.025*w]
            lo = max(l, min([round(u-.012*w)] + [a for a, _ in occupied]))
            hi = min(r, max([round(v+.012*w)] + [b for _, b in occupied]))
            t, z = min(p.y for p in group)/drawing.sy, max(p.y for p in group)/drawing.sy
            panels.append(Panel((int(lo), round(t), int(hi), round(z)), group))
    return panels


def _table_like(mask, box):
    a, b, c, d = box
    patch = mask[b:d, a:c]
    if not patch.size:
        return False
    return (len(intervals(patch.mean(0) > .65)) >= 4 and
            len(intervals(patch.mean(1) > .7)) >= 4)


def _graphic_groups(mask, boxes, bounds):
    """An independent whitespace partition for drawings with missing collar symbols."""
    x0, y0, x1, y1 = bounds
    w, h = x1-x0, y1-y0
    seeds = [b for b in boxes if b[2]-b[0] >= .13*w and b[3]-b[1] >= .05*h
             and not _table_like(mask, b)]
    if not seeds:
        # Thin, widely separated horizons on a diagram may never form a dense
        # stack. Join nearby strokes for proposing regions only.
        broad = neighborhood(neighborhood(mask, max(3, round(.006*w)), 1),
                             max(4, round(.027*h)), 0)
        seeds = [b for b, area in components(broad)
                 if b[2]-b[0] >= .16*w and b[3]-b[1] >= .13*h and area >= .016*w*h]
        if not seeds:
            return []

    def divide(box, items):
        if len(items) < 2:
            return [union(items)]
        a, b, c, d = box
        patch = mask[b:d, a:c]
        choices = []
        for axis, start, total, values in [(0, a, w, patch.sum(0)), (1, b, h, patch.sum(1))]:
            for u, v in intervals(values <= 1):
                if v-u < max(7, .015*total):
                    continue
                cut = round(start+(u+v)/2)
                before = [s for s in items if s[axis+2] <= cut]
                after = [s for s in items if s[axis] >= cut]
                if not before or not after or len(before)+len(after) != len(items):
                    continue
                choices.append(((v-u)/total, axis, cut, before, after))
        if not choices:
            return [union(items)]
        _, axis, cut, before, after = max(choices, key=lambda choice: choice[0])
        left, right = list(box), list(box)
        left[axis+2] = right[axis] = cut
        return divide(left, before) + divide(right, after)

    return divide(bounds, seeds)


_HEADING = re.compile(r"лини[ияюей]|палеодолин|разрез|профил|сечени|продолжени", re.I)
_SITE_PROFILE = re.compile(r"""[А-ЯЁ][а-яё]{4,}(?:[ -][А-Яа-яЁё]{2,}){0,2}\s*[-–—]\s*\d+(?:["'«“”]?[А-Яа-яЁё]["'»“”]?)?""",
                           re.IGNORECASE)
_DIRECTION = re.compile(r"^(?:СЗ|СВ|ЮЗ|ЮВ|С-З|С-В|Ю-З|Ю-В|NW|NE|SW|SE)$", re.I)


def _read_heading(image, drawing, panel, ocr):
    x0, y0, x1, y1 = drawing.bounds
    w, h = x1-x0, y1-y0
    a, b, c, d = panel.core
    # For a headless panel the first strong geological horizon can lie well below the surface.
    distance = .145*h if panel.heads else .22*h
    box = drawing.native((max(x0, a-.018*w), max(y0, b-distance), min(x1, c+.018*w),
                          min(y1, max(d if panel.heads else b, b+.012*h)+.004*h)))
    text, words = ocr.read(image, box, zoom=1.5, max_side=2700)
    panel.title = text
    panel.title_box = box
    panel.line_ids = line_ids(text)
    if len(panel.heads) == 1 and len(panel.line_ids) == 1:
        # A singleton panel can be narrower than its printed heading. Only reread
        # a number touching the crop edge and require the printed line heading again.
        original = panel.line_ids[0]
        for word in words:
            if word.text != original or box[2]-word.box[2] > word.height*1.3:
                continue
            margin = max(8,word.height)
            wide = drawing.native((x0,y0,x1,y1))
            line_box = (box[0],max(wide[1],word.box[1]-margin),
                        min(wide[2],box[2]+5*margin),min(wide[3],word.box[3]+margin))
            line_text,_ = ocr.read(image,line_box,psm=7,zoom=2)
            complete = line_ids(line_text)
            if len(complete) == 1 and len(complete[0]) > len(original) and complete[0].startswith(original):
                panel.line_ids = complete
                panel.title = text + "\n" + line_text
                panel.title_box = union([box,line_box])
                break
    panel.scales = read_scales(text)
    if any(panel.scales.values()):
        panel.scale_text, panel.scale_box = text, box
    anchors = [v.box[1]/drawing.sy for v in words
               if _HEADING.search(v.text) or _DIRECTION.match(v.text.strip(".,:"))]
    anchors.extend(p.label[1].box[1]/drawing.sy for p in panel.heads if p.label)
    if not anchors:
        anchors = [b - max(.025*h, max((p.size/drawing.sy*5 for p in panel.heads), default=4))]
    panel.heading_top = max(y0, min(b, round(min(anchors))))


def _header_cut(mask, panel, bounds):
    x0, y0, x1, y1 = bounds
    a, _, c, _ = panel.core
    w, h = x1-x0, y1-y0
    anchor = panel.heading_top
    low = max(y0, round(anchor-.12*h))
    roi = mask[low:anchor, max(x0, round(a-.012*w)):min(x1, round(c+.012*w))]
    if not roi.size:
        return y0
    whitespace = intervals(roi.sum(1) <= max(1, round(.001*roi.shape[1])))
    valid = [(u, v) for u, v in whitespace if v-u >= max(2, .003*h)]
    if not valid:
        return max(y0, round(anchor-.012*h))
    u, v = valid[-1]
    return round(low+(u+v)/2)


def _reading_order(panels, height):
    ordered = []
    for p in sorted(panels, key=lambda p: p.core[1]):
        if not ordered or p.core[1]-ordered[-1][0].core[1] > .09*height:
            ordered.append([])
        ordered[-1].append(p)
    return [p for row in ordered for p in sorted(row, key=lambda p: p.core[0])]


def _printed_titles(image, drawing, ocr):
    a, b, c, d = drawing.frame
    excluded = [drawing.stamp] if drawing.has_stamp else []
    anchors = []
    for y0, y1 in tile_ranges(b, d, 1750, 200):
        for x0, x1 in tile_ranges(a, c, 3750, 400):
            _, words = ocr.read(image, (x0, y0, x1, y1), max_side=2350, zoom=1.5, exclude=excluded)
            rows = {}
            for word in words:
                rows.setdefault(word.line_key, []).append(word)
            for row in rows.values():
                chunks = []
                for word in sorted(row, key=lambda v: v.box[0]):
                    if not chunks or word.box[0]-chunks[-1][-1].box[2] > max(20, 5*word.height):
                        chunks.append([])
                    chunks[-1].append(word)
                for chunk in chunks:
                    text = " ".join(w.text for w in chunk)
                    if not line_ids(text) and not re.search(
                        r"\bразрез\s+(?:№?\s*\d+|[а-яa-z]{1,4}\s*[-–—]\s*[а-яa-z]{1,4})", text, re.I
                    ):
                        continue
                    box = union([w.box for w in chunk])
                    if not any(abs(box[1]-v[1]) < 1.2*(box[3]-box[1]) and
                               overlap((box[0], box[2]), (v[0], v[2])) > 0 for v, _ in anchors):
                        anchors.append((box, text))
    return anchors


def _panels_from_titles(image, drawing, mask, ocr, marked):
    x0, y0, x1, y1 = drawing.bounds
    w, h = x1-x0, y1-y0
    anchors = [(round((a+c)/2/drawing.sx), round(b/drawing.sy), round(d/drawing.sy), text)
               for (a, b, c, d), text in _printed_titles(image, drawing, ocr)]
    found = []
    for x, y, base, text in anchors:
        if any(p.core[0]-.02*w < x < p.core[2]+.02*w and
               -.03*h < p.core[1]-y < .18*h for p in marked):
            continue
        same_row = [tx for tx, ty, _, _ in anchors if abs(ty-y) < .075*h and tx != x]
        left = max([(u+x)//2 for u in same_row if u < x], default=x0)
        right = min([(u+x)//2 for u in same_row if u > x], default=x1)
        band = mask[min(y1-1, base+2):min(y1, base+max(12, round(.23*h)))]
        if not band.size or right <= left:
            continue
        cols = band[:, left:right].sum(0) > max(1, .012*len(band))
        spans = intervals(close_gaps(cols[None, :], max(3, round(.01*w)), 1)[0])
        if not spans:
            continue
        l, r = min(spans, key=lambda s: max(s[0]+left-x, x-left-s[1], 0))
        l, r = int(l+left), int(r+left)
        if r-l < .045*w:
            continue
        ground = base+max(3, round(.045*h))
        panel = Panel((l, ground, r, ground))
        _read_heading(image, drawing, panel, ocr)
        panel.heading_top = min(y, panel.heading_top)
        panel.title = text + "\n" + panel.title
        panel.line_ids = line_ids(text) or panel.line_ids
        found.append(panel)
    return found


def locate_panels(image, drawing, heads, ocr, expected_lines=()):
    """Return complete rectangular panel crops in the coordinate system of the sheet."""
    x0, y0, x1, y1 = drawing.bounds
    w, h = x1-x0, y1-y0
    mask = content_mask(drawing)
    bodies = body_boxes(mask, w, h)
    panels = _panels_from_heads(drawing, mask, heads, bodies)
    if (not panels or len(panels) < len(set(expected_lines))) and mask.sum() > max(20, .0004*w*h):
        panels.extend(_panels_from_titles(image, drawing, mask, ocr, panels))
    graphic = _graphic_groups(mask, bodies, drawing.bounds)
    marked = list(panels)
    for box in graphic:
        # A lower part of the same geological body or an assay table can also
        # contain long strokes. A new unmarked panel needs its own heading
        # when other collar-confirmed panels already occupy this sheet.
        if any(b.core[1] <= box[3]+.025*h and b.core[3] >= box[1]-.20*h
               and horizontal_overlap(b.core, box) > .24 for b in marked):
            continue
        candidate = Panel(box)
        _read_heading(image, drawing, candidate, ocr)
        if not marked or candidate.line_ids or _HEADING.search(candidate.title):
            if not candidate.line_ids and not _HEADING.search(candidate.title):
                candidate.warnings.append("unlabelled_graphic_region")
            panels.append(candidate)
    if not panels:
        if mask.sum() < max(20, .0004*w*h):
            return []
        panels = [Panel((x0, y0+round(.12*h), x1, y0+round(.12*h)))]
        panels[0].warnings.append("section_extent_unconfirmed")
    for panel in panels:
        if panel.title_box is None:
            _read_heading(image, drawing, panel, ocr)
        panel.top = _header_cut(mask, panel, drawing.bounds)
    panels = _reading_order(panels, h)
    if len(panels) == 1:
        panels[0].box = drawing.frame
        return panels

    extents = []
    for panel in panels:
        lower = [p.top for p in panels if p.core[1] > panel.core[3]+.065*h and
                 horizontal_overlap(p.core, panel.core) > .12]
        upper = [p for p in panels if p.core[3] < panel.core[1]-.065*h and
                 horizontal_overlap(p.core, panel.core) > .12]
        extents.append((panel.top if upper else y0, min(lower, default=y1)))
    for i, panel in enumerate(panels):
        a, _, c, _ = panel.core
        top, bottom = extents[i]
        left, right = x0, x1
        for j, other in enumerate(panels):
            if i == j or overlap((top, bottom), extents[j]) < .018*h:
                continue
            l, _, r, _ = other.core
            if r <= a:
                left = max(left, (r+a)//2)
            elif l >= c:
                right = min(right, (c+l)//2)
        area = mask[top:bottom, left:right]
        ys, xs = np.nonzero(area)
        if not len(xs):
            panel.box = drawing.native((left, top, right, bottom))
            panel.warnings.append("section_extent_unconfirmed")
            continue
        pad = max(3, round(min(w, h)*.008))
        # bounds uses inclusive last pixels. Allow padding at outside paper
        # edges, while keeping the separating cuts between neighbours fixed.
        panel.box = drawing.native((max(left-pad if left == x0 else left, left+xs.min()-pad),
                                    max(top-pad if top == y0 else top, top+ys.min()-pad),
                                    min(right+pad+1 if right == x1 else right, left+xs.max()+1+pad),
                                    min(bottom+pad+1 if bottom == y1 else bottom, top+ys.max()+1+pad)))
    return panels


def shared_notes(image, drawing, ocr):
    """Ссылку на легенду и помету об экземпляре сохраняем как общие части листа."""
    if not drawing.has_stamp:
        return []
    x0, y0, x1, y1 = drawing.bounds
    w, h = x1-x0, y1-y0
    a, b, c, d = drawing.stamp_grid
    regions = [drawing.native((max(x0, a-.29*w), max(y0, d-.07*h), a, d)),
               drawing.native((max(a, c-.4*(c-a)), max(y0, b-.035*h), c, b))]
    found = []
    for box in regions:
        _, words = ocr.read(image, box, zoom=1.7, max_side=1200)
        for word in words:
            if not re.search(r"условн|обознач|^экз", word.text, re.I):
                continue
            line = [v for v in words if abs(v.box[3]-word.box[3]) < max(4, .6*word.height)]
            bounds = union([v.box for v in line])
            if word.text.casefold() == "экз" and bounds[2] == word.box[2]:
                # OCR sometimes omits the full stop in «Экз.». A single dot
                # above the stamp would stretch a neighbouring profile to its edge.
                left, top, right, bottom = bounds
                bounds = (left, top, min(image.width, right+round(.7*word.height)), bottom)
            if bounds not in [r["bbox_px"] for r in found]:
                found.append({"bbox_px": bounds, "text": " ".join(v.text for v in line)})
    return found


def panel_footer(image, drawing, panel, ocr):
    a, b, c, d = panel.box
    box = (a, round(b+.72*(d-b)), c, d)
    if box[3] <= box[1]:
        return
    excluded = [drawing.stamp] if drawing.has_stamp else []
    text, words = ocr.read(image, box, max_side=2350, zoom=1.5, exclude=excluded)
    panel.scale_bar = ruler_from_words(image, words)
    scales = read_scales(text)
    if not any(scales.values()):
        return
    for axis, value in scales.items():
        if value is None:
            continue
        if panel.scales.get(axis) not in (None, value):
            panel.warnings.append("conflicting_panel_scales")
            panel.scales[axis] = None
        else:
            panel.scales[axis] = value
    panel.scale_text, panel.scale_box = text, box


def join_mark(panel, drawing, side):
    """Вертикальная линия совмещения за крайним стволом доходит до нижнего плана."""
    if not panel.heads or not panel.plans:
        return False
    a, b, c, d = panel.box
    w = c-a
    y_ground = min(p.y for p in panel.heads)
    y_plan = panel.plans[0]["y_px"]
    span = y_plan-y_ground
    if span < .19*(d-b):
        return False
    extreme = (min if side == "left" else max)(p.x for p in panel.heads)
    margin = max(3, round(.008*w))
    ends = panel.plans[0]["x_intervals_px"]
    endpoint = ends[0][0] if side == "left" else ends[-1][1]
    radius = max(10, .018*w)
    if side == "left":
        left, right = max(a, endpoint-radius), min(endpoint+radius, extreme-margin)
    else:
        left, right = max(extreme+margin, endpoint-radius), min(c, endpoint+radius)
    left, right = round(left/drawing.sx), round(right/drawing.sx)
    top, bottom = round((y_ground+.07*span)/drawing.sy), round((y_plan+.01*span)/drawing.sy)
    mask = drawing.plan_ink[top:bottom, left:right]
    if not mask.size:
        return False
    # Marks sometimes stop below the body instead of reaching the plan.
    # Look for one uninterrupted vertical edge, not unrelated spots of ink.
    mask = close_gaps(mask, 2, 0)
    for x in np.flatnonzero(mask.mean(0) >= .31):
        if any(v-u > .31*len(mask) and u < .3*len(mask) for u, v in intervals(mask[:, x])):
            return True
    return False


def collect_sections(panels, drawing, stamp_lines, stamp_text=""):
    groups = []
    for p in panels:
        previous = groups[-1][-1] if groups else None
        continuation = False
        if previous is not None:
            named = (bool(_HEADING.search(p.title))
                     or any(_SITE_PROFILE.fullmatch(line.strip()) for line in p.title.splitlines()))
            explicit = bool(re.search(r"продолжени[ея]|окончани[ея]", p.title, re.I))
            prior_ids = {identifier for part in groups[-1] for identifier in part.line_ids}
            compatible = not p.line_ids or not prior_ids or bool(prior_ids.intersection(p.line_ids))
            continuation = compatible and (explicit or
                not named and (len(stamp_lines) == 1 or len(prior_ids) == 1 or
                               re.search(r"по\s+скважинам\s+\d", stamp_text, re.I)) and
                join_mark(previous, drawing, "right") and join_mark(p, drawing, "left"))
        if continuation:
            groups[-1].append(p)
        else:
            groups.append([p])
    return groups
