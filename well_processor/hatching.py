"""Deterministic measurements of complete printed marks on native raster pixels."""
from collections import defaultdict
from dataclasses import dataclass
from math import atan2, ceil, cos, degrees, floor, hypot, isfinite, pi, radians, sin, sqrt

import numpy as np


METHOD = "native-hatch-v1"
FAMILY_ANGLES = {"horizontal": 0, "descending": 45, "vertical": 90, "ascending": -45}


def size_metric(family):
    if family.endswith("_span"):
        return "length_lower_bound"
    return {"dot":"diameter","horizontal_wave":"span_x"}.get(family,"length")


@dataclass
class Mark:
    x: float
    y: float
    length: float
    width: float
    angle: float
    relief: float = 0.


def paper_distance(dx, dy, pitch):
    """Physical distance on the drawing. Axes may have different or unknown pitches."""
    dimensions = []
    for delta, axis in ((dx, "horizontal"), (dy, "vertical")):
        if abs(delta) < 1e-8:
            continue
        value = (pitch or {}).get(axis)
        if not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
            return None
        dimensions.append(delta * value)
    return hypot(*dimensions) if dimensions else 0.


def _native_ink(rgb, region):
    from scipy import ndimage

    light = rgb.max(axis=2)
    coloured = light.astype(np.int16) - rgb.min(axis=2) > 48
    valid = region & ~ndimage.binary_dilation(coloured, structure=np.ones((3, 3), bool))
    contrast = ndimage.maximum_filter(light, size=13).astype(np.int16) - light
    threshold = max(22., .38 * np.quantile(contrast[valid], .995)) if valid.any() else 255.
    return (contrast >= threshold) & valid, valid


def _wave(component, area):
    """Require both an interior crest and a trough in one narrow, unbranched ink band."""
    from scipy import ndimage

    h, w = component.shape
    if w < 18 or h < 5 or h > .42*w or w*w < 6*area:
        return None
    heights = component.sum(0)
    upper = component.argmax(0)
    lower = h-1-component[::-1].argmax(0)
    if np.any(lower-upper+1 != heights) or heights.max() > 2*max(2., np.median(heights)):
        return None
    center = ndimage.gaussian_filter1d((upper+lower)/2, sigma=1)
    if abs(center[-1]-center[0]) > .25*w:
        return None
    # Remove any overall tilt, then compare both extrema with the two ends.
    residual = center - np.linspace(center[0], center[-1], w)
    relief = float(np.ptp(residual))
    if relief < max(3., 1.4*area/w) or min(-residual.min(), residual.max()) < .20*relief:
        return None
    extrema = [residual.argmin(),residual.argmax()]
    if min(extrema) < .07*w or max(extrema) > .93*w or abs(extrema[0]-extrema[1]) < .2*w:
        return None
    return relief


def _marks(ink, valid):
    from scipy import ndimage

    labels, _ = ndimage.label(ink, structure=np.ones((3, 3), bool))
    inner = ndimage.binary_erosion(valid, structure=np.ones((3, 3), bool))
    groups = defaultdict(list)
    other = 0
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None:
            continue
        component = labels[box] == index
        ys, xs = np.nonzero(component)
        area = len(xs)
        if area < 3:
            continue
        complete = inner[box][ys, xs].all()
        h, w = component.shape
        across_patch = (w == ink.shape[1] and w >= 30) or (h == ink.shape[0] and h >= 30)
        if not complete and not across_patch:
            continue
        x, y = xs.mean(), ys.mean()
        cx, cy = x + box[1].start, y + box[0].start
        if (complete and min(w, h) >= 2 and max(w, h) <= 15 and max(w, h) <= 1.6 * min(w, h)
                and area >= .57*w*h and np.array_equal(component, ndimage.binary_fill_holes(component))):
            groups["dot"].append(Mark(cx, cy, 2*sqrt(area/pi), 0., 0.))
            continue
        coords = np.column_stack((xs-x, ys-y))
        _, vectors = np.linalg.eigh(coords.T @ coords)
        ux, uy = vectors[:, 1]
        along = coords @ vectors[:, 1]
        across = coords @ vectors[:, 0]
        length = float(np.ptp(along) + abs(ux) + abs(uy))
        width = area / length
        # A filled elongated stroke stays close to one straight axis over its whole length.
        if (length < 5 or length < 3.5*max(1., width) or width > 9
                or np.max(np.abs(across)) > max(1.1, .58*width + .35)):
            relief = _wave(component, area) if complete else None
            if relief is not None:
                groups["horizontal_wave"].append(Mark(box[1].start+(w-1)/2, cy, w, area/w, 0., relief))
                continue
            other += int(complete)
            continue
        angle = (degrees(atan2(uy, ux)) + 90) % 180 - 90
        absolute = abs(angle)
        family = ("horizontal" if absolute <= 16 else "vertical" if absolute >= 74
                  else "descending" if angle > 0 else "ascending")
        mid = (along.max() + along.min()) / 2
        if not complete:
            inside_y = 0 < box[0].start and box[0].stop < ink.shape[0]
            inside_x = 0 < box[1].start and box[1].stop < ink.shape[1]
            if ((family == "horizontal" and w == ink.shape[1] and inside_y) or
                    (family == "vertical" and h == ink.shape[0] and inside_x)):
                family += "_span"
            else:
                continue
        groups[family].append(Mark(cx + ux*mid, cy + uy*mid, length, width, angle))
    return groups, other


def _segment_valid(valid, a, b):
    steps = ceil(max(abs(b.x-a.x), abs(b.y-a.y))) + 1
    xs = np.rint(np.linspace(a.x, b.x, steps)).astype(int)
    ys = np.rint(np.linspace(a.y, b.y, steps)).astype(int)
    return valid[ys, xs].all()


def _dash_metrics(marks, family, valid, ink, pitch):
    samples = defaultdict(list)
    spanning = family.endswith("_span")
    wave = family == "horizontal_wave"
    anchor = FAMILY_ANGLES[family.removesuffix("_span").removesuffix("_wave")]
    angles = [anchor + (m.angle-anchor+90) % 180 - 90 for m in marks]
    angle = float(np.median(angles))
    ux, uy = cos(radians(angle)), sin(radians(angle))
    aligned = []
    for mark, theta in zip(marks, angles):
        tx, ty = cos(radians(theta)), sin(radians(theta))
        key = size_metric(family)
        samples[key].append((mark.length, paper_distance(mark.length*tx, mark.length*ty, pitch)))
        if wave:
            samples["relief_y"].append((mark.relief, paper_distance(0, mark.relief, pitch)))
        if abs(theta-angle) <= 8:
            aligned.append((mark.x*ux + mark.y*uy, -mark.x*uy + mark.y*ux, mark))
    rows = []
    row_tolerance = max(1.5, min(4., np.median([m.width for m in marks]) + .7))
    for entry in sorted(aligned, key=lambda item: item[1]):
        if not rows or entry[1] - rows[-1][0][1] > row_tolerance:
            rows.append([])
        rows[-1].append(entry)
    for row in rows:
        row.sort(key=lambda item: item[0])
        for (s1, _, a), (s2, _, b) in zip(row, row[1:]):
            step = s2-s1
            gap = step - .5*(a.length*abs(cos(radians(a.angle-angle))) + b.length*abs(cos(radians(b.angle-angle))))
            if gap <= 0 or not _segment_valid(valid, a, b):
                continue
            # A dot, a broken glyph or another stroke between the ends invalidates a clear gap.
            inside = np.arange(1.2 + a.length/2, step - b.length/2 - .2, 1.)
            xi = np.rint(a.x + (b.x-a.x)*inside/step).astype(int)
            yi = np.rint(a.y + (b.y-a.y)*inside/step).astype(int)
            if spanning or ink[yi, xi].any():
                continue
            for key, value in (("gap", gap), ("pitch", step)):
                samples[key].append((value, paper_distance(value*ux, value*uy, pitch)))
    for upper, lower in zip(rows, rows[1:]):
        if not spanning and (min(len(upper), len(lower)) < 2 or
                             max(upper[0][0],lower[0][0]) > min(upper[-1][0],lower[-1][0])):
            continue
        a, b = min(((u, l) for u in upper for l in lower), key=lambda pair: abs(pair[0][0]-pair[1][0]))
        if not _segment_valid(valid, a[2], b[2]):
            continue
        normal = float(np.median([p[1] for p in lower]) - np.median([p[1] for p in upper]))
        px, py = paper_distance(1,0,pitch), paper_distance(0,1,pitch)
        mm = normal * px * py / hypot(ux*px, uy*py) if px and py else paper_distance(-uy*normal, ux*normal, pitch)
        samples["row_pitch"].append((normal, mm))
    return samples


def _dot_metrics(marks, valid, pitch):
    from scipy.spatial import cKDTree

    px, py = paper_distance(1,0,pitch), paper_distance(0,1,pitch)
    samples = defaultdict(list)
    for m in marks:
        samples["diameter"].append((m.length, m.length*sqrt(px*py) if px and py else None))
    if len(marks) >= 2:
        coords = [(m.x, m.y) for m in marks]
        _, nearest = cKDTree(coords).query(coords, k=2)
        for i, j in sorted({tuple(sorted((i, int(j)))) for i, j in enumerate(nearest[:, 1])}):
            a, b = marks[i], marks[j]
            if _segment_valid(valid, a, b):
                samples["nearest_pitch"].append((hypot(b.x-a.x,b.y-a.y),paper_distance(b.x-a.x,b.y-a.y,pitch)))
    return samples


def observe(image, origin=(0, 0), pitch=None, region=None):
    rgb = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)
    region = np.ones(rgb.shape[:2], bool) if region is None else region
    ink, valid = _native_ink(rgb, region)
    groups, other = _marks(ink, valid)
    measurements, examples = {}, {}
    for family, marks in groups.items():
        measurements[family] = (_dot_metrics(marks, valid, pitch) if family == "dot"
                                else _dash_metrics(marks, family, valid, ink, pitch))
        examples[family] = [{"center_px": [round(m.x+origin[0], 2), round(m.y+origin[1], 2)],
                             "size_px": round(m.length, 2), "angle_deg": round(m.angle, 1)} for m in marks[:4]]
    return measurements, examples, other, int(valid.sum())


def _distribution(values):
    pixels, mm = zip(*values)
    def quartiles(items, places):
        return [round(float(v), places) for v in np.quantile(items, [.25, .5, .75])]
    return {"n": len(values), "px": quartiles(pixels, 2),
            "mm": quartiles(mm, 4) if all(v is not None for v in mm) else None}


def summarize(observations):
    combined, examples = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    area = other = 0
    for measurements, witnesses, count, valid_area in observations:
        area += valid_area
        other += count
        for family, metrics in measurements.items():
            for key, values in metrics.items():
                combined[family][key].extend(values)
            examples[family].extend(witnesses[family][:max(0, 4-len(examples[family]))])
    families = {family:{key:_distribution(values) for key, values in metrics.items() if values}
                for family, metrics in combined.items()}
    repeated = any(max(metric["n"] for metric in metrics.values()) >= 3 for metrics in families.values())
    return {"status": "repeated" if repeated else "few_marks" if families else "insufficient",
            "families": families, "valid_area_px2": area, "other_complete_components": other,
            "examples_source_px": dict(examples)}


def interval_hatching(image, origin, interval, pitch=None, tracks=()):
    """Observe flanks independently. Source coordinates map to this native crop by subtracting origin."""
    from .interval_crops import contact_y

    ends = [interval[k] for k in ("top","bottom")]
    (xt, top), (xb, base) = [end["source_px"] for end in ends]
    height = base-top
    index = [end.get("unet_track", end.get("track")) for end in ends]
    paths = [tracks[i] if isinstance(i, int) and 0 <= i < len(tracks) and len(tracks[i]) >= 2 else None for i in index]
    count = sum(path is not None for path in paths)
    width = min(230, max(68, round(3*height))) if count < 2 else 230
    x0, y0 = origin
    all_obs, flanks, boxes = [], {}, {}
    for side, (lo, hi) in (("left", (min(xt,xb)-width,min(xt,xb)-16)),
                           ("right", (max(xt,xb)+16,max(xt,xb)+width))):
        lo, hi = max(x0,ceil(lo)), min(x0+image.width,floor(hi))
        obs, side_boxes = [], []
        if hi > lo and height > 0:
            xs = np.arange(lo,hi)
            bounds = []
            for end, idx, path in zip(ends, index, paths):
                if path is not None or "slope" in end:
                    levels, supported = contact_y(dict(end, track=idx), xs, tracks, origin)
                    bounds.append(np.where(supported, levels, np.nan))
                else:
                    bounds.append(np.full(len(xs), end["source_px"][1]))
            pad = np.maximum(2, np.minimum(10, (bounds[1]-bounds[0])*.12))
            upper, lower = bounds[0]+pad, bounds[1]-pad
            good = np.isfinite(upper) & np.isfinite(lower) & (lower>upper)
            if good.any():
                middle = .5*(upper+lower)
                # Keep two disjoint native bands when a very thick layer would dominate sampling.
                bands = [(upper,lower)]
                if height > 280:
                    shift = .22*(lower-upper)
                    split = np.floor(middle)
                    bands = [(np.maximum(upper,middle-shift-53),np.minimum(split,middle-shift+53)),
                             (np.maximum(split+1,middle+shift-53),np.minimum(lower,middle+shift+53))]
                for low, high in bands:
                    y1 = max(y0,ceil(float(np.min(low[good]))))
                    y2 = min(y0+image.height,floor(float(np.max(high[good])))+1)
                    if y2 <= y1:
                        continue
                    yy = np.arange(y1,y2)[:,None]
                    region = good & (yy >= low) & (yy <= high)
                    patch = image.crop((lo-x0,y1-y0,hi-x0,y2-y0))
                    obs.append(observe(patch, (lo,y1), pitch, region))
                    side_boxes.append([lo,y1,hi,y2])
        all_obs.extend(obs)
        flanks[side], boxes[side] = summarize(obs), side_boxes
    return {"method": METHOD, "bounds": ("axis_band","one_trace","two_traces")[count],
            "source_boxes_px": boxes, "paper_pixel_pitch_mm": pitch, "flanks": flanks, **summarize(all_obs)}


def well_profiles(root, well, part):
    """Older VLM packages retain a 1:1 context inside the annotated panel."""
    from PIL import Image
    from .records import sha256

    profiles = {i["id"]: i["hatch_measurements"] for i in well["intervals"]
                if i.get("hatch_measurements", {}).get("method") == METHOD}
    missing = [i for i in well["intervals"] if i["id"] not in profiles
               and all(i.get(k, {}).get("source_px") for k in ("top", "bottom"))]
    panel = well["panels"]
    if not missing or "context_source_bbox_px" not in panel or "context_header_px" not in panel:
        return profiles
    path = root / panel["context"]
    if sha256(path) != panel["context_sha256"]:
        raise ValueError("Контекст скважины изменился после подготовки")
    x, y, r, b = panel["context_source_bbox_px"]
    h = panel["context_header_px"]
    with Image.open(path) as panel_image:
        if panel_image.width < r-x or panel_image.height != h+b-y:
            raise ValueError("Размер нативного контекста скважины расходится с паспортом")
        with panel_image.crop((0, h, r-x, h+b-y)) as image:
            for interval in missing:
                profiles[interval["id"]] = interval_hatching(image, (x, y), interval, part.get("paper_pixel_pitch_mm"))
    return profiles


def request_profiles(root, request):
    parts = {p["id"]: p for p in request.get("parts", [])}
    profiles = {}
    for well in request["wells"]:
        profiles.update(well_profiles(root, well, parts.get(well.get("part_id"), {})))
    return profiles


def _prompt_profile(profile, unit):
    result = {}
    for family, metrics in profile.get("families", {}).items():
        values = {}
        for name, stat in metrics.items():
            quartiles = stat.get(unit)
            if quartiles:
                q1, med, q3 = quartiles
                values[name] = [stat["n"], med, q1, q3]
        if values:
            result[family] = values
    return result


def compare_profiles(legend_profiles, interval):
    """Compare like measurements. Do not pool axes, glyph families, or pixels of different rasters."""
    comparisons = {}
    for family, observed in interval["families"].items():
        if family.endswith("_span"):
            continue  # A clipped lower bound cannot supply a glyph size or a scale factor.
        key = size_metric(family)
        size = observed[key]
        if size["n"] < 3:
            continue
        candidates = {}
        for code, profile in legend_profiles.items():
            ref = profile["families"].get(family)
            if not ref or ref[key]["n"] < 3:
                continue
            candidate = {}
            if size["mm"] and ref[key]["mm"]:
                candidate["size_delta_mm"] = round(size["mm"][1] - ref[key]["mm"][1], 3)
            for spacing in ("gap", "pitch", "nearest_pitch"):
                first, second = observed.get(spacing), ref.get(spacing)
                if not first or not second or min(first["n"], second["n"]) < 3:
                    continue
                # Projected dash spacing and length share an axis. Dot neighbourhoods
                # may have different X/Y pitches; prefer metric values when present.
                def ratio(step, mark):
                    unit = "mm" if step["mm"] and mark["mm"] else "px"
                    return step[unit][1]/mark[unit][1]
                candidate[spacing+"_to_size_delta"] = round(ratio(first,size)-ratio(second,ref[key]),3)
            if candidate:
                candidates[code] = candidate
        if candidates:
            comparisons[family] = candidates
    return comparisons


def prompt_evidence(legend, profiles, ids):
    """Keep the same numerical evidence when retrying a subset of interval IDs."""
    import json

    if not legend or not legend["codes"] or not any(i in profiles for i in ids):
        return ""
    def entry(profile, pitch):
        unit = "mm" if pitch and all(paper_distance(*d, pitch) for d in [(1,0),(0,1)]) else "px"
        return {"unit": unit, **_prompt_profile(profile, unit)}
    refs = {code: entry(profile, legend.get("paper_pixel_pitch_mm")) for code,profile in legend["codes"].items()
            if profile["families"]}
    intervals = {}
    for i in ids:
        if i not in profiles:
            continue
        profile = profiles[i]
        values = entry(profile, profile.get("paper_pixel_pitch_mm"))
        values["bounds"] = profile["bounds"]
        # Per-side sizes expose mixed windows without doubling the full distributions.
        for family in profile["families"]:
            key = size_metric(family)
            sides = []
            for flank in ("left","right"):
                stat = profile["flanks"][flank]["families"].get(family, {}).get(key, {})
                q = stat.get(values["unit"])
                sides.append([stat["n"], q[1]] if q else None)
            values[family]["left_right"] = sides
        differences = compare_profiles(legend["codes"], profile)
        if differences:
            values["differences"] = differences
        intervals[i] = values
    evidence = {"legend_location": legend["location_source"], "legend": refs, "intervals": intervals}
    return ("""\nИзмерения исходного рисунка. mm означает миллиметры на бумаге, px — исходные пиксели конкретного растра.
Сравнивай абсолютные размеры при совместимых единицах и масштабе рисунка. При разном или неизвестном масштабе
сравнивай отношения gap/length и pitch/length внутри рисунка. Формат [число наблюдений, медиана, Q1, Q3].
length — длина целого прямого штриха, gap — чистый просвет в ряду, pitch — шаг между центрами,
row_pitch — шаг между рядами, length_lower_bound — только видимая длина пересекающей окно линии.
span_x и relief_y — ширина пологой волны и размах её изгиба, diameter — диаметр точки по площади,
nearest_pitch — расстояние до ближайшей точки. Направления заданы в растре,
ось Y вниз. left_right — [число, медиана] отдельно слева и справа. axis_band означает полосу по уровням
оси без трассировки обеих границ. vlm_proposed_interiors означает приблизительные области самой легенды.
differences — разности медиан «разрез минус легенда» при трёх и более повторах с обеих сторон сравнения.
size_delta_mm выражена в мм листа, gap_to_size_delta и аналогичные поля — разность отношений шага
или просвета к размеру знака. Масштаб печати узора в легенде и на разрезе может различаться.
Проверяй несколько повторов и разброс; одиночный знак, отсутствие замеров или совпадение одной длины
с несколькими кодами не определяют породу. Учитывай волны, точки, уголки и другие составные знаки по изображению.
Если узор остаётся неоднозначным, верни null.\n""" + json.dumps(evidence, ensure_ascii=False, separators=(",",":")))
