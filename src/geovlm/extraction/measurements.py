import math
import re
from dataclasses import dataclass

from .schema import Mark, SheetExtraction, Text, Well

UNSIGNED = r"(?:\d+(?:[.,]\d+)?|[.,]\d+)"
CAPTION_FIELDS = ("top_depth_m", "bottom_depth_m", "thickness_m", "grade_pct", "metre_pct")
CAPTION = re.compile(r"\s*[-–—−]\s*".join(f"({UNSIGNED})" for _ in CAPTION_FIELDS))
Anchor = tuple[int, float, str]  # Image y, absolute elevation, observation pointer


def number(text: Text | None) -> float | None:
    if text is None:
        return None
    raw = re.sub(r"(?<=\d)\s+(?=\d{3}\b)", "", text.raw.replace("−", "-"))
    tokens = re.findall(r"[+-]?" + UNSIGNED, raw)
    if len(tokens) == 1:
        value = float(tokens[0].replace(",", "."))
        if math.isfinite(value):
            return value
    return None


def _y(point, size):
    if point and 0 <= point[0] < size[0] and 0 <= point[1] < size[1]:
        return point[1]
    return None


def _check_geometry(value, size, issues, ref=""):
    if isinstance(value, list):
        for i, child in enumerate(value):
            _check_geometry(child, size, issues, f"{ref}/{i}")
    elif isinstance(value, dict):
        for key, child in value.items():
            path = f"{ref}/{key}"
            if key in {"box", "pattern_box"} and isinstance(child, list):
                x0, y0, x1, y1 = child
                if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
                    issues.append(f"{path}: invalid bounding box")
            elif key in {"point", "base_point", "top", "bottom"} and isinstance(child, list):
                if _y(child, size) is None:
                    issues.append(f"{path}: point outside image")
            else:
                _check_geometry(child, size, issues, path)


@dataclass
class WellAxis:
    size: tuple[int, int]
    collar_y: int | None
    bottom_y: int | None
    collar_z: float | None
    total_depth: float | None
    metres_per_pixel: float | None
    datum: Anchor | None
    evidence: list[str]

    def elevation(self, point):
        y = _y(point, self.size)
        if self.datum is None or y is None:
            return None
        y0, z0, _ = self.datum
        if y == y0:
            return z0
        if self.metres_per_pixel is not None:
            return z0 - (y - y0) * self.metres_per_pixel
        return None

    def depth(self, point):
        y = _y(point, self.size)
        if y is not None and self.collar_y is not None and self.metres_per_pixel is not None:
            return (y - self.collar_y) * self.metres_per_pixel
        z = self.elevation(point)
        return self.collar_z - z if z is not None and self.collar_z is not None else None


def _calibrate(collar: Mark, bottom: Mark, anchors: list[Anchor], size, ref) -> WellAxis:
    yc, yb = _y(collar.point, size), _y(bottom.point, size)
    z, depth = number(collar.label), number(bottom.label)
    available = anchors.copy()
    if yc is not None and z is not None:
        available.append((yc, z, ref + "/collar"))
    datum = available[-1] if available else None
    slope, evidence = None, []
    if yc is not None and yb is not None and yb > yc and depth is not None and depth > 0:
        slope = depth / (yb - yc)
        evidence = [ref + "/collar", ref + "/bottom"]
    elif len(available) >= 2:
        upper = min(available, key=lambda a: a[0])
        lower = max(available, key=lambda a: a[0])
        if lower[0] > upper[0] and upper[1] > lower[1]:
            slope = (upper[1] - lower[1]) / (lower[0] - upper[0])
            if yc is None or z is None:
                datum = upper
            evidence = [upper[2], lower[2]]
    axis = WellAxis(size, yc, yb, z, depth, slope, datum, evidence)
    if axis.collar_z is None:
        axis.collar_z = axis.elevation(collar.point)
    return axis


def _water_levels(well, axis, ref, issues):
    if well.water is None:
        return None
    result = []
    for i, mark in enumerate(well.water):
        value = number(mark.label)
        if value is not None and mark.value_type == "elevation_m":
            z = value
        elif value is not None and mark.value_type == "depth_m" and axis.collar_z is not None:
            z = axis.collar_z - value
        else:
            z = axis.elevation(mark.point)
        result.append({"horizon": mark.horizon, "elevation_m": z, "evidence": f"{ref}/water/{i}"})
    if len(result) > 1:
        issues.append(f"{ref}/water: multiple water levels")
    return result


def _layers(well, axis, catalog, ref, issues):
    if well.layers is None:
        return None
    result = []
    previous_y = axis.collar_y
    for i, layer in enumerate(well.layers):
        path = f"{ref}/layers/{i}"
        ids = layer.lithology_ids
        if catalog and any(k not in catalog for k in ids or []):
            issues.append(f"{path}/lithology_ids: outside catalog")
        if ids and layer.pattern_box is None:
            issues.append(f"{path}: missing pattern evidence")
        point = layer.base_point
        if point is None and layer.base_kind == "well_bottom" and well.bottom:
            point = well.bottom.point
        y = _y(point, axis.size)
        if y is not None:
            if (previous_y is not None and y <= previous_y) or (axis.bottom_y is not None and y > axis.bottom_y):
                issues.append(f"{path}: layer order or bottom depth")
            previous_y = y
        result.append({"base_elevation_m": axis.elevation(point), "lithology_ids": ids,
                       "lithology": " ".join(catalog.get(k, k) for k in ids) if ids else None,
                       "base_kind": layer.base_kind, "evidence": path})
    return result


def _crossings(well, axis, ref, issues):
    if well.ore_crossings is None:
        return None
    result = []
    for i, ore in enumerate(well.ore_crossings):
        path = f"{ref}/ore_crossings/{i}"
        top, base = axis.depth(ore.top), axis.depth(ore.bottom)
        if top is not None and base is not None and (
            top < 0 or base < top or (axis.total_depth is not None and base > axis.total_depth)
        ):
            issues.append(f"{path}: depths outside well or reversed")
        result.append({"band": ore.band, "top_depth_m": top, "bottom_depth_m": base,
                       "top_elevation_m": axis.elevation(ore.top), "bottom_elevation_m": axis.elevation(ore.bottom),
                       "evidence": path})
    return result


def _captions(well, ref, issues):
    if well.ore_captions is None:
        return None
    result = []
    for i, text in enumerate(well.ore_captions):
        path = f"{ref}/ore_captions/{i}"
        match = CAPTION.fullmatch(text.raw.strip())
        parts = [float(v.replace(",", ".")) for v in match.groups()] if match else []
        if not parts or not all(math.isfinite(v) for v in parts):
            issues.append(f"{path}: unreadable five-field caption")
            parts = [None] * len(CAPTION_FIELDS)
        result.append(dict(zip(CAPTION_FIELDS, parts), raw=text.raw, evidence=path))
    return result


def _well_row(well: Well, section_no, anchors, size, catalog, ref, issues):
    collar = well.collar or Mark(point=None, label=None)
    bottom = well.bottom or Mark(point=None, label=None)
    axis = _calibrate(collar, bottom, anchors, size, ref)
    water = _water_levels(well, axis, ref, issues)
    well_id = well.number.raw if well.number else None
    scale = None
    if axis.metres_per_pixel is not None:
        scale = {"metres_per_pixel": axis.metres_per_pixel, "evidence": axis.evidence,
                 "datum_evidence": axis.datum[2] if axis.datum else None}
    return {
        "section": section_no, "number": well_id, "evidence": ref,
        "collar_elevation_m": axis.collar_z, "total_depth_m": axis.total_depth,
        "water_elevation_m": water[0]["elevation_m"] if water and len(water) == 1 else None,
        "water": water, "layers": _layers(well, axis, catalog, ref, issues),
        "ore_crossings": _crossings(well, axis, ref, issues), "ore_captions": _captions(well, ref, issues),
        "scale": scale,
        "printed": {
            "number": well_id, "collar": collar.label.raw if collar.label else None,
            "bottom": bottom.label.raw if bottom.label else None,
            "water": [w.label.raw if w.label else None for w in well.water] if well.water is not None else None,
            "ore_captions": [t.raw for t in well.ore_captions] if well.ore_captions is not None else None,
        },
    }


def normalize(sheet: SheetExtraction, width: int, height: int, catalog: dict[str, str]) -> dict:
    rows, issues = [], []
    size = (width, height)
    _check_geometry(sheet.model_dump(), size, issues)
    if sheet.sections is None:
        issues.append("/sections: unreadable")
    for si, section in enumerate(sheet.sections or []):
        prefix = f"/sections/{si}"
        anchors = []
        for i, line in enumerate(section.elevation_lines or []):
            y, z = _y(line.point, size), number(line.label)
            if y is not None and z is not None:
                anchors.append((y, z, f"{prefix}/elevation_lines/{i}"))
        if section.wells is None:
            issues.append(f"{prefix}/wells: unreadable")
        for wi, well in enumerate(section.wells or []):
            rows.append(_well_row(well, si + 1, anchors, size, catalog, f"{prefix}/wells/{wi}", issues))
    return {"rows": rows, "issues": issues}
