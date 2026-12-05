"""Vector intersections and source/local coordinates, independent of rendering."""
from __future__ import annotations

import numpy as np


def intersections(contacts, well):
    """Intersect a vertical axis with polylines, keeping close distinct contacts.

    Shared vertices are deduplicated only within the same contact at 1e-7 px.
    Collinear segments have no unique crossing and are reported as ambiguous.
    """
    x = float(well["x"])
    points, ambiguous = [], []
    for contact in contacts:
        path = np.asarray(contact["points"], dtype=float)
        if contact.get("closed") and not np.allclose(path[0], path[-1]):
            path = np.vstack((path, path[0]))
        values = []
        for a, b in zip(path[:-1], path[1:]):
            if abs(b[0] - a[0]) < 1e-10:
                if abs(a[0] - x) < 1e-8 and max(a[1], b[1]) >= well["top"] and min(a[1], b[1]) <= well["bottom"]:
                    ambiguous.append({"contact_id": contact["id"], "reason": "axis_collinear_with_contact"})
                continue
            t = (x - a[0]) / (b[0] - a[0])
            if -1e-10 <= t <= 1 + 1e-10:
                y = float(a[1] + t * (b[1] - a[1]))
                if well["top"] < y < well["bottom"] and not any(abs(y-z) < 1e-7 for z in values):
                    values.append(y)
        for j, y in enumerate(sorted(values)):
            points.append({"id": f"{contact['id']}-{j}", "contact_id": contact["id"], "point_px": [x, y]})
    return sorted(points, key=lambda p: p["point_px"][1]), ambiguous


def strip_annotation(geometry, well_index, bbox, valid=None):
    x0, y0, x1, y1 = map(int, bbox)
    well = geometry["wells"][well_index]
    points, ambiguous = intersections(geometry["contacts"], well)
    for point in points:
        x, y = point["point_px"]
        point["source_point_px"] = [x, y]
        point["point_px"] = [x-x0, y-y0]
        point["opaque_at_axis"] = bool(valid is not None and valid[int(round(y)), int(round(x))] == 0)
    bounds = [well["top"]] + [p["source_point_px"][1] for p in points] + [well["bottom"]]
    intervals = [{"top_y_px": a-y0, "bottom_y_px": b-y0, "thickness_px": b-a,
                  "lithology": None} for a, b in zip(bounds[:-1], bounds[1:])]
    return {
        "well_index": well_index, "crop_bbox_px": list(bbox), "source_bbox_px": list(bbox),
        "image_origin_px": [x0, y0], "resampling": "none", "pixel_scale": None,
        "shaft": {"x": well["x"]-x0, "top": well["top"]-y0, "bottom": well["bottom"]-y0},
        "side_context_px": [well["x"]-x0, x1-1-well["x"]],
        "intersections": points, "intervals": intervals, "ambiguous": ambiguous,
        "truth_status": "exact synthetic vector geometry; not real expert annotations",
        "coordinate_convention": "integer coordinates are pixel centres, exclusive xyxy",
    }
