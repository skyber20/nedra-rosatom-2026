"""Use the verified one-sheet interval records in the existing offline 3D viewer."""

import json
from urllib.parse import quote

from .develop import ASSETS
from .records import sha256


def write_scene(book, request, labels, plotly):
    answers = {r["interval_id"]: r for r in labels["labels"]}
    parts = {p["id"]: dict(id=p["id"], section=p["section_id"], line=p["line"], raster=p["source_id"],
                           page=p["page"], part=p["part"], x0=p["source_bbox_px"][0], y0=p["source_bbox_px"][1],
                           horizontal=p["scale"]["horizontal"], wells=[]) for p in request["parts"]}
    for row, w in enumerate(request["wells"], 2):
        x, y = w["collar"]["source_px"]
        water = (w.get("water_point") or {}).get("source_px", [None, None])
        well = dict(id=w["id"], number=w["number"], part=w["part_id"], x=x, y=y, z=w["collar"]["elevation_m"],
                    along=w["collar"]["along_m"], depth=w["printed_depth_m"], water=w["water_m"],
                    water_x=water[0], water_y=water[1], intervals=[], ore=[])
        for i in w["intervals"]:
            top, base, label = i["top"], i["bottom"], answers[i["id"]]
            well["intervals"].append(dict(id=i["id"], well=w["id"], part=w["part_id"], order=i["order"],
                code=label["code"], name=label["name"] or "Не определено", evidence=label["evidence"], row=row,
                status="Проверить" if label.get("geometry_review") else "", x1=top["source_px"][0], y1=top["source_px"][1],
                x2=base["source_px"][0], y2=base["source_px"][1], d1=top["depth_m"], d2=base["depth_m"],
                z1=top["elevation_m"], z2=base["elevation_m"], s1=top["along_m"], s2=base["along_m"]))
        for hit in w.get("red_ore_intervals", []):
            x1, y1 = hit["source_top_px"]
            x2, y2 = hit["source_bottom_px"]
            well["ore"].append(dict(x1=x1, y1=y1, x2=x2, y2=y2, d1=hit["from_m"], d2=hit["to_m"]))
        parts[w["part_id"]]["wells"].append(well)
    for part in parts.values():
        part["metres"] = bool(part["wells"]) and all(w["z"] is not None and w["along"] is not None and
            all(None not in (i["s1"], i["s2"], i["z1"], i["z2"]) for i in w["intervals"]) for w in part["wells"])
    scene = dict(parts=list(parts.values()), legend=[{"id": e["code"], "name": e["name"]} for e in labels["legend"]],
                 workbook_name=book.name, sheet_name="Sheet1", workbook_sha256=sha256(book), workbook_link=quote(book.name))
    template = (ASSETS/"section_3d.html").read_text()
    data = json.dumps(scene, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    library = plotly.read_text().replace("</script", "<\\/script")
    book.with_name("Разрез-3D.html").write_text(template.replace("__NEDRA_SCENE__", data)
        .replace("__NEDRA_PLOTLY__", "<script>"+library+"</script>"), encoding="utf-8")
