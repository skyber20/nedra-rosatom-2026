"""Версия develop от исходного чертежа до рабочих интервалов, Excel и 3D."""

from contextlib import contextmanager
from argparse import BooleanOptionalAction
from itertools import combinations
import json
from math import ceil, isfinite
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile

from .legend_reference import prepare_legend as _prepare_legend
from .records import read_json, sha256, write_json


ASSETS = Path(__file__).with_name("develop_assets")
REQUEST_SCHEMA = "nedra/develop-request-v1"
WELL_EVIDENCE_SCHEMA = "nedra/reviewed-wells-v1"


@contextmanager
def new_directory(destination):
    """Publish an entire stage only after all its files have been written."""
    if destination.exists():
        raise FileExistsError(f"Каталог уже существует: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        folder = Path(staging) / "result"
        folder.mkdir()
        yield folder
        folder.rename(destination)


def _part_scale(section, number):
    from .calibration import part_vertical_reference

    data = section["pixel_scale"]
    values = data["metres_per_pixel"]
    methods = data["sources"]
    marks = next((group["marks"] for group in data["elevation_marks_in_source"]
                  if group["part"] == number), [])
    h, hm = values["horizontal"], methods["horizontal"]
    denominators = section["scale_denominators"]
    if denominators["horizontal"] == 1 and hm != "scale_bar":
        h, hm = None, None
    v, vm = part_vertical_reference(data, number, len(section["parts"]) > 1)
    if denominators["vertical"] == 1 and vm not in {"elevation_marks", "part_elevation_lines", "part_horizon_and_collars"}:
        v, vm = None, None
    return {"horizontal": h, "vertical": v, "horizontal_source": hm, "vertical_source": vm,
            "elevation_marks": marks, "warnings": data["warnings"]}


def _reviewed_wells(path, source):
    if path is None:
        return {}
    data = read_json(path)
    if (data.get("schema") != WELL_EVIDENCE_SCHEMA or data.get("source_sha256") != source["sha256"]
            or data.get("page") != source["page"]):
        raise ValueError("Паспорт ручных наблюдений должен относиться к этому файлу и странице")
    return data["wells"]


def _well_geometry(well, trace, part, scale, evidence, overprints=None, *, image=None, repeated_surface=None):
    from experiments.well_contacts.extract import axis_x
    from .water_level import nominal_scale_conflicts, water_line_crossings

    well_id = f"{part['id']}:w{trace['well_index']:03}"
    collar = well["mouth_px"]
    left, top, right, bottom = part["source_bbox_px"]
    toe = evidence.get("toe_px")
    toe_status = "detected_toe" if evidence.get("method") or evidence.get("toe_source", "").startswith("native_") else "reviewed_toe"
    printed_depth = evidence.get("printed_depth_m")
    water_depth = evidence.get("water_depth_m")
    water_depth = None if water_depth is None else float(water_depth)
    water_px = evidence.get("water_point_px")
    rejected_points = evidence.get("excluded_contacts_y_px", [])
    overprints = overprints or {}
    collar_z = evidence.get("collar_elevation_m", well["printed_collar_elevation_m"])
    vertical, vertical_source = scale["vertical"], scale["vertical_source"]
    if evidence:
        reference = evidence["collar_px"]
        if max(abs(a - b) for a, b in zip(reference, collar, strict=True)) > 6:
            raise ValueError(f"{well_id}: ручное наблюдение относится к другому устью")
    if toe is not None:
        if not (left <= toe[0] < right and collar[1] < toe[1] < bottom):
            raise ValueError(f"{well_id}: забой вне своей части или выше устья")
        if printed_depth is not None:
            if not isfinite(printed_depth) or printed_depth <= 0:
                raise ValueError(f"{well_id}: неположительная вертикальная глубина")
            reviewed = printed_depth / (toe[1] - collar[1])
            if vertical is not None and abs(reviewed / vertical - 1) > .08:
                if vertical_source in {"part_elevation_lines", "elevation_marks"} and len(scale["elevation_marks"]) >= 2:
                    vertical_source = "horizons_disagree_with_printed_depth"
                else:
                    vertical, vertical_source = None, "conflicting_vertical_references"
            elif vertical_source not in {"part_elevation_lines", "part_horizon_and_collars"}:
                vertical, vertical_source = reviewed, "printed_depth_and_" + toe_status
    ore = evidence.get("ore", [])
    if any(not (0 <= hit["from_m"] < hit["to_m"] and hit["grade_pct"] >= 0
                and (printed_depth is None or hit["to_m"] <= printed_depth)) for hit in ore):
        raise ValueError(f"{well_id}: проверьте глубины и содержание в наблюдениях оруднения")
    if water_depth is not None and not (0 <= water_depth and (printed_depth is None or water_depth <= printed_depth)):
        raise ValueError(f"{well_id}: проверьте напечатанную глубину уровня воды")
    if water_px is not None and not (left <= water_px[0] < right and collar[1] <= water_px[1] < (toe[1] if toe else bottom)):
        raise ValueError(f"{well_id}: уровень воды вне ствола")
    collar_source = evidence.get("collar_elevation_source") or ("printed_collar" if collar_z is not None else None)
    if collar_z is None and vertical is not None and scale["elevation_marks"]:
        mark = min(scale["elevation_marks"], key=lambda value: abs(value["y_px"] - collar[1]))
        collar_z = mark["elevation_m"] + (mark["y_px"] - collar[1]) * vertical
        collar_source = "projected_from_elevation_rule"

    def endpoint(point_px, status):
        delta_y = point_px[1] - collar[1]
        depth = 0.0 if delta_y == 0 else None if vertical is None else delta_y * vertical
        elevation = None if collar_z is None or depth is None else collar_z - depth
        along = None if scale["horizontal"] is None else (point_px[0] - left) * scale["horizontal"]
        return {"source_px": point_px, "depth_m": depth, "elevation_m": elevation,
                "along_m": along, "status": status}

    points = [endpoint(collar, "collar")]
    discarded_review = []
    for candidate in sorted(trace["candidates"], key=lambda item: item["point_in_source_px"][1]):
        x, y = candidate["point_in_source_px"]
        if not (left <= x < right and points[-1]["source_px"][1] < y < bottom):
            continue
        if repeated_surface is not None and candidate.get("track") == repeated_surface and y-collar[1] <= 3:
            discarded_review.append(dict(candidate, reason="collar_surface"))
            continue
        if water_depth is not None and vertical and abs((y-collar[1])*vertical-water_depth) <= max(.22, 3.5*vertical):
            discarded_review.append(dict(candidate, review_reason="water_marker"))
            continue
        if y >= evidence.get("geometry_limit_y_px", bottom):
            continue
        if toe is not None and y >= toe[1]:
            discarded_review.append(dict(candidate, review_reason="at_or_below_toe"))
            continue
        plan = part.get("confirmed_plan")
        if plan is not None and y >= plan["y_source_px"]-2:
            discarded_review.append(dict(candidate, review_reason="confirmed_lower_plan"))
            continue
        if max(abs(x - collar[0]), abs(y - collar[1])) <= 1:
            discarded_review.append(dict(candidate, review_reason="collar_surface_pixel"))
            continue
        if any(abs(y - review) <= .25 for review in rejected_points):
            discarded_review.append(dict(candidate, review_reason="reviewed_graphical_mark"))
            continue
        if candidate.get("track") in overprints:
            discarded_review.append(dict(candidate, review_reason=overprints[candidate["track"]]))
            continue
        point = dict(endpoint([x, y], candidate["position_status"]), unet_track=candidate.get("track"),
                     unet_score=candidate.get("score"), axis_evidence=candidate.get("axis_evidence"))
        for key in ("slope", "track"):
            if key in candidate:
                point[key] = candidate[key]
        points.append(point)
    toe_point = endpoint(toe, toe_status) if toe is not None else None
    if toe_point is not None:
        toe_point["detection_method"] = evidence.get("toe_source", "reviewed")
        toe_point["position_range_y_px"] = evidence.get("toe_position_range_y_px", [toe[1], toe[1]])
    if toe is not None:
        points.append(toe_point)

    intervals = []
    for i, (upper, lower) in enumerate(zip(points, points[1:]), 1):
        middle_y = (upper["source_px"][1] + lower["source_px"][1]) / 2
        middle_x = float(axis_x(trace["axis_in_part_px"], middle_y - top)) + left
        intervals.append({"id": f"{well_id}:i{i:02}", "well_key": well_id, "part_id": part["id"],
                          "order": i, "top": upper, "bottom": lower,
                          "texture_center_px": [middle_x, middle_y]})
    water_z = None if collar_z is None or water_depth is None else collar_z - water_depth
    water_source = evidence.get("water_source")
    if water_source is None and water_depth is not None:
        water_source = "reviewed_water_depth"
    water_point = endpoint(water_px, water_source or "observed_water_mark") if water_px is not None else None
    if water_point is not None and water_depth is not None:
        water_point["minus_printed_depth_m"] = (None if water_point["depth_m"] is None
                                                else water_point["depth_m"] - water_depth)
        water_point["depth_m"] = water_depth
        water_point["elevation_m"] = water_z
    water_candidates = []
    if image is not None and water_point is None and water_depth is None:
        water_candidates = water_line_crossings(
            image, part, trace["axis_in_part_px"], collar[1], toe[1] if toe is not None else None
        )
        if len(water_candidates) == 1:
            water_source = "blue_line_intersection"
            water_point = endpoint(water_candidates[0], water_source)
            if nominal_scale_conflicts(vertical, vertical_source, collar[1], collar_z, scale["elevation_marks"]):
                water_point.update(depth_m=None, elevation_m=None, calibration_warning="inconsistent_collar_elevation")
            water_depth = water_point["depth_m"]
            water_z = water_point["elevation_m"]
    return {"id": well_id, "number": str(well["id"] or ""), "part_id": part["id"],
            "collar": endpoint(collar, "collar"), "collar_check": well["collar_check"],
            "collar_elevation_source": collar_source,
            "toe": toe_point,
            "printed_depth_m": printed_depth, "water_m": water_z, "water_depth_m": water_depth,
            "water_point": water_point, "water_source": water_source,
            "water_line_candidates_px": water_candidates if len(water_candidates) > 1 else [],
            "vertical_metres_per_pixel": vertical, "vertical_source": vertical_source,
            "ore": ore, "reviewed": "number" in evidence, "intervals": intervals,
            "excluded_contacts": discarded_review, "trace_review_count": len(trace["review"])}


def _scan_well_marks(local, part, traces, wells, reviewed, ocr):
    from .well_annotations import collar_elevation, toe_marker, water_marker

    a, b, _, _ = part["source_bbox_px"]
    observations = {}
    for trace in traces:
        ordinal = trace["well_index"]
        well = wells[ordinal - 1]
        evidence = dict(reviewed.get(f"{part['id']}:w{ordinal:03}", well.get("auto_marks", {})))
        axis = trace["axis_in_part_px"]
        if "collar_elevation_m" not in evidence and well["printed_collar_elevation_m"] is None:
            header = collar_elevation(local, axis, well["id"], ocr)
            if header is not None:
                evidence.update(collar_elevation_m=header["elevation_m"], collar_elevation_source="local_header_ocr")
        if evidence.get("toe_px") is None:
            toe = toe_marker(local, axis, ocr, prior_scale=part["scale"]["vertical"], allow_geometry=True)
            if toe is not None:
                x, y = toe["source_px"]
                evidence.update(toe_px=[x + a, y + b], printed_depth_m=toe["depth_m"],
                                toe_source="native_cap_and_ocr" if toe["depth_m"] is not None else "native_terminal_cap")
                evidence["toe_position_range_y_px"] = [v+b for v in toe.get("position_range_y_px", [y, y])]
        if evidence.get("water_point_px") is None and evidence.get("water_depth_m") is None:
            limit = evidence["toe_px"][1] - b if evidence.get("toe_px") is not None else local.height
            prior_scale = part["scale"]["vertical"]
            if (prior_scale is None and evidence.get("printed_depth_m") and evidence.get("toe_px")
                    and limit > axis["top"]):
                prior_scale = evidence["printed_depth_m"] / (limit - axis["top"])
            mark = water_marker(local, axis, limit, ocr, prior_scale=prior_scale)
            if mark is not None and evidence.get("water_depth_m", mark["depth_m"]) == mark["depth_m"]:
                x, y = mark["source_px"]
                evidence.update(water_depth_m=mark["depth_m"], water_point_px=[x + a, y + b],
                                water_source="printed_blue_water_mark")
        if evidence:
            evidence.setdefault("collar_px", well["mouth_px"])
        observations[ordinal] = evidence
    return observations


def _scale_from_collars(scale, traces, wells, observations):
    if scale["vertical"] is not None:
        return
    anchors = [(mark["y_px"], mark["elevation_m"]) for mark in scale["elevation_marks"]]
    for trace in traces:
        ordinal = trace["well_index"]
        well = wells[ordinal - 1]
        height = observations[ordinal].get("collar_elevation_m", well["printed_collar_elevation_m"])
        if height is not None:
            anchors.append((well["mouth_px"][1], height))
    pairs = [(y2 - y1, (z1 - z2) / (y2 - y1))
             for (y1, z1), (y2, z2) in combinations(sorted(anchors), 2) if y2 - y1 >= 64]
    if pairs:
        _, rate = max(pairs)
        if rate > 0 and all(abs(v / rate - 1) <= .035 for _, v in pairs):
            scale.update(vertical=rate, vertical_source="printed_collar_references")
            scale["warnings"] = [flag for flag in scale["warnings"] if flag != "vertical_pixel_scale_unknown"]


def _scale_from_printed_depths(scale, traces, wells, observations):
    """Recover a common scale within one panel from independent measured shafts."""
    if scale["vertical"] is not None:
        return
    ratios = []
    for trace in traces:
        ordinal = trace["well_index"]
        evidence = observations[ordinal]
        depth, toe = evidence.get("printed_depth_m"), evidence.get("toe_px")
        if toe is None or depth is None or evidence.get("method") == "shaft_end_and_printed_depth":
            continue
        span = toe[1] - wells[ordinal-1]["mouth_px"][1]
        if span >= 64 and isfinite(depth) and depth > 0:
            ratios.append(depth / span)
    if len(ratios) < 3:
        return
    rate = median(ratios)
    if all(abs(value / rate - 1) <= .015 for value in ratios):
        scale.update(vertical=rate, vertical_source="printed_depths_in_part")
        scale["warnings"] = [flag for flag in scale["warnings"] if flag != "vertical_pixel_scale_unknown"]


def _interval_strips(strip, left, top, intervals, root, name, font):
    """One wide, labelled row per interval; keep the original aspect ratio in tall overviews."""
    from PIL import Image, ImageDraw

    rows = []
    boxes = {}
    for interval in intervals:
        upper, lower = (interval[end]["source_px"] for end in ("top", "bottom"))
        y1 = max(0, int(upper[1] - top) - 5)
        y2 = min(strip.height, ceil(lower[1] - top) + 6)
        sample = strip.crop((0, y1, strip.width, y2))
        points = ImageDraw.Draw(sample)
        for x, y in (upper, lower):
            for dx in (-13, 5):
                points.line((x-left+dx, y-top-y1, x-left+dx+8, y-top-y1), fill="#af1c60", width=2)
        sample.thumbnail((strip.width, 196), Image.Resampling.LANCZOS)
        rows.append((interval["order"], sample))
        boxes[interval["id"]] = [left, top + y1, left + strip.width, top + y2]

    gutter = 56
    panel = Image.new("RGB", (gutter + strip.width, sum(max(24, im.height) + 6 for _, im in rows)), "#f3f6f7")
    draw = ImageDraw.Draw(panel)
    y = 0
    for order, sample in rows:
        row_height = max(24, sample.height)
        draw.text((6, y + (row_height - 16) // 2), f"i{order:02d}", fill="#68103d", font=font)
        panel.paste(sample, (gutter, y + (row_height - sample.height) // 2))
        y += row_height + 6
    panel.save(root / name)
    return {"image": name, "sha256": sha256(root / name), "source_boxes_px": boxes}


def _well_panels(image, part, well, root, tracks=None, *, batch_size=16):
    """Preserve native pixels from inside each interval, both sides of the shaft."""
    from PIL import Image, ImageDraw, ImageFont

    a, b, c, d = part["source_bbox_px"]
    ox, oy = part["image_origin_px"]
    xs = [well["collar"]["source_px"][0]]
    xs.extend(point["source_px"][0] for interval in well["intervals"] for point in (interval["top"], interval["bottom"]))
    margin = min(440, max(144, round((c - a) * .08)))
    left = max(a, int(min(xs)) - margin)
    right = min(c, ceil(max(xs)) + margin + 1)
    top = max(b, int(well["collar"]["source_px"][1])-70)
    extent = (well["toe"] or (well["intervals"][-1]["bottom"] if well["intervals"] else well["collar"]))
    bottom = min(d, ceil(extent["source_px"][1])+28)
    strip = image.crop((left-a+ox, top-b+oy, right-a+ox, bottom-b+oy))
    header = 28
    panel = Image.new("RGB", (strip.width+90, strip.height+header), "white")
    panel.paste(strip, (0, header))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=15)
    draw.text((6, 5), f"Well {well['number'] or well['id']} / native context", fill="#223237", font=font)
    # The numbered brackets are in the margin; their endpoints also mark the shaft.
    for interval in well["intervals"]:
        y1 = interval["top"]["source_px"][1] - top + header
        y2 = interval["bottom"]["source_px"][1] - top + header
        rail = strip.width + 5
        draw.line([(rail + 5, y1), (rail, y1), (rail, y2), (rail + 5, y2)], fill="#af1c60")
        draw.text((rail + 10, (y1 + y2) / 2 - 7), f"i{interval['order']:02d}", fill="#68103d", font=font)
        for point in (interval["top"], interval["bottom"]):
            x, y = point["source_px"]
            y = y - top + header
            for dx in (-13, 5):
                draw.line((x - left + dx, y, x - left + dx + 8, y), fill="#af1c60", width=2)
    stem = well["id"].replace(":", "-")
    context_name = f"panels/{stem}-context.png"
    panel.save(root / context_name)
    batches = []
    for offset in range(0, len(well["intervals"]), batch_size):
        batch = well["intervals"][offset:offset + batch_size]
        canvas = Image.new("RGB", (572, 32 + 86*len(batch)), "#f3f6f7")
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 7), f"Well {well['number'] or stem}   LEFT  /  RIGHT", fill="#223237", font=font)
        expanded = []
        for i, interval in enumerate(batch):
            x, y = interval["texture_center_px"]
            row_y = i*86 + 32
            draw.text((10, row_y+12), f"i{interval['order']:02d}", fill="#36515a", font=font)
            draw.text((10, row_y+35), f"y={y:.1f}", fill="#36515a", font=font)
            y1 = max(b, ceil(interval["top"]["source_px"][1]+1))
            y2 = min(d, ceil(interval["bottom"]["source_px"][1]-1))
            height = y2 - y1
            if height >= 98:
                band = 33
                centers = [round(y1 + height * fraction) for fraction in (.27, .73)]
                windows = [(mid - band//2, mid - band//2 + band) for mid in centers]
            else:
                windows = [(max(y1, round(y)-28), min(y2, round(y)+29))]
            boxes = []
            full_height = []
            for j, (x1, x2) in enumerate(((round(x)-126, round(x)-12), (round(x)+12, round(x)+126))):
                # Bound pixels by midlines between the traced shafts at this depth.
                axes = part.get("sampling_axes", [])
                ymid = y - b
                from experiments.well_contacts.extract import axis_x
                other_x = [a + float(axis_x(axis, ymid)) for key, axis in axes if key != well["id"]]
                left_mid = max([a, *(ceil((x+xx)/2) for xx in other_x if xx<x)])
                right_mid = min([c, *(int((x+xx)/2) for xx in other_x if xx>x)])
                x1, x2 = max(left_mid, x1), min(right_mid, x2)
                if height >= 98 and x2 > x1:
                    full_height.append((j, [x1, y1, x2, y2]))
                paste_y = row_y + 4
                for lo, hi in windows:
                    if x2 <= x1 or hi <= lo:
                        continue
                    boxes.append([x1, lo, x2, hi])
                    patch = image.crop((x1-a+ox, lo-b+oy, x2-a+ox, hi-b+oy))
                    factor = min(2, 72 / patch.height) if len(windows) == 1 else 1
                    if factor > 1:
                        patch = patch.resize((round(patch.width*factor), round(patch.height*factor)),
                                             Image.Resampling.NEAREST)
                    canvas.paste(patch, (89+j*240, paste_y))
                    paste_y += patch.height + 3
            interval["texture_source_boxes_px"] = boxes
            if full_height:
                expanded.append((interval, full_height))
        name = f"panels/{stem}-{offset//batch_size+1:02d}.png"
        canvas.save(root / name)
        descriptor = {"image": name, "sha256": sha256(root / name), "interval_ids": [r["id"] for r in batch]}
        if tracks is not None:
            from .interval_crops import make_board
            descriptor["adaptive"] = make_board(image,part,well,batch,tracks,root,name.replace(".png","-adaptive.png"))
        descriptor["interval_strips"] = _interval_strips(
            strip, left, top, batch, root, name.replace(".png", "-strips.png"), font
        )
        if expanded:
            detail = Image.new("RGB", (556, 164*ceil(len(expanded)/2)), "#f3f6f7")
            captions = ImageDraw.Draw(detail)
            tiles = {}
            for i, (interval, boxes) in enumerate(expanded):
                tile_x, tile_y = (i % 2)*278, (i//2)*164
                x_at, y_at = tile_x + 7, tile_y + 5
                tiles[interval["id"]] = [tile_x, tile_y, tile_x+278, tile_y+164]
                captions.text((x_at, y_at), f"i{interval['order']:02d}    LEFT / RIGHT", fill="#36515a", font=font)
                for side, (x1, y1, x2, y2) in boxes:
                    patch = image.crop((x1-a+ox, y1-b+oy, x2-a+ox, y2-b+oy))
                    patch.thumbnail((114, 134), Image.Resampling.LANCZOS)
                    detail.paste(patch, (x_at+side*132, y_at+20))
                interval["texture_detail_boxes_px"] = [box for _, box in boxes]
            file = name.replace(".png", "-detail.png")
            detail.save(root / file)
            descriptor["detail"] = {"image": file, "sha256": sha256(root / file),
                                    "interval_ids": list(tiles), "tiles_xyxy": tiles}
        batches.append(descriptor)
    return {"context": context_name, "context_sha256": sha256(root / context_name),
            "context_source_bbox_px": [left, top, right, bottom], "context_header_px": header, "batches": batches}


def prepare_request(extraction, traces, root, legend=None, legend_page=None, well_evidence=None, *, legend_catalog=None, progress=None, reader=None):
    """Prepare geometry and raster evidence bound to the exact inference run."""
    from .recognition import LocalOCR

    manifest = extraction / "manifest.json"
    contacts = traces / "contacts.json"
    meta, found = read_json(manifest), read_json(contacts)
    if found["input_manifest_sha256"] != sha256(manifest):
        raise ValueError("Трассы рассчитаны для другого паспорта нарезки")
    original = meta["source"]
    checked = _reviewed_wells(well_evidence, original)
    legend_data = _prepare_legend(root, legend, legend_page, legend_catalog)
    request = {"schema": REQUEST_SCHEMA, "source": {k: original[k] for k in ("filename", "page", "sha256")},
               "manifest_sha256": sha256(manifest), "contacts_sha256": sha256(contacts),
               "checkpoint_sha256": found["checkpoint_sha256"], "settings": found["settings"],
               "contact_method": found.get("model"), "trained_crossing_target": found.get("trained_crossing_target"),
               "legend": legend_data,
               "well_evidence_sha256": sha256(well_evidence) if well_evidence else None,
               "parts": [], "wells": [], "unresolved_wells": []}
    (root / "panels").mkdir()
    used = set()
    with tempfile.TemporaryDirectory() as ocr_dir, LocalOCR(ocr_dir) as ocr:
        _prepare_wells(meta, found, checked, request, used, extraction, traces, root, ocr, reader)
    if set(checked) - used:
        raise ValueError(f"Нет скважин из ручных наблюдений: {', '.join(sorted(set(checked)-used))}")
    from .red_ore import add_red_ore

    if progress:
        progress("uranium", "Ищем красные интервалы урана отдельно от пород.")
    add_red_ore(extraction, root, meta["sections"], found["sections"], request)
    write_json(root / "request.json", request)
    return request


def _prepare_wells(meta, found, checked, request, used, extraction, traces, root, ocr, reader):
    import numpy as np
    from PIL import Image
    from .collar_surface import repeated_surface_track
    from .legend_reference import uses_first_catalog
    from .printed_symbols import interval_marks, set_printed_symbols

    from .well_annotations import technical_contacts, confirmed_plan_y
    measure_print = reader == "develop" and uses_first_catalog(request["legend"])

    for section, traced in zip(meta["sections"], found["sections"], strict=True):
        file = extraction / section["image"]
        if traced["id"] != section["id"] or traced["image_sha256"] != sha256(file):
            raise ValueError(f"Трассы или PNG не соответствуют {section['id']}")
        request["unresolved_wells"].extend(
            dict(item, section_id=section["id"]) for item in traced["unresolved_wells"]
        )
        with Image.open(file) as image:
            for geometry, part in zip(section["parts"], traced["parts"], strict=True):
                number = part["part"]
                if any(geometry[key] != part[key] for key in ("source_bbox_px", "image_origin_px")):
                    raise ValueError(f"{section['id']}: координаты части изменились")
                descriptor = {"id": f"{section['id']}:p{number}", "section_id": section["id"],
                              "line": section["line"], "source_id": section["source_id"],
                              "page": section["source_page"], "part": number,
                              "source_bbox_px": part["source_bbox_px"], "image_origin_px": part["image_origin_px"],
                              "preview": part.get("preview"), "trace_file": part.get("trace_file"),
                              "scale": _part_scale(section, number)}
                request["parts"].append(descriptor)
                a, b, c, d = descriptor["source_bbox_px"]
                ox, oy = descriptor["image_origin_px"]
                local = image.crop((ox, oy, ox + c - a, oy + d - b))
                descriptor["confirmed_plan"] = confirmed_plan_y(local, geometry, section["wells"], ocr)
                observations = _scan_well_marks(local, descriptor, part["wells"], section["wells"], checked, ocr)
                _scale_from_collars(descriptor["scale"], part["wells"], section["wells"], observations)
                _scale_from_printed_depths(descriptor["scale"], part["wells"], section["wells"], observations)
                from .interval_crops import load_tracks
                tracks = load_tracks(traces, part) if part.get("trace_file") else []
                axes = [(f"{descriptor['id']}:w{tr['well_index']:03}", tr["axis_in_part_px"]) for tr in part["wells"]]
                records = []
                print_measurements = []
                for trace in part["wells"]:
                    well = section["wells"][trace["well_index"]-1]
                    key = f"{descriptor['id']}:w{trace['well_index']:03}"
                    evidence = observations[trace["well_index"]]
                    if trace["well_id"] != well["id"] or (key in checked and checked[key]["number"] != well["id"]):
                        raise ValueError(f"{key}: номер скважины расходится с паспортом")
                    water = evidence.get("water_point_px")
                    overprints = technical_contacts(local, trace["candidates"], tracks, None if water is None else water[1]-b)
                    surface = repeated_surface_track(image, descriptor, well, trace, tracks)
                    if reader:
                        from .native_contacts import bilateral_contacts
                        extra = bilateral_contacts(image, descriptor, trace, well["mouth_px"], evidence)
                        trace = dict(trace, candidates=trace["candidates"]+extra)
                    record = _well_geometry(well, trace, descriptor, descriptor["scale"], evidence, overprints, image=image, repeated_surface=surface)
                    panel = dict(descriptor, sampling_axes=axes)
                    if reader == "overview":
                        from .interval_overview import overview_panels
                        record["panels"] = overview_panels(image, panel, record, root)
                    elif reader == "local":
                        from .interval_crops import local_panels
                        record["panels"] = local_panels(image, panel, record, tracks, root)
                    else:
                        record["panels"] = _well_panels(image, panel, record, root, tracks if reader != "develop" else None,
                                                       batch_size=4 if reader == "develop" else 16)
                        if reader == "develop":
                            record["panels"]["native_source_available"] = True
                            if measure_print:
                                from .interval_focus import prepare_focus
                                for interval in record["intervals"]:
                                    marks = interval_marks(image, panel, record, interval, tracks)
                                    if marks is not None:
                                        print_measurements.append((interval, marks))
                                    focus = prepare_focus(image, panel, record, interval, tracks,
                                                          trace["axis_in_part_px"], root)
                                    if focus:
                                        interval["focus"] = focus
                    request["wells"].append(record)
                    records.append(record)
                    used.add(key)
                set_printed_symbols(print_measurements)
                local.close()
                if descriptor["preview"]:
                    _export_points_preview(image, descriptor, records, root / "previews" / descriptor["preview"])


def _export_points_preview(image, part, wells, destination):
    from PIL import Image, ImageDraw

    a, b, c, d = part["source_bbox_px"]
    ox, oy = part["image_origin_px"]
    preview = image.crop((ox, oy, ox + c - a, oy + d - b)).convert("RGB")
    preview.thumbnail((1500, 1000), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(preview)
    sx, sy = preview.width / (c - a), preview.height / (d - b)
    for well in wells:
        contacts = [(i["bottom"], "#206a52", 4) for i in well["intervals"] if i["bottom"].get("unet_track") is not None]
        landmarks = [(well["collar"], "#282c36", 4), (well["toe"], "#282c36", 4), (well["water_point"], "#057ab4", 5)]
        for point, color, radius in landmarks + contacts:
            if point is None:
                continue
            x, y = point["source_px"]
            x, y = (x - a) * sx, (y - b) * sy
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color, outline="white", width=1)
    destination.parent.mkdir(exist_ok=True)
    preview.save(destination)


def prepare(args):
    from .pipeline import process_upload
    from .contacts import trace_extraction

    catalog = getattr(args, "legend_catalog", None)
    legend = args.legend or (args.input if args.legend_page is not None else None)
    with new_directory(args.output) as root:
        process_upload(args.input, root / "extraction", page=args.page, include_wells=False,
                       read_well_marks=True)
        traces = trace_extraction(root / "extraction", root / "traces", args.checkpoint,
                                  threshold=args.threshold, threads=args.threads)
        traces["input_directory"] = str((args.output / "extraction").resolve())
        write_json(root / "traces" / "contacts.json", traces)
        (root / "vlm").mkdir()
        prepare_request(root / "extraction", root / "traces", root / "vlm",
                        legend, args.legend_page, args.well_evidence, legend_catalog=catalog)
    print(f"Материалы VLM  {args.output / 'vlm' / 'request.json'}")


def request_from_saved(args):
    with new_directory(args.output) as root:
        prepare_request(args.extraction, args.traces, root, args.legend, args.legend_page, args.well_evidence,
                        legend_catalog=args.legend_catalog)
    print(f"Материалы VLM  {args.output / 'request.json'}")


def _node(args, arguments):
    modules = args.artifact_modules or os.environ.get("NEDRA_ARTIFACT_MODULES")
    node = args.node or os.environ.get("NEDRA_NODE") or "node"
    if not modules and arguments[0] == "single" and len(arguments) == 3 and (ASSETS.parent/"node_modules/exceljs").is_dir():
        subprocess.run([node, str(ASSETS/"workbook.mjs"), "single-portable", *map(str, arguments[1:])], check=True)
        return
    if not modules:
        cache = (Path.home() / ".cache" / "codex-runtimes" / "codex-primary-runtime"
                 / "dependencies" / "node")
        if (cache / "node_modules" / "@oai" / "artifact-tool").exists():
            modules = cache / "node_modules"
            node = args.node or os.environ.get("NEDRA_NODE") or str(cache / "bin" / "node")
    if not modules:
        if arguments[0] == "single" and len(arguments) == 3:
            subprocess.run([node, str(ASSETS / "workbook.mjs"), "single-portable", *map(str, arguments[1:])], check=True)
            return
        raise ValueError("Укажите каталог node_modules с @oai/artifact-tool через --artifact-modules")
    with tempfile.TemporaryDirectory() as directory:
        staging = Path(directory)
        (staging / "node_modules").symlink_to(Path(modules).resolve(), target_is_directory=True)
        shutil.copyfile(ASSETS / "workbook.mjs", staging / "workbook.mjs")
        subprocess.run([node, str(staging / "workbook.mjs"), *map(str, arguments)], check=True)


def export(args):
    from .legend_vlm import validate_result
    from .validation import validate_geometry, finalize_xlsx

    request = read_json(args.request / "request.json")
    validate_geometry(request)
    labels = validate_result(args.request, read_json(args.labels))
    with new_directory(args.output) as root:
        bundle = root / "workbook-input.json"
        write_json(bundle, {"request": request, "labels": labels})
        _node(args, ["export", bundle, root, "preview" if args.preview else "plain"])
        bundle.unlink()
        finalize_xlsx(root / "Разрез.xlsx")
        progress = getattr(args, "progress", None)
        if progress:
            progress("model", "Строим 3D из сохранённого Excel.")
        _build_scene(args, root / "Разрез.xlsx", root / "Разрез-3D.html")
    print(f"Excel и 3D  {args.output}")


def _build_scene(args, workbook, output):
    from urllib.parse import quote

    if output.exists():
        raise FileExistsError(f"Файл уже существует: {output}")
    if args.plotly_js:
        library = Path(args.plotly_js).read_text(encoding="utf-8")
        library = "<script>" + library.replace("</script", "<\\/script") + "</script>"
    else:
        library = '<script src="https://cdn.plot.ly/plotly-3.3.0.min.js"></script>'
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "scene.json"
        _node(args, ["scene", workbook.resolve(), path])
        scene = read_json(path)
    scene["workbook_sha256"] = sha256(workbook)
    scene["workbook_name"] = workbook.name
    scene["workbook_link"] = quote(os.path.relpath(workbook.resolve(), output.parent.resolve()), safe="/")
    payload = json.dumps(scene, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    template = (ASSETS / "section_3d.html").read_text(encoding="utf-8")
    content = template.replace("__NEDRA_SCENE__", payload).replace("__NEDRA_PLOTLY__", library)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        file.write(content)


def refresh(args):
    _build_scene(args, args.workbook, args.output)
    print(f"3D из книги  {args.output}")


def check_canny(args):
    from .canny_lithology import write_report

    report = write_report(args.request, args.labels, args.output)
    print(f"Проверено интервалов {len(report['rows'])}, расхождений {report['counts'].get('disagree', 0)}. {args.output}")


def workbook_args(single_sheet):
    from .trial import single
    single_sheet.add_argument("input", type=Path)
    single_sheet.add_argument("output", type=Path)
    single_sheet.add_argument("--series", type=int, choices=(1, 2, 3), default=0,
                              help="Папка исходного чертежа для измерений. Легенда пород едина для всех файлов")
    single_sheet.add_argument("--reader", choices=("auto", "overview", "develop", "local"), default="auto",
                              help="Авто: печатная легенда, полосы и фрагменты с DeepSeek, иначе локальный OpenCV")
    single_sheet.add_argument("--detector", choices=("unet", "nvidia", "cv"), default="unet")
    single_sheet.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    single_sheet.add_argument("--checkpoint", type=Path, help="Локальные веса выбранного детектора")
    single_sheet.add_argument("--threshold", type=float, help="Порог вероятности контакта для нейросетевого детектора")
    single_sheet.add_argument("--page", type=int, default=1)
    single_sheet.add_argument("--raster", type=int, help="Только указанный растр PDF (с 1). По умолчанию вся страница")
    single_sheet.add_argument("--threads", type=int, default=4)
    single_sheet.add_argument("--workers", type=int, default=4)
    single_sheet.add_argument("--env-file", type=Path)
    single_sheet.add_argument("--run-dir", type=Path, help="Сохранить растры, трассы, ответы модели и замеры")
    single_sheet.add_argument("--canny-report", type=Path, metavar="JSON",
                              help="Сравнить ID DeepSeek с контурами штриховок и сохранить отчёт для проверки")
    single_sheet.set_defaults(action=single)


def register_parser(parser):
    from .legend_vlm import label

    stage = parser.add_subparsers(dest="develop_stage", required=True)
    workbook_args(stage.add_parser("single", help="Из растра в XLSX с одним листом, ID фото и замерами"))
    check = stage.add_parser("check-canny", help="Сверить готовые ответы с контурами штриховок на сохранённых панелях")
    check.add_argument("request", type=Path, help="Каталог с request.json и панелями")
    check.add_argument("labels", type=Path, help="Готовые labels.json для этого запроса")
    check.add_argument("output", type=Path, help="Путь к отчёту JSON")
    check.set_defaults(action=check_canny)
    prepared = stage.add_parser("prepare", help="Нарезка, скважины, U-Net и материалы для VLM")
    prepared.add_argument("input", type=Path)
    prepared.add_argument("output", type=Path)
    prepared.add_argument("--page", type=int, default=1)
    prepared.add_argument("--checkpoint", type=Path, required=True)
    prepared.add_argument("--threshold", type=float)
    prepared.add_argument("--threads", type=int, default=4)
    prepared.add_argument("--legend", type=Path, help="Файл с легендой, по умолчанию исходный PDF")
    prepared.set_defaults(action=prepare)

    request = stage.add_parser("request", help="Материалы VLM из уже рассчитанной нарезки и трасс")
    request.add_argument("extraction", type=Path)
    request.add_argument("traces", type=Path)
    request.add_argument("output", type=Path)
    request.add_argument("--legend", type=Path)
    request.set_defaults(action=request_from_saved)
    for command in (prepared, request):
        reference = command.add_mutually_exclusive_group()
        reference.add_argument("--legend-page", type=int, help="Страница новой легенды")
        reference.add_argument("--legend-catalog", type=Path, help="Общий справочник литологических знаков")
        command.add_argument("--well-evidence", type=Path, help="Проверенные координаты забоев и печатные отметки")

    labels = stage.add_parser("label", help="Прочитать легенду и сопоставить интервалы через VLM")
    labels.add_argument("request", type=Path)
    labels.add_argument("output", type=Path)
    labels.add_argument("--endpoint", required=True, help="Явный базовый URL OpenAI-совместимого VLM, включая /v1")
    labels.add_argument("--model", required=True)
    labels.add_argument("--visual-ids", action=BooleanOptionalAction,
                        help="Responses API, ID-коллаж, вырезки по контактам и reasoning none. Автовыбор для Selectel DeepSeek")
    labels.add_argument("--timeout", type=int, default=180)
    labels.add_argument("--workers", type=int, help="Число одновременных запросов к VLM, для визуальных ID по умолчанию 3")
    labels.add_argument("--reasoning-effort", help="Режим рассуждений провайдера, например none")
    labels.set_defaults(action=label)

    workbook = stage.add_parser("export", help="Собрать целевой Excel и связанный с ним 3D")
    workbook.add_argument("request", type=Path)
    workbook.add_argument("labels", type=Path)
    workbook.add_argument("output", type=Path)
    workbook.add_argument("--preview", action="store_true", help="Рендер предпросмотра каждого листа Excel")
    workbook.set_defaults(action=export)

    scene = stage.add_parser("refresh-3d", help="Обновить 3D из отредактированного Excel")
    scene.add_argument("workbook", type=Path)
    scene.add_argument("output", type=Path)
    scene.set_defaults(action=refresh)
    for command in (workbook, scene):
        command.add_argument("--node", help="Путь к Node.js")
        command.add_argument("--artifact-modules", help="Каталог node_modules с @oai/artifact-tool")
        command.add_argument("--plotly-js", type=Path, help="Локальный Plotly.js для автономного HTML")
