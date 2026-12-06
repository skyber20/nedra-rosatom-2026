"""Обработка загруженного листа в исходном разрешении. Основной объект — геологический разрез."""

import hashlib
import json
import re
import struct
import tempfile
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageCms

from .calibration import collar_elevation_check, part_vertical_reference, section_pixel_scale, stamp_ruler
from .layout import Drawing, clamp, geometric_heads, header_evidence, match_headers
from .recognition import LocalOCR, legend_sheet_title, line_ids, printed_collar_elevation, printed_well_id, read_scales, scale_axis
from .sections import collect_sections, legend_key_in_body, locate_panels, panel_footer, shared_notes, union
from .source import load_sources


SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def save_json(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_png(image, path):
    image.save(path, icc_profile=SRGB, compress_level=3)


def sheet_context(image, drawing, ocr, root, number):
    box = drawing.stamp
    stamp, _ = ocr.read(image, box, zoom=2, max_side=1600)
    scales = read_scales(stamp)
    if not all(scales.values()):
        a, b, c, d = box
        cell = clamp((a, d-.32*(d-b), a+.42*(c-a), d), image.size)
        extra, words = ocr.read(image, cell, zoom=2, psm=6)
        for axis, value in read_scales(extra).items():
            if scales[axis] is None:
                scales[axis] = value
        stamp += "\n" + extra
        # A faint colon can disappear in block OCR. Read the printed axis and
        # ratio together on their own line before accepting a denominator.
        recovered = {"horizontal": set(), "vertical": set()}
        for word in words:
            axis = scale_axis(word.text)
            if axis and scales[axis] is None:
                left, top, right, bottom = word.box
                h = max(1, word.height)
                row = clamp((max(a, left-h), top-.45*h, min(c, right+15*h), bottom+.45*h), image.size)
                text, _ = ocr.read(image, row, zoom=2, psm=7)
                value = read_scales(text)[axis]
                if value:
                    recovered[axis].add(value)
                    stamp += "\n" + text
        for axis, values in recovered.items():
            if len(values) == 1:
                scales[axis] = values.pop()
    suffix = "" if number == 1 else f"-{number:02d}"
    stamp_image = f"context/stamp{suffix}.png"
    save_png(image.crop(box), root / stamp_image)
    notes = shared_notes(image, drawing, ocr)
    drawing.shared_note_boxes = [note["bbox_px"] for note in notes]
    for i, note in enumerate(notes, 1):
        a, b, c, d = note["bbox_px"]
        note["image"] = f"context/note-{number:02d}-{i:02d}.png"
        bounds = clamp((a-4, b-4, c+4, d+4), image.size)
        note["bbox_px"] = bounds
        save_png(image.crop(bounds), root / note["image"])
    return {"stamp_ocr": stamp, "stamp_bbox_px": box, "stamp_image": stamp_image,
            "stamp_line_ids": line_ids(stamp), "sheet_scales": scales, "shared_notes": notes}


def well_crop(head, ordered, index, frame, size):
    x0, _, x1, _ = frame
    left = (ordered[index-1].x + head.x)//2 if index else x0
    right = (ordered[index+1].x + head.x)//2 if index+1 < len(ordered) else x1
    margin = 2*head.size
    left, right = min(left-margin, head.x-7*head.size), max(right+margin, head.x+7*head.size)
    if head.label:
        _, a, b = head.label
        left = min(left, a.box[0]-margin, b.box[0]-margin)
        right = max(right, a.box[2]+margin, b.box[2]+margin)
    return clamp((left, 0, right, size[1]), size)


def _safe_name(value):
    return re.sub(r"[^\w-]", "_", value)


def _section_metadata(group, panels, context, has_stamp):
    warnings = list(dict.fromkeys(flag for p in group for flag in p.warnings))
    ids = {v for p in group for v in p.line_ids}
    stamp_ids = context["stamp_line_ids"]
    all_named = {v for p in panels for v in p.line_ids}
    line = next(iter(ids)) if len(ids) == 1 else None
    if not ids and len(stamp_ids) == 1 and all_named.issubset(stamp_ids):
        line = stamp_ids[0]
    if not line:
        warnings.append("ambiguous_line" if len(ids) > 1 else "line_not_read")
    common = (len(panels) == 1 or has_stamp and
              (len(stamp_ids) != 1 or line in stamp_ids or all_named.issubset(stamp_ids)))
    scales, sources = {}, {}
    for axis in ("horizontal", "vertical"):
        local = {p.scales[axis] for p in group if p.scales.get(axis)}
        if len(local) == 1:
            scales[axis], sources[axis] = next(iter(local)), "section"
        elif not local and common and "conflicting_panel_scales" not in warnings:
            scales[axis] = context["sheet_scales"][axis]
            sources[axis] = "sheet_stamp" if scales[axis] else None
        else:
            scales[axis], sources[axis] = None, None
    if not all(scales.values()):
        warnings.append("scale_not_fully_read")
    return line, scales, sources, warnings


def _section_image(image, drawing, group, panels):
    parts = [p.box for p in group]
    if len(parts) == 1:
        box = parts[0]
    elif len(group) == len(panels):
        box = drawing.frame
    else:
        box = union(parts)
        others = [p for p in panels if all(p is not own for own in group)]
        if any(min(box[2], p.box[2]) > max(box[0], p.box[0]) and
               min(box[3], p.box[3]) > max(box[1], p.box[1]) for p in others):
            box = None
    if box:
        return image.crop(box), box, [(a-box[0], b-box[1]) for a, b, _, _ in parts]
    # A rectangular crop of a wrapped section would also include another section.
    # Copy its printed fragments at native sampling and record both coordinate systems.
    gap = 16
    out = Image.new("RGB", (max(c-a for a, b, c, d in parts),
                             sum(d-b for a, b, c, d in parts) + gap*(len(parts)-1)), "white")
    y, origins = 0, []
    for box in parts:
        origins.append((0, y))
        out.paste(image.crop(box), (0, y))
        y += box[3]-box[1]+gap
    return out, None, origins


def _collar_data(head, calibration, part, *, multipart=False):
    elevation = printed_collar_elevation(head)
    return {"printed_collar_elevation_m": elevation,
            "collar_check": collar_elevation_check(calibration, part, head.y, elevation, multipart=multipart)}


def _save_well(root, image, source, panel, collar, section, head, well_id, index, ordinal, repeated, stamp):
    flags = []
    if head.similarity is None:
        flags.append("mouth_inferred_from_label_and_vertical_stroke")
    if well_id is None:
        flags.append("well_id_not_read")
    elif repeated:
        flags.append("repeated_id_on_sheet")
    header = None
    if head.label:
        _, upper, lower = head.label
        header = {"identifier_text": upper.text, "identifier_bbox_px": upper.box,
                  "lower_text": lower.text, "lower_bbox_px": lower.box,
                  "ocr_confidence": round(min(upper.confidence, lower.confidence), 1)}
        if well_id != head.label[0]:
            header["identifier_source"] = "header_and_printed_well_list"
        if header["ocr_confidence"] < 65:
            flags.append("low_header_ocr_confidence")
    left, _, right, _ = well_crop(head, panel.heads, index, panel.box, image.size)
    a, b, c, d = panel.box
    box = (max(a, left), b, min(c, right), d)
    stem = f"wells/{ordinal:03d}_" + _safe_name(well_id or "unknown")
    save_png(image.crop(box), root / (stem+".png"))
    item = dict(id=well_id, mouth_px=[head.x, head.y], triangle_similarity=head.similarity,
                triangle_orientation=head.triangle_orientation, **collar,
                section_id=section["id"], section_record=section["record"], source_id=source["id"],
                line=section["line"], scale_denominators=section["scale_denominators"], pixel_scale=section["pixel_scale"],
                image=stem+".png", crop_bbox_px=box, image_size_px=[box[2]-box[0], box[3]-box[1]],
                mouth_in_crop_px=[head.x-box[0], head.y-box[1]], source=source["source"],
                source_page=source["page"], metadata="manifest.json", stamp=stamp,
                header=header, warnings=flags+section["warnings"])
    save_json(root / (stem+".json"), item)
    return {"id": well_id, "section_id": section["id"], "image": item["image"],
            "record": stem+".json", "warnings": flags}


def _process_sheet(sheet, result, root, ocr, include_wells, read_well_marks=False):
    image = sheet.image
    drawing = Drawing(image)
    number = len(result["sources"])+1
    context = sheet_context(image, drawing, ocr, root, number)
    source = dict(sheet.info, id=f"source-{number:02d}", size_px=image.size,
                  frame_bbox_px=drawing.frame, evidence=context,
                  coordinates="upright source, origin top-left, xyxy half-open")
    result["sources"].append(source)
    result["warnings"].extend(sheet.warnings)
    if legend_sheet_title(context["stamp_ocr"], framed=drawing.has_stamp):
        source["kind"] = "legend"
        return
    if not context["stamp_line_ids"] and not any(context["sheet_scales"].values()):
        heading = legend_key_in_body(image, drawing, ocr)
        if heading:
            context["legend_heading"] = heading
            source["kind"] = "legend"
            return
    source["kind"] = "drawing"
    if drawing.has_stamp and ("масштаб" in context["stamp_ocr"].casefold() or any(context["sheet_scales"].values())):
        ruler = stamp_ruler(image, drawing.stamp, ocr)
        if ruler:
            context["scale_bar"] = ruler
    heads = geometric_heads(image, drawing.frame)
    labels = header_evidence(image, drawing.frame, heads, ocr)
    heads = match_headers(image, heads, labels, ocr)
    panels = locate_panels(image, drawing, heads, ocr, context["stamp_line_ids"])
    for p in panels:
        p.plans = drawing.plan_candidates(p.heads, p.box)
        if len(panels) > 1 or not drawing.has_stamp or not all(context["sheet_scales"].values()):
            panel_footer(image, drawing, p, ocr)
    groups = collect_sections(panels, drawing, context["stamp_line_ids"], context["stamp_ocr"])
    if not groups:
        result["warnings"].append("no_section_found")
    well_ids = {id(p): printed_well_id(p.label[0], context["stamp_ocr"]) if p.label else None for p in heads}
    ids = list(well_ids.values())
    for group in groups:
        line, scales, scale_sources, warnings = _section_metadata(group, panels, context, drawing.has_stamp)
        calibration = section_pixel_scale(image, source, group, scales, scale_sources, ocr, sole_section=len(groups) == 1)
        warnings.extend(calibration["warnings"])
        if include_wells and not any(p.heads for p in group):
            warnings.append("no_wellheads_found")
        serial = len(result["sections"])+1
        stem = f"sections/{serial:02d}" + ("_line_"+_safe_name(line) if line else "")
        canvas, box, origins = _section_image(image, drawing, group, panels)
        with canvas:
            size = canvas.size
            save_png(canvas, root / (stem+".png"))
        section = dict(id=f"section-{serial:02d}", line=line, scale_denominators=scales,
                       scale_sources=scale_sources, pixel_scale=calibration, image=stem+".png", record=stem+".json",
                       image_size_px=size, crop_bbox_px=box,
                       layout="source_crop" if box else "stacked_source_parts",
                       source_id=source["id"], source=source["source"], source_page=source["page"],
                       stamp=context["stamp_image"], shared_notes=context["shared_notes"],
                       parts=[], wells=[], warnings=list(dict.fromkeys(warnings)))
        for part_number, (panel, origin) in enumerate(zip(group, origins), 1):
            a, b, _, _ = panel.box
            part = dict(source_bbox_px=panel.box, image_origin_px=origin, heading_ocr=panel.title,
                        heading_bbox_px=panel.title_box, line_ids=panel.line_ids,
                        local_scale_ocr=panel.scale_text, local_scale_bbox_px=panel.scale_box,
                        plan_candidates=panel.plans)
            section["parts"].append(part)
            vertical, _ = part_vertical_reference(calibration, part_number, len(group) > 1)
            for index, head in enumerate(panel.heads):
                well_id = well_ids[id(head)]
                marker = dict(id=well_id, source_id=source["id"], section_id=section["id"],
                              mouth_px=[head.x, head.y], triangle_similarity=head.similarity,
                              triangle_orientation=head.triangle_orientation)
                result["candidates"].append(marker)
                collar = _collar_data(head, calibration, part_number, multipart=len(group) > 1)
                entry = dict(marker, **collar, mouth_in_section_px=[head.x-a+origin[0], head.y-b+origin[1]])
                if read_well_marks:
                    from .well_marks import read_marks
                    entry["auto_marks"] = read_marks(image, panel, head, vertical, ocr)
                if include_wells:
                    well = _save_well(root, image, source, panel, collar, section, head, well_id, index,
                                      len(result["wells"])+1, ids.count(well_id)>1, context["stamp_image"])
                    result["wells"].append(well)
                    entry["record"] = well["record"]
                section["wells"].append(entry)
        save_json(root / section["record"], section)
        result["sections"].append(section)


def process_upload(path, output, *, page=1, original_name=None, include_wells=True, read_well_marks=False, pdf_image=None):
    """Обработать все разрезы выбранного листа. Каталог результата публикуется атомарно."""
    path, output = Path(path), Path(output)
    if output.exists():
        raise FileExistsError(f"Каталог результата уже существует: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        root = Path(staging)/"result"
        context = root/"context"
        context.mkdir(parents=True)
        (root/"sections").mkdir()
        if include_wells:
            (root/"wells").mkdir()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        result = dict(schema_version=2, sources=[], sections=[], wells=[], candidates=[], warnings=[])
        with tempfile.TemporaryDirectory(dir=staging) as work, LocalOCR(work) as ocr:
            for sheet in load_sources(path, page, context, **({"pdf_image":pdf_image} if pdf_image else {})):
                with sheet.image:
                    if pdf_image and sheet.info.get("pdf_image") != pdf_image:
                        continue
                    _process_sheet(sheet, result, root, ocr, include_wells, read_well_marks)
        result["ocr_timing"] = {"seconds":getattr(ocr,"seconds",0), "reads":getattr(ocr,"calls",0),
                                "cache_hits":getattr(ocr,"cache_hits",0)}
        if not result["sources"]:
            raise ValueError(f"Растр {pdf_image} отсутствует на странице {page}")
        sources, sections = result["sources"], result["sections"]
        # Preserve the single-sheet API fields and give per-section values for mixed sheets.
        result["source"] = (dict(sources[0]) if len(sources) == 1 else
                            dict(method="multiple_native_scans", page=page, page_file="context/page.pdf"))
        result["source"].update(filename=original_name or path.name, sha256=digest)
        result["frame_bbox_px"] = sources[0]["frame_bbox_px"] if len(sources) == 1 else None
        result["evidence"] = dict(sources[0]["evidence"]) if len(sources) == 1 else {}
        if len(sections) == 1:
            part = sections[0]["parts"][0]
            result["evidence"].update(title_ocr=part["heading_ocr"], title_bbox_px=part["heading_bbox_px"],
                                      title_line_ids=part["line_ids"])
        def shared(values):
            values = set(values)
            return values.pop() if len(values) == 1 else None
        result["line"] = shared(s["line"] for s in sections)
        result["scale_denominators"] = {axis: shared(s["scale_denominators"][axis] for s in sections)
                                        for axis in ("horizontal", "vertical")}
        result["plan_candidates"] = [dict(plan, section_id=s["id"], source_id=s["source_id"])
                                     for s in sections for p in s["parts"] for plan in p["plan_candidates"]]
        result["warnings"] = list(dict.fromkeys(result["warnings"]))
        result["status"] = ("needs_review" if result["warnings"] or any(s["warnings"] for s in sections)
                            or any(w["warnings"] for w in result["wells"]) else "ok")
        save_json(root/"manifest.json", result)
        root.rename(output)
    return result


def archive_result(directory, destination, *, skip_viewer=False):
    with ZipFile(destination, "w", allowZip64=True) as archive:
        for path in sorted(Path(directory).rglob("*")):
            relative = path.relative_to(directory)
            if path.is_file() and not (skip_viewer and relative.parts[0] == "viewer"):
                archive.write(path, relative)


def _member_range(raw, item):
    raw.seek(item.header_offset+26)
    name_size, extra_size = struct.unpack("<HH", raw.read(4))
    return item.header_offset+30+name_size+extra_size, item.file_size


def viewer_archive(directory, destination):
    """Return a normal ZIP plus the location of its browser index. Offsets address stored members."""
    directory, destination = Path(directory), Path(destination)
    manifest = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
    archive_result(directory, destination, skip_viewer=True)
    previews = {}
    with ZipFile(destination, "a", allowZip64=True) as archive:
        for i, section in enumerate(manifest["sections"], 1):
            name = f"viewer/preview-{i}.jpg"
            with Image.open(directory/section["image"]) as image:
                image.thumbnail((880, 520), Image.Resampling.LANCZOS)
                with BytesIO() as thumb:
                    image.convert("RGB").save(thumb, format="JPEG", quality=88)
                    archive.writestr(name, thumb.getvalue())
            previews[section["id"]] = name
    with ZipFile(destination, "a", allowZip64=True) as archive, destination.open("rb") as raw:
        files = {item.filename: _member_range(raw, item) for item in archive.infolist()
                 if item.filename == "manifest.json" or item.filename.startswith(("sections/", "wells/", "viewer/"))}
        contents = json.dumps({"files": files, "previews": previews}, ensure_ascii=False, separators=(",", ":"))
        archive.writestr("viewer/index.json", contents.encode("utf-8"))
    with ZipFile(destination) as archive, destination.open("rb") as raw:
        return _member_range(raw, archive.getinfo("viewer/index.json"))


def section_downloads(destination, sections):
    """Позволяет браузеру открыть PNG как срез полученного ZIP, без повторной загрузки."""
    links = []
    with ZipFile(destination) as archive, Path(destination).open("rb") as raw:
        for section in sections:
            item = archive.getinfo(section["image"])
            start, length = _member_range(raw, item)
            links.append({"image": section["image"], "line": section["line"],
                          "scale_denominators": section["scale_denominators"],
                          "metres_per_pixel": (section.get("pixel_scale") or {}).get("metres_per_pixel"),
                          "pixel_scale_warnings": (section.get("pixel_scale") or {}).get("warnings", []),
                          "well_count": len(section["wells"]), "offset": start, "length": length})
    return links
