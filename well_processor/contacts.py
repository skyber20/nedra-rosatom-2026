"""Trace candidate lines on the native PNGs and geometry of a saved extraction."""
from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw
from well_processor.calibration import elevation_marks
from well_processor.recognition import LocalOCR

from experiments.georas2vec.pixel_refinement import refine_shaft
from experiments.well_contacts.extract import axis_x
from experiments.well_contacts.real_drawings import read_json, sha256, write_json
from experiments.well_contacts.section_tracing import TraceSettings, join_fragments, trace_fragments, well_crossings


def shaft_from_collar(rgb, collar):
    """Look for a local vertical stroke in successive windows, retaining the whole part."""
    x, y = map(float, collar)
    height, width = rgb.shape[:2]
    last = height - 1
    if not (0 <= x < width and 0 <= y <= last):
        raise ValueError("Устье вне своей части разреза")
    guess = x
    knots, supported = [[x, y]], []
    for top in range(int(np.ceil(y)), height, 96):
        end = min(top + 96, height)
        left, right = max(0, round(guess)-12), min(width, round(guess)+13)
        try:
            found = refine_shaft(rgb[top:end, left:right], guess-left, 0, end-top)
        except ValueError:
            continue
        xs = found["x_by_y"] + left
        supported.append([top, end])
        for row in sorted(set(range(top, end, 8)) | {end-1}):
            if row > knots[-1][1]:
                knots.append([float(xs[row-top]), row])
        guess = float(xs[-1])
    if last > knots[-1][1]:
        knots.append([guess, last])
    return {"x": x, "top": y, "bottom": last, "points": knots,
            "supported_windows_y_part_px": supported, "lower_limit": "part_edge_bottom_of_well_unknown"}


def part_box(part, size):
    a, b, c, d = part["source_bbox_px"]
    ox, oy = part["image_origin_px"]
    box = (ox, oy, ox+c-a, oy+d-b)
    if not (0 <= ox < box[2] <= size[0] and 0 <= oy < box[3] <= size[1]):
        raise ValueError(f"Некорректная геометрия части {box} на PNG {size}")
    return box


def assign_wells(section):
    assigned = [[] for _ in section["parts"]]
    unresolved = []
    for ordinal, well in enumerate(section["wells"], 1):
        x, y = well["mouth_in_section_px"]
        matches = []
        for i, part in enumerate(section["parts"]):
            left, top, right, bottom = part_box(part, section["image_size_px"])
            if not (left <= x < right and top <= y < bottom):
                continue
            a, b = part["source_bbox_px"][:2]
            source_xy = [x-left+a, y-top+b]
            if "mouth_px" not in well or np.allclose(source_xy, well["mouth_px"], atol=1e-5, rtol=0):
                matches.append(i)
        if len(matches) == 1:
            assigned[matches[0]].append((ordinal, well))
        else:
            unresolved.append({"well_index": ordinal, "well_id": well["id"], "mouth_in_section_px": [x, y],
                               "reason": "ambiguous_part" if matches else "missing_part_or_inconsistent_origin"})
    return assigned, unresolved


def _point_record(candidate, axis, part):
    y = candidate["y_px"]
    x = float(axis_x(axis, y))
    ox, oy = part["image_origin_px"]
    a, b = part["source_bbox_px"][:2]
    windows = axis["supported_windows_y_part_px"]
    return {"track": candidate["track"], "point_in_part_px": [x, y],
            "point_in_section_px": [x+ox, y+oy], "point_in_source_px": [x+a, y+b],
            "coarse_y_in_part_px": candidate["coarse_y_px"], "score": candidate["score"],
            "flank_scores": candidate["flank_scores"], "trace_evidence": candidate["trace_evidence"],
            "trace_gap_px": candidate["trace_gap_px"], "span_px": candidate["span_px"],
            "position_status": candidate["status"], "native_fit_in_strip": candidate["refinement"],
            "axis_evidence": "vertical_stroke_in_window" if any(lo <= y < hi for lo, hi in windows)
                             else "projected_from_collar_or_supported_windows"}


def _well_record(rgb, tracks, ordinal, well, part, marks, settings):
    ox, oy = part["image_origin_px"]
    mx, my = well["mouth_in_section_px"]
    axis = shaft_from_collar(rgb, [mx-ox, my-oy])
    record = {"well_index": ordinal, "well_id": well["id"], "axis_in_part_px": axis,
              "mouth_in_section_px": [mx, my], "raw_crossings": [], "elevation_crossings": [],
              "candidates": [], "review": []}
    if len(axis["points"]) < 2:
        return dict(record, warning="no_rows_below_collar")
    result = well_crossings(rgb, tracks, axis, settings, elevation_marks=marks)
    record["native_strip_bbox_part_px"] = result["native_strip_bbox_part_px"]
    record["raw_crossings"] = [_point_record(p, axis, part) for p in result["raw_crossings"]]
    record["candidates"] = [_point_record(p, axis, part) for p in result["candidates"]]
    record["review"] = [{"reason": item["reason"], "candidate": _point_record(item["point"], axis, part),
                         "mark_in_part": item.get("mark"), "evidence": item["evidence"]}
                        for item in result["review"]]
    record["elevation_crossings"] = [
        {**item["candidate"], "elevation_m": item["mark_in_part"]["elevation_m"],
         "elevation_line_y_in_part_px": item["mark_in_part"]["y_px"], "geological_overlap": "undetermined"}
        for item in record["review"] if item["reason"] == "overlaps_labelled_elevation_rule"]
    return record


def _save_tracks(path, tracks):
    lengths = [len(track) for track in tracks]
    values = np.concatenate(tracks) if tracks else np.empty((0, 3))
    np.savez_compressed(path, samples_xy_score=values.astype(np.float32),
                        offsets=np.cumsum([0] + lengths, dtype=np.int64))


def _preview(path, rgb, tracks, wells, step):
    height, width = rgb.shape[:2]
    scale = min(1., 1600 / width, 1100 / height)
    preview = Image.fromarray(rgb).resize((max(1, round(width*scale)), max(1, round(height*scale))),
                                          Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(preview)
    sx, sy = preview.width/width, preview.height/height
    points = [p for well in wells for p in well["candidates"]]
    for index in sorted({p["track"] for p in points}):
        track = tracks[index]
        breaks = np.flatnonzero(np.diff(track[:, 0]) > step) + 1
        for segment in np.split(track, breaks):
            if len(segment) > 1:
                draw.line([(x*sx, y*sy) for x, y in segment[:, :2]], fill="#168584", width=1)
        for i in breaks:
            a, b = track[i-1, :2], track[i, :2]
            for start in np.arange(0, 1, .35):
                x, y = (a + (b-a)*start) * [sx, sy]
                u, v = (a + (b-a)*min(1., start+.19)) * [sx, sy]
                draw.line([(x,y),(u,v)], fill="#ad2682", width=1)
    for point in points:
        x, y = point["point_in_part_px"]
        x, y = x*sx, y*sy
        colour = "#69389c" if point["axis_evidence"].startswith("projected") else "#075454"
        draw.ellipse((x-3, y-3, x+3, y+3), fill="white" if point["position_status"] == "refined" else None,
                     outline=colour, width=2)
    for well in wells:
        for point in well["elevation_crossings"]:
            x, y = point["point_in_part_px"]
            x, y = x*sx, y*sy
            draw.rectangle((x-3, y-3, x+3, y+3), outline="#245ed3", width=2)
    preview.save(path)


def _well_region(rgb, part, wells, tile, stride):
    """Keep the original tile grid and one full tile of context beyond known endpoints."""
    h, w = rgb.shape[:2]
    a, b = part["source_bbox_px"][:2]
    mouths = [well["mouth_px"] for _, well in wells]
    toes = [(well.get("auto_marks") or {}).get("toe_px") for _, well in wells]
    xlo, xhi, yhi = 0, w, h
    ylo = max(0, (int(min(p[1] for p in mouths)-b)-tile)//stride*stride)
    if all(toes):
        points = [*mouths, *toes]
        xlo = max(0, (int(min(p[0] for p in points)-a)-tile)//stride*stride)
        xhi = min(w, int(np.ceil((max(p[0] for p in points)-a+tile)/stride))*stride+tile)
        yhi = min(h, int(np.ceil((max(p[1] for p in toes)-b+tile)/stride))*stride+tile)
    return xlo, ylo, xhi, yhi


def part_elevation_marks(part_image, part, number, scale):
    """Cache coordinates are in the source raster. OCR on a legacy crop uses part coordinates."""
    for group in scale.get("elevation_marks_in_source", []):
        if group["part"] == number:
            return ([dict(mark, y_px=mark["y_px"]-part["source_bbox_px"][1]) for mark in group["marks"]],
                    "section_passport")
    try:
        with tempfile.TemporaryDirectory() as work, LocalOCR(work) as ocr:
            return elevation_marks(part_image, (0, 0, *part_image.size), ocr), "part_ocr"
    except (OSError, RuntimeError) as error:
        return [], f"ocr_unavailable: {error}"


def _section(section, input_dir, destination, model, settings, tile, stride, kind="unet", *, focused=False, device="cpu"):
    from experiments.well_contacts.models import predict
    path = input_dir / section["image"]
    assigned, unresolved = assign_wells(section)
    scale = section.get("pixel_scale") or {}
    result = {k: section.get(k) for k in ("id", "line", "source_id", "source_page", "source", "layout",
                                         "image", "image_size_px", "crop_bbox_px")}
    result.update(image_sha256=sha256(path), parts=[], unresolved_wells=unresolved)
    with Image.open(path) as image:
        if list(image.size) != section["image_size_px"]:
            raise ValueError(f"Размер PNG расходится с паспортом {path}")
        for number, (part, wells) in enumerate(zip(section["parts"], assigned), 1):
            with image.crop(part_box(part, image.size)).convert("RGB") as part_image:
                marks, mark_method = part_elevation_marks(part_image, part, number, scale)
                rgb = np.asarray(part_image)
            bounds = [0, 0, rgb.shape[1], rgb.shape[0]]
            tracks = []
            if wells or not focused:
                if focused and wells:
                    bounds = _well_region(rgb, part, wells, tile, stride)
                l, t, r, bottom = bounds
                window = rgb[t:bottom, l:r]
                probability = predict(model, kind, window, tile=tile, stride=stride, device=device)
                fragments = trace_fragments(probability, settings)
                tracks = join_fragments(fragments, settings, window)
                for track in tracks:
                    track[:, 0] += l
                    track[:, 1] += t
                del probability, fragments
            records = [_well_record(rgb, tracks, ordinal, well, part, marks, settings) for ordinal, well in wells]
            stem = destination.name + f"-part-{number:02d}"
            _save_tracks(destination.parent / (stem+".npz"), tracks)
            if not focused:
                _preview(destination.parent / (stem+".png"), rgb, tracks, records, settings.step)
            result["parts"].append({"part": number, "source_bbox_px": part["source_bbox_px"],
                                    "image_origin_px": part["image_origin_px"], "track_count": len(tracks),
                                    "elevation_marks_in_part": marks, "elevation_mark_source": mark_method,
                                    "trace_file": stem+".npz", "inference_bbox_part_px": bounds,
                                    "preview": None if focused else stem+".png", "wells": records})
            print(f"{section['id']}, часть {number}: скважин {len(records)}, "
                  f"пересечений {sum(len(w['candidates']) for w in records)}", flush=True)
    return result


@lru_cache(maxsize=2)
def _loaded_network(checkpoint, digest, device, method):
    import torch
    from experiments.well_contacts.models import load_model
    with checkpoint.open("rb") as stream:
        if stream.read(80).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"{checkpoint.name} — указатель Git LFS. Загрузите веса командой git lfs pull")
    weights = Path(__file__).resolve().parents[1]/"weights"
    if checkpoint.parent == weights and (weights/"manifest.json").is_file():
        published = next((v for v in read_json(weights/"manifest.json")["models"] if Path(v["file"]).name == checkpoint.name), None)
        if published and (published["sha256"] != digest or published["bytes"] != checkpoint.stat().st_size):
            raise ValueError(f"{checkpoint.name} не совпадает с опубликованным манифестом весов")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    kind = state.get("kind", "unet")
    if method is not None and kind != method:
        raise ValueError(f"Веса {kind} не соответствуют выбранному методу {method}")
    model = load_model(kind, checkpoint, device, state=state)
    return model, kind, state.get("threshold"), int(state.get("tile", 256)), state.get("crossing_target", "geology")


def trace_extraction(input_dir, output, checkpoint=None, *, threshold=None, threads=4, method=None, focused=False,
                     device="auto"):
    """Publish one contact manifest with coordinates and trace files in a new directory."""
    if method == "cv":
        return trace_cv_extraction(input_dir, output)
    import torch

    input_dir, output, checkpoint = map(Path, (input_dir, output, checkpoint))
    if output.exists():
        raise FileExistsError(f"Каталог уже существует: {output}")
    manifest = input_dir / "manifest.json"
    extraction = read_json(manifest)
    if device == "auto":
        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
    if device not in {"cpu", "cuda", "mps"} or (device == "cuda" and not torch.cuda.is_available()) or (
            device == "mps" and not torch.backends.mps.is_available()):
        raise ValueError(f"Недоступное устройство для детектора: {device}")
    digest = sha256(checkpoint)
    model, kind, trained_threshold, tile, trained_target = _loaded_network(checkpoint.resolve(), digest, device, method)
    threshold = trained_threshold if threshold is None else threshold
    if threshold is None or not 0 < threshold <= 1 or threads < 1:
        raise ValueError("Укажите порог --threshold в (0,1] и положительное число потоков")
    stride = 3*tile//4
    torch.set_num_threads(threads)
    settings = TraceSettings(threshold=float(threshold))
    result = {"schema": "well-processor/contact-traces-v1", "coordinate_convention": "native pixel centres, xyxy half-open",
              "input_directory": "../extraction" if focused else str(input_dir.resolve()), "input_manifest_sha256": sha256(manifest),
              "original": {k: extraction.get("source", {}).get(k) for k in ("filename", "sha256")},
              "checkpoint_sha256": digest, "model": kind, "device": device,
              "trained_crossing_target": trained_target,
              "settings": asdict(settings),
              "tile_px": tile, "stride_px": stride, "resampling": "none", "sections": []}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        root = Path(staging)/"result"
        root.mkdir()
        for index, section in enumerate(extraction["sections"], 1):
            result["sections"].append(_section(section, input_dir, root/f"section-{index:02d}",
                                                model, settings, tile, stride, kind, focused=focused, device=device))
        write_json(root/"contacts.json", result)
        root.rename(output)
    return result


def trace_cv_extraction(input_dir, output):
    """Use the existing bilateral native stroke detector, with no neural checkpoint."""
    from experiments.well_contacts.classical_scanline import detect, ScanSettings
    from experiments.well_contacts.contact_review import review_crossings

    input_dir, output = Path(input_dir), Path(output)
    if output.exists():
        raise FileExistsError(output)
    extraction = read_json(input_dir / "manifest.json")
    settings = ScanSettings()
    result = {"schema": "well-processor/contact-traces-v1", "model": "cv", "checkpoint_sha256": None,
              "trained_crossing_target": None, "candidate_target": "all-lines",
              "input_manifest_sha256": sha256(input_dir / "manifest.json"),
              "settings": asdict(settings), "resampling": "none", "sections": []}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp) / "result"
        root.mkdir()
        for index, section in enumerate(extraction["sections"], 1):
            assigned, unresolved = assign_wells(section)
            record = {"id": section["id"], "image_sha256": sha256(input_dir / section["image"]),
                      "parts": [], "unresolved_wells": unresolved}
            with Image.open(input_dir / section["image"]) as image:
                for number, (part, wells) in enumerate(zip(section["parts"], assigned), 1):
                    with image.crop(part_box(part, image.size)).convert("RGB") as local:
                        marks, source = part_elevation_marks(local, part, number, section.get("pixel_scale") or {})
                        rgb = np.asarray(local)
                    tracks, records = [], []
                    ox, oy = part["image_origin_px"]
                    a, b = part["source_bbox_px"][:2]
                    for ordinal, well in wells:
                        mx, my = well["mouth_in_section_px"]
                        axis = shaft_from_collar(rgb, [mx-ox, my-oy])
                        found = detect(rgb, axis, settings=settings) if axis["top"] < axis["bottom"] else {"candidates": []}
                        raw = []
                        for item in found["candidates"]:
                            x, y = item["point_px"]
                            samples = np.asarray(item["samples_px"])
                            track = len(tracks)
                            tracks.append(np.column_stack((samples, np.full(len(samples), item["score"]))))
                            raw.append({"track": track, "y_px": y, "point_in_part_px": [x, y],
                                        "point_in_section_px": [x+ox, y+oy], "point_in_source_px": [x+a, y+b],
                                        "score": item["score"], "position_status": "refined",
                                        "axis_evidence": "vertical_stroke_in_window", "native_fit": item})
                        reviewed = review_crossings(rgb, axis, dict(enumerate(tracks)), raw, elevation_marks=marks)
                        kept, review = reviewed["candidates"], reviewed["review"]
                        elevation = [dict(r["point"], elevation_m=r["mark"]["elevation_m"])
                                     for r in review if r["reason"] == "overlaps_labelled_elevation_rule"]
                        records.append({"well_index": ordinal, "well_id": well["id"], "axis_in_part_px": axis,
                                        "raw_crossings": raw, "candidates": kept, "review": review,
                                        "elevation_crossings": elevation})
                    stem = f"section-{index:02d}-part-{number:02d}"
                    _save_tracks(root / (stem + ".npz"), tracks)
                    _preview(root / (stem + ".png"), rgb, tracks, records, 1)
                    record["parts"].append({"part": number, **part, "wells": records, "track_count": len(tracks),
                                             "trace_file": stem+".npz", "preview": stem+".png",
                                             "elevation_marks_in_part": marks, "elevation_mark_source": source})
            result["sections"].append(record)
        write_json(root / "contacts.json", result)
        root.rename(output)
    return result
