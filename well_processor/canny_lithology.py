"""Compare outline shapes in the same raster cells and ID legend sent to DeepSeek."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import os
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image

from .interval_crops import BOARD_WIDTH, ROW_HEIGHT, patch_cell
from .legend_vlm import validate_result
from .records import read_json, sha256 as file_hash
from .visual_reader import id_legend


@dataclass(frozen=True)
class Strokes:
    shapes: np.ndarray
    sizes: np.ndarray


def _strokes(image, *, reference=False):
    rgb = np.asarray(image)
    light = rgb.max(axis=2)
    chroma = light - rgb.min(axis=2)
    background = cv2.morphologyEx(light, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    neutral = np.clip((76.0 - chroma) / 52.0, 0, 1)
    ink = (background - light) * neutral >= 25
    if not reference:
        excess = cv2.subtract(chroma, cv2.medianBlur(chroma, 15))
        annotations = cv2.dilate((excess > 22).astype(np.uint8), np.ones((7, 7), np.uint8))
        ink &= annotations == 0
    edges = cv2.Canny(ink.astype(np.uint8) * 255, 50, 200)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(edges)
    shapes, sizes = [], []
    for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        on_edge = x == 0 or y == 0 or x + w == image.width or y + h == image.height
        if area < 2 or w > 105 or h > 75 or (on_edge and not reference):
            continue
        glyph = (labels[y:y + h, x:x + w] == label).astype(np.float32)
        ratio = 20 / max(w, h)
        sw, sh = max(1, round(w * ratio)), max(1, round(h * ratio))
        px, py = (24 - sw) // 2, (24 - sh) // 2
        canvas = np.zeros((24, 24), np.float32)
        canvas[py:py + sh, px:px + sw] = cv2.resize(glyph, (sw, sh), interpolation=cv2.INTER_AREA)
        shape = cv2.GaussianBlur(canvas, (3, 3), 0.75).ravel()
        shapes.append(shape / max(np.linalg.norm(shape), 1e-8))
        sizes.append(max(w, h))
    return Strokes(np.asarray(shapes, np.float32), np.asarray(sizes, np.float32))


def _similarity(observed, reference):
    if not len(reference.sizes):
        return -1.0
    shapes = np.einsum("if,jf->ij", observed.shapes, reference.shapes)
    sizes = np.log2(observed.sizes[:, None] / reference.sizes[None, :])
    # Allow for differences in scan and legend scale before comparing outlines.
    outside = np.maximum(0, np.maximum(-0.55 - sizes, sizes - 1.40))
    matches = shapes * np.exp(-0.8 * outside**2)
    precision = matches.max(axis=1).mean()
    recall = matches.max(axis=0).mean()
    return float(2 * precision * recall / max(precision + recall, 1e-8))


@lru_cache(maxsize=3)
def legend_strokes(png, codes):
    """Cache by image content and code order, including for different folder legends."""
    with Image.open(BytesIO(png)) as image:
        if image.size != (1088, 105 * ((len(codes) + 3) // 4)):
            raise ValueError("Неизвестный формат ID-коллажа")
        image = image.convert("RGB")
    references = []
    for index in range(len(codes)):
        x, y = 272 * (index % 4), 105 * (index // 4)
        # Header, ID and grid lines must never contribute to similarity.
        references.append(_strokes(image.crop((x + 2, y + 22, x + 270, y + 104)), reference=True))
    return tuple(references)


def _unique_top(scores):
    best = int(scores.argmax())
    if scores[best] > 0 and np.count_nonzero(np.isclose(scores, scores[best], rtol=0, atol=1e-8)) == 1:
        return best
    return None


def board_votes(png, intervals, codes, references, *, with_scores=False):
    """Bind each vote to the full interval ID, also when short row IDs repeat in other wells."""
    with Image.open(BytesIO(png)) as image:
        if image.size != (BOARD_WIDTH, ROW_HEIGHT * len(intervals)):
            raise ValueError("Размер панели штриховок не соответствует интервалам")
        board = image.convert("RGB")
    votes = {}
    for row, interval in enumerate(intervals):
        sides = []
        for side, (x0, y0, x1, y1) in enumerate(interval.get("adaptive_texture_boxes_px", [])):
            cell = patch_cell(row, side, x1 - x0, y1 - y0)
            strokes = _strokes(board.crop(cell))
            if len(strokes.sizes):
                sides.append(np.array([_similarity(strokes, ref) for ref in references]))
        best = _unique_top(np.mean(sides, axis=0)) if sides else None
        scores = np.mean(sides, axis=0) if sides else None
        votes[interval["id"]] = {
            "candidate": codes[best] if best is not None else None,
            "sides_with_strokes": len(sides),
            "both_sides_agree": best is not None and len(sides) == 2 and all(_unique_top(s) == best for s in sides),
        }
        if with_scores:
            votes[interval["id"]].update(
                similarity=float(scores[best]) if best is not None else None,
                margin=float(scores[best]-np.delete(scores, best).max()) if best is not None and len(codes)>1 else None)
    return votes


def _review_status(vote, model_code):
    if vote is None:
        return "unavailable"
    if vote["candidate"] is None:
        return "ambiguous" if vote["sides_with_strokes"] else "no_strokes"
    if model_code is None:
        return "candidate_only"
    return "agree" if vote["candidate"] == model_code else "disagree"


def compare_request(directory, labels):
    """Run on a prepared request, using its geometry and the already finalised model answers."""
    request = read_json(directory / "request.json")
    checked = validate_result(directory, labels)
    answers = {r["interval_id"]: r for r in checked["labels"]}
    votes = {}
    rows = []
    codes = references = legend_hash = None
    for well in request["wells"]:
        intervals = {i["id"]: i for i in well["intervals"]}
        panels = well.get("panels", {})
        for batch in panels.get("batches", []):
            desc = batch.get("adaptive")
            if not (desc or batch.get("overview") or panels.get("native_source_available")):
                continue
            if references is None:
                legend = request["legend"]
                swatches = legend.get("swatches")
                if swatches and file_hash(directory / swatches["image"]) != swatches["sha256"]:
                    raise ValueError("Изменились образцы легенды")
                png, ordered = id_legend(directory, legend)
                legend_hash = sha256(png).hexdigest()
                codes = tuple(ordered)
                references = legend_strokes(png, codes)
            ids = batch["interval_ids"]
            if len(set(ids)) != len(ids) or set(ids).intersection(votes) or not set(ids).issubset(intervals):
                raise ValueError("Некорректная привязка строк панели к интервалам")
            if desc:
                data = (directory / desc["image"]).read_bytes()
                if sha256(data).hexdigest() != desc["sha256"]:
                    raise ValueError("Изменились фрагменты штриховок")
                observed = [intervals[i] for i in ids]
            else:
                from .alternate_readers import saved_stroke_board
                data, observed = saved_stroke_board(directory, request, well, ids)
            votes.update(board_votes(data, observed, codes, references))
        for key in intervals:
            answer = answers[key]
            vote = votes.get(key)
            rows.append({
                "well": well["number"], "interval_id": key,
                "model_code": answer["code"], "status": _review_status(vote, answer["code"]),
                "canny": vote,
                "mixed_lithology": answer.get("mixed_lithology", False),
                "geometry_review": answer.get("geometry_review", False),
            })
    priority = {s: i for i, s in enumerate(("disagree", "candidate_only", "ambiguous", "no_strokes", "unavailable", "agree"))}
    rows.sort(key=lambda r: priority[r["status"]])
    return {
        "schema": "nedra/canny-review-v1", "request_sha256": checked["request_sha256"],
        "model": checked["producer"], "legend_png_sha256": legend_hash,
        "counts": dict(Counter(r["status"] for r in rows)), "rows": rows,
    }


def write_report(directory, labels_path, output):
    labels = labels_path.read_bytes()
    report = compare_request(directory, json.loads(labels))
    report["labels_sha256"] = sha256(labels).hexdigest()
    output.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent) as tmp:
        json.dump(report, tmp, ensure_ascii=False, indent=2, allow_nan=False)
        tmp.write("\n")
        tmp.flush()
        try:
            os.link(tmp.name, output)
        except FileExistsError:
            # A resumed job can reuse the same report. Never replace another run's files.
            if file_hash(output) != file_hash(tmp.name):
                raise FileExistsError(f"Файл уже занят другим результатом: {output}") from None
    return report
