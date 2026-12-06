"""Read explicit grade annotations and distinguish assay grade from metre-percent."""

from collections import defaultdict
from pathlib import Path
import re
import tempfile

import numpy as np
from PIL import Image

from .layout import tile_ranges
from .recognition import LocalOCR


VALUE = r"(\d{1,3}[.,]\d{1,4})"
SEP = r"\s*[-–—]\s*"
ASSAY = re.compile(r"(?<![\d.,])" + SEP.join([VALUE] * 5) + r"(?![\d.,])")


def _bars(image, well, *, below=False):
    rate = well["vertical_metres_per_pixel"]
    toe = well["toe"]
    if not rate or not toe:
        return []
    x, y = map(round, well["collar"]["source_px"])
    tx, ty = map(round, toe["source_px"])
    left = max(0, min(x, tx) - 36)
    right = min(image.width, max(x, tx) + 37)
    rgb = np.asarray(image.crop((left, y, right, ty + 1)).convert("RGB")).astype(np.int16)
    red = (
        (rgb[:, :, 0] > 120)
        & (rgb[:, :, 0] - rgb[:, :, 1] > 65)
        & (rgb[:, :, 0] - rgb[:, :, 2] > 45)
    )
    if below:
        red = ((rgb[:, :, 1] > 110) & (rgb[:, :, 1]-rgb[:, :, 0] > 55)
               & (rgb[:, :, 1]-rgb[:, :, 2] > 44))
    axis = np.interp(np.arange(y, ty + 1), [y, ty], [x - left, tx - left]).round().astype(int)
    rows = np.arange(len(axis))
    runs = []
    for sign in (-1, 1):

        def count(offsets):
            col = np.clip(axis[:, None] + sign * offsets, 0, red.shape[1] - 1)
            return red[rows[:, None], col].sum(axis=1)

        near = count(np.arange(1, 8))
        outer = count(np.arange(13, 20))
        on = (near >= 4) & (near - outer >= 3)
        changes = np.flatnonzero(np.diff(np.r_[False, on, False]))
        for start, end in zip(changes[::2], changes[1::2]):
            if end - start >= 3:
                runs.append((int(start), int(end)))
    merged = []
    for start, end in sorted(runs):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return [
        dict(
            from_m=(a + 0.0) * rate,
            to_m=(b - 1) * rate,
            **({"grade_max_exclusive_pct": 0.01, "method": "green_bar_series_legend"} if below
               else {"grade_min_pct": 0.01, "method": "red_bar_series_legend"}),
        )
        for a, b in merged
        if b - a > 2
    ]


def _printed(image, section, part, wells, ocr):
    a, b, c, d = part["source_bbox_px"]
    low = max((w["toe"] or w["collar"])["source_px"][1] for w in wells)
    low = max(b, round(low))
    if d - low < 55:
        return {}
    groups = {}
    ids = {w["number"].casefold().replace("а", "a"): w for w in wells if w["number"]}
    headers = []
    assays = []
    for top, bottom in tile_ranges(low, d, 1050, 100):
        for left, right in tile_ranges(a, c, 2000, 200):
            _, words = ocr.read(image, (left, top, right, bottom), max_side=1900)
            lines = defaultdict(list)
            for w in words:
                key = w.text.strip(" .()").casefold().replace("а", "a")
                if key in ids and w.confidence >= 60:
                    headers.append((w.cx, w.box[3], ids[key]))
                lines[w.line_key].append(w)
            for line in lines.values():
                text = " ".join(s.text for s in line)
                match = ASSAY.search(text)
                if not match:
                    continue
                start, end, thick, grade, product = [
                    float(z.replace(",", ".")) for z in match.groups()
                ]
                if end <= start or abs(end - start - thick) > 0.15 or grade > 5:
                    continue
                # The fifth column is the metre-percent product and checks the grade column's role.
                if abs(thick * grade - product) > max(0.025, 0.25 * product):
                    continue
                near = [w for w in line if any(ch.isdigit() for ch in w.text)]
                xx = (near[0].box[0] + near[-1].box[2]) / 2
                yy = near[0].box[1]
                width = near[-1].box[2] - near[0].box[0]
                assays.append((start, end, grade, xx, yy, width))
    for start, end, grade, x, y, width in assays:
        opts = [
            (abs(hx - x) / max(65, width) + (y - hy) / 450, w["id"])
            for hx, hy, w in headers
            if -4 <= y - hy < 480
            and abs(hx - x) < max(115, 0.65 * width)
            and (not w["printed_depth_m"] or end <= w["printed_depth_m"] + 0.2)
        ]
        if not opts:
            continue
        _, wid = min(opts)
        groups.setdefault(wid, {})[(start, end)] = dict(
            from_m=start, to_m=end, grade_pct=grade, method="printed_assay"
        )
    return {k: list(v.values()) for k, v in groups.items()}


def measure(root, request, folder):
    from .records import read_json

    manifest = read_json(Path(root) / "extraction/manifest.json")
    result = {w["id"]: [] for w in request["wells"]}
    if not result:
        return result
    with (
        tempfile.TemporaryDirectory() as work,
        LocalOCR(work) as ocr,
    ):
        for source in manifest["sources"]:
            sections = [s for s in manifest["sections"] if s["source_id"] == source["id"]]
            if not sections:
                continue
            from .source import load_saved_pixels
            with load_saved_pixels(Path(root)/"extraction", source) as image:
                for section in sections:
                    for j, part in enumerate(section["parts"], 1):
                        group = [w for w in request["wells"] if w["part_id"] == f"{section['id']}:p{j}"]
                        if not group:
                            continue
                        printed = _printed(image, section, part, group, ocr)
                        for w in group:
                            hits = list(printed.get(w["id"], ()))
                            if folder in (1, 3):
                                for zone in w.get("red_ore_intervals", []):
                                    start, end = zone["from_m"], zone["to_m"]
                                    if (start is not None and end is not None and 0 <= start < end
                                            and zone["axis_supported"] and zone["mark_evidence"] == "mark_confirmed"
                                            and not any(h["from_m"] < end and start < h["to_m"] for h in hits)):
                                        hits.append(dict(from_m=start, to_m=end, grade_min_pct=.01, method="confirmed_red_zone"))
                                for below in (False, True):
                                    for bar in _bars(image, w, below=below):
                                        if not any(h["from_m"] < bar["to_m"] and bar["from_m"] < h["to_m"] for h in hits):
                                            hits.append(bar)
                            result[w["id"]] = sorted(hits, key=lambda hit: hit["from_m"])
    return result
