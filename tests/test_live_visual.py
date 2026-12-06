"""Protect crop ownership, multilingual legend glyphs, and repeated per-well row IDs."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageChops, ImageDraw

from well_processor.interval_crops import pick_patches
from well_processor.interval_selector import VERSION
from well_processor.layout import Head, match_headers
from well_processor.recognition import Word
from well_processor.sections import Panel, _crosses_gutter, collect_sections
from well_processor.legend_reference import DEFAULT_CATALOG, prepare_legend
from well_processor.records import sha256, write_json
from well_processor.visual_reader import id_legend, label_request


class LiveVisualTests(unittest.TestCase):
    def test_bounded_rows_skip_empty_intervals_and_never_request_legacy_detail(self):
        from well_processor.interval_crops import BOARD_WIDTH, ROW_HEIGHT

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            legend = prepare_legend(root, catalog_path=DEFAULT_CATALOG)
            wells = []
            for name, usable in (("a", (0, 2)), ("b", ())):
                ids = [f"{name}:i{n:02}" for n in (1, 2, 3)]
                data = Image.new("RGB", (BOARD_WIDTH, ROW_HEIGHT*3))
                for n, color in enumerate(("red", "green", "blue")):
                    data.paste(color, (0, n*ROW_HEIGHT, BOARD_WIDTH, (n+1)*ROW_HEIGHT))
                path = root/(name+".png")
                data.save(path)
                board = {"image": path.name, "sha256": sha256(path), "selector": VERSION}
                batch = {"image": path.name, "interval_ids": ids, "adaptive": board,
                         "detail": {"image": "unverified.png", "interval_ids": ids}}
                wells.append({"number": name, "intervals": [
                    {"id": key, "adaptive_texture_boxes_px": [[0, 0, 5, 6]] if n in usable else []}
                    for n, key in enumerate(ids)], "panels": {"batches": [batch]}})
            write_json(root/"request.json", {"schema": "nedra/develop-request-v1", "legend": legend, "wells": wells})

            def read(_config, _reference, fragments, ids, allowed, **_):
                self.assertEqual(ids, ["i01", "i03"])
                with Image.open(BytesIO(fragments)) as visible:
                    self.assertEqual(visible.size, (BOARD_WIDTH, ROW_HEIGHT*2))
                    self.assertEqual(visible.getpixel((0, ROW_HEIGHT)), (0, 0, 255))
                return {"rows": [{"id": key, "code": None, "seen": "пусто", "mixed": False} for key in ids]}

            with patch("well_processor.visual_reader.classify", side_effect=read) as mock:
                result = label_request(root, root/"labels.json", {"VLM_MODEL": "fixture"}, workers=1)
            mock.assert_called_once()
            self.assertEqual(len(result["labels"]), 6)
            self.assertTrue(all(r["code"] is None for r in result["labels"]))

    def test_two_site_titles_keep_separate_section_ids_with_one_stamp_line(self):
        left = Panel((0, 10, 110, 30), title="Тысегдинская - 2")
        right = Panel((200, 10, 240, 30), title='Тысегдинская - 2"а”')
        with patch("well_processor.sections.join_mark", return_value=True):
            self.assertEqual(
                collect_sections([left, right], None, ["318"]), [[left], [right]]
            )
            right.title = "Продолжение разреза"
            self.assertEqual(
                collect_sections([left, right], None, ["318"]), [[left, right]]
            )

    def test_interior_digit_needs_two_matching_header_reads(self):
        class Reader:
            def __init__(self, confirmation):
                self.confirmation = confirmation

            def read(self, source, box, *, psm, **kwargs):
                digits = "7175" if psm == 11 else self.confirmation
                return "", [
                    Word(digits, (48, 87, 94, 101), 91),
                    Word("1174.60", (36, 107, 104, 120), 95),
                ]

        image = Image.new("RGB", (480, 220), "white")
        for confirm, expected in (("7175", "7175"), ("7172", "1")):
            heads = []
            for x, number in ((70, "1"), (195, "7324"), (320, "7325")):
                upper = Word(number, (x - 15, 87, x + 15, 101), 94)
                lower = Word("1174.60", (x - 34, 107, x + 34, 120), 96)
                heads.append(Head(x, 142, 14, label=(number, upper, lower)))
            result = match_headers(
                image, heads, [h.label for h in heads], Reader(confirm)
            )
            self.assertEqual(result[0].label[0], expected)

    def test_separated_elevation_rules_keep_a_broken_profile_together(self):
        ink = np.zeros((140, 220), dtype=bool)
        ink[[20, 24], 20:200] = True
        self.assertTrue(_crosses_gutter(ink, (78, 115), 10, 120, 220))
        self.assertFalse(_crosses_gutter(ink, (78, 115), 10, 120, 220, separation=16))
        ink[64, 20:200] = True
        self.assertTrue(_crosses_gutter(ink, (78, 115), 10, 120, 220, separation=16))

    def test_sloping_contacts_and_neighbour_clip_the_entire_crop(self):
        image = Image.new("RGB", (520, 210), "white")
        draw = ImageDraw.Draw(image)
        for x in range(5, 505, 13):
            for y in range(5, 200, 11):
                draw.rectangle((x, y, x + 2, y + 2), fill="black")
        xx = np.arange(520)
        tracks = [np.column_stack((xx, 25 + 0.15 * xx + offset)) for offset in (0, 40)]
        sample = {
            "top": {"source_px": [240, 61], "track": 0, "status": "refined"},
            "bottom": {"source_px": [242, 101.3], "track": 1, "status": "refined"},
            "texture_center_px": [241, 81],
        }
        part = {
            "source_bbox_px": [0, 0, 520, 210],
            "image_origin_px": [0, 0],
            "sampling_axes": [("neighbour", {"x": 310})],
        }
        crops = pick_patches(image, part, {"id": "well"}, sample, tracks)
        self.assertEqual(len(crops), 2)
        for _, (x0, y0, x1, y1), _ in crops:
            self.assertGreater(y0, 25 + 0.15 * (x1 - 1))
            self.assertLess(y1, 65 + 0.15 * x0)
            self.assertLessEqual(x1, 275)
            self.assertTrue(x1 <= 228 or x0 >= 255)

    def test_model_only_sees_ids_and_answers_remain_bound_to_each_well(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            legend = prepare_legend(root, catalog_path=DEFAULT_CATALOG)
            png, codes = id_legend(root, legend)
            with (
                Image.open(root / legend["swatches"]["image"]) as src,
                Image.open(BytesIO(png)) as ref,
            ):
                for r in range((len(codes) + 3) // 4):
                    self.assertIsNone(
                        ImageChops.difference(
                            ref.crop((0, r * 105, 1088, r * 105 + 105)),
                            src.crop((0, r * 167, 1088, r * 167 + 105)),
                        ).getbbox()
                    )
            wells = []
            for n in (1, 2):
                suffix = f"w{n}:i01"
                file = f"patch{n}.png"
                Image.new("RGB", (25, 25), ("red", "green")[n - 1]).save(root / file)
                descriptor = {
                    "image": file,
                    "sha256": sha256(root / file),
                    "interval_ids": [suffix],
                }
                wells.append(
                    {
                        "number": str(n),
                        "intervals": [{"id": suffix}],
                        "panels": {"batches": [descriptor]},
                    }
                )
            write_json(
                root / "request.json",
                {
                    "schema": "nedra/develop-request-v1",
                    "legend": legend,
                    "wells": wells,
                },
            )

            def fake(_config, ref, fragments, ids, allowed, *, prompt, timeout):
                self.assertEqual(ids, ["i01"])
                self.assertEqual(ref, png)
                self.assertEqual(allowed, codes)
                self.assertFalse(
                    any(entry["name"] in prompt for entry in legend["entries"])
                )
                code = (
                    codes[0]
                    if fragments == (root / "patch1.png").read_bytes()
                    else codes[1]
                )
                return {
                    "rows": [
                        {"id": "i01", "code": code, "seen": "штрих", "mixed": False}
                    ]
                }

            with patch("well_processor.visual_reader.classify", side_effect=fake):
                result = label_request(
                    root, root / "labels.json", {"VLM_MODEL": "fixture"}, workers=2
                )
            self.assertEqual(
                [r["interval_id"] for r in result["labels"]], ["w1:i01", "w2:i01"]
            )
            self.assertEqual(
                [r["name"] for r in result["labels"]],
                [e["name"] for e in legend["entries"][:2]],
            )
