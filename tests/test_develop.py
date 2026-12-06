"""Checks for invalid scales, legend provenance and the VLM handoff."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from well_processor.develop import _part_scale, _prepare_legend, _scale_from_collars, _scale_from_printed_depths, _well_geometry
from well_processor.legend_vlm import label, validate_result
from well_processor.recognition import Word
from well_processor.records import read_json, sha256, write_json
from well_processor.well_annotations import technical_contacts, toe_marker


class DevelopTest(unittest.TestCase):
    def test_technical_marks_keep_nearby_thin_contacts(self):
        image = Image.new("RGB", (201, 131), "white")
        draw = ImageDraw.Draw(image)
        draw.line((0, 42, 200, 42), fill="#3388c4")
        draw.rectangle((0, 74, 200, 78), fill="#f8ddcb", outline="#bc392b")
        draw.line((0, 88, 200, 88), fill="#333333")
        draw.line((0, 91, 200, 91), fill="#444444")
        traces = [42, 74, 78, 88, 91]
        candidates = [{"track": i, "point_in_part_px": [100, y]} for i, y in enumerate(traces)]
        tracks = [np.array([(x, y, .9) for x in range(0, 201, 2)]) for y in traces]
        self.assertEqual(technical_contacts(image, candidates, tracks, 42), {
            0: "verified_water_line", 1: "verified_ore_overprint", 2: "verified_ore_overprint"
        })
        self.assertNotIn(0, technical_contacts(image, candidates, tracks, None))
        # One red edge can coincide with a genuine contact beyond the overprint.
        draw.line((120, 74, 200, 74), fill="#333333")
        self.assertEqual(technical_contacts(image, candidates, tracks, 42), {
            0: "verified_water_line", 2: "verified_ore_overprint"
        })

    def test_elevation_in_metres_keeps_the_observed_water_pixels(self):
        part = {"id": "section-01:p1", "source_bbox_px": [100, 200, 500, 1100]}
        scale = {"horizontal": .127, "vertical": None, "vertical_source": None, "elevation_marks": []}
        well = {"id": "7", "mouth_px": [250, 300], "printed_collar_elevation_m": None, "collar_check": None}
        trace = {"well_index": 1, "axis_in_part_px": {"points": [[150, 100], [150, 900]]},
                 "review": [], "candidates": [
                     {"point_in_source_px": [250, 600], "position_status": "refined", "track": 5, "score": .82},
                     {"point_in_source_px": [250, 950], "position_status": "refined"},
                 ]}
        evidence = {"number": "7", "collar_px": [250, 300], "collar_elevation_m": 1100.0,
                    "toe_px": [250, 800], "printed_depth_m": 63.5, "water_depth_m": 8.0,
                    "water_point_px": [250, 363], "water_source": "printed_blue_water_mark"}
        record = _well_geometry(well, trace, part, scale, evidence)
        self.assertEqual(record["water_point"]["source_px"], [250, 363])
        self.assertEqual(record["water_m"], 1092.0)
        self.assertEqual(len(record["intervals"]), 2)
        self.assertAlmostEqual(record["intervals"][0]["bottom"]["elevation_m"], 1061.9)
        self.assertEqual(record["intervals"][0]["bottom"]["source_px"], [250, 600])
        self.assertEqual(record["intervals"][0]["bottom"]["unet_track"], 5)
        self.assertNotIn("unet_track", record["intervals"][1]["bottom"])
        self.assertAlmostEqual(record["intervals"][1]["bottom"]["elevation_m"], 1036.5)

    def test_toe_is_read_only_with_a_printed_depth_at_the_end_cap(self):
        image = Image.new("RGB", (200, 270), "white")
        draw = ImageDraw.Draw(image)
        draw.line((100, 40, 100, 200), fill="black", width=2)
        draw.line((92, 200, 108, 200), fill="black", width=2)
        axis = {"x": 100, "top": 40, "bottom": 269, "points": [[100, 40], [100, 269]]}
        ocr = SimpleNamespace(read=lambda *args, **kwargs: ("20.3", [Word("20.3", (19, 10, 36, 31), 91)]))
        result = toe_marker(image, axis, ocr, prior_scale=.127)
        self.assertAlmostEqual(result["source_px"][0], 100, delta=1)
        self.assertAlmostEqual(result["source_px"][1], 200, delta=1)
        self.assertEqual(result["depth_m"], 20.3)
        self.assertIsNone(toe_marker(image, axis, ocr, prior_scale=.25))
        ocr.read = lambda *args, **kwargs: ("", [])
        self.assertIsNone(toe_marker(image, axis, ocr))

    def test_small_toe_label_is_read_even_if_ink_opening_erases_digits(self):
        image = Image.new("RGB", (200, 270), "white")
        draw = ImageDraw.Draw(image)
        draw.line((100, 40, 100, 200), fill="black", width=2)
        draw.line((92, 200, 108, 200), fill="black", width=2)
        axis = {"x": 100, "top": 40, "bottom": 269, "points": [[100, 40], [100, 269]]}

        def read(source, bounds, **options):
            if source is not image or bounds[2] - bounds[0] <= 47:
                return "", []
            return "20.3", [Word("20.3", (85, 215, 115, 232), 94)]

        result = toe_marker(image, axis, SimpleNamespace(read=read), prior_scale=.127)
        self.assertEqual(result["depth_m"], 20.3)
        self.assertAlmostEqual(result["source_px"][1], 200, delta=1)

    def test_wide_toe_label_requires_a_cap_and_agrees_with_scale(self):
        image = Image.new("RGB", (240, 280), "white")
        draw = ImageDraw.Draw(image)
        draw.line((120, 40, 120, 200), fill="black", width=2)
        draw.line((104, 200, 136, 200), fill="black", width=2)
        axis = {"x": 120, "top": 40, "bottom": 279, "points": [[120, 40], [120, 279]]}

        def read(source, bounds, **_):
            if source is image and bounds[2]-bounds[0] > 90:
                return "20.3", [Word("20.3", (85, 220, 159, 250), 94)]
            return "", []

        ocr = SimpleNamespace(read=read)
        self.assertIsNone(toe_marker(image, axis, ocr))
        self.assertIsNone(toe_marker(image, axis, ocr, prior_scale=.25))
        found = toe_marker(image, axis, ocr, prior_scale=.127)
        self.assertEqual(found["depth_m"], 20.3)
        self.assertAlmostEqual(found["source_px"][1], 200, delta=1)

    def test_printed_collar_and_water_heights_without_vertical_scale(self):
        part = {"id": "section-01:p1", "source_bbox_px": [100, 200, 500, 1100]}
        scale = {"horizontal": None, "vertical": None, "vertical_source": None, "elevation_marks": []}
        well = {"id": "7", "mouth_px": [250, 300], "printed_collar_elevation_m": 1100.0, "collar_check": None}
        trace = {"well_index": 1, "axis_in_part_px": {"points": [[150, 100], [150, 900]]},
                 "review": [], "candidates": [{"point_in_source_px": [250, 600], "position_status": "refined"}]}
        record = _well_geometry(well, trace, part, scale, {
            "collar_px": [250, 300], "water_depth_m": 8.0, "water_point_px": [250, 363],
        })
        self.assertEqual(record["collar"]["elevation_m"], 1100.0)
        self.assertEqual(record["water_m"], 1092.0)
        self.assertIsNone(record["intervals"][0]["bottom"]["elevation_m"])

    def test_printed_collars_calibrate_their_part(self):
        scale = {"vertical": None, "elevation_marks": [{"y_px": 600, "elevation_m": 1050}],
                 "warnings": ["vertical_pixel_scale_unknown"]}
        trace = [{"well_index": 1}, {"well_index": 2}]
        wells = [{"mouth_px": [0, 200], "printed_collar_elevation_m": None},
                 {"mouth_px": [10, 300], "printed_collar_elevation_m": 1080}]
        _scale_from_collars(scale, trace, wells, {1: {"collar_elevation_m": 1090}, 2: {}})
        self.assertEqual(scale["vertical"], .1)
        self.assertEqual(scale["vertical_source"], "printed_collar_references")
        self.assertEqual(scale["warnings"], [])

    def test_unknown_vertical_stays_unknown_with_misread_ratio(self):
        section = {
            "parts": [{}], "scale_denominators": {"horizontal": 1000, "vertical": 1},
            "pixel_scale": {"metres_per_pixel": {"horizontal": .127, "vertical": .000127},
                            "sources": {"horizontal": "scale_bar", "vertical": "pdf_size_and_printed_scale"},
                            "warnings": [], "elevation_marks_in_source": []},
        }
        self.assertEqual(_part_scale(section, 1)["horizontal"], .127)
        self.assertIsNone(_part_scale(section, 1)["vertical"])

    def test_part_scale_requires_three_independent_agreeing_depths(self):
        wells = [{"mouth_px": [x, 200]} for x in (100, 200, 300, 400)]
        traces = [{"well_index": i} for i in range(1, 5)]
        observations = {
            1: {"toe_px": [100, 400], "printed_depth_m": 25.4},
            2: {"toe_px": [200, 500], "printed_depth_m": 38.1},
            3: {"toe_px": [300, 600], "printed_depth_m": 50.8},
            4: {"toe_px": [400, 460], "printed_depth_m": 62.9, "method": "shaft_end_and_printed_depth"},
        }
        scale = {"vertical": None, "vertical_source": None, "warnings": ["vertical_pixel_scale_unknown"]}
        _scale_from_printed_depths(scale, traces[:2], wells, observations)
        self.assertIsNone(scale["vertical"])
        _scale_from_printed_depths(scale, traces, wells, observations)
        self.assertAlmostEqual(scale["vertical"], .127)
        self.assertEqual(scale["vertical_source"], "printed_depths_in_part")
        self.assertEqual(scale["warnings"], [])
        observations[2]["printed_depth_m"] = 48.1
        scale["vertical"] = None
        _scale_from_printed_depths(scale, traces, wells, observations)
        self.assertIsNone(scale["vertical"])

    def test_part_does_not_inherit_other_part_elevation_origin(self):
        section = {
            "parts": [{}, {}], "scale_denominators": {"horizontal": 1000, "vertical": 1000},
            "pixel_scale": {
                "metres_per_pixel": {"horizontal": .127, "vertical": .127},
                "sources": {"horizontal": "scale_bar", "vertical": "elevation_marks"},
                "warnings": [], "elevation_marks_in_source": [
                    {"part": 1, "marks": [{"y_px": 100, "elevation_m": 1000}, {"y_px": 200, "elevation_m": 990}]},
                    {"part": 2, "marks": [{"y_px": 100, "elevation_m": 900}]},
                ],
            },
        }
        self.assertEqual(_part_scale(section, 1)["vertical"], .1)
        self.assertIsNone(_part_scale(section, 2)["vertical"])

    def test_vlm_round_trip_binds_legend_and_ids_to_request(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            picture = root / "evidence.png"
            picture.write_bytes(b"image payload for request")
            digest = sha256(picture)
            interval_id = "section-01:p1:w001:i01"
            request = {
                "schema": "nedra/develop-request-v1", "legend": {"image": picture.name, "sha256": digest},
                "wells": [{"id": "w001", "number": "1", "intervals": [{"id": interval_id}],
                           "panels": {"context": picture.name, "context_sha256": digest,
                                      "batches": [{"image": picture.name, "sha256": digest,
                                                   "interval_ids": [interval_id]}]}}],
            }
            write_json(root / "request.json", request)
            args = SimpleNamespace(request=root, output=root / "labels.json", model="local-test",
                                   endpoint="http://127.0.0.1:5000/v1", timeout=1, reasoning_effort="none")
            replies = [
                {"legend": [{"code": "L01", "name": "Глины", "pattern": "Волны"}]},
                {"labels": [{"interval_id": interval_id, "code": None, "evidence": "Знак неоднозначен"}]},
            ]
            with patch("well_processor.legend_vlm.urlopen") as urlopen:
                bodies = [{"choices": [{"message": {"content": json.dumps(reply)}}]} for reply in replies]
                from io import StringIO
                urlopen.return_value.__enter__.side_effect = [StringIO(json.dumps(body)) for body in bodies]
                label(args)
                self.assertEqual(urlopen.call_count, 2)
                sent = json.loads(urlopen.call_args.args[0].data)
                self.assertEqual(sent["reasoning_effort"], "none")
                content = sent["messages"][0]["content"]
                self.assertIn(interval_id, content[0]["text"])
                self.assertEqual([item["type"] for item in content[1:]], ["image_url"] * 3)
            result = read_json(args.output)
            self.assertEqual(result["reasoning_effort"], "none")
            self.assertIsNone(result["labels"][0]["code"])
            result["labels"][0]["code"] = "foreign-code"
            with self.assertRaisesRegex(ValueError, "отсутствует"):
                validate_result(root, result)
            result["labels"] = []
            with self.assertRaisesRegex(ValueError, "все запрошенные ID"):
                validate_result(root, result)
            write_json(root / "request.json", {**request, "changed": True})
            with self.assertRaisesRegex(ValueError, "другому запросу"):
                validate_result(root, result)

    def test_shared_legend_uses_saved_codes_and_swatches_in_the_single_interval_request(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            picture = root / "interval.png"
            picture.write_bytes(b"synthetic interval")
            digest = sha256(picture)
            codes = [{"code": "L07", "name": "Глины", "pattern": "Пологие волны"}]
            interval = "section-01:p1:w001:i01"
            atlas = root / "swatches.png"
            atlas.write_bytes(b"synthetic swatches")
            catalog = root / "catalog.json"
            reference = "reference_hash"
            write_json(catalog, {
                "schema": "nedra/legend-catalog-v1", "source": {"file": "legend.pdf", "page": 1},
                "legend": codes, "reference_image_sha256": reference,
                "swatches": {"image": atlas.name, "sha256": sha256(atlas), "reference_image_sha256": reference},
            })
            legend = _prepare_legend(root, None, None, catalog)
            write_json(root / "request.json", {
                "schema": "nedra/develop-request-v1",
                "legend": legend,
                "wells": [{"id": "w001", "number": "1", "intervals": [{"id": interval}],
                           "panels": {"context": picture.name, "context_sha256": digest,
                                      "batches": [{"image": picture.name, "sha256": digest,
                                                   "interval_ids": [interval]}]}}],
            })
            args = SimpleNamespace(request=root, output=root / "labels.json", model="local-test",
                                   endpoint="http://127.0.0.1:5000/v1", timeout=1)
            answer = {"labels": [{"interval_id": interval, "code": "L07", "evidence": "Видны волны"}]}
            with patch("well_processor.legend_vlm._chat", return_value=answer) as chat:
                label(args)
                chat.assert_called_once()
                sent = chat.call_args.args[3]
                self.assertIn("Пологие волны", sent[0]["text"])
                self.assertIn("исходные образцы штриховки", sent[0]["text"])
                self.assertEqual([part["type"] for part in sent[1:]], ["image_url"] * 3)
                self.assertNotEqual(sent[1], sent[2])
            self.assertEqual(read_json(args.output)["legend"], codes)

            request = read_json(root / "request.json")
            detail = root / "detail.png"
            Image.new("RGB", (40, 20), "white").save(detail)
            request["wells"][0]["panels"]["batches"][0]["detail"] = {
                "image": detail.name, "sha256": sha256(detail), "interval_ids": [interval],
                "tiles_xyxy": {interval: [20, 0, 40, 20]},
            }
            write_json(root / "request.json", request)
            args.output = root / "labels-retried.json"
            pending = {"labels": [{"interval_id": interval, "code": None, "evidence": "Нет знака",
                                   "geometry_review": True}]}
            with patch("well_processor.legend_vlm._chat", side_effect=[pending, answer]) as chat:
                label(args)
                self.assertEqual(chat.call_count, 2)
                self.assertIn("непрерывные фрагменты", chat.call_args.args[3][0]["text"])
                self.assertEqual(len(chat.call_args.args[3]), 3)
            recovered = read_json(args.output)["labels"][0]
            self.assertEqual(recovered["code"], "L07")
            self.assertEqual(recovered["texture_sample"], "full_height")
            self.assertTrue(recovered["geometry_review"])

            atlas.write_bytes(b"changed swatches")
            with self.assertRaisesRegex(ValueError, "изменились"):
                _prepare_legend(root, None, None, catalog)
