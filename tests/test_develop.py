"""Checks for invalid scales, legend provenance and the VLM handoff."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from well_processor.develop import _part_scale
from well_processor.legend_vlm import label, validate_result
from well_processor.records import read_json, sha256, write_json


class DevelopTest(unittest.TestCase):
    def test_unknown_vertical_stays_unknown_with_misread_ratio(self):
        section = {
            "parts": [{}], "scale_denominators": {"horizontal": 1000, "vertical": 1},
            "pixel_scale": {"metres_per_pixel": {"horizontal": .127, "vertical": .000127},
                            "sources": {"horizontal": "scale_bar", "vertical": "pdf_size_and_printed_scale"},
                            "warnings": [], "elevation_marks_in_source": []},
        }
        self.assertEqual(_part_scale(section, 1)["horizontal"], .127)
        self.assertIsNone(_part_scale(section, 1)["vertical"])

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
                                   endpoint="http://127.0.0.1:5000/v1", timeout=1)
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
                content = sent["messages"][0]["content"]
                self.assertIn(interval_id, content[0]["text"])
                self.assertEqual([item["type"] for item in content[1:]], ["image_url"] * 3)
            result = read_json(args.output)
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
