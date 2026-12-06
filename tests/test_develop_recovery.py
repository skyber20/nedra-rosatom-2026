from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from well_processor.alternate_readers import label_develop
from well_processor.legend_reference import prepare_legend
from well_processor.legend_vlm import ImageEvidenceError
from well_processor.records import read_json, sha256, write_json
from well_processor.visual_reader import LOCAL_MODEL


class DevelopRecoveryTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.job = Path(temp.name)
        self.folder = self.job / "request"
        self.folder.mkdir()
        self.legend = prepare_legend(self.folder)
        Image.new("RGB", (552, 91), "white").save(self.folder / "tile.png")
        tile = {"image": "tile.png", "sha256": sha256(self.folder / "tile.png")}
        self.batches = [{**tile, "interval_ids": [key]} for key in ("w:i01", "w:i02")]
        self.well = {"id": "w", "number": "100", "intervals": [{"id": b["interval_ids"][0]} for b in self.batches],
                     "panels": {"context": "tile.png", "context_sha256": tile["sha256"], "batches": self.batches}}
        self.request = {"schema": "nedra/develop-request-v1", "legend": self.legend, "wells": [self.well]}

    def run_reader(self, replies):
        write_json(self.folder / "request.json", self.request)
        result = self.job / "labels.json"
        with patch("well_processor.alternate_readers.responses", side_effect=replies):
            label_develop(self.folder, result, self.job,
                          {"VLM_MODEL": "test-provider", "VLM_BASE_URL": "https://example.invalid"}, 1)
        return read_json(result)["labels"], read_json(self.job / "batches.json")["calls"]

    def test_partial_outage_retains_successful_rows_and_every_id(self):
        first = {"interval_id": "w:i01", "code": self.legend["entries"][0]["code"], "evidence": "Печатный знак",
                 "geometry_review": False, "mixed_lithology": False}
        rows, calls = self.run_reader([({"labels": [first]}, {"response_id": "simulated"}), TimeoutError()])
        self.assertEqual([(r["interval_id"], r["code"]) for r in rows], [("w:i01", first["code"]), ("w:i02", None)])
        self.assertEqual(rows[0]["name"], self.legend["entries"][0]["name"])
        self.assertNotIn("provider_error", rows[0])
        self.assertEqual((rows[1]["provider_error"], calls[1]["fallback"]), ("TimeoutError", "unclassified"))

    def test_saved_local_tiles_can_be_used_without_source_raster(self):
        for batch, interval in zip(self.batches, self.well["intervals"]):
            batch["adaptive"] = {"image": "tile.png", "sha256": sha256(self.folder / "tile.png")}
            interval["adaptive_texture_boxes_px"] = []
        rows, calls = self.run_reader([TimeoutError(), TimeoutError()])
        self.assertTrue(all(r["code"] is None and r["reader"] == LOCAL_MODEL for r in rows))
        self.assertEqual([x["fallback"] for x in calls], [LOCAL_MODEL, LOCAL_MODEL])

    def test_custom_legend_without_local_layout_preserves_intervals(self):
        self.request["legend"] = {"source_sha256": "a" * 64, "page": 1,
                                  "entries": [{"code": "Z", "name": "Порода проекта", "pattern": "Узор проекта"}]}
        rows, calls = self.run_reader([TimeoutError(), TimeoutError()])
        self.assertEqual([r["interval_id"] for r in rows], ["w:i01", "w:i02"])
        self.assertTrue(all(r["reader"] == "unclassified" for r in rows))
        self.assertTrue(all(c["fallback"] == "unclassified" for c in calls))

    def test_tampered_primary_tile_is_not_a_provider_outage(self):
        self.batches[0]["sha256"] = "0" * 64
        with self.assertRaises(ImageEvidenceError):
            self.run_reader([])
        self.assertFalse((self.job / "labels.json").exists())

    def test_tampered_cached_fallback_tile_is_rejected(self):
        self.batches[0]["adaptive"] = {"image": "tile.png", "sha256": "0" * 64}
        self.well["intervals"][0]["adaptive_texture_boxes_px"] = []
        with self.assertRaises(ImageEvidenceError):
            self.run_reader([TimeoutError()])
        self.assertFalse((self.job / "labels.json").exists())
