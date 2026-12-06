from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from well_processor.canny_lithology import board_votes, legend_strokes, write_report
from well_processor.interval_crops import patch_cell
from well_processor.legend_reference import DEFAULT_CATALOG, prepare_legend
from well_processor.records import read_json, sha256, write_json
from well_processor.trial import live_workbook


def png(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class CannyLithologyTest(unittest.TestCase):
    def test_exact_duplicates_and_empty_cells_cannot_confirm_a_rock(self):
        codes = ("circle", "same-circle", "angle")
        legend = Image.new("RGB", (1088, 105), "white")
        draw = ImageDraw.Draw(legend)
        for column in (0, 272):
            draw.ellipse((column + 35, 40, column + 45, 50), outline="black", width=2)
        draw.line([(580, 40), (580, 52), (592, 52)], fill="black", width=2)
        refs = legend_strokes(png(legend), codes)
        board = Image.new("RGB", (552, 3 * 91), "white")
        draw = ImageDraw.Draw(board)
        intervals = []
        for row in range(3):
            boxes = [[0, 0, 119, 40], [150, 0, 269, 40]]
            intervals.append({"id": f"w1:i{row}", "adaptive_texture_boxes_px": boxes})
            draw.text((8, 91 * row + 12), str(row), fill="black")
            for side in (0, 1):
                x, y, _, _ = patch_cell(row, side, 119, 40)
                if row == 0:
                    draw.line([(x + 35, y + 15), (x + 35, y + 27), (x + 47, y + 27)], fill="black", width=2)
                elif row == 1:
                    draw.ellipse((x + 35, y + 15, x + 45, y + 25), outline="black", width=2)
        votes = board_votes(png(board), intervals, codes, refs)
        self.assertEqual(votes["w1:i0"], {"candidate": "angle", "sides_with_strokes": 2, "both_sides_agree": True})
        self.assertIsNone(votes["w1:i1"]["candidate"])
        self.assertFalse(votes["w1:i1"]["both_sides_agree"])
        self.assertEqual(votes["w1:i2"]["sides_with_strokes"], 0)
        self.assertIsNone(votes["w1:i2"]["candidate"])

    def test_legacy_and_blank_adaptive_rows_remain_bound_to_wells_and_input_files(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            legend = prepare_legend(root, catalog_path=DEFAULT_CATALOG)
            board = root / "board.png"
            Image.new("RGB", (552, 91), "white").save(board)
            wells, labels = [], []
            for well in ("w1", "w2"):
                key = well + ":i01"
                interval = {"id": key}
                batch = {"interval_ids": [key]}
                if well == "w2":
                    batch["adaptive"] = {"image": board.name, "sha256": sha256(board)}
                    interval["adaptive_texture_boxes_px"] = []
                wells.append({"number": well, "intervals": [interval], "panels": {"batches": [batch]}})
                labels.append({"interval_id": key, "code": None, "evidence": "Проверка"})
            req, saved, out = root / "request.json", root / "labels.json", root / "check.json"
            write_json(req, {"schema": "nedra/develop-request-v1", "legend": legend, "wells": wells})
            write_json(saved, {"schema": "nedra/develop-labels-v1", "request_sha256": sha256(req),
                               "producer": "fixture", "legend": legend["entries"], "labels": labels})
            original = sha256(saved)
            report = write_report(root, saved, out)
            self.assertEqual(write_report(root, saved, out), read_json(out))
            self.assertEqual(report["counts"], {"unavailable": 1, "no_strokes": 1})
            self.assertEqual({r["interval_id"]: r["status"] for r in report["rows"]},
                             {"w1:i01": "unavailable", "w2:i01": "no_strokes"})
            with self.assertRaises(FileExistsError):
                write_report(root, saved, saved)
            self.assertEqual(original, sha256(saved))
            board.write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "Изменились фрагменты"):
                write_report(root, saved, root / "invalid.json")
            self.assertFalse((root / "invalid.json").exists())

    def test_single_workbook_reports_only_when_requested_and_reuses_saved_answers(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            source = root / "scan.png"
            source.write_bytes(b"fixture")
            for name in ("extraction", "review", "request"):
                (root / name).mkdir()
            write_json(root / "request/request.json", {"legend": prepare_legend(root / "request")})
            write_json(root / "source.json", {"folder": 3, "page": 1, "object_index": 1})
            write_json(root / "extraction/manifest.json", {"source": {"sha256": sha256(source)}})
            write_json(root / "labels.json", {})
            write_json(root / "review/batches.json", {"provider": "fixture"})
            book, report = root / "sheet.xlsx", root / "canny.json"
            args = (source, root, book, 3, 1, 1, None, 1, {"VLM_MODEL": "fixture"})
            with (
                patch("well_processor.visual_reader.label_request", side_effect=AssertionError("API called")),
                patch("well_processor.trial_export.export") as export,
                patch("well_processor.canny_lithology.write_report") as check,
            ):
                live_workbook(*args)
                check.assert_not_called()
                live_workbook(*args, canny_report=report)
                check.assert_called_once_with(root / "request", root / "labels.json", report)
                self.assertEqual(export.call_count, 2)
                with self.assertRaisesRegex(ValueError, "разные пути"):
                    live_workbook(*args, canny_report=book)
                write_json(root / "request/request.json", {"legend": {"catalog_sha256": "previous-catalog"}})
                with self.assertRaisesRegex(ValueError, "другой справочник"):
                    live_workbook(*args)
