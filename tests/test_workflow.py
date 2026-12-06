import copy
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

from well_processor.contacts import trace_extraction
from well_processor.develop import _well_geometry
from well_processor.legend_vlm import _chat, VLMError
from well_processor.records import write_json
from well_processor.validation import finalize_xlsx, validate_geometry
from well_processor.well_annotations import confirmed_plan_y, toe_marker
from well_processor.recognition import Word
from well_processor.workflow import Workflow, credentials, quality
from well_processor.workflow_web import WorkflowHandler


class WorkflowTest(unittest.TestCase):
    def test_packaged_plotly_enables_3d_in_a_fresh_install(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            bundle = root / "well_processor/node_modules/plotly.js-dist-min/plotly.min.js"
            bundle.parent.mkdir(parents=True)
            bundle.write_text("/* Plotly */")
            with patch("well_processor.workflow.ROOT", root):
                app = Workflow()
                self.assertEqual(app.plotly, bundle)
                self.assertTrue(app.capabilities()["scene_available"])
                write_json(root / "config.json", {"plotly_js": "custom.js"})
                self.assertEqual(Workflow(root / "config.json").plotly, root / "custom.js")

    def test_lfs_pointer_does_not_make_a_model_available(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"unet.pt").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:" + "a"*64 + "\nsize 100\n")
            write_json(root/"config.json", {"models": {"unet": {"checkpoint": "unet.pt"}}})
            app = Workflow(root/"config.json")
            method = next(m for m in app.capabilities()["methods"] if m["id"] == "unet")
            self.assertFalse(method["available"])
            self.assertIn("git lfs pull", method["reason"])

    def test_vlm_network_failure_has_a_specific_public_reason(self):
        with patch("well_processor.legend_vlm.urlopen", side_effect=TimeoutError("socket timed out")):
            with self.assertRaises(VLMError) as caught:
                _chat("https://api.tf.selcloud.ru/v1", "deepseek-v4.1-flash-1017", "secret", [], 1)
        self.assertEqual(caught.exception.kind, "connection_failed")
        self.assertNotIn("secret", str(caught.exception))

    def test_terminal_cap_does_not_depend_on_ocr_or_first_shaft_break(self):
        image = Image.new("RGB", (220, 360), "white")
        draw = ImageDraw.Draw(image)
        draw.line((110, 30, 110, 290), fill="#777777", width=1)
        draw.line((110, 152, 110, 158), fill="white")
        draw.line((102, 150, 118, 150), fill="black")
        draw.line((104, 290, 116, 290), fill="#dddddd")
        axis = {"x": 110, "top": 30, "bottom": 359, "points": [[110,30],[110,359]]}
        unreadable = SimpleNamespace(read=lambda *a, **k: ("", []))
        result = toe_marker(image, axis, unreadable, allow_geometry=True)
        self.assertEqual(result["source_px"], [110, 290])
        self.assertIsNone(result["depth_m"])
        self.assertEqual(result["method"], "terminal_cap")
        draw.line((104, 290, 116, 290), fill="white")
        self.assertIsNone(toe_marker(image, axis, unreadable, allow_geometry=True))

    def test_depth_digits_immediately_below_cap_are_not_cut_off(self):
        image = Image.new("RGB", (200, 300), "white")
        draw = ImageDraw.Draw(image)
        draw.line((100, 30, 100, 240), fill="black", width=2)
        draw.line((93, 240, 107, 240), fill="black")
        axis = {"x": 100, "top": 30, "bottom": 299, "points": [[100,30],[100,299]]}
        def read(source, box, **options):
            if source is image and box[1] <= 244 and box[3] >= 255:
                return "21.0", [Word("21.0", (86,244,115,255), 97)]
            return "", []
        result = toe_marker(image, axis, SimpleNamespace(read=read), prior_scale=.1)
        self.assertEqual(result["depth_m"], 21)
        self.assertEqual(result["source_px"][1], 240)

    def test_export_rejects_cached_errors_without_damaging_workbook(self):
        ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"test.xlsx"
            with ZipFile(path, "w") as archive:
                archive.writestr("xl/workbook.xml", f'<workbook xmlns="{ns}"/>')
                archive.writestr("xl/worksheets/sheet1.xml",
                                 f'<worksheet xmlns="{ns}"><sheetData><row><c r="A1" t="e"><v>#REF!</v></c></row></sheetData></worksheet>')
            original = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "A1"):
                finalize_xlsx(path)
            self.assertEqual(path.read_bytes(), original)
            sheet = f'<worksheet xmlns="{ns}"><sheetData><row><c r="A1"><v>0</v></c></row></sheetData></worksheet>'
            with ZipFile(path, "w") as archive:
                archive.writestr("xl/workbook.xml", f'<workbook xmlns="{ns}"/>')
                archive.writestr("xl/worksheets/sheet1.xml", sheet)
            finalize_xlsx(path)
            with ZipFile(path) as archive:
                self.assertEqual(archive.read("xl/worksheets/sheet1.xml").decode(), sheet)
                calc = ET.fromstring(archive.read("xl/workbook.xml")).find(f"{{{ns}}}calcPr")
                self.assertEqual(calc.get("calcMode"), "autoNoTable")

    def test_cv_keeps_thin_layer_and_removes_only_labelled_rule(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = Image.new("RGB", (241, 300), "white")
            draw = ImageDraw.Draw(image)
            draw.line((120, 20, 120, 290), fill="black")
            for y in (70, 74, 200):
                draw.line((0, y, 240, y), fill="black")
            image.save(root/"section.png")
            part = {"source_bbox_px": [1000, 2000, 1241, 2300], "image_origin_px": [0, 0]}
            section = {"id": "section-01", "image": "section.png", "image_size_px": [241, 300], "parts": [part],
                       "pixel_scale": {"elevation_marks_in_source": [{"part": 1, "marks": [{"y_px": 2200, "elevation_m": 900}]}]},
                       "wells": [{"id": "7", "mouth_in_section_px": [120, 20], "mouth_px": [1120, 2020]}]}
            write_json(root/"manifest.json", {"sections": [section]})
            out = trace_extraction(root, root/"traces", method="cv")
            well = out["sections"][0]["parts"][0]["wells"][0]
            self.assertEqual(len(well["raw_crossings"]), 3)
            self.assertEqual(len(well["candidates"]), 2)
            np.testing.assert_allclose([c["point_in_source_px"][1] for c in well["candidates"]], [2070, 2074], atol=.5)
            self.assertIsNone(out["checkpoint_sha256"])

    def test_geometry_rejects_bad_units_and_preserves_unknowns(self):
        part = {"id": "p1", "source_bbox_px": [0, 0, 300, 400]}
        well = {"id": "7", "mouth_px": [150, 30], "printed_collar_elevation_m": 1000, "collar_check": None}
        trace = {"well_index": 1, "axis_in_part_px": {"points": [[150,30],[150,390]]}, "review": [],
                 "candidates": [{"point_in_source_px": [150,130], "position_status": "refined"}]}
        scale = {"horizontal": None, "vertical": None, "vertical_source": None, "elevation_marks": []}
        record = _well_geometry(well, trace, part, scale, {})
        request = {"parts": [part], "wells": [record]}
        validate_geometry(request)
        self.assertIsNone(record["intervals"][0]["bottom"]["elevation_m"])
        wrong = copy.deepcopy(request)
        wrong["wells"][0]["intervals"][0]["bottom"]["depth_m"] = 0
        with self.assertRaisesRegex(ValueError, "Глубина"):
            validate_geometry(wrong)
        wrong = copy.deepcopy(request)
        wrong["wells"][0]["intervals"][0]["order"] = 2
        with self.assertRaises(ValueError):
            validate_geometry(wrong)
        part["confirmed_plan"] = {"y_source_px": 130}
        filtered = _well_geometry(well, trace, part, scale, {})
        self.assertEqual(filtered["intervals"], [])
        self.assertEqual(filtered["excluded_contacts"][0]["review_reason"], "confirmed_lower_plan")

    def test_long_line_without_plan_labels_is_not_excluded(self):
        image = Image.new("RGB", (300, 400), "white")
        geometry = {"source_bbox_px": [0, 1000, 300, 1400], "plan_candidates": [{"y_px": 1300}]}
        wells = [{"id": "17"}, {"id": "18"}]
        words = [Word("17", (10,290,20,299), 90), Word("18", (100,290,110,299), 90)]
        ocr = SimpleNamespace(read=lambda *a, **k: ("17 18", words))
        self.assertIsNone(confirmed_plan_y(image, geometry, wells, ocr))
        ocr.read = lambda *a, **k: ("Аз.68 17 18", words)
        self.assertEqual(confirmed_plan_y(image, geometry, wells, ocr)["y_source_px"], 1300)

    def test_responses_model_alias_and_incomplete_answer(self):
        model = "deepseek-v4.1-flash-1017"
        content = [{"type": "text", "text": "Return JSON"},
                   {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}]
        reply = {"status": "completed", "model": "deepseek-v4-1-flash-1017", "output": [
            {"type": "message", "content": [{"type": "output_text", "text": '{"labels":[]}'}]}]}
        with patch("well_processor.legend_vlm.urlopen", return_value=StringIO(json.dumps(reply))) as send:
            self.assertEqual(_chat("https://api.tf.selcloud.ru/v1", model, "secret", content, 90), {"labels": []})
            req = send.call_args.args[0]
            self.assertTrue(req.full_url.endswith("/responses"))
            self.assertEqual(json.loads(req.data)["input"][0]["content"][1]["type"], "input_image")
        for field, value in [("model", "another-model"), ("status", "incomplete")]:
            bad = {**reply, field: value}
            with patch("well_processor.legend_vlm.urlopen", return_value=StringIO(json.dumps(bad))):
                with self.assertRaises(ValueError):
                    _chat("https://api.tf.selcloud.ru/v1", model, None, content, 90)

    def test_options_do_not_fall_back_to_another_model(self):
        workflow = Workflow.__new__(Workflow)
        workflow.api_key = None
        workflow.capabilities = lambda: {"methods": [{"id": "unet", "available": False, "reason": "Нет весов"},
                                                    {"id": "cv", "available": True}], "export_available": True}
        with self.assertRaisesRegex(ValueError, "Нет весов"):
            workflow.validate_options({"method": "unet", "vlm": False})
        with self.assertRaises(ValueError):
            workflow.validate_options({"method": "cv", "vlm": True})
        workflow.validate_options({"method": "cv", "vlm": False})

    def test_no_secret_or_shell_execution_from_env_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/".env"
            path.write_text('VLM_API_KEY="value with spaces"\nIGNORE=$(touch unwanted)\n')
            with patch.dict("os.environ", {}, clear=True):
                self.assertEqual(credentials(path), {"VLM_API_KEY": "value with spaces"})

    def test_other_origin_cannot_start_paid_job(self):
        handler = WorkflowHandler.__new__(WorkflowHandler)
        handler.path = "/api/jobs"
        handler.headers = {"Host": "localhost:8772", "Origin": "https://another.site"}
        response = []
        handler.error_json = lambda *args: response.append(args)
        handler.do_POST()
        self.assertEqual(response[0][0], 403)

    def test_plain_upload_defaults_to_deepseek_and_offline_is_explicit(self):
        from threading import BoundedSemaphore

        with tempfile.TemporaryDirectory() as directory:
            workflow = SimpleNamespace(output=Path(directory), pending=BoundedSemaphore(2),
                                       validate_options=lambda options: None, run=lambda *args: None)
            for query, enabled, reader in (("", True, "develop"), ("&vlm=0", False, "local")):
                with self.subTest(query=query):
                    handler = WorkflowHandler.__new__(WorkflowHandler)
                    handler.server = SimpleNamespace(workflow=workflow)
                    handler.path = "/api/jobs?name=section.png" + query
                    handler.headers = {"Host": "localhost:8765", "Origin": "http://localhost:8765", "Content-Length": "3"}
                    handler.rfile = BytesIO(b"png")
                    sent = []
                    handler.json = lambda status, data: sent.append((status, data))
                    with patch("well_processor.workflow_web.threading.Thread") as thread:
                        handler.do_POST()
                    self.assertEqual(sent[0][0], 202)
                    options = thread.call_args.kwargs["args"][-1]
                    self.assertEqual((options["method"], options["vlm"], options["reader"]), ("unet", enabled, reader))

    def test_file_route_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            token = "a"*32
            (root/token).mkdir()
            write_json(root/token/"status.json", {"state": "done"})
            handler = WorkflowHandler.__new__(WorkflowHandler)
            handler.server = SimpleNamespace(workflow=SimpleNamespace(output=root))
            handler.path = f"/api/jobs/{token}/%2e%2e/input/secret"
            response = []
            handler.error_json = lambda *args: response.append(args)
            handler.do_GET()
            self.assertEqual(response[0][0], 404)


if __name__ == "__main__":
    unittest.main()
