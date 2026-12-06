"""Проверки соответствия ответа, страницы 9 и подписей в экспорте."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from well_processor.legend_reference import DEFAULT_CATALOG, prepare_legend, read_catalog
from well_processor.legend_vlm import RESULT_SCHEMA, label, validate_result
from well_processor.records import read_json, sha256, write_json


class ReferenceLegendTest(unittest.TestCase):
    def test_develop_sends_the_id_cards_and_canonical_dictionary_on_both_passes(self):
        from base64 import b64decode
        import json
        from PIL import Image
        from well_processor.alternate_readers import label_develop
        from well_processor.visual_reader import id_legend

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            portal = prepare_legend(root, catalog_path=DEFAULT_CATALOG.with_name("folder2-page24.json"))
            Image.new("RGB", (40, 20), "white").save(root / "patch.png")
            tile = {"image": "patch.png", "sha256": sha256(root / "patch.png")}
            key = "w:i01"
            batch = {**tile, "interval_ids": [key], "detail": {**tile, "interval_ids": [key]}}
            well = {"id": "w", "number": "7", "intervals": [{"id": key}],
                    "panels": {"context": tile["image"], "context_sha256": tile["sha256"], "batches": [batch]}}
            write_json(root / "request.json", {"schema": "nedra/develop-request-v1", "legend": portal, "wells": [well]})
            atlas, _ = id_legend(root, portal)
            self.assertNotEqual(atlas, (root / portal["swatches"]["image"]).read_bytes())
            config = {"VLM_MODEL": "test-provider", "VLM_BASE_URL": "https://example.invalid"}
            uncertain = {"interval_id": key, "code": None, "geometry_review": False,
                         "mixed_lithology": False, "evidence": "Проверить знак"}
            recovered = {**uncertain, "code": "F2-16", "evidence": "Полые треугольники и заполненные точки"}
            replies = [({"labels": [r]}, {"response_id": "test"}) for r in (uncertain, recovered)]
            with patch("well_processor.alternate_readers.responses", side_effect=replies) as provider:
                label_develop(root, root / "labels.json", root, config, workers=1)
            self.assertEqual(provider.call_count, 2)
            for call in provider.call_args_list:
                content = call.args[1]
                self.assertEqual(b64decode(content[1]["image_url"].split(",", 1)[1]), atlas)
                dictionary = content[0]["text"].split("\nЛегенда: ")[1].split("\nID: ")[0]
                self.assertEqual(json.loads(dictionary), portal["entries"])
            result = read_json(root / "labels.json")
            self.assertEqual(result["legend"], portal["entries"])
            name = next(row["name"] for row in portal["entries"] if row["code"] == "F2-16")
            self.assertEqual(result["labels"][0]["name"], name)

    def test_unrelated_document_on_page_nine_uses_its_own_catalog(self):
        from well_processor.legend_reference import request_reference

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = [{"code": "L01", "name": "Другая порода", "pattern": "Локальный знак"}]
            source = {"file": "полная 1 папка .pdf", "page": 9, "source_sha256": "a" * 64}
            custom = root / "custom.json"
            write_json(custom, {"schema": "nedra/legend-catalog-v1", "source": source, "legend": entries})
            portal = prepare_legend(root, catalog_path=custom)
            self.assertEqual(request_reference(root, portal), (entries, None))
            self.assertEqual(request_reference(root, dict(source, image="raw.png")), (None, None))
            with self.assertRaisesRegex(ValueError, "справочник или файл"):
                prepare_legend(root, root / "other.pdf", 9, custom)

    def test_wide_context_retains_a_rare_sign_at_native_coordinates(self):
        from PIL import Image
        from well_processor.develop import _well_panels

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "panels").mkdir()
            with Image.new("RGB", (6010, 220), "white") as image:
                part = {"source_bbox_px": [1000, 200, 7000, 400], "image_origin_px": [7, 4]}
                # A distinctive sign 340 source pixels to the right of the shaft, outside its zoom tiles.
                x, y = 3900, 295
                image.putpixel((x - 1000 + 7, y - 200 + 4), (13, 35, 57))
                top, bottom = {"source_px": [3560, 250]}, {"source_px": [3560, 345]}
                interval = {"id": "w:i01", "order": 1, "texture_center_px": [3560, 297], "top": top, "bottom": bottom}
                well = {"id": "w", "number": "1", "collar": top, "toe": bottom, "intervals": [interval]}
                panels = _well_panels(image, part, well, root)
            left, start, right, end = panels["context_source_bbox_px"]
            with Image.open(root / panels["context"]) as context:
                self.assertEqual(context.getpixel((x-left, y-start+panels["context_header_px"])), (13, 35, 57))
            strips = panels["batches"][0]["interval_strips"]
            x0, y0, x1, y1 = strips["source_boxes_px"]["w:i01"]
            self.assertEqual((x0, x1), (left, right))
            self.assertTrue(y0 < y < y1)
            with Image.open(root / strips["image"]) as sample:
                self.assertEqual(sample.getpixel((56 + x - x0, y - y0)), (13, 35, 57))
            self.assertTrue(left < x < right and start < y < end)
            self.assertFalse(any(x0 <= x < x1 for x0, _, x1, _ in interval["texture_source_boxes_px"]))

    def test_printed_variants_and_separate_patterns(self):
        catalog = read_catalog(DEFAULT_CATALOG)
        entries = {row["code"]: row["name"] for row in catalog["legend"]}
        self.assertEqual(catalog["source"]["page"], 9)
        self.assertEqual(len(entries), 33)
        self.assertEqual(entries["P1_05.1"], "Пепловые туфы")
        self.assertEqual(entries["P1_05.2"], "туфопески")
        self.assertEqual(entries["P1_11"], "Пески глинистые, слабосвязанные")
        self.assertEqual(entries["P1_12"], "Пески алевритистые, слабосвязанные")
        boxes = catalog["swatches"]["boxes_in_reference_px"]
        self.assertEqual(set(entries), set(boxes))
        self.assertLessEqual(boxes["P1_05.2"][3], boxes["P1_05.1"][1])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            portal = prepare_legend(root)
            self.assertEqual(portal["entries"], catalog["legend"])
            self.assertEqual(sha256(root / portal["swatches"]["image"]), catalog["swatches"]["sha256"])

    def test_model_uses_only_codes_and_resolves_names_locally(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            portal = prepare_legend(root)
            swatch = portal["swatches"]
            ids = ["i01", "i02", "i03"]
            panels = {"context": swatch["image"], "context_sha256": swatch["sha256"],
                      "batches": [{"image": swatch["image"], "sha256": swatch["sha256"], "interval_ids": ids}]}
            request = {"schema": "nedra/develop-request-v1", "legend": portal,
                       "wells": [{"number": "7", "id": "w1", "intervals": [{"id": i} for i in ids], "panels": panels}]}
            write_json(root / "request.json", request)
            reply = {"labels": [{"interval_id": i, "code": code, "name": "выдуманное имя", "evidence": "знаки"}
                                for i, code in zip(ids, ("P1_11", "L01", None))]}
            args = SimpleNamespace(request=root, output=root / "out.json", model="test",
                                   endpoint="http://localhost/v1", timeout=1)
            with patch("well_processor.legend_vlm._chat", return_value=reply) as chat:
                label(args)
            chat.assert_called_once()
            result = read_json(args.output)
            self.assertEqual([row["name"] for row in result["labels"]], ["Пески глинистые, слабосвязанные", None, None])
            self.assertEqual([row["code"] for row in result["labels"]], ["P1_11", None, None])
            self.assertEqual(result["legend"], portal["entries"])

    def test_long_internal_line_requires_review_without_merging_or_splitting_intervals(self):
        from PIL import Image, ImageDraw
        from well_processor.legend_vlm import _internal_line

        image = Image.new("RGB", (340, 120), "white")
        draw = ImageDraw.Draw(image)
        draw.line((0, 11, 339, 11), fill="black", width=3)  # existing roof
        draw.line((0, 26, 339, 26), fill=(4, 106, 189), width=3)  # coloured water level
        draw.line((20, 50, 97, 50), fill="black", width=2)  # one-sided
        for x in range(0, 340, 30):
            draw.line((x, 67, x + 13, 67), fill="black")
        self.assertIsNone(_internal_line(image, 170, 10, 110))
        draw.line((12, 78, 328, 78), fill="black", width=2)
        self.assertLessEqual(abs(_internal_line(image, 170, 10, 110) - 78), 1)
        self.assertIsNone(_internal_line(image, 170, 74, 110))

        from well_processor.develop import _well_panels
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "panels").mkdir()
            interval = {"id": "w:i01", "order": 1, "top": {"source_px": [670, 610]},
                        "bottom": {"source_px": [670, 710]}, "texture_center_px": [670, 660]}
            well = {"id": "w", "number": "1", "collar": interval["top"],
                    "toe": interval["bottom"], "intervals": [interval]}
            geometry = {"source_bbox_px": [500, 600, 840, 720], "image_origin_px": [0, 0]}
            well["panels"] = _well_panels(image, geometry, well, root)
            request = {"schema": "nedra/develop-request-v1", "legend": prepare_legend(root), "wells": [well]}
            write_json(root / "request.json", request)
            args = SimpleNamespace(request=root, output=root / "out.json", model="test",
                                   endpoint="http://localhost/v1", timeout=1)
            reply = {"labels": [{"interval_id": "w:i01", "code": "P1_06", "evidence": "Дуги."}]}
            with patch("well_processor.legend_vlm._chat", return_value=reply):
                label(args)
            [row] = read_json(args.output)["labels"]
            self.assertIsNone(row["name"])
            self.assertIsNone(row["code"])
            self.assertTrue(row["geometry_review"])
            self.assertEqual(row["vlm_candidate_code"], "P1_06")
            self.assertLessEqual(abs(row["internal_line_source_y_px"] - 678), 1)

    def test_mixed_interval_preserves_evidence_and_stays_open(self):
        from well_processor.legend_vlm import _model_labels, _labels

        row = {"interval_id": "i01", "code": "P1_06", "mixed_lithology": True,
               "evidence": "Сверху тире, ниже границы дуги и треугольники"}
        [checked] = _model_labels([row], ["i01"], {"P1_06"})
        self.assertIsNone(checked["code"])
        self.assertTrue(checked["geometry_review"])
        self.assertEqual(checked["evidence"], row["evidence"])
        with self.assertRaisesRegex(ValueError, "Смешанный интервал"):
            _labels([row], {"i01"}, {"P1_06"})

    def test_external_result_cannot_rename_or_substitute_legend(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = read_catalog(DEFAULT_CATALOG)
            # Historical requests contained only an image and the source file identity.
            request = {"schema": "nedra/develop-request-v1", "legend": dict(catalog["source"], image="old.png"),
                       "wells": [{"intervals": [{"id": "i01"}]}]}
            write_json(root / "request.json", request)
            result = {"schema": RESULT_SCHEMA, "producer": "test", "request_sha256": sha256(root / "request.json"),
                      "legend": list(reversed(catalog["legend"])),
                      "labels": [{"interval_id": "i01", "code": "P1_29", "evidence": "сплошной плюс"}]}
            self.assertEqual(validate_result(root, result)["labels"][0]["name"],
                             "Граниты роговообманково-биотитовые, биотитовые")
            for field, value in (("name", "Гранит"), ("code", "L01"), ("pattern", "Чужой знак")):
                altered = deepcopy(result)
                altered["legend"][0][field] = value
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "совпадать"):
                    validate_result(root, altered)
            altered = {**result, "legend": result["legend"][:-1]}
            with self.assertRaisesRegex(ValueError, "совпадать"):
                validate_result(root, altered)
            request["legend"]["entries"] = altered["legend"]
            write_json(root / "request.json", request)
            result["request_sha256"] = sha256(root / "request.json")
            with self.assertRaisesRegex(ValueError, "совпадать"):
                validate_result(root, result)
