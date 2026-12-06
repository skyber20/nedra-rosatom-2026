import json
import tempfile
import unittest
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from well_processor.pipeline import viewer_archive


class ViewerArchiveTests(unittest.TestCase):
    def test_extract_form_has_one_control_for_each_upload_option(self):
        controls = []

        class FormControls(HTMLParser):
            def handle_starttag(self, tag, attrs):
                if tag in {"input", "button"}:
                    controls.append(dict(attrs).get("id"))

        page = Path(__file__).resolve().parents[1] / "well_processor" / "upload.html"
        FormControls().feed(page.read_text(encoding="utf-8"))
        for field in ("drawing", "page", "raster", "include-wells", "workbook", "run"):
            self.assertEqual(controls.count(field), 1, field)

    def test_index_opens_native_images_and_section_specific_markers(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)/"result"
            (root/"sections").mkdir(parents=True)
            (root/"wells").mkdir()
            (root/"viewer").mkdir()
            (root/"viewer/index.json").write_text("previous index")
            sections = []
            for i, color in enumerate(["red", "blue"], 1):
                section_id = f"section-{i}"
                image = f"sections/{i}_линия.png"
                Image.new("RGB", (1275, 600), color).save(root/image)
                record = f"wells/{i}_Д-1.json"
                (root/record).write_text(json.dumps({"id": "Д-1", "section_id": section_id}), encoding="utf-8")
                sections.append({"id": section_id, "image": image, "image_size_px": [1275, 600],
                                 "wells": [{"id": "Д-1", "mouth_px": [2600*i, 1200],
                                            "mouth_in_section_px": [28*i, 60], "record": record}]})
            (root/"manifest.json").write_text(json.dumps({"sections": sections}), encoding="utf-8")
            target = Path(work)/"sheet.zip"
            start, size = viewer_archive(root, target)
            raw = target.read_bytes()
            with ZipFile(target) as archive:
                self.assertIsNone(archive.testzip())
                self.assertEqual(archive.namelist().count("viewer/index.json"), 1)
                index = json.loads(raw[start:start+size])
                self.assertEqual(index, json.loads(archive.read("viewer/index.json")))
                for name, (offset, length) in index["files"].items():
                    self.assertEqual(raw[offset:offset+length], archive.read(name))
                self.assertEqual(json.loads(archive.read("manifest.json"))["sections"], sections)
                for s in sections:
                    self.assertEqual(archive.read(s["image"]), (root/s["image"]).read_bytes())
                    original_marker = s["wells"][0]
                    self.assertEqual(json.loads(archive.read(original_marker["record"]))["section_id"], s["id"])
                    with Image.open(BytesIO(archive.read(index["previews"][s["id"]]))) as preview:
                        self.assertEqual(preview.format, "JPEG")
                        self.assertLessEqual(preview.width, 880)

    def test_legend_with_no_sections_keeps_a_readable_manifest(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)/"result"
            root.mkdir()
            (root/"manifest.json").write_text('{"sections":[],"sources":[{"kind":"legend"}]}')
            target = Path(work)/"legend.zip"
            start, size = viewer_archive(root, target)
            raw = target.read_bytes()
            index = json.loads(raw[start:start+size])
            self.assertEqual(index["previews"], {})
            offset, length = index["files"]["manifest.json"]
            self.assertEqual(json.loads(raw[offset:offset+length])["sources"][0]["kind"], "legend")
