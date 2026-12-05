"""Regressions for replay order, native raster selection and the one-sheet sample."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, NumberObject

from well_processor.legend_reference import DEFAULT_CATALOG, read_catalog
from well_processor.legend_vlm import label
from well_processor.records import read_json, sha256, write_json
from well_processor.source import load_sources
from well_processor.trial import match_token, prepare


class TrialPipelineTest(unittest.TestCase):
    def test_pdf_page_and_raster_selection_fails_cleanly_before_processing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "vector.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=200, height=100)
            writer.write(source)
            with patch("well_processor.pipeline.process_upload", side_effect=RuntimeError("selected")) as process:
                for page, raster in [(2, 1), (1, 2)]:
                    with self.assertRaises(ValueError):
                        prepare(source, root / "run", 3, page, raster, None, 1)
                process.assert_not_called()
                with self.assertRaisesRegex(RuntimeError, "selected"):
                    prepare(source, root / "run", 3, 1, 1, None, 1)
                self.assertIsNone(process.call_args.kwargs["pdf_image"])

    def test_select_one_of_two_native_jpegs_and_keep_its_pitch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            writer = PdfWriter()
            page = writer.add_blank_page(width=200, height=100)
            images = DictionaryObject()
            originals = []
            for k, color in enumerate(["red", "blue"], 1):
                buffer = BytesIO()
                Image.new("RGB", (16, 10), color).save(buffer, format="JPEG")
                data = buffer.getvalue()
                originals.append(data)
                stream = DecodedStreamObject()
                stream.set_data(data)
                for name, val in [
                    ("Type", "XObject"),
                    ("Subtype", "Image"),
                    ("ColorSpace", "DeviceRGB"),
                    ("Filter", "DCTDecode"),
                ]:
                    stream[NameObject("/" + name)] = NameObject("/" + val)
                for name, val in [("Height", 10), ("Width", 16), ("BitsPerComponent", 8)]:
                    stream[NameObject("/" + name)] = NumberObject(val)
                images[NameObject("/Im" + str(k))] = writer._add_object(stream)
            resources = DictionaryObject()
            resources[NameObject("/XObject")] = images
            page[NameObject("/Resources")] = resources
            contents = DecodedStreamObject()
            contents.set_data(b"q 32 0 0 20 0 0 cm /Im1 Do Q q 64 0 0 40 95 0 cm /Im2 Do Q")
            page[NameObject("/Contents")] = writer._add_object(contents)
            pdf = root / "two.pdf"
            writer.write(pdf)
            items = list(load_sources(pdf, 1, root, pdf_image="/Im2"))
            self.assertEqual(len(items), 1)
            with items[0].image as im:
                self.assertEqual(im.size, (16, 10))
            self.assertEqual((root / "source.jpg").read_bytes(), originals[1])
            self.assertAlmostEqual(items[0].info["pixel_pitch_mm"]["vertical"], 4 * 25.4 / 72)

    def test_concurrent_batches_preserve_order_and_exact_names(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = read_catalog(DEFAULT_CATALOG)
            entries = ref["legend"]
            q = root / "context.png"
            Image.new("RGB", (44, 44), "white").save(q)
            digest = sha256(q)
            wells = []
            for idx in ["a", "b", "c"]:
                batch = {"interval_ids": [idx], "image": q.name, "sha256": digest}
                wells.append(
                    {
                        "id": idx,
                        "number": idx,
                        "intervals": [{"id": idx}],
                        "panels": {"context": q.name, "context_sha256": digest, "batches": [batch]},
                    }
                )
            request = {
                "schema": "nedra/develop-request-v1",
                "legend": {"entries": entries},
                "wells": wells,
            }
            write_json(root / "request.json", request)

            def local(endpoint, model, key, content, timeout, **kwargs):
                import json

                ids = json.loads(content[0]["text"].rsplit("\nID: ", 1)[1])
                return {
                    "labels": [
                        {"interval_id": v, "code": "P1_05.2", "evidence": "Образец."} for v in ids
                    ]
                }

            args = SimpleNamespace(
                request=root,
                output=root / "answers.json",
                workers=3,
                endpoint="https://offline.invalid",
                model="test",
                timeout=1,
            )
            label(args, chat=local)
            results = read_json(args.output)["labels"]
            self.assertEqual([x["interval_id"] for x in results], ["a", "b", "c"])
            self.assertEqual([x["name"] for x in results], ["туфопески"] * 3)

    def test_known_composite_and_flagged_unknown(self):
        self.assertEqual(match_token("32D~", 3), ("F3-32D", True, False))
        self.assertEqual(match_token("!", 2), (None, True, True))
        self.assertEqual(match_token("5.2", 1), ("P1_05.2", False, False))


if __name__ == "__main__":
    unittest.main()
