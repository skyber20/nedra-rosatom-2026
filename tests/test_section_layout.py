import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image, ImageChops, ImageDraw

from well_processor.layout import Drawing
from well_processor.pipeline import _section_image, archive_result, process_upload, section_downloads
from well_processor.recognition import Word, legend_sheet_title
from well_processor.sections import Panel, collect_sections, content_mask, legend_key_in_body, shared_notes


class CaptionOCR:
    """OCR observations for an independently drawn fixture, in original pixels."""
    def __init__(self, rows):
        self.rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def read(self, _image, box, *, exclude=(), **_):
        lines, words = [], []
        for row, (x, y, text) in enumerate(self.rows):
            if not (box[0] <= x < box[2] and box[1] <= y < box[3]):
                continue
            if any(a <= x < c and b <= y < d for a, b, c, d in exclude):
                continue
            lines.append(text)
            for value in text.split():
                width = len(value)*8
                words.append(Word(value, (x, y, x+width, y+15), 96., (row,)))
                x += width+5
        return "\n".join(lines), words


class SectionLayoutTests(unittest.TestCase):
    def test_legend_columns_and_heading_require_a_sheet_without_profile(self):
        image = Image.new("RGB", (1200, 760), "white")
        pen = ImageDraw.Draw(image)
        pen.rectangle((1, 1, 1198, 758), outline="black")
        for x in (38, 444):
            for y in range(90, 680, 55):
                pen.rectangle((x, y, x+48, y+23), outline="black", width=2)
        ocr = CaptionOCR([(815, 46, "Прочие условные обозначения")])
        self.assertIsNotNone(legend_key_in_body(image, Drawing(image), ocr))
        self.assertIsNone(legend_key_in_body(image, Drawing(image), CaptionOCR([])))
        pen.line((672, 168, 1130, 168), fill="black", width=2)
        self.assertIsNone(legend_key_in_body(image, Drawing(image), ocr))

    def test_copy_mark_period_stays_with_stamp_when_ocr_omits_it(self):
        image = Image.new("RGB", (1000, 600), "white")
        pen = ImageDraw.Draw(image)
        pen.rectangle((2, 2, 996, 596), outline="black")
        pen.rectangle((700, 450, 996, 596), outline="black")
        for y in (475, 500, 550):
            pen.line((700, y, 996, y), fill="black")
        pen.rectangle((962, 443, 963, 444), fill="black")
        drawing = Drawing(image)
        notes = shared_notes(image, drawing, CaptionOCR([(930, 430, "Экз")]))
        self.assertEqual(len(notes), 1)
        self.assertGreater(notes[0]["bbox_px"][2], 963)
        drawing.shared_note_boxes = [notes[0]["bbox_px"]]
        self.assertFalse(content_mask(drawing)[443, 962])

    def test_standalone_legend_keeps_its_source_and_has_no_sections_or_wells(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = Image.new("RGB", (900, 600), "white")
            draw = ImageDraw.Draw(image)
            draw.rectangle((2, 2, 896, 596), outline="black")
            draw.rectangle((580, 410, 896, 596), outline="black")
            for y in (450, 490, 540):
                draw.line((580, y, 896, y), fill="black")
            # A real legend includes a worked example of a well symbol.
            draw.polygon([(250, 121), (240, 145), (260, 145)], outline="black")
            draw.line((250, 145, 250, 230), fill="black")
            image.save(root/"legend.png")
            rows = [(605, 420, "УСЛОВНЫЕ ОБОЗНАЧЕНИЯ"), (600, 442, "Приложение 7"),
                    (605, 475, "к геологическим разрезам")]
            with patch("well_processor.pipeline.LocalOCR", return_value=CaptionOCR(rows)):
                result = process_upload(root/"legend.png", root/"result")
            self.assertEqual(result["sources"][0]["kind"], "legend")
            self.assertEqual((result["sections"], result["wells"], result["candidates"]), ([], [], []))
            source = root/"result"/result["sources"][0]["source"]
            self.assertEqual(source.read_bytes(), (root/"legend.png").read_bytes())
            self.assertEqual(result["status"], "ok")

    def test_legend_reference_on_section_is_distinct_from_a_legend_sheet(self):
        self.assertFalse(legend_sheet_title("Условные обозначения см. прил. 10", framed=True))
        self.assertFalse(legend_sheet_title("ГЕОЛОГИЧЕСКИЙ РАЗРЕЗ\nУсловные обозначения\n"
                                            "к геологическим разрезам", framed=True))
        self.assertFalse(legend_sheet_title("Легенда к разрезу", framed=False))
        self.assertTrue(legend_sheet_title("Легенда к разрезу", framed=True))

    def test_unmarked_drawings_have_independent_full_pngs_and_scales(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            im = Image.new("RGB", (1350, 640), "white")
            pen = ImageDraw.Draw(im)
            captions = []
            for x, line, scale in [(35, "11", 1250), (730, "28", 2500)]:
                for j in range(7):
                    pen.line([(u, int(115+35*j+12*math.sin(u/70))) for u in range(x, x+561, 3)],
                             fill="black", width=2)
                for u in range(x+5, x+555, 20):
                    for v in range(135, 310, 25):
                        pen.line((u, v, u+6, v+4), fill="#777", width=2)
                pen.line((x, 420, x+560, 420), fill="#888", width=1)
                # Visible marks at the positions of the title and the scale.
                pen.text((x+173, 62), "Section "+line, fill="#111")
                pen.text((x+12, 462), "1:"+str(scale), fill="#111")
                captions.extend([(x+173, 64, "Поисковая линия "+line), (x+12, 463, f"Масштаб 1:{scale}")])
            im.save(root / "drawing.png")
            with patch("well_processor.pipeline.LocalOCR", return_value=CaptionOCR(captions)):
                result = process_upload(root/"drawing.png", root/"out", include_wells=False)
            sections = result["sections"]
            self.assertEqual([s["line"] for s in sections], ["11", "28"])
            self.assertEqual([s["scale_denominators"]["vertical"] for s in sections], [1250, 2500])
            self.assertTrue(all(s["pixel_scale"]["metres_per_pixel"] == {"horizontal": None, "vertical": None}
                                for s in sections))
            self.assertIsNone(result["scale_denominators"]["horizontal"])
            self.assertEqual(result["wells"], [])
            self.assertFalse((root/"out/wells").exists())
            uncovered = im.copy()
            for section in sections:
                box = section["crop_bbox_px"]
                with Image.open(root/"out"/section["image"]) as export:
                    self.assertEqual(export.mode, "RGB")
                    self.assertEqual(export.size, im.crop(box).size)
                    self.assertIsNone(ImageChops.difference(export, im.crop(box)).getbbox())
                uncovered.paste("white", box)
            self.assertIsNone(ImageChops.difference(uncovered, Image.new("RGB", im.size, "white")).getbbox())
            self.assertLessEqual(sections[0]["crop_bbox_px"][2], sections[1]["crop_bbox_px"][0])
            archive_result(root/"out", root/"sheet.zip")
            links = section_downloads(root/"sheet.zip", sections)
            raw = (root/"sheet.zip").read_bytes()
            with ZipFile(root/"sheet.zip") as z:
                for link in links:
                    self.assertEqual(link["metres_per_pixel"], {"horizontal": None, "vertical": None})
                    self.assertIn("vertical_pixel_scale_unknown", link["pixel_scale_warnings"])
                    start = link["offset"]
                    self.assertEqual(raw[start:start+link["length"]], z.read(link["image"]))
                self.assertEqual(len(json.loads(z.read("manifest.json"))["sections"]), 2)
            im.save(root/"with_density.png", dpi=(254, 254))
            with patch("well_processor.pipeline.LocalOCR", return_value=CaptionOCR(captions)):
                calibrated = process_upload(root/"with_density.png", root/"calibrated", include_wells=False)
            per_section = [s["pixel_scale"]["metres_per_pixel"] for s in calibrated["sections"]]
            for axes, expected in zip(per_section, [.125, .25], strict=True):
                self.assertAlmostEqual(axes["horizontal"], expected)
                self.assertAlmostEqual(axes["vertical"], expected)

    def test_continuation_excludes_an_intervening_section_and_keeps_pixels(self):
        first = Panel((0, 0, 80, 10), box=(3, 4, 90, 70))
        tail = Panel((0, 70, 35, 90), box=(3, 75, 40, 140))
        other = Panel((52, 70, 90, 90), box=(48, 75, 94, 140))
        image = Image.new("RGB", (100, 150), "white")
        image.paste("red", first.box)
        image.paste("blue", tail.box)
        image.paste("green", other.box)
        export, box, origins = _section_image(image, None, [first, tail], [first, tail, other])
        self.assertIsNone(box)
        for part, (x, y) in zip([first, tail], origins):
            a, b, c, d = part.box
            inside = export.crop((x, y, x+c-a, y+d-b))
            self.assertIsNone(ImageChops.difference(inside, image.crop(part.box)).getbbox())
        self.assertNotIn((0, 128, 0), [color for _, color in export.getcolors()])

    def test_repeated_named_line_keeps_separately_captioned_profiles(self):
        a = Panel((20, 10, 160, 40), title="Палеодолина Восточная\nПоисковая линия 5", line_ids=["5"])
        b = Panel((20, 60, 140, 90), title="Палеодолина Западная\nПоисковая линия 5", line_ids=["5"])
        self.assertEqual(collect_sections([a, b], None, ["5"]), [[a], [b]])


if __name__ == "__main__":
    unittest.main()
