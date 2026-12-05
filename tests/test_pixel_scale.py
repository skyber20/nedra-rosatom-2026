import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw
from pypdf import PdfWriter
from pypdf.generic import FloatObject, NameObject

from well_processor.calibration import collar_elevation_check, part_vertical_reference, section_pixel_scale, stamp_ruler
from well_processor.layout import Drawing, Head
from well_processor.recognition import Word
from well_processor.sections import Panel, panel_footer
from well_processor.source import load_source


class RegionOCR:
    def __init__(self, words):
        self.words = words

    def read(self, image, box, *, exclude=(), **options):
        def contains(bounds, word):
            x, y = word.cx, (word.box[1]+word.box[3])/2
            a, b, c, d = bounds
            return a <= x < c and b <= y < d
        words = [w for w in self.words if contains(box, w) and not any(contains(e, w) for e in exclude)]
        return " ".join(w.text for w in words), words


class PixelScaleTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (800, 410), "white")
        self.box = (0, 0, *self.image.size)
        self.panel = Panel(self.box, box=self.box)
        self.scales = {"horizontal": 2000, "vertical": 1000}
        self.source = {"method": "native_image", "evidence": {"sheet_scales": self.scales.copy()}}

    def calibrate(self, words=(), panels=None):
        return section_pixel_scale(self.image, self.source, panels or [self.panel], self.scales,
                                   {"horizontal": "section", "vertical": "section"}, RegionOCR(words), sole_section=True)

    def horizons(self, values):
        draw, words = ImageDraw.Draw(self.image), []
        for i, (elevation, y) in enumerate(values):
            draw.line((10, y, 170, y), fill="black")
            words.extend([Word("Гор.", (15, y-18, 49, y-3), 95, (i,)),
                          Word(str(elevation)+"м", (52, y-18, 116, y-3), 95, (i,))])
        return words

    def collars(self, locations):
        return [Head(x=220 + i*50, y=y, size=12, similarity=.95,
                     label=(str(i), Word(str(i), (0, 0, 10, 10), 95),
                            Word(f"{z:.2f}", (0, 12, 10, 22), 90)))
                for i, (y, z) in enumerate(locations)]

    def test_one_horizon_requires_consensus_from_different_wellheads(self):
        words = self.horizons([(1000, 350)])
        self.panel.heads = self.collars([(90, 1065), (110, 1060), (150, 1050), (130, 1550)])
        cal = self.calibrate(words)
        self.assertEqual(cal["sources"]["vertical"], "part_horizon_and_collars")
        self.assertEqual(cal["elevation_marks_in_source"][0]["collar_scale"],
                         {"metres_per_pixel": .25, "well_ids": ["0", "1", "2"]})
        self.assertEqual(collar_elevation_check(cal, 1, 150, 1050)["minus_printed_m"], 0)
        self.panel.heads[2].similarity = None
        self.assertIsNone(self.calibrate(words)["metres_per_pixel"]["vertical"])
        self.panel.heads = self.collars([(92, 1064.5), (93, 1064.25), (94, 1064)])
        self.assertIsNone(self.calibrate(words)["metres_per_pixel"]["vertical"])

    def test_scales_from_one_horizon_stay_inside_their_part(self):
        words = self.horizons([(1000, 190), (900, 395)])
        upper = Panel((0, 0, 800, 200), box=(0, 0, 800, 200),
                      heads=self.collars([(10, 1045), (38, 1038), (62, 1032)]))
        lower = Panel((0, 201, 800, 410), box=(0, 201, 800, 410),
                      heads=self.collars([(215, 990), (245, 975), (285, 955)]))
        cal = self.calibrate(words, [upper, lower])
        self.assertIsNone(cal["metres_per_pixel"]["vertical"])
        self.assertEqual(part_vertical_reference(cal, 1, True), (.25, "part_horizon_and_collars"))
        self.assertEqual(part_vertical_reference(cal, 2, True), (.5, "part_horizon_and_collars"))
        lower.heads = lower.heads[:1]
        cal = self.calibrate(words, [upper, lower])
        self.assertEqual(part_vertical_reference(cal, 2, True), (None, None))
        self.assertIsNone(collar_elevation_check(cal, 2, 215, 990, multipart=True))

    def test_depth_uses_distances_between_printed_lines_on_one_part(self):
        words = self.horizons([(1100, 90), (1000, 290)])
        cal = self.calibrate(words)
        self.assertEqual(cal["metres_per_pixel"], {"horizontal": None, "vertical": .5})
        self.assertEqual(cal["sources"]["vertical"], "elevation_marks")
        marks = cal["elevation_marks_in_source"][0]["marks"]
        self.assertEqual([m["y_px"] for m in marks], [90, 290])
        check = collar_elevation_check(cal, 1, 50, 1123)
        self.assertEqual(check["at_detected_mouth_m"], 1120)
        self.assertEqual(check["minus_printed_m"], -3)
        self.assertIsNone(collar_elevation_check(cal, 2, 50, 1123))
        parts = [(0, 0, 800, 190), (0, 190, 800, 410)]
        wrapped = self.calibrate(words, [Panel(box, box=box) for box in parts])
        self.assertIsNone(wrapped["metres_per_pixel"]["vertical"])

    def test_conflicting_elevations_are_flagged_even_when_density_is_available(self):
        self.source["pixel_pitch_mm"] = {"horizontal": .12, "vertical": .1}
        cal = self.calibrate(self.horizons([(1100, 90), (1200, 290)]))
        self.assertIsNone(cal["metres_per_pixel"]["vertical"])
        self.assertEqual(cal["nominal_metres_per_pixel"]["vertical"], .1)
        self.assertIn("inconsistent_elevation_marks", cal["warnings"])
        self.assertEqual(cal["metres_per_pixel"]["horizontal"], .24)

    def test_linear_ruler_requires_metric_labels_ticks_and_a_baseline(self):
        words = [Word(label, (x-8, 300, x+8, 316), 97, (1,)) for label, x in
                 zip(["0", "10", "20", "30м"], [60, 140, 220, 300])]
        ocr = RegionOCR(words)
        draw = ImageDraw.Draw(self.image)
        for word in words:
            draw.line((word.cx, 323, word.cx, 342), fill="black")
        self.assertIsNone(stamp_ruler(self.image, self.box, ocr))
        draw.line((60, 342, 300, 342), fill="black")
        bar = stamp_ruler(self.image, self.box, ocr)
        self.assertEqual(bar["metres_per_pixel"], .125)
        self.source["evidence"]["scale_bar"] = bar
        self.source["evidence"]["sheet_scales"]["horizontal"] = 1000
        self.assertIsNone(self.calibrate()["metres_per_pixel"]["horizontal"])
        panel_footer(self.image, Drawing(self.image), self.panel, ocr)
        local = self.calibrate()
        self.assertEqual(local["metres_per_pixel"]["horizontal"], .125)
        self.assertEqual(local["scale_bar"]["location"], "section")
        self.assertIsNone(local["metres_per_pixel"]["vertical"])

    def test_raster_density_requires_units_and_follows_image_orientation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            context = root/"context"
            context.mkdir()
            self.image.save(root/"bare.png")
            self.assertIsNone(load_source(root/"bare.png", 1, context).info.get("pixel_pitch_mm"))
            self.image.save(root/"known.png", dpi=(300, 150))
            pitch = load_source(root/"known.png", 1, context).info["pixel_pitch_mm"]
            # A PNG pHYs record stores an integer number of pixels per metre.
            self.assertAlmostEqual(pitch["horizontal"], 1000/round(300/.0254))
            self.assertAlmostEqual(pitch["vertical"], 1000/round(150/.0254))
            exif = Image.Exif()
            exif[274] = 6
            self.image.save(root/"turned.jpg", dpi=(300, 150), exif=exif)
            turned = load_source(root/"turned.jpg", 1, context)
            self.assertEqual(turned.image.size, self.image.size[::-1])
            self.assertAlmostEqual(turned.info["pixel_pitch_mm"]["horizontal"], 25.4/150)
            self.assertAlmostEqual(turned.info["pixel_pitch_mm"]["vertical"], 25.4/300)

    def test_rendered_pdf_user_units_calibrate_actual_pixel_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            writer = PdfWriter()
            page = writer.add_blank_page(width=200, height=104)
            page[NameObject("/UserUnit")] = FloatObject(2)
            writer.write(root/"drawing.pdf")
            context = root/"context"
            context.mkdir()
            sheet = load_source(root/"drawing.pdf", 1, context)
            self.assertEqual(sheet.info["method"], "rendered_pdf_page")
            pitch = sheet.info["pixel_pitch_mm"]
            self.assertAlmostEqual(pitch["horizontal"]*sheet.image.width, 200*2*25.4/72)
            self.assertAlmostEqual(pitch["vertical"]*sheet.image.height, 104*2*25.4/72)
