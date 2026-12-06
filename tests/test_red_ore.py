from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageDraw

from well_processor.red_ore import AREA, TRACE, add_red_ore, detect_zones


class RedOreTests(unittest.TestCase):
    def test_detects_pink_area_and_preserves_a_separate_trace(self):
        image = Image.new("RGB", (200, 125), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((20, 10, 160, 30), fill=(255, 225, 230), outline=(155, 25, 48))
        draw.rectangle((20, 50, 160, 70), fill=(147, 205, 158), outline=(55, 135, 80))
        draw.ellipse((18, 82, 45, 99), fill=(238, 135, 58))
        draw.line((85, 93, 85, 111), fill=(155, 25, 48))
        zones, _ = detect_zones(image)
        self.assertEqual(zones.shape, (125, 200))
        self.assertTrue((zones[10:31, 85] == AREA).all())
        self.assertFalse(zones[50:71].any())
        self.assertFalse(zones[82:100, 18:46].any())
        self.assertEqual(zones[99, 85], TRACE)

    def test_request_exports_native_parts_and_respects_the_toe(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = Image.new("RGB", (355, 160), "white")
            draw = ImageDraw.Draw(image)
            draw.rectangle((30, 35, 122, 49), fill=(255, 225, 230), outline=(155, 25, 48))
            draw.rectangle((30, 60, 122, 82), fill=(255, 225, 230), outline=(155, 25, 48))
            draw.rectangle((210, 60, 300, 82), fill=(147, 205, 158), outline=(55, 135, 80))
            image.save(root / "section.png")
            parts = [
                {"id": "section-01:p1", "source_bbox_px": [100, 200, 260, 340], "image_origin_px": [5, 10]},
                {"id": "section-01:p2", "source_bbox_px": [700, 800, 860, 940], "image_origin_px": [180, 10]},
            ]
            axis = {"x": 60, "top": 5, "bottom": 139, "points": [[60, 5], [60, 139]],
                    "supported_windows_y_part_px": [[5, 140]]}
            traces = [{"parts": [{"part": 1, "wells": [{"well_index": 1, "axis_in_part_px": axis}]},
                                 {"part": 2, "wells": []}]}]
            reviewed = [{"from_m": 1, "to_m": 2, "grade_pct": .03}]
            well = {"id": "section-01:p1:w001", "toe": {"source_px": [160, 265]},
                    "collar": {"source_px": [160, 205]}, "vertical_metres_per_pixel": .1, "ore": reviewed}
            request = {"parts": parts, "wells": [well]}
            add_red_ore(root, root, [{"id": "section-01", "image": "section.png"}], traces, request)
            first, second = well["red_ore_intervals"]
            self.assertEqual((first["section_top_px"], first["section_bottom_px"]), ([65, 35], [65, 50]))
            self.assertEqual((second["source_top_px"], second["source_bottom_px"]), ([160, 250], [160, 265]))
            self.assertEqual(second["vertical_thickness_px"], 15)
            self.assertEqual((second["from_m"], second["to_m"]), (4.5, 6.0))
            self.assertTrue(second["axis_supported"])
            self.assertEqual(well["ore"], reviewed)
            self.assertEqual(request["red_ore_legend"]["cutoff_percent"], .01)
            self.assertIsNone(parts[1]["red_ore"]["mask"])
            with Image.open(root / parts[0]["red_ore"]["mask"]) as mask:
                self.assertEqual(mask.size, (160, 140))
                self.assertTrue(mask.getpixel((60, 51)))
                self.assertFalse(mask.getpixel((60, 45)))

    def test_long_dark_shaft_keeps_one_band_when_local_axis_drifts(self):
        from well_processor.red_ore import _well_intervals
        import numpy as np

        image = Image.new("RGB", (230, 550), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((83, 295, 148, 370), fill=(255, 225, 230), outline=(155, 25, 48))
        draw.line((100, 25, 100, 529), fill=(0, 0, 0), width=2)
        zones, red = detect_zones(image)
        part = {"source_bbox_px": [0, 0, 230, 550], "image_origin_px": [0, 0]}
        well = {"toe": None, "collar": {"source_px": [100, 25]}, "vertical_metres_per_pixel": None}
        axis = {"top": 25, "bottom": 549,
                "points": [[100, 25], [100, 303], [60, 320], [60, 349], [100, 367], [100, 549]]}
        intervals, _ = _well_intervals(zones, red, np.asarray(image).max(axis=2), part, well, axis)
        self.assertEqual(len(intervals), 1)
        self.assertEqual(intervals[0]["source_top_px"][1], 295)
        self.assertEqual(intervals[0]["source_bottom_px"][1], 371)
        self.assertEqual(intervals[0]["axis_method"], "near_vertical_dark_stroke_fit")


if __name__ == "__main__":
    unittest.main()
