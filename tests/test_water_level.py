import unittest

from PIL import Image, ImageDraw

from well_processor.develop import _well_geometry


class WaterLevelTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (195, 175), "white")
        self.addCleanup(self.image.close)
        self.draw = ImageDraw.Draw(self.image)
        self.part = {"id": "s1:p2", "source_bbox_px": [410, 600, 560, 750], "image_origin_px": [25, 16]}
        self.well = {"id": "7", "mouth_px": [470, 621], "printed_collar_elevation_m": 120.0, "collar_check": None}
        self.trace = {"well_index": 1, "axis_in_part_px": {"points": [[60, 21], [60, 149]]},
                      "candidates": [], "review": []}
        self.scale = {"horizontal": .4, "vertical": .2, "vertical_source": "part_elevation_lines",
                      "elevation_marks": []}

    def geometry(self, evidence=None):
        return _well_geometry(self.well, self.trace, self.part, self.scale, evidence or {}, image=self.image)

    def line(self, y):
        self.draw.line((55, y, 150, y), fill="#2899c8")

    def test_unlabelled_line_at_black_shaft_is_saved_in_pixels_and_metres(self):
        self.line(97)
        self.draw.line((84, 37, 84, 140), fill="black", width=3)
        result = self.geometry()
        self.assertEqual(result["water_point"]["source_px"], [470, 681])
        self.assertEqual(result["water_depth_m"], 12.0)
        self.assertEqual(result["water_m"], 108.0)
        self.assertEqual(result["water_source"], "blue_line_intersection")

    def test_no_vertical_scale_keeps_pixels_and_conflicting_references_leave_metres_empty(self):
        self.line(97)
        self.scale.update(vertical=None, vertical_source="conflicting_vertical_references")
        result = self.geometry()
        self.assertEqual(result["water_point"]["source_px"], [470, 681])
        self.assertIsNone(result["water_depth_m"])
        self.assertIsNone(result["water_m"])

    def test_water_depth_is_available_without_an_absolute_collar_elevation(self):
        self.line(97)
        self.well["printed_collar_elevation_m"] = None
        result = self.geometry()
        self.assertEqual(result["water_depth_m"], 12.0)
        self.assertIsNone(result["water_m"])

    def test_nominal_scale_is_checked_against_the_collar_and_elevation_line(self):
        self.line(97)
        mark = {"elevation_m": 108.0, "y_px": 721}
        self.scale.update(vertical_source="pdf_size_and_printed_scale", elevation_marks=[mark])
        result = self.geometry()
        self.assertEqual(result["water_point"]["source_px"], [470, 681])
        self.assertEqual(result["water_point"]["calibration_warning"], "inconsistent_collar_elevation")
        self.assertIsNone(result["water_depth_m"])
        self.assertIsNone(result["water_m"])

        mark["elevation_m"] = 100.0
        result = self.geometry()
        self.assertEqual(result["water_depth_m"], 12.0)
        self.assertNotIn("calibration_warning", result["water_point"])

    def test_keeps_a_reviewed_depth_at_the_collar(self):
        self.line(97)
        result = self.geometry({"number": "7", "collar_px": [470, 621], "water_depth_m": 0.0})
        self.assertEqual(result["water_depth_m"], 0.0)
        self.assertEqual(result["water_m"], 120.0)

    def test_multiple_rules_are_saved_for_review(self):
        self.line(80)
        self.line(97)
        result = self.geometry()
        self.assertEqual(result["water_line_candidates_px"], [[470, 664], [470, 681]])
        self.assertIsNone(result["water_point"])
        self.assertIsNone(result["water_depth_m"])

    def test_ignores_green_ink_blue_arrowhead_and_lines_outside_the_well(self):
        self.line(25)
        self.line(135)
        self.draw.line((55, 55, 140, 55), fill="#269242")
        self.draw.point((85, 63), fill="#2899c8")
        self.draw.polygon([(76, 80), (100, 80), (88, 106)], fill="#2899c8")
        result = self.geometry({"number": "7", "collar_px": [470, 621], "toe_px": [470, 706]})
        self.assertIsNone(result["water_point"])
        self.assertEqual(result["water_line_candidates_px"], [])


if __name__ == "__main__":
    unittest.main()
