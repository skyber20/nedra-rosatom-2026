import unittest
from importlib.util import find_spec

from PIL import Image, ImageDraw


def section(with_cap=True):
    image = Image.new("RGB", (320, 400), "white")
    pen = ImageDraw.Draw(image)
    pen.polygon([(125, 24), (118, 38), (132, 38)], fill="white", outline="black", width=2)
    pen.line(((125, 38), (144, 230)), fill="black", width=3)
    pen.line(((0, 122), (319, 122)), fill="gray", width=2)
    if with_cap:
        pen.line(((136, 230), (152, 230)), fill="black", width=2)
    return image


@unittest.skipUnless(find_spec("cv2") and find_spec("numpy"), "requires the local extra")
class AutomaticAxisTests(unittest.TestCase):
    def test_tilted_shaft_ends_at_cap_and_crossing_does_not_replace_missing_cap(self):
        import numpy as np
        from geovlm.local.shaft import collar_point, find_heads, find_toe

        for with_cap in (True, False):
            with self.subTest(with_cap=with_cap):
                gray = np.asarray(section(with_cap).convert("L"))
                head, = find_heads(gray)
                self.assertEqual(collar_point(gray, head)[1], 38)
                toe = find_toe(gray, head)
                if with_cap:
                    self.assertAlmostEqual(toe[0], 144, delta=1)
                    self.assertAlmostEqual(toe[1], 230, delta=1)
                else:
                    self.assertIsNone(toe)

    def test_missing_depth_preserves_geometry_and_leaves_metres_unknown(self):
        from geovlm.local.auto_axes import extract_axes
        from geovlm.local.ocr import Word

        def read(image):
            if image.height >= 55:
                return []
            mid = image.width / 2
            return [Word("0424", (mid-12, 2, mid+12, 14)), Word("105.50", (mid-14, 24, mid+14, 38))]

        well, = extract_axes(section(), reader=read)["wells"]
        self.assertEqual((well["number"], well["collar_m"]), ("0424", 105.5))
        self.assertEqual(well["toe"][1], 230)
        self.assertEqual(well["status"], "depth_unreadable")
        for key in ("depth_m", "metres_per_pixel", "contacts"):
            self.assertIsNone(well[key])

    def test_spurious_leading_digit_requires_corroboration_on_character_row(self):
        from geovlm.local.labels import depth_label
        from geovlm.local.ocr import Word

        image = Image.new("RGB", (300, 140), "white")
        pen = ImageDraw.Draw(image)
        for x in (123, 136, 149, 169):
            pen.rectangle((x, 65, x+8, 84), outline="black", width=3)
        pen.rectangle((162, 82, 164, 84), fill="black")

        for other_reading, expected in (("102,3", 102.3), ("802,9", None)):
            with self.subTest(other_reading=other_reading):
                def read(crop):
                    if crop.mode == "RGB":
                        value = "1102.3"
                    else:
                        value = "102.3" if crop.width < 200 else other_reading
                    x, y = crop.width/2, crop.height/2
                    return [Word(value, (x-12, y-8, x+12, y+8))]

                depth, issue, _ = depth_label(image, (150, 42), 22, read)
                self.assertEqual(depth.value if depth else None, expected)
                self.assertEqual(issue, "depth_unconfirmed" if expected is None else None)

    def test_contact_evaluation_compares_heights_in_each_axis_calibration(self):
        from geovlm.local.raster import Axis
        from geovlm.local.shaft_evaluation import _contacts

        reference = Axis((20, 0), (20, 100), 100.0, 50.0)
        wrong_scale = [{"y": 20, "elevation_m": 94.0}]
        score = _contacts([90.0], wrong_scale, reference, 0.5)
        self.assertEqual(score["pairs"], [])
        self.assertEqual(score["missed_y"], [20])
        self.assertEqual(score["extra_y"], [20])

    def test_only_a_label_at_the_same_position_is_flagged_as_reused(self):
        from geovlm.local.auto_axes import shared_headers

        wells = [{"number": "017", "evidence": {"number": {"box": box}}} for box in
                 [(12, 14, 54, 30), (13, 14, 53, 31), (12, 124, 54, 140)]]
        self.assertEqual(shared_headers(wells), [[0, 1]])
