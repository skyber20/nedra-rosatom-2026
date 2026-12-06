"""Contacts must not move when drawing-only distractions are added."""
import copy
import unittest

import numpy as np
from PIL import Image

from experiments.well_contacts.field_noise import decorate
from experiments.well_contacts.generate import geometry_for, render
from experiments.well_contacts.geometry import intersections


def toy_bank():
    glyph = Image.new("L", (3, 3), 0)
    glyph.putpixel((1, 1), 255)
    return [({"id": "dot", "sha256": "test", "spacing_px": [26, 26]}, glyph)]


class FieldNoiseTests(unittest.TestCase):
    def test_paired_decorations_change_pixels_but_not_contacts_masks_or_validity(self):
        geometry = geometry_for(701, "thin_lens", width=256, height=256, profile="field-v2")
        unchanged = copy.deepcopy(geometry)
        a, ma, va, ia = render(geometry, 81, toy_bank(), ss=2, profile="field-v2", nuisance="quiet")
        b, mb, vb, ib = render(geometry, 81, toy_bank(), ss=2, profile="field-v2", nuisance="cluttered")
        self.assertEqual(geometry, unchanged)
        np.testing.assert_array_equal(ma, mb)
        np.testing.assert_array_equal(va, vb)
        self.assertGreater(np.count_nonzero(np.asarray(a) != np.asarray(b)), 100)
        for key in ("regions", "boundary_widths_px", "blur_sigma_px", "jpeg_quality"):
            self.assertEqual(ia[key], ib[key])
        for well in geometry["wells"]:
            self.assertEqual(intersections(geometry["contacts"], well), intersections(unchanged["contacts"], well))

    def test_dense_curves_and_datums_do_not_turn_negative_scene_into_truth(self):
        geometry = geometry_for(702, "negative", width=256, height=256, profile="field-v2")
        _, mask, _, info = render(geometry, 82, toy_bank(), ss=2, profile="field-v2")
        self.assertEqual(int(np.asarray(mask).sum()), 0)
        self.assertTrue(info["decorations"]["datums"])
        self.assertEqual(len(info["decorations"]["logs"]), 3)
        for well in geometry["wells"]:
            self.assertEqual(intersections(geometry["contacts"], well)[0], [])

    def test_thin_lens_keeps_two_separate_vector_crossings(self):
        geometry = geometry_for(703, "thin_lens", profile="field-v2")
        lens = next(c for c in geometry["contacts"] if c["closed"])
        x = np.mean([min(p[0] for p in lens["points"]), max(p[0] for p in lens["points"])])
        points, ambiguous = intersections([lens], {"x": x, "top": 0., "bottom": 768.})
        self.assertEqual(len(points), 2)
        self.assertFalse(ambiguous)
        gap = points[1]["point_px"][1]-points[0]["point_px"][1]
        self.assertAlmostEqual(gap, geometry["lens"]["maximum_gap_px"], places=6)

    def test_datums_vary_and_are_not_fixed_old_image_rows(self):
        g = geometry_for(704, "negative", profile="field-v2")
        a = decorate(Image.new("RGB", (768, 768), "white"), g, 100, ss=1, enabled=False)
        b = decorate(Image.new("RGB", (768, 768), "white"), g, 101, ss=1, enabled=False)
        self.assertNotEqual(a["datums"], b["datums"])
        self.assertTrue(all(not d["is_contact"] for d in a["datums"]+a["logs"]+a["water_levels"]))


if __name__ == "__main__":
    unittest.main()
