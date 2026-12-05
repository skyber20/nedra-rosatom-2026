import unittest

from geovlm.extraction.measurements import _calibrate
from geovlm.extraction.schema import Mark, Text


class DepthCalibrationTests(unittest.TestCase):
    def test_slide_formula_uses_the_collar_as_origin(self):
        collar = Mark(point=[100, 270], label=Text(raw="1221,10", box=[80, 230, 120, 250]))
        bottom = Mark(point=[100, 1029], label=Text(raw="60.0", box=[80, 1030, 120, 1050]))
        axis = _calibrate(collar, bottom, [], (300, 1200), "/well")
        self.assertAlmostEqual(axis.elevation([100, 621]), 1221.10 - 60 * 351 / 759)
        self.assertAlmostEqual(axis.depth([100, 1029]), 60.0)

    def test_depth_remains_measurable_when_absolute_datum_is_missing(self):
        collar = Mark(point=[5, 10], label=None)
        bottom = Mark(point=[5, 110], label=Text(raw="20", box=[3, 112, 7, 117]))
        axis = _calibrate(collar, bottom, [], (20, 120), "/well")
        self.assertEqual(axis.depth([5, 60]), 10)
        self.assertIsNone(axis.elevation([5, 60]))
        self.assertIsNone(axis.depth([25, 60]))
