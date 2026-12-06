from copy import deepcopy
import unittest

import numpy as np
from PIL import Image, ImageDraw

from well_processor.legend_reference import DEFAULT_CATALOG
from well_processor.printed_symbols import interval_marks, set_printed_symbols, verify_labels


class PrintedSymbolsTest(unittest.TestCase):
    def setUp(self):
        self.part = {"source_bbox_px": [400, 500, 1120, 680], "image_origin_px": [0, 0],
                     "sampling_axes": [("w", {"x": 360})]}
        self.well = {"id": "w"}
        self.tracks = [np.column_stack((np.arange(720), np.full(720, y))) for y in (16, 160)]
        self.interval = {"id": "w:i01", "top": {"source_px": [760, 516], "track": 0, "status": "refined"},
                         "bottom": {"source_px": [760, 660], "track": 1, "status": "refined"}}
        self.sand = dict(self.interval, id="w:i02")

    def corners(self, porous=True):
        with Image.open(DEFAULT_CATALOG.with_suffix(".png")) as atlas:
            dx = 272 if porous else 0
            glyph = atlas.crop((dx+19, 34, dx+67, 87)).convert("RGB")
        image = Image.new("RGB", (720, 180), "white")
        for x in (74, 190, 438, 568):
            image.paste(glyph, (x, 65))
        return image

    def dots(self, pitch):
        image = Image.new("RGB", (720, 180), "white")
        pen = ImageDraw.Draw(image)
        for k, y in enumerate(range(28, 155, pitch//2)):
            for x in range(8+(k%2)*pitch//2, 714, pitch):
                pen.ellipse((x-2, y-2, x+3, y+3), fill="black")
        pen.line((0, 99, 719, 99), fill="#008fc5", width=4)
        return image

    def marks(self, image):
        return interval_marks(image, self.part, self.well, self.interval, self.tracks)

    def test_pores_and_pitch_are_measured_against_first_legend(self):
        set_printed_symbols([(self.interval, self.marks(self.corners())),
                             (self.sand, self.marks(self.dots(59)))])
        self.assertEqual(self.interval["printed_symbol"], {"code": "P1_02", "count": 4, "flanks": 2})
        self.assertEqual(self.sand["printed_symbol"]["code"], "P1_10")
        self.assertEqual(self.sand["printed_symbol"]["pitch_px"], [59, 59])
        rows = [{"interval_id": "w:i01", "code": "P1_01", "evidence": "angle"},
                {"interval_id": "w:i02", "code": "P1_09", "evidence": "dots"}]
        verify_labels([{"intervals": [self.interval, self.sand]}], rows)
        self.assertEqual([r["code"] for r in rows], ["P1_02", "P1_10"])
        self.assertEqual([r["vlm_original_code"] for r in rows], ["P1_01", "P1_09"])

    def test_unknown_scale_competing_grain_sizes_and_missing_trace(self):
        set_printed_symbols([(self.sand, self.marks(self.dots(59)))])
        self.assertNotIn("printed_symbol", self.sand)
        set_printed_symbols([(self.interval, self.marks(self.corners(False))), (self.sand, self.marks(self.dots(30)))])
        self.assertEqual(self.interval["printed_symbol"]["code"], "P1_01")
        self.assertNotIn("printed_symbol", self.sand)
        self.interval["top"] = {"source_px": [760, 516], "status": "collar"}
        self.assertIsNone(self.marks(self.corners()))

    def test_protects_geometry_provider_fallbacks_and_other_stippled_symbols(self):
        self.sand["printed_symbol"] = {"code": "P1_10", "flanks": 2, "count": 15,
                                       "pitch_px": [59, 59], "reference_pitch_px": 59}
        rows = [{"interval_id": self.sand["id"], "evidence": "original", "code": code, **flags}
                for code, flags in [(None, {}), ("P1_13", {}), ("P1_09", {"mixed_lithology": True}),
                                    ("P1_09", {"geometry_review": True}), ("P1_09", {"provider_error": "timeout"})]]
        original = deepcopy(rows)
        verify_labels([{"intervals": [self.sand]}], rows)
        self.assertEqual(rows, original)
