import unittest

import numpy as np
from PIL import Image, ImageDraw

from well_processor.collar_surface import repeated_surface_track


class CollarSurfaceTests(unittest.TestCase):
    def setUp(self):
        self.part = {"source_bbox_px": [500, 300, 700, 420], "image_origin_px": [0, 40]}
        self.head = {"mouth_px": [600, 340], "triangle_similarity": .96}
        self.trace = {"candidates": [{"point_in_source_px": [600, 342], "track": 0}]}
        self.image = Image.new("RGB", (200, 160), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.draw.line((10, 82, 190, 82), fill="black", width=2)
        self.tracks = [np.array([[x, 42] for x in range(10, 191)])]

    def crossing(self):
        return repeated_surface_track(self.image, self.part, self.head, self.trace, self.tracks)

    def test_single_ground_stroke_and_trace_in_stacked_part_coordinates(self):
        self.assertEqual(self.crossing(), 0)
        self.tracks[0] = self.tracks[0][:80]  # The trace stops before the dark shaft.
        self.assertEqual(self.crossing(), 0)
        self.tracks[0] = self.tracks[0][:10]
        self.assertIsNone(self.crossing())

    def test_keep_contact_when_a_second_stroke_opens_only_on_one_side(self):
        self.draw.line((100, 79, 181, 74), fill="black")
        self.assertIsNone(self.crossing())

    def test_unverified_head_or_missing_track_cannot_remove_a_contact(self):
        self.head["triangle_similarity"] = None
        self.assertIsNone(self.crossing())
        self.head["triangle_similarity"] = .96
        self.tracks = None
        self.assertIsNone(self.crossing())
