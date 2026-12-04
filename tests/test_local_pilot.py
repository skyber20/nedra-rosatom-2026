import unittest
from importlib.util import find_spec
from types import SimpleNamespace

from geovlm.local.scoring import contact_scores, rock_scores


class LocalScoringTests(unittest.TestCase):
    def test_inclusions_abstentions_and_unknown_labels(self):
        truth = {"base": "silt", "details": ["plant"], "compound": True}
        base_only = {"base": "silt", "details": []}
        extra_detail = {"base": "silt", "details": ["plant", "ash"]}
        rows = [
            {"expected": truth, "candidates": [base_only, truth]},
            {"expected": truth, "candidates": [extra_detail]},
            {"expected": truth, "candidates": []},
            {"expected": {"base": "sand", "details": None}, "candidates": []},
            {"expected": {"base": None, "details": None}, "candidates": []},
        ]
        result = rock_scores(rows)
        self.assertEqual(result["all"]["base_top1"], {"correct": 2, "total": 4})
        self.assertEqual(result["compound"]["full_top1"], {"correct": 0, "total": 3})
        self.assertEqual(result["all"]["full_top2"], {"correct": 1, "total": 3})

    def test_adjacent_contacts_only_get_one_match_per_detection(self):
        detected = [{"y": 123}, {"y": 150}]
        score = contact_scores([122, 127], detected, SimpleNamespace(metres_per_pixel=0.1), 4, 127)
        self.assertEqual(len(score["pairs"]), 1)
        self.assertEqual(score["pairs"][0]["error_m"], 0.1)
        self.assertEqual(score["missed_y"], [127])
        self.assertEqual(score["extra_y"], [])
        self.assertEqual(score["outside_labeled_depth_y"], [150])


@unittest.skipUnless(find_spec("cv2") and find_spec("numpy"), "requires the local extra")
class LocalGeometryTests(unittest.TestCase):
    def test_detector_only_needs_axes_and_handles_a_tilted_contact(self):
        from PIL import Image, ImageDraw
        from geovlm.local.boundaries import detect_contacts
        from geovlm.local.raster import Axis

        axis = Axis((146, 10), (154, 190), 102.0, 90.0)
        image = Image.new("RGB", (300, 201), "white")
        pen = ImageDraw.Draw(image)
        pen.line((0, 67, 299, 97), fill="#555555", width=2)
        pen.line((0, 135, 299, 135), fill="blue", width=2)
        pen.line((axis.collar, axis.toe), fill="black", width=2)
        contacts = detect_contacts(image, axis)
        self.assertEqual(len(contacts), 1)
        self.assertAlmostEqual(contacts[0]["y"], 82, delta=2)
        self.assertAlmostEqual(axis.y_at(contacts[0]["elevation_m"]), contacts[0]["y"])
