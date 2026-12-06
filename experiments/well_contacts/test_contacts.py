import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from experiments.well_contacts.extract import candidates
from experiments.well_contacts.geometry import intersections, strip_annotation
from experiments.well_contacts.metrics import match_points, score_cases
from experiments.well_contacts.models import predict
from experiments.well_contacts.train import axis_loss, native_contact_logits


class GeometryTests(unittest.TestCase):
    def test_vertex_is_one_crossing_but_close_boundaries_stay_distinct(self):
        paths = [{"id": "a", "points": [[0, 10], [5, 10.25], [10, 11]]},
                 {"id": "b", "points": [[0, 12], [10, 12]]}]
        points, ambiguous = intersections(paths, {"x": 5, "top": 0, "bottom": 20})
        self.assertEqual(len(points), 2)
        self.assertEqual([p["point_px"][1] for p in points], [10.25, 12.])
        self.assertEqual(ambiguous, [])

    def test_lens_has_two_crossings(self):
        points, _ = intersections([{"id": "lens", "closed": True,
                                    "points": [[0, 10], [10, 5], [20, 10], [10, 15]]}],
                                  {"x": 10, "top": 0, "bottom": 20})
        self.assertEqual([p["point_px"][1] for p in points], [5, 15])

    def test_collinear_is_explicitly_ambiguous(self):
        _, ambiguous = intersections([{"id": "v", "points": [[5, 2], [5, 9]]}],
                                     {"x": 5, "top": 0, "bottom": 20})
        self.assertTrue(ambiguous)

    def test_crop_coordinates_round_trip(self):
        geo = {"contacts": [{"id": "a", "points": [[0, 25.4], [100, 25.4]]}],
               "wells": [{"x": 43.25, "top": 11., "bottom": 49.}]}
        annotation = strip_annotation(geo, 0, [20, 10, 80, 50])
        point = annotation["intersections"][0]
        np.testing.assert_allclose(np.array(point["point_px"])+annotation["image_origin_px"], point["source_point_px"])
        self.assertAlmostEqual(annotation["shaft"]["x"], 23.25)
        self.assertAlmostEqual(annotation["intervals"][0]["thickness_px"], 14.4)


class MetricTests(unittest.TestCase):
    def test_maximum_cardinality_not_greedy(self):
        self.assertEqual(len(match_points([0, 2], [1, 3], 1)), 2)

    def test_misses_false_points_and_duplicates_not_hidden(self):
        metrics = score_cases([{"truth_y": [10, 12, 30], "predicted_y": [10, 10.1, 12, 80]},
                               {"truth_y": [], "predicted_y": [20]}])
        m = metrics["tolerances_px"]["1"]
        self.assertEqual((m["matched"], m["missed"], m["false_predictions"], m["duplicates_near_truth"]), (2, 1, 3, 1))
        self.assertAlmostEqual(m["recall_all_truth"], 2/3)
        self.assertEqual(m["thin_layers_both_contacts_found"], 1)
        self.assertEqual(metrics["false_predictions_on_negative_wells"], 1)

    def test_one_prediction_cannot_find_both_thin_layer_contacts(self):
        m = score_cases([{"truth_y": [10, 12], "predicted_y": [11]}])["tolerances_px"]["5"]
        self.assertEqual(m["thin_layer_recall"], 0.)
        self.assertEqual(m["matched"], 1)

    def test_empty_predictions_and_invalid_numbers(self):
        self.assertEqual(match_points([2], [], 1), [])
        with self.assertRaises(ValueError):
            match_points([np.nan], [1], 1)


class PixelPipelineTests(unittest.TestCase):
    def test_drifting_shaft_is_sampled_in_its_own_coordinates(self):
        p = np.zeros((80, 64), dtype=np.float32)
        p[40, 30] = 1
        found = candidates(p, {"points": [[10, 0], [49.5, 79]], "top": 5., "bottom": 75.}, .2)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0]["y_px"], 40.)

    def test_common_loss_maps_two_yolo_classes_to_same_contact_logit(self):
        u = torch.randn(2, 1, 8, 8, requires_grad=True)
        offset = torch.randn_like(u)
        y = torch.cat([offset, u+offset], dim=1)
        a = native_contact_logits(u, "unet", (32, 32))
        b = native_contact_logits((y, y), "yolo", (32, 32))
        torch.testing.assert_close(a, b)
        loss = axis_loss(a, torch.tensor([12.25, 17.]), torch.zeros((2, 32)), torch.ones((2, 32)))
        loss.backward()
        self.assertTrue(torch.isfinite(u.grad).all())
        self.assertEqual(float(axis_loss(a.detach(), torch.tensor([12., 17.]), torch.zeros((2, 32)), torch.zeros((2, 32)))), 0.)

    def test_two_pixel_peaks_survive(self):
        p = np.zeros((80, 32), dtype=np.float32)
        p[30] = 1
        p[32] = 1
        found = candidates(p, {"x": 16., "top": 5., "bottom": 70.}, .2)
        self.assertEqual(len(found), 2)
        np.testing.assert_allclose([q["y_px"] for q in found], [30, 32], atol=.1)

    def test_common_padding_preserves_native_shape_and_normalization(self):
        class FakeUnet(torch.nn.Module):
            def forward(self, inputs):
                return inputs[:, :1]
        class FakeYolo(torch.nn.Module):
            def forward(self, inputs):
                logit = inputs[:, :1]*2-1
                return torch.cat([torch.zeros_like(logit), logit], dim=1)
        pixels = np.zeros((47, 65, 3), np.uint8)
        pixels[..., 0] = np.arange(65)*3
        u = predict(FakeUnet(), "unet", pixels, tile=32, stride=24)
        y = predict(FakeYolo(), "yolo", pixels, tile=32, stride=24)
        self.assertEqual(u.shape, (47, 65))
        np.testing.assert_allclose(u, y, atol=2e-7)
        expected = 1/(1+np.exp(-(pixels[..., 0].astype(float)/127.5-1)))
        np.testing.assert_allclose(u, expected, atol=2e-7)


if __name__ == "__main__":
    unittest.main()
