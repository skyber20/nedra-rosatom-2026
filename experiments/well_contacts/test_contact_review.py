import unittest

import numpy as np

from experiments.well_contacts.contact_review import review_crossings


class ContactReviewTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((96, 128, 3), 255, dtype=np.uint8)
        self.shaft = {"x": 64, "top": 10, "bottom": 90}

    @staticmethod
    def trace(at, end=124):
        return np.asarray([(x, at(x), .9) for x in range(4, end+1, 2)])

    @staticmethod
    def candidates(ys):
        return [{"y_px": y, "track": i, "score": .8} for i, y in enumerate(ys)]

    def test_two_paths_on_one_thick_native_stroke(self):
        self.image[39:43, :] = 20
        paths = [self.trace(lambda x: 39.4), self.trace(lambda x: 41.4)]
        original = self.candidates([39.4, 41.4])
        result = review_crossings(self.image, self.shaft, paths, original)
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(result["review"][0]["reason"], "same_native_stroke")
        self.assertEqual({result["candidates"][0]["y_px"], result["review"][0]["point"]["y_px"]}, {39.4, 41.4})

    def test_thin_lens_keeps_two_points_even_with_a_missing_flank(self):
        self.image[39, :] = 20
        self.image[41, :71] = 20
        paths = [self.trace(lambda x: 39.), self.trace(lambda x: 41., end=70)]
        result = review_crossings(self.image, self.shaft, paths, self.candidates([39., 41.]))
        self.assertEqual([p["y_px"] for p in result["candidates"]], [39., 41.])
        self.assertGreater(result["nearby_pair_evidence"][0]["left"]["distinct"], 5)
        self.assertFalse(result["review"])

    def test_a_labelled_rule_is_reviewed_but_a_nearby_contact_is_kept(self):
        self.image[40, :] = 20
        boundary = lambda x: 41.5 + .22*(x-64)
        for x in range(self.image.shape[1]):
            self.image[round(boundary(x)), x] = 20
        paths = [self.trace(lambda x: 40.), self.trace(boundary)]
        marks = [{"y_px": 40., "elevation_m": 1050.}]
        result = review_crossings(self.image, self.shaft, paths, self.candidates([40., 41.5]), elevation_marks=marks)
        self.assertEqual([p["y_px"] for p in result["candidates"]], [41.5])
        self.assertEqual([p["reason"] for p in result["review"]], ["overlaps_labelled_elevation_rule"])


if __name__ == "__main__":
    unittest.main()
