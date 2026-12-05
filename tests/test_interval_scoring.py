import unittest

from geovlm.evaluation.metrics import Scores, score_case


class IntervalScoringTests(unittest.TestCase):
    def test_missing_thin_layer_does_not_shift_subsequent_matches(self):
        layers = [
            {"base_elevation_m": 82, "lithology": "Алевриты"},
            {"base_elevation_m": 81.8, "lithology": "Глины"},
            {"base_elevation_m": 70, "lithology": "Глины"},
        ]
        gold = {"rows": [{"number": "10", "layers": layers}]}
        observed = [{"section": 1, "number": "10", "layers": [layers[0], layers[2]]}]
        scores = Scores()
        score_case(scores, "sheet", gold, observed, tolerance=0.1)
        result = scores.summary()
        self.assertEqual(result["layer_boundaries"]["matched"], 2)
        self.assertEqual(result["lithology_accuracy"], 2 / 3)

    def test_unannotated_ore_band_does_not_count_as_a_false_positive(self):
        annotated = {"band": ">=0.01%", "top_depth_m": 15, "bottom_depth_m": 17}
        other = {"band": "<0.01%", "top_depth_m": 18, "bottom_depth_m": 19}
        gold = {"rows": [{"number": "10", "ore_crossings": [annotated], "ore_bands": [annotated["band"]]}]}
        observed = [{"section": 1, "number": "10", "ore_crossings": [annotated, other]}]
        scores = Scores()
        score_case(scores, "sheet", gold, observed, tolerance=0)
        self.assertEqual(scores.summary()["ore_correct_band"]["f1"], 1)
