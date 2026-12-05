import unittest

import numpy as np

from experiments.well_contacts.section_tracing import TraceSettings, join_fragments, trace_fragments, well_crossings
from well_processor.contacts import _point_record, assign_wells


class SectionTracingTests(unittest.TestCase):
    def setUp(self):
        self.settings = TraceSettings()

    def test_bent_thin_pair_across_opaque_shaft(self):
        yy, xx = np.mgrid[:100, :180]
        top = 40 + 6 * np.sin((xx-90)/28)
        separation = 4.
        distance = np.minimum(abs(yy-top), abs(yy-top-separation))
        probability = np.exp(-.5 * (distance/.85)**2).astype(np.float32)
        probability[:, 80:101] = 0.
        grey = (255*np.minimum(1., distance/1.4)).astype(np.uint8)
        grey[:, 80:101] = 247
        grey[:, 90] = 0
        rgb = np.repeat(grey[..., None], 3, axis=-1)
        shaft = {"x": 90, "top": 10, "bottom": 90, "points": [[88, 10], [90, 40], [93, 90]]}
        fragments = trace_fragments(probability, self.settings)
        self.assertFalse(well_crossings(rgb, fragments, shaft, self.settings)["candidates"])
        tracks = join_fragments(fragments, self.settings)
        result = well_crossings(rgb, tracks, shaft, self.settings)
        self.assertEqual(len(result["candidates"]), 2)
        for y, hit in zip([40., 44.], result["candidates"]):
            self.assertEqual(hit["trace_evidence"], "interpolated_gap")
            self.assertAlmostEqual(hit["y_px"], y, delta=.65)
            self.assertEqual(hit["status"], "refined")
        self.assertFalse(result["review"])

    def test_ambiguous_or_long_gaps_stay_open(self):
        def line(start, stop, y):
            return np.asarray([[x, y, .97] for x in range(start, stop+1, 2)])
        left = line(0, 40, 30.)
        near_a, near_b = line(62, 108, 29.), line(62, 108, 31.)
        self.assertEqual(len(join_fragments([left, near_a, near_b], self.settings)), 3)
        self.assertEqual(len(join_fragments([left, line(80, 126, 30.)], self.settings)), 2)
        self.assertEqual(len(join_fragments([left, near_a], self.settings)), 1)

    def test_native_evidence_can_fail_without_dropping_a_candidate(self):
        track = np.asarray([[x, 40., .98] for x in range(0, 156, 2)])
        rgb = np.full((84, 156, 3), 248, dtype=np.uint8)
        result = well_crossings(rgb, [track], {"x": 82, "top": 4, "bottom": 80}, self.settings)
        self.assertEqual(len(result["candidates"]), 1)
        point = result["candidates"][0]
        self.assertEqual(point["status"], "coarse_retained")
        self.assertEqual(point["y_px"], 40.)

    def test_wide_map_dropout_requires_native_stroke_on_both_sides(self):
        x = np.arange(0, 184, 2)
        track = np.column_stack([x, np.full(len(x), 40.), np.full(len(x), .97)])
        pieces = [track[x <= 52], track[x >= 128]]
        image = np.full((100, 184, 3), 245, dtype=np.uint8)
        self.assertEqual(len(join_fragments(pieces, self.settings, image)), 2)
        image[40, :81] = 25
        image[40, 102:] = 25
        tracks = join_fragments(pieces, self.settings, image)
        self.assertEqual(len(tracks), 1)
        hits = well_crossings(image, tracks, {"x": 88., "top": 2, "bottom": 90}, self.settings)["candidates"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["trace_gap_px"], 76.)
        self.assertEqual(hits[0]["status"], "refined")
        image[40, 68:110] = 245
        self.assertEqual(len(join_fragments(pieces, self.settings, image)), 2)

    def test_stacked_parts_keep_source_coordinates_and_unresolved_wells(self):
        parts = [{"image_origin_px": [0, 0], "source_bbox_px": [200, 350, 300, 430]},
                 {"image_origin_px": [0, 96], "source_bbox_px": [1100, 800, 1200, 880]}]
        section = {"parts": parts, "image_size_px": [100, 176], "wells": [
            {"id": "A", "mouth_in_section_px": [40, 106], "mouth_px": [1140, 810]},
            {"id": "B", "mouth_in_section_px": [40, 90], "mouth_px": [240, 440]}]}
        assigned, unresolved = assign_wells(section)
        self.assertEqual([len(group) for group in assigned], [0, 1])
        self.assertEqual(unresolved[0]["well_id"], "B")
        axis = {"x": 40, "points": [[40, 10], [42, 50]], "supported_windows_y_part_px": []}
        p = {"y_px": 30., "coarse_y_px": 29.8, "track": 1, "score": .9, "flank_scores": [.9, .9],
             "trace_evidence": "sampled_ridge", "trace_gap_px": 2., "span_px": 60,
             "status": "refined", "refinement": {}}
        mapped = _point_record(p, axis, parts[1])
        self.assertEqual(mapped["point_in_part_px"], [41., 30.])
        self.assertEqual(mapped["point_in_section_px"], [41., 126.])
        self.assertEqual(mapped["point_in_source_px"], [1141., 830.])
        self.assertTrue(mapped["axis_evidence"].startswith("projected"))


if __name__ == "__main__":
    unittest.main()
