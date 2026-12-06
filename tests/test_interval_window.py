import unittest
from copy import deepcopy

import numpy as np
from PIL import Image, ImageDraw

from experiments.architecture_trial.interval_window import extra_patch, follow_stroke, gallery_glyphs
from well_processor.interval_selector import MAX_COLUMNS, select_interval
from well_processor.interval_shapes import keep_outside_logs, logging_regions
from experiments.architecture_trial.replay_intervals import align_reference_rows


class ReferenceAlignmentTest(unittest.TestCase):
    def test_inserted_contact_shifts_id_without_changing_the_reference_layer(self):
        def layer(key, top, bottom):
            return {"id": key, "top": {"source_px": [48, top]}, "bottom": {"source_px": [48, bottom]}}

        reference = [{"interval_id": "w:i02", "expected": "F2-13"}]
        original = {
            "source": {"sha256": "same"},
            "wells": [{"number": "8152", "intervals": [layer("w:i01", 0, 30), layer("w:i02", 30, 60)]}],
        }
        current = deepcopy(original)
        current["wells"][0]["intervals"] = [
            layer("w:i01", 0, 4),
            layer("w:i02", 4, 30),
            layer("w:i03", 30.15, 60.35),
        ]
        result = align_reference_rows(reference, original, current)
        self.assertEqual(list(result), ["w:i03"])
        self.assertEqual(
            (result["w:i03"]["expected"], result["w:i03"]["original_interval"]), ("F2-13", "w:i02")
        )
        with self.assertRaisesRegex(ValueError, "вырезки эталона"):
            align_reference_rows(
                [dict(reference[0], baseline_boxes_px=[[0, 0, 5, 6]])], original, current
            )
        current["wells"][0]["intervals"].append(layer("ambiguous", 30, 60))
        with self.assertRaises(ValueError):
            align_reference_rows(reference, original, current)


class IntervalWindowTest(unittest.TestCase):
    def setUp(self):
        card = Image.new("RGB", (1088, 105), "white")
        ImageDraw.Draw(card).ellipse((44, 44, 52, 52), outline="black", width=2)
        self.gallery = gallery_glyphs(card, ["ring"])

    def select(
        self, *, wedge=True, break_base=False, third_line=False, peer_x=12, full=False, bounded=False
    ):
        width, height, shaft = 420, 150, 270
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        xs = np.arange(width)
        roof = np.full(width, 55)
        base = roof + 3
        if wedge:
            base += np.rint(0.19 * np.maximum(shaft - xs, 0)).astype(int)
        draw.line([(0, 55), (width - 1, 55)], fill="black")
        draw.line(list(zip(xs.tolist(), base.tolist())), fill="black")
        if break_base:
            draw.rectangle((196, 60, 201, 88), fill="white")
        mark = (162, 62, 171, 71)
        draw.ellipse((mark[0], mark[1], mark[2] - 1, mark[3] - 1), outline="black", width=2)
        draw.line((shaft, 10, shaft, height - 1), fill="black")
        tracks = [np.column_stack((xs, y)) for y in (roof, base)]
        if third_line:
            contour_x = np.arange(157, 223)
            mid = (roof[contour_x] + base[contour_x]) // 2
            draw.line(list(zip(contour_x.tolist(), mid.tolist())), fill="black")
            tracks.append(np.column_stack((contour_x, mid)))
        # Source coordinates have a different origin from this panel image.
        ox, oy = 100, 30
        part = {
            "source_bbox_px": (ox, oy, ox + width, oy + height),
            "image_origin_px": (0, 0),
            "sampling_axes": [("ours", {"x": shaft}), ("peer", {"x": peer_x})],
        }
        interval = {
            "top": {"source_px": [ox + shaft, oy + roof[shaft]], "track": 0},
            "bottom": {"source_px": [ox + shaft, oy + base[shaft]], "track": 1},
            "adaptive_texture_boxes_px": [[280, 60, 291, 80], [300, 60, 314, 75]] if full else [],
        }
        if bounded:
            return select_interval(image, part, {"id": "ours"}, interval, tracks, self.gallery)
        selected = extra_patch(image, part, {"id": "ours"}, interval, tracks, self.gallery)
        return selected, (mark[0] + ox, mark[1] + oy, mark[2] + ox, mark[3] + oy)

    def test_three_pixels_at_shaft_can_widen_to_a_complete_sign(self):
        selected, mark = self.select()
        self.assertIsNotNone(selected)
        self.assertEqual(selected.glyph, mark)
        x, y, right, bottom = selected.box
        self.assertTrue(x <= mark[0] < mark[2] <= right and y <= mark[1] < mark[3] <= bottom)
        within = (selected.xs >= x) & (selected.xs < right)
        self.assertTrue(np.all(selected.upper[within] < y))
        self.assertTrue(np.all(selected.lower[within] > bottom - 1))

    def test_three_pixels_everywhere_gives_no_whole_sign(self):
        self.assertIsNone(self.select(wedge=False)[0])

    def test_gap_in_printed_base_stops_even_with_unbroken_predicted_trace(self):
        self.assertIsNone(self.select(break_base=True)[0])

    def test_third_contact_nearer_than_symbol_blocks_travel(self):
        self.assertIsNone(self.select(third_line=True)[0])

    def test_neighbor_and_previously_full_row_prevent_new_crop(self):
        self.assertIsNone(self.select(peer_x=120)[0])
        self.assertIsNone(self.select(full=True)[0])

    def test_short_t_junction_allowed_only_when_it_points_outside_layer(self):
        ink = np.zeros((50, 180), np.uint8)
        ink[22, :] = 1
        ink[23:29, 86] = 1
        args = (ink, np.full(180, 22), np.arange(180), 0, 8, 2)
        self.assertEqual(len(follow_stroke(*args, roof=False)[0]), 180)
        self.assertEqual(len(follow_stroke(*args, roof=True)[0]), 86)

    def test_bounded_machine_reaches_distant_mark_and_never_uses_other_layer_or_well(self):
        windows, report = self.select(bounded=True)
        self.assertEqual(report["states"], ["scan_left", "scan_right", "select", "ready"])
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0].glyph, (262, 92, 271, 101))
        for scenario in ({"wedge": False}, {"break_base": True}, {"third_line": True}, {"peer_x": 120}):
            with self.subTest(scenario=scenario):
                windows, report = self.select(bounded=True, **scenario)
                self.assertEqual((windows, report["state"]), ([], "no_readable_patch"))
                for side in report["sides"].values():
                    self.assertLessEqual(side["reachable_columns"], side["searched_columns"])
                    self.assertLessEqual(side["searched_columns"], MAX_COLUMNS)

    def test_both_searches_exhaust_their_bounds_and_complementary_marks_share_one_row(self):
        width, shaft = 1100, 550
        image = Image.new("RGB", (width, 130), "white")
        pen = ImageDraw.Draw(image)
        xx = np.arange(width)
        tracks = []
        for y in (22, 100):
            pen.line((0, y, width - 1, y), fill="black")
            tracks.append(np.column_stack((xx, np.full(width, y))))
        for x in (296, 378):
            pen.ellipse((x, 50, x + 8, 58), outline="black", width=2)
        pen.line((760, 72, 790, 72), fill="black", width=2)
        pen.line((35, 75, 58, 75), fill="black", width=2)  # beyond the allowed search
        card = Image.new("RGB", (1088, 105), "white")
        ref = ImageDraw.Draw(card)
        ref.ellipse((44, 44, 52, 52), outline="black", width=2)
        ref.line((80, 60, 110, 60), fill="black", width=2)
        part = {
            "source_bbox_px": (0, 0, width, 130),
            "image_origin_px": (0, 0),
            "sampling_axes": [("well", {"x": shaft})],
        }
        ends = {
            "top": {"source_px": [shaft, 22], "track": 0},
            "bottom": {"source_px": [shaft, 100], "track": 1},
        }
        windows, meta = select_interval(
            image, part, {"id": "well"}, ends, tracks, gallery_glyphs(card, ["a"])
        )
        self.assertEqual(len(windows), 2)
        self.assertTrue(any(p.box[0] <= 760 and p.box[2] >= 791 for p in windows))
        for side in meta["sides"].values():
            self.assertEqual((side["searched_columns"], side["stop"]), (MAX_COLUMNS, "column_limit"))
        for p in windows:
            self.assertLess(max(abs(p.box[0] - shaft), abs(p.box[2] - shaft)), MAX_COLUMNS + 15)

    def test_coloured_log_and_its_black_companion_are_removed_but_tinted_hatch_is_kept(self):
        image = Image.new("RGB", (140, 80), (235, 245, 215))
        own = np.zeros(80)
        self.assertEqual(logging_regions(np.asarray(image), 0, 0, own, 1), [])
        pen = ImageDraw.Draw(image)
        for offset, colour in ((0, "black"), (11, (10, 112, 45))):
            curve = [(19 + offset + round(6 * np.sin(y * 0.37)), y) for y in range(5, 75)]
            pen.line(curve, fill=colour, width=2)
        areas = logging_regions(np.asarray(image), 0, 0, own, 1)
        self.assertIsNone(keep_outside_logs((4, 17, 100, 64), (18, 30, 25, 45), areas))
        l, t, r, b = keep_outside_logs((4, 17, 105, 64), (90, 30, 98, 43), areas)
        self.assertTrue(36 < l < 90 and t < 30 and r > 98 and b > 43)
