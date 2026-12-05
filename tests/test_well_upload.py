import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from well_processor.layout import Drawing, Head, header_evidence, underlined_label
from well_processor.pipeline import sheet_context, well_crop
from well_processor.recognition import Word, line_ids, printed_well_id, read_scales, well_labels


class UploadTests(unittest.TestCase):
    def test_scale_retry_reads_the_named_row_and_requires_a_printed_ratio(self):
        image = Image.new("RGB", (900, 500), "white")
        drawing = Mock(stamp=(450, 260, 880, 490))
        axis = Word("верт.", (485, 440, 526, 454), 92)
        for line, expected in [("верт. 1:2000", 2000), ("верт. 12000", None)]:
            ocr = Mock()
            ocr.read.side_effect = [("гориз. 1:10000", []), ("верт. 12000", [axis]), (line, [])]
            with tempfile.TemporaryDirectory() as work, patch("well_processor.pipeline.shared_notes", return_value=[]):
                root = Path(work)
                (root/"context").mkdir()
                ctx = sheet_context(image, drawing, ocr, root, 1)
            self.assertEqual(ctx["sheet_scales"], {"horizontal": 10000, "vertical": expected})

    def test_reread_uses_a_printed_underline_and_keeps_the_elevation(self):
        im = Image.new("L", (360, 220), 255)
        lower = Word("1035.00", (81, 99, 179, 120), 96)
        ocr = Mock()
        self.assertIsNone(underlined_label(im, lower, ocr))
        ocr.read.assert_not_called()
        ImageDraw.Draw(im).line((103, 90, 158, 90), fill=0)
        upper = Word("7777", (105, 67, 156, 88), 93)
        ocr.read.side_effect = [("ТТТ", [Word("ТТТ", upper.box, 18)]), ("7777", [upper])]
        self.assertEqual(underlined_label(im, lower, ocr), ("7777", upper, lower))

    def test_weak_letter_prefix_requires_a_matching_second_read(self):
        im = Image.new("L", (360, 220), 255)
        ImageDraw.Draw(im).line((103, 90, 158, 90), fill=0)
        elevation = Word("1038.00", (81, 99, 179, 120), 95)
        weak = Word("Д-1", (105, 67, 156, 88), 47)
        for text, expected in [("Д-1", "Д-1"), ("Д-7", None)]:
            repeated = Word(text, weak.box, 90)
            ocr = Mock()
            ocr.read.side_effect = [("", []), ("", []), ("", [weak, elevation]),
                                    ("", [repeated, elevation])]
            pair = underlined_label(im, elevation, ocr)
            self.assertEqual(pair[0] if pair else None, expected)

    def test_separate_axes_and_missing_axis(self):
        self.assertEqual(read_scales("Масштаб: гор.1:25 000\nверт. 1:2 000"),
                         {"horizontal": 25000, "vertical": 2000})
        self.assertEqual(read_scales("гор. 1:2000"), {"horizontal": 2000, "vertical": None})
        self.assertEqual(read_scales("Масштаб\n1:1000"), {"horizontal": 1000, "vertical": 1000})
        self.assertEqual(read_scales("Масштаб 1:1000\nМасштаб 1:2000"),
                         {"horizontal": None, "vertical": None})

    def test_line_and_ocr_evidence(self):
        self.assertEqual(line_ids("по поисковым линиям 340, 650, 651"), ["340", "650", "651"])
        self.assertEqual(line_ids("Разрез по линии А–А′"), ["А–А′"])
        stamp = "Разрез по скважинам 444, 1234г, 507"
        self.assertEqual(printed_well_id("12341", stamp), "1234г")
        self.assertEqual(printed_well_id("12341", "Приложение 1234г"), "12341")

    def test_small_mark_next_to_water_level_is_not_a_well_label(self):
        water = Word("9.0", (0, 23, 45, 50), 95)
        speck = Word("4", (17, 18, 22, 22), 31)
        self.assertFalse(well_labels([speck, water]))
        collar = Word("1230.20", (2, 40, 90, 68), 95)
        identifier = Word("1234", (22, 0, 71, 28), 96)
        self.assertEqual(well_labels([identifier, collar])[0][0], "1234")
        suffix = Word("1234бис", (7, 0, 87, 28), 96)
        self.assertEqual(well_labels([suffix, collar])[0][0], "1234бис")
        for name, expected in [("Д-1", "Д-1"), ("908.", "908")]:
            word = Word(name, (22, 0, 71, 28), 96)
            self.assertEqual(well_labels([word, collar])[0][0], expected)

    def test_number_in_heading_cannot_claim_another_numbers_elevation(self):
        heading = Word("1", (0, 2, 22, 51), 98)
        identifier = Word("8761", (33, 112, 113, 140), 92)
        elevation = Word("1205.30", (9, 155, 140, 183), 96)
        self.assertEqual([p[0] for p in well_labels([heading, elevation, identifier])], ["8761"])

    def test_overlapping_ocr_tiles_keep_whole_numbers_and_sheet_edge(self):
        ocr = Mock()
        whole = [Word("7854", (300, 60, 350, 76), 93),
                 Word("1130.40", (289, 82, 359, 99), 93)]
        sheet_edge = [Word("8", (6, 60, 18, 76), 92),
                      Word("134.0", (0, 82, 30, 99), 92)]
        clipped = [Word("54", (315, 60, 350, 76), 98),
                   Word("0.40", (315, 82, 359, 99), 98)]
        ocr.read.side_effect = [("", whole + sheet_edge), ("", clipped)]
        image = Image.new("RGB", (900, 200), "white")
        labels = header_evidence(image, (0, 0, 900, 200), [], ocr)
        self.assertEqual([p[0] for p in labels], ["7854", "8"])

    def test_stamp_border_reaches_the_bottom_of_the_frame(self):
        im = Image.new("RGB", (1000, 600), "white")
        d = ImageDraw.Draw(im)
        d.rectangle((2, 2, 996, 597), outline="black")
        d.rectangle((460, 320, 615, 581), outline="black")
        d.rectangle((795, 472, 996, 597), outline="black")
        stamp = Drawing(im).stamp
        self.assertLessEqual(stamp[0], 795)
        self.assertGreater(stamp[0], 770)
        self.assertLessEqual(stamp[1], 472)

    def test_two_separate_plan_lines_keep_the_gap(self):
        im = Image.new("RGB", (1000, 600), "white")
        d = ImageDraw.Draw(im)
        d.rectangle((2, 2, 996, 597), outline="black")
        for a, b in ((50, 440), (565, 945)):
            d.line((a, 475, b, 475), fill="#909090", width=1)
        heads = [Head(x, 120, 16) for x in [100, 340, 620, 900]]
        plans = Drawing(im).plan_candidates(heads)
        self.assertEqual(plans[0]["y_px"], 475)
        self.assertEqual(plans[0]["gaps_px"], [[441, 565]])

    def test_crops_overlap_and_keep_full_height(self):
        heads = [Head(20, 75, 7), Head(32, 78, 7)]
        frame = (0, 5, 300, 290)
        a, b = [well_crop(p, heads, i, frame, (300, 300)) for i, p in enumerate(heads)]
        self.assertGreater(a[2], b[0])
        self.assertEqual((a[1], a[3], b[1], b[3]), (0, 300, 0, 300))


if __name__ == "__main__":
    unittest.main()
