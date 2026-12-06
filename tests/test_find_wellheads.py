"""Поведенческие проверки на независимо нарисованных схемах, без исходного PDF."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from find_wellheads import analyze, read_pdf, triangle_templates
from well_processor.layout import geometric_heads, nearby_stem
from well_processor.recognition import Word


def triangle(draw, x, y, shaft=True):
    # Обычный контурный треугольник, а не шаблон из детектора.
    draw.polygon([(x, y - 25), (x - 9, y), (x + 9, y)], fill='white', outline='black', width=3)
    if shaft:
        draw.line((x, y, x, y + 170), fill='black', width=2)


def section(draw, left=30, right=670, top=110, heads=(120, 350, 560), slope=0):
    def ground(x):
        return round(top + (x - left) * slope)

    draw.line((left, ground(left), right, ground(right)), fill='black', width=2)
    for x in range(left + 10, right, 20):
        for depth in (20, 45, 70):
            y = ground(x) + depth
            draw.ellipse((x, y, x + 2, y + 2), fill='black')
    for x in heads:
        triangle(draw, x, ground(x))
        draw.text((x - 12, ground(x) - 65), '1234', fill='black')
        draw.line((x - 15, ground(x) - 48, x + 15, ground(x) - 48), fill='black')
    return [(x, ground(x)) for x in heads]


class SurfaceSearchTests(unittest.TestCase):
    def assert_heads(self, result, expected, tolerance=4):
        actual = result['candidates']
        self.assertEqual(len(actual), len(expected), actual)
        for x, y in expected:
            self.assertTrue(any(abs(p['x_px'] - x) <= tolerance and abs(p['y_px'] - y) <= tolerance
                                for p in actual), (x, y, actual))

    def test_surface_and_shaft_reject_internal_triangles_and_frame(self):
        image = Image.new('RGB', (700, 420), 'white')
        draw = ImageDraw.Draw(image)
        draw.rectangle((1, 1, 698, 418), outline='black', width=2)
        expected = section(draw)
        draw.line((30, 205, 670, 205), fill='black', width=2)
        triangle(draw, 450, 205)  # Похожий знак на нижней границе слоя.
        triangle(draw, 210, 110, shaft=False)  # Знак без ствола.
        self.assert_heads(analyze(image), expected)

    def test_sloping_surface_and_independent_sections(self):
        image = Image.new('L', (900, 750), 255)
        draw = ImageDraw.Draw(image)
        expected = section(draw, right=850, heads=(130, 440, 760), slope=0.08)
        expected += section(draw, left=40, right=410, top=480, heads=(150, 330))
        expected += section(draw, left=510, right=850, top=510, heads=(610, 780))
        result = analyze(image)
        self.assert_heads(result, expected)
        self.assertEqual(len(result['surfaces']), 3)

    def test_triangle_crossing_surface_and_small_shaft_gap(self):
        image = Image.new('RGB', (700, 420), 'white')
        draw = ImageDraw.Draw(image)
        draw.line((30, 110, 670, 110), fill='black', width=2)
        triangle(draw, 180, 120)  # Основание на 10 px ниже контура грунта.
        triangle(draw, 490, 110)
        draw.rectangle((487, 131, 493, 132), fill='white')
        self.assert_heads(analyze(image), [(180, 110), (490, 110)])

    def test_mixed_orientations_and_dashed_shaft_on_one_slope(self):
        image = Image.new('RGB', (820, 410), 'white')
        draw = ImageDraw.Draw(image)
        draw.line((10, 150, 810, 110), fill='black', width=2)
        y_at = lambda x: round(150-(x-10)*.05)
        triangle(draw, 130, y_at(130))
        for x in [420, 600, 730]:
            y = y_at(x)
            draw.polygon([(x-10, y-25), (x+10, y-25), (x, y)], fill='white', outline='black', width=3)
            if x == 420:
                draw.line((x, y, x, y+130), fill='black', width=2)
            if x == 600:
                for start in range(y, y+145, 15):
                    draw.line((x, start, x, start+9), fill='black', width=2)
        # Water arrow and leader within the body; a separate empty triangle at 730 has no shaft.
        draw.line((635, 157, 665, 157, 665, 190), fill='#0878a9', width=3)
        draw.polygon([(656, 183), (674, 183), (665, 199)], fill='#0878a9')
        draw.line((12, 220, 807, 220), fill='black', width=2)
        draw.polygon([(180, 195), (200, 195), (190, 220)], fill='white', outline='black', width=3)
        draw.line((190, 220, 190, 345), fill='black', width=2)
        result = analyze(image)
        self.assert_heads(result, [(x, y_at(x)) for x in (130,420,600)], tolerance=2)
        self.assertEqual([p['triangle_orientation'] for p in result['candidates']], ['up','down','down'])

    def test_label_guided_downward_collar_precedes_an_off_axis_water_leader(self):
        image = Image.new('RGB', (450, 330), 'white')
        draw = ImageDraw.Draw(image)
        draw.line((110, 173, 310, 93), fill='black', width=2)
        draw.polygon([(197, 101), (223, 101), (210, 133)], fill='white', outline='black', width=4)
        for start in range(133, 275, 17):
            draw.line((210, start, 210, start+10), fill='black', width=2)
        draw.line((216, 218, 241, 218, 241, 155), fill='#0878a9', width=3)
        label = ('Д-1', Word('Д-1', (190, 25, 228, 50), 90), Word('1038.00', (158, 54, 261, 80), 95))
        head = nearby_stem(image, label)
        self.assertEqual(head.triangle_orientation, 'down')
        self.assertLessEqual(max(abs(head.x-210),abs(head.y-133)), 1)
        blank = Image.new('RGB', image.size, 'white')
        ImageDraw.Draw(blank).line((210, 115, 210, 255), fill='black', width=2)
        fallback = nearby_stem(blank, label)
        self.assertIsNone(fallback.triangle_orientation)
        self.assertIsNone(fallback.similarity)

    def test_thin_downward_outlines_without_labels(self):
        # Независимый чертёж с однопиксельным штрихом и сглаживанием сканера.
        scale = 4
        image = Image.new('L', (800 * scale, 330 * scale), 255)
        draw = ImageDraw.Draw(image)

        def stroke(points, shade=55):
            draw.line([(x * scale, y * scale) for x, y in points], fill=shade, width=scale)

        def ground(x):
            return 135 - x / 25

        stroke([(0, ground(0)), (800, ground(800))])
        for x in (125, 325, 475, 650):
            y = ground(x)
            tip = (x, y)
            left, right = (x - 7.5, y - 21), (x + 7.5, y - 21)
            stroke([left, tip, right])
            if x != 475:  # Разомкнутая буква V со стволом.
                stroke([left, right])
            if x != 650:  # Замкнутый знак без ствола.
                stroke([tip, (x, y + 105)])

        scan = image.resize((800, 330), Image.Resampling.LANCZOS)
        result = analyze(scan)
        self.assert_heads(result, [(125, ground(125)), (325, ground(325))], tolerance=1)
        self.assertTrue(all(head['triangle_orientation'] == 'down' for head in result['candidates']))

    def test_thin_tip_crossing_a_bend_in_the_surface(self):
        image = Image.new('L', (2400, 1120), 255)
        draw = ImageDraw.Draw(image)

        def stroke(points):
            draw.line([(4 * x, 4 * y) for x, y in points], fill=45, width=4)

        stroke([(25, 147), (240, 147), (315, 113), (570, 113)])
        stroke([(232, 131), (248, 131), (240, 154), (232, 131)])
        stroke([(240, 154), (240, 245)])
        result = analyze(image.resize((600, 280), Image.Resampling.LANCZOS))
        self.assert_heads(result, [(240, 147)], tolerance=2)
        self.assertEqual(result['candidates'][0]['triangle_orientation'], 'down')

    def test_blank_small_image_and_symbols_without_surface(self):
        for size in ((700, 400), (8, 8)):
            self.assertEqual(analyze(Image.new('L', size, 255))['candidates'], [])
        image = Image.new('RGB', (700, 400), 'white')
        triangle(ImageDraw.Draw(image), 200, 100)
        self.assertEqual(analyze(image)['candidates'], [])

    def test_short_underlines_do_not_replace_surface(self):
        image = Image.new('RGB', (700, 420), 'white')
        draw = ImageDraw.Draw(image)
        expected = section(draw)
        draw.line((20, 335, 680, 335), fill='black')  # Линия плана под разрезом.
        for x in (120, 350, 560):
            draw.ellipse((x - 5, 330, x + 5, 340), outline='black')
        self.assert_heads(analyze(image), expected)

    def test_dense_annotations_above_ground_do_not_hide_the_surface(self):
        image = Image.new('RGB', (700, 420), 'white')
        draw = ImageDraw.Draw(image)
        heads = (120, 350, 560)
        expected = section(draw, heads=heads)
        # Длинная строка плотных мелких надписей непосредственно над грунтом;
        # сами знаки устья остаются видимыми.
        for i, x in enumerate(range(30, 670, 4)):
            if all(abs(x - head) > 22 for head in heads):
                # Разная высота штрихов: надписи не образуют ещё одну линию.
                y = 94 + (i * 7) % 10
                draw.rectangle((x, y, x + 2, y + 2), fill='black')
        self.assert_heads(analyze(image), expected)

    def test_pale_small_scan_keeps_source_pixels_and_native_coordinates(self):
        image = Image.new('RGB', (700, 420), 'white')
        draw = ImageDraw.Draw(image)
        draw.line((30, 110, 670, 110), fill=(210, 210, 210), width=2)
        expected = (120, 350, 560)
        for x in expected:
            triangle(draw, x, 110, shaft=False)
            draw.line((x, 111, x, 310), fill=(210, 210, 210), width=2)
        original = image.tobytes()
        heads = geometric_heads(image, (0, 0, *image.size))
        self.assertEqual(len(heads), 3)
        for x in expected:
            self.assertTrue(any(abs(p.x-x) <= 2 and abs(p.y-110) <= 2 for p in heads), heads)
        self.assertEqual(image.tobytes(), original)

    def test_cli_json_and_previews_and_invalid_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / 'section.png', root / 'results' / 'heads.json'
            image = Image.new('RGB', (700, 420), 'white')
            section(ImageDraw.Draw(image))
            image.save(source)
            command = [sys.executable, str(Path(__file__).resolve().parents[1] / 'find_wellheads.py'),
                       str(source), '--output', str(output), '--preview-dir', str(root / 'preview')]
            process = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            payload = json.loads(output.read_text())
            result = payload['rasters'][0]
            self.assertEqual(payload['coordinate_system'], 'source_raster_pixels_top_left')
            self.assertEqual(len(result['candidates']), 3)
            for key in ('preview', 'detail_preview'):
                with Image.open(result[key]) as preview:
                    preview.verify()
            process = subprocess.run(command + ['--score-threshold', '1.5'], capture_output=True, text=True)
            self.assertNotEqual(process.returncode, 0)

    def test_pdf_page_selection_and_original_pixel_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'sections.pdf'
            first = Image.new('RGB', (700, 420), 'white')
            expected = section(ImageDraw.Draw(first))
            blank = Image.new('RGB', (700, 420), 'white')
            first.save(source, 'PDF', save_all=True, append_images=[blank], resolution=150, quality=100)
            results = read_pdf(source, [2, 1, 1], [2], triangle_templates())
            self.assertEqual(len(results), 1)
            self.assertEqual((results[0]['width_px'], results[0]['height_px']), (700, 420))
            self.assert_heads(results[0], expected)
            with self.assertRaises(ValueError):
                read_pdf(source, [3], [], triangle_templates())


if __name__ == '__main__':
    unittest.main()
