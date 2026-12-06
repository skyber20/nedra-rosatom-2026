from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from well_processor.interval_overview import interval_card, overview_panels
from well_processor.legend_reference import DEFAULT_CATALOG, SERIES_CATALOGS, known_series, prepare_combined, read_catalog
from well_processor.native_contacts import bilateral_contacts
from well_processor.visual_reader import id_legend, load_config


class FinalWorkbookTest(unittest.TestCase):
    def test_unknown_raster_uses_a_checked_union_of_literal_names(self):
        names = {r["name"] for path in SERIES_CATALOGS.values() for r in read_catalog(path)["legend"]}
        with TemporaryDirectory() as work:
            root = Path(work)
            portal = prepare_combined(root)
            self.assertEqual({e["name"] for e in portal["entries"]}, names)
            self.assertEqual(len(portal["entries"]), len(names))
            self.assertEqual(known_series("unknown", "unknown"), 0)
            self.assertEqual(known_series(read_catalog(DEFAULT_CATALOG)["source"]["source_sha256"], None), 1)
            _, codes = id_legend(root, portal)
            self.assertEqual(len(codes), len(names))
            (root/"legend-ids.png").write_bytes(b"other image")
            with self.assertRaises(ValueError):
                id_legend(root, portal)

    def test_bilateral_line_recovery_ignores_water_and_labelled_horizon(self):
        image = Image.new("RGB", (240,210), "white")
        pen = ImageDraw.Draw(image)
        pen.line((120, 10, 120, 202), fill="black")
        pen.line((0, 60, 239, 60), fill="black")
        pen.line((0, 88, 239, 88), fill="#0085c1", width=2)
        pen.line((0, 98, 239, 158), fill="black", width=2)
        part = dict(source_bbox_px=[400,500,640,710], image_origin_px=[0,0], scale={"elevation_marks":[{"y_px":560}]})
        trace = dict(candidates=[], axis_in_part_px={"points":[[120,10],[120,202]]})
        hits = bilateral_contacts(image, part, trace, [520,510], {"toe_px":[520,702]})
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0]["point_in_source_px"][1], 628, delta=2)
        self.assertAlmostEqual(hits[0]["slope"], .25, delta=.06)
        trace["candidates"] = hits
        self.assertEqual(bilateral_contacts(image, part, trace, [520,510], {"toe_px":[520,702]}), [])

    def test_overview_handles_two_pixel_layer_and_stacked_panel_origin(self):
        image = Image.new("RGB", (340,210), "black")
        ImageDraw.Draw(image).rectangle((35,42,314,191), fill="white")
        part = dict(source_bbox_px=[870,600,1150,750], image_origin_px=[35,42],
                    sampling_axes=[("other", {"points":[[200,0],[200,149]]})])
        interval = dict(id="w:i01", top={"source_px":[990,665]}, bottom={"source_px":[991,667]},
                        texture_center_px=[990.5,666])
        card, box = interval_card(image, part, "w", interval)
        self.assertLessEqual(box[0],990)
        self.assertLessEqual(box[2],1031)
        self.assertLess(box[1],665)
        self.assertGreater(box[3],667)
        self.assertEqual(card.getpixel((card.width//2,24)), (255,255,255))
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"panels").mkdir()
            well={"id":"w","intervals":[dict(interval,id=f"w:i{i:02}") for i in range(1,6)]}
            boards=overview_panels(image,part,well,root)["batches"]
            self.assertEqual([len(x["interval_ids"]) for x in boards], [4,1])

    def test_explicit_local_mode_ignores_provider_settings(self):
        with patch.dict("os.environ", {"VLM_API_KEY":"unused"}, clear=True):
            self.assertEqual(load_config(None, offline=True)["reader"], "local")
            with self.assertRaises(ValueError):
                load_config(None)
