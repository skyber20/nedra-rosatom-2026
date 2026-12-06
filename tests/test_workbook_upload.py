from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.parse import urlencode

from well_processor.web import Handler


class WorkbookUploadTests(unittest.TestCase):
    def upload(self, **params):
        handler = object.__new__(Handler)
        handler.path = "/api/workbook?" + urlencode(params)
        handler.rfile = BytesIO(b"image-bytes")
        handler.headers = {"Content-Length": "11"}
        handler.wfile = BytesIO()
        handler.server = SimpleNamespace(vlm_env_file=Path("server.env"))
        handler.send_response, handler.send_header, handler.end_headers = Mock(), Mock(), Mock()
        handler.do_POST()
        return handler

    @patch("well_processor.web.live_workbook")
    @patch("well_processor.web.load_config", return_value={"VLM_MODEL": "test"})
    def test_forwards_original_name_and_series_and_streams_one_workbook(self, load, live):
        def produce(path, root, book, series, page, raster, expected, threads, config):
            self.assertEqual((path.name, path.read_bytes()), ("Разрез.jpg", b"image-bytes"))
            self.assertEqual((series, page, raster, config["VLM_MODEL"]), (3, 1, 1, "test"))
            book.write_bytes(b"one workbook")
        live.side_effect = produce
        handler = self.upload(series=3, name="folder/Разрез.jpg")
        load.assert_called_once_with(Path("server.env"))
        live.assert_called_once()
        handler.send_response.assert_called_once_with(200)
        headers = dict(call.args for call in handler.send_header.call_args_list)
        self.assertIn("spreadsheetml.sheet", headers["Content-Type"])
        self.assertIn("filename*=UTF-8''%D0%A0", headers["Content-Disposition"])
        self.assertEqual(handler.wfile.getvalue(), b"one workbook")
        self.assertFalse(live.call_args.args[0].exists())

    @patch("well_processor.web.live_workbook")
    @patch("well_processor.web.load_config", side_effect=ValueError("test"))
    def test_invalid_input_and_missing_configuration_skip_processing(self, load, live):
        for params in ({"series": 4}, {"series": 3, "raster": 0}, {"series": 1, "page": -1}):
            self.upload(**params).send_response.assert_called_once_with(400)
        load.assert_not_called()
        self.upload(series=2).send_response.assert_called_once_with(503)
        live.assert_not_called()
