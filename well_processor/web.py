"""Локальная форма загрузки и HTTP API с бинарным телом запроса."""

import json
import shutil
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit
from zipfile import ZipFile

from PIL import Image
from pypdf.errors import PdfReadError

from .pipeline import archive_result, process_upload, section_downloads, viewer_archive
from .trial import DEFAULT_READER, live_workbook
from .visual_reader import load_config


ASSETS = {"/": ("upload.html", "text/html"), "/workbench.css": ("workbench.css", "text/css"),
          "/viewer.js": ("viewer.js", "text/javascript")}


class Handler(BaseHTTPRequestHandler):
    slots = threading.BoundedSemaphore(1)

    def respond(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def error_json(self, status, message):
        self.respond(status, "application/json; charset=utf-8",
                     json.dumps({"error": message}, ensure_ascii=False).encode())

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ASSETS:
            name, mime = ASSETS[path]
            self.respond(200, mime+"; charset=utf-8", Path(__file__).with_name(name).read_bytes())
            return
        example = getattr(self.server, "example", None)
        if path == "/api/example/info":
            self.respond(200, "application/json; charset=utf-8",
                         json.dumps(example["info"] if example else None, ensure_ascii=False).encode())
        elif example and path == "/api/example/preview.jpg":
            self.respond(200, "image/jpeg", example["preview"])
        elif example and path == "/api/example":
            self.send_archive(example["path"], {"X-Viewer-Index": example["range"]})
        else:
            self.error_json(404, "Страница не найдена.")

    def send_archive(self, archive, headers, *, workbook_name=None):
        self.send_response(200)
        if workbook_name is None:
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", 'attachment; filename="sections.zip"')
        else:
            self.send_header("Content-Type", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            self.send_header("Content-Disposition", "attachment; filename=\"section.xlsx\"; filename*=UTF-8''" + quote(workbook_name, safe=""))
        self.send_header("Content-Length", str(archive.stat().st_size))
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        with archive.open("rb") as f:
            try:
                shutil.copyfileobj(f, self.wfile)
            except (BrokenPipeError, ConnectionResetError):
                return

    def do_POST(self):
        target = urlsplit(self.path)
        if target.path not in {"/api/process", "/api/view", "/api/workbook"}:
            self.error_json(404, "Укажите /api/process.")
            return
        try:
            args = parse_qs(target.query)
            page = int(args.get("page", ["1"])[0])
            if target.path == "/api/workbook":
                series = int(args.get("series", ["0"])[0])
                method = args.get("method", ["unet"])[0]
                reader = args.get("reader", [DEFAULT_READER])[0]
                if method not in {"unet", "nvidia", "cv"} or reader not in {"auto", "local", "overview", "develop"}:
                    raise ValueError("Неизвестный детектор или способ определения породы.")
                raster = int(args["raster"][0]) if "raster" in args else None
                if raster is None and Path(args.get("name", [""])[0]).suffix.lower() in {".jpg", ".jpeg", ".tif", ".tiff", ".png"}:
                    raster = 1
                if series not in (0, 1, 2, 3) or (raster is not None and raster < 1):
                    raise ValueError("Автоматический справочник или папка 1–3, номер растра от 1.")
            keep = args.get("include_wells", ["1"])[0].lower()
            if keep not in {"1", "0", "true", "false"}:
                raise ValueError("Параметр include_wells принимает 1 или 0.")
            size = int(self.headers.get("Content-Length", "-1"))
            if page < 1 or size < 1:
                raise ValueError("Передайте файл с Content-Length и номер страницы от 1.")
        except ValueError as error:
            self.error_json(400, str(error))
            return
        if size > 512*1024**2:
            self.error_json(413, "Предельный размер одной загрузки 512 МиБ.")
            return
        name = Path(args.get("name", ["drawing"])[0].replace("\\", "/")).name or "drawing"
        name = name.encode("utf-8")[:240].decode("utf-8", errors="ignore")
        if name in {".", ".."} or any(ord(char) < 32 for char in name):
            self.error_json(400, "Некорректное имя файла.")
            return
        if target.path == "/api/workbook":
            try:
                env_file = getattr(self.server, "vlm_env_file", None)
                config = load_config(env_file, offline=True) if reader == "local" else load_config(env_file)
                if reader not in {"local", "auto"}:
                    if config.get("reader") == "local":
                        raise ValueError("Для выбранного способа нужен настроенный API")
                    config["reader"] = reader
            except (OSError, ValueError):
                self.error_json(503, "На сервере не настроена модель для распознавания пород.")
                return
        with self.slots, tempfile.TemporaryDirectory(prefix="section-upload-") as work:
            work = Path(work)
            incoming = work / "input"
            incoming.mkdir()
            path = incoming / name
            try:
                with path.open("wb") as f:
                    remaining = size
                    while remaining:
                        block = self.rfile.read(min(remaining, 1024**2))
                        if not block:
                            raise ValueError("Загрузка прервалась.")
                        f.write(block)
                        remaining -= len(block)
                if target.path == "/api/workbook":
                    book = work / "section.xlsx"
                    workflow = getattr(self.server, "workflow", None)
                    options = {"detector": method} if method != "unet" else {}
                    if workflow:
                        options.update(detector=method, checkpoint=workflow.checkpoints.get(method),
                                       threshold=workflow.thresholds.get(method), catalog=workflow.catalog, device=workflow.device)
                    live_workbook(path, work / "run", book, series, page, raster, None, 4, config, **options)
                    self.send_archive(book, {}, workbook_name=Path(name).stem + ".xlsx")
                    return
                result = process_upload(path, work / "result", original_name=name, page=page,
                                        include_wells=keep in {"1", "true"})
                archive = work / "sections.zip"
                if target.path == "/api/view":
                    offset, length = viewer_archive(work/"result", archive)
                    headers = {"X-Viewer-Index": f"{offset},{length}"}
                else:
                    archive_result(work/"result", archive)
                    links = section_downloads(archive, result["sections"])
                    summary = {key: result[key] for key in ("line", "scale_denominators", "status", "warnings")}
                    summary.update(count=len(result["wells"]), section_count=len(links), sections=links,
                                   legend_count=sum(s.get("kind") == "legend" for s in result["sources"]))
                    headers = {"X-Result": quote(json.dumps(summary, ensure_ascii=False))}
            except (ValueError, OSError, PdfReadError, Image.DecompressionBombError) as error:
                self.error_json(422, str(error))
                return
            except Exception as error:
                self.log_error("Ошибка обработки: %r", error)
                self.error_json(500, "Не удалось завершить обработку. Подробности в журнале сервера.")
                return
            self.send_archive(archive, headers)


def serve(host, port, example=None, *, workflow_config=None, legacy=False, env_file=None):
    handler = Handler
    workflow = None
    if not legacy:
        from .workflow import Workflow
        from .workflow_web import WorkflowHandler
        workflow, handler = Workflow(workflow_config, env_file=env_file), WorkflowHandler
    with tempfile.TemporaryDirectory(prefix="section-example-") as work, ThreadingHTTPServer((host, port), handler) as server:
        server.workflow = workflow
        server.vlm_env_file = env_file or (workflow.env_file if workflow and workflow.env_file.is_file() else None)
        if example is not None:
            manifest = json.loads((Path(example)/"manifest.json").read_text(encoding="utf-8"))
            if not manifest["sections"]:
                raise ValueError("Для примера нужен результат хотя бы с одним разрезом.")
            path = Path(work)/"example.zip"
            offset, length = viewer_archive(example, path)
            with ZipFile(path) as archive:
                preview = archive.read("viewer/preview-1.jpg")
            source = manifest["source"]
            server.example = dict(path=path, range=f"{offset},{length}", preview=preview,
                                  info=dict(filename=source["filename"], page=source["page"],
                                            sections=len(manifest["sections"])))
        print(f"Форма загрузки http://{host}:{server.server_port}/", flush=True)
        server.serve_forever()
