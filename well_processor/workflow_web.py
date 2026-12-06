"""HTTP surface for persistent processing jobs. Existing extraction API stays available."""
from contextlib import suppress
import json
from pathlib import Path
import re
import shutil
import threading
from urllib.parse import parse_qs, quote, unquote, urlsplit
from uuid import uuid4

from .develop import ASSETS
from .records import read_json
from .trial import DEFAULT_READER
from .web import Handler
from .workflow import update

FILES = {"Разрез.xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
         "Разрез-3D.html": "text/html; charset=utf-8", "result.json": "application/json; charset=utf-8"}


class WorkflowHandler(Handler):
    def json(self, status, value):
        self.respond(status, "application/json; charset=utf-8", json.dumps(value, ensure_ascii=False).encode())

    def file(self, path, mime, *, download=False):
        if not path.is_file():
            return self.error_json(404, "Файл ещё не сформирован.")
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + quote(path.name))
        self.end_headers()
        with suppress(ConnectionError), path.open("rb") as stream:
            shutil.copyfileobj(stream, self.wfile)

    def do_GET(self):
        target = urlsplit(self.path)
        path = unquote(target.path)
        if path in {"/", "/develop"}:
            return self.file(ASSETS/"upload.html", "text/html; charset=utf-8")
        if path == "/extract":
            return self.file(Path(__file__).with_name("upload.html"), "text/html; charset=utf-8")
        if path in {"/workflow.js", "/workflow.css"}:
            return self.file(ASSETS/path[1:], "application/javascript" if path.endswith(".js") else "text/css")
        if path == "/api/capabilities":
            return self.json(200, self.server.workflow.capabilities())
        match = re.fullmatch(r"/api/jobs/([a-f0-9]{32})(?:/(.*))?", path)
        if not match:
            return super().do_GET()
        token, resource = match.groups()
        folder = self.server.workflow.output/token
        if not (folder/"status.json").is_file():
            return self.error_json(404, "Прогон не найден.")
        if not resource:
            return self.json(200, read_json(folder/"status.json"))
        if resource in FILES:
            return self.file(folder/"result"/resource, FILES[resource], download=resource.endswith(".xlsx"))
        if resource == "sections.zip":
            return self.file(folder/resource, "application/zip", download=True)
        if resource == "interval-view":
            query = parse_qs(target.query)
            interval_id = query.get("id", [""])[0]
            view = query.get("view", ["overview"])[0]
            if not re.fullmatch(r"section-[0-9]+:p[0-9]+:w[0-9]+:i[0-9]+", interval_id) or view not in {"overview","detail"}:
                return self.error_json(404, "Кадр интервала не найден.")
            suffix = "-focus-detail.png" if view == "detail" else "-focus.png"
            filename = interval_id.replace(":", "-") + suffix
            return self.file(folder/"analysis/request/panels"/filename, "image/png")
        if resource == "image":
            try:
                index = int(parse_qs(target.query).get("section", ["0"])[0])
                manifest = read_json(folder/"analysis/extraction/manifest.json")
                if not 0 <= index < len(manifest["sections"]):
                    raise ValueError()
                return self.file(folder/"analysis/extraction"/manifest["sections"][index]["image"], "image/png")
            except (ValueError, IndexError, FileNotFoundError):
                return self.error_json(404, "Разрез не найден.")
        return self.error_json(404, "Файл не найден.")

    def do_POST(self):
        target = urlsplit(self.path)
        if target.path != "/api/jobs":
            return super().do_POST()
        # Same-origin browser requests only; a form on another website must not spend GPU/API resources.
        origin = urlsplit(self.headers.get("Origin", ""))
        if origin.scheme not in {"http", "https"} or origin.netloc != self.headers.get("Host"):
            return self.error_json(403, "Отправьте файл через форму этого приложения.")
        workflow = self.server.workflow
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 512*1024**2:
                raise ValueError("Предельный размер файла — 512 МиБ.")
            query = parse_qs(target.query)
            page = int(query.get("page", ["1"])[0])
            if page < 1:
                raise ValueError("Номер страницы начинается с 1.")
            name = Path(query.get("name", ["drawing"])[0]).name[:255]
            if Path(name).suffix.lower() not in {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
                raise ValueError("Выберите PDF, PNG, JPEG или TIFF.")
            vlm = query.get("vlm", ["1"])[0]
            if vlm not in {"0", "1"}:
                raise ValueError("Параметр vlm принимает 0 или 1.")
            options = {"method": query.get("method", ["unet"])[0], "vlm": vlm == "1"}
            options["series"] = int(query.get("series", ["0"])[0])
            options["raster"] = int(query["raster"][0]) if "raster" in query else None
            options["reader"] = query.get("reader", [DEFAULT_READER])[0]
            if (options["series"] not in (0, 1, 2, 3) or options["reader"] not in {"overview", "develop"}
                    or (options["raster"] is not None and options["raster"] < 1)):
                raise ValueError("Проверьте номер исходной папки, способ распознавания пород и номер растра.")
            if not options["vlm"]:
                options["reader"] = "local"
            workflow.validate_options(options)
        except ValueError as error:
            return self.error_json(400, str(error))
        if not workflow.pending.acquire(blocking=False):
            return self.error_json(429, "Очередь заполнена. Повторите после завершения текущего прогона.")
        folder = workflow.output/uuid4().hex
        try:
            (folder/"input").mkdir(parents=True)
            drawing = folder/"input"/name
            with drawing.open("wb") as stream:
                remaining = size
                while remaining:
                    block = self.rfile.read(min(remaining, 1024**2))
                    if not block:
                        raise ValueError("Загрузка прервалась.")
                    stream.write(block)
                    remaining -= len(block)
            update(folder, state="queued", message="Чертёж принят в обработку.", options=options, filename=name)
            threading.Thread(target=workflow.run, args=(folder, drawing, page, options), daemon=True).start()
        except (OSError, ValueError):
            workflow.pending.release()
            return self.error_json(400, "Не удалось сохранить загрузку.")
        return self.json(202, {"id": folder.name})
