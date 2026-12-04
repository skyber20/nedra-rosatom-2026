import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import httpx
from pypdf.errors import PdfReadError

from geovlm.config import Settings
from geovlm.extraction.client import VisionClient
from geovlm.extraction.images import ImageSources
from geovlm.extraction.runner import run
from geovlm.storage import read_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Один VLM-запрос на цветной растр разреза")
    parser.add_argument("--input", type=Path, required=True, help="Изображение, PDF со сканами или папка")
    parser.add_argument("--legend", type=Path, required=True, help="Изображение легенды или PDF")
    parser.add_argument("--legend-page", type=int, help="Страница PDF с легендой, начиная с 1")
    parser.add_argument("--legend-image", type=int, help="Номер встроенного растра на странице легенды")
    parser.add_argument("--pages", help="Страницы входного PDF, например 2,12,15-17")
    parser.add_argument("--catalog", type=Path, help="Необязательный JSON-словарь ID пород → название")
    parser.add_argument("--env-file", type=Path, help="Файл параметров, по умолчанию .env из текущей папки")
    parser.add_argument("--model", help="Переопределить VLM_MODEL для этого прогона")
    parser.add_argument("--jobs", type=int, help="Одновременные запросы к разным листам")
    parser.add_argument("--output", type=Path, help="Новая папка прогона, по умолчанию runs/<уникальный ID>")
    args = parser.parse_args()
    started = perf_counter()
    try:
        settings = Settings.load(args.env_file, args.model, args.jobs)
        catalog = read_json(args.catalog) if args.catalog else {}
        if not isinstance(catalog, dict) or not all(isinstance(v, str) and v for v in catalog.values()):
            raise ValueError("Каталог должен быть JSON-объектом ID → название породы")
        headers = {"Authorization": f"Bearer {settings.api_key.get_secret_value()}"} if settings.api_key else {}
        with ExitStack() as stack:
            sources = ImageSources(stack)
            legend = sources.legend(args.legend, args.legend_page, args.legend_image)
            legend_raster = sources.read(legend)
            cases = [case for case in sources.cases(args.input, args.pages) if case != legend]
            http = stack.enter_context(httpx.Client(headers=headers, timeout=settings.timeout_seconds))
            client = VisionClient(http, settings, legend_raster, catalog)
            _, stats = run(sources, cases, legend, legend_raster, client, args.output, started)
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return int(stats["failed"] > 0)
    except (ValueError, OSError, PdfReadError) as exc:
        parser.exit(2, f"{exc}\n")
