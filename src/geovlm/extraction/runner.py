import json
import platform
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from importlib.metadata import version
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import uuid4

from pydantic import ValidationError

from geovlm.storage import write_json

from .client import VisionClient, content_from
from .images import ImageSources, Raster, Source
from .measurements import normalize
from .schema import SheetExtraction


def _error_message(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        errors = exc.errors(include_input=False, include_url=False)
        return "; ".join(f"{e['loc']}: {e['type']}" for e in errors[:5])
    return f"{type(exc).__name__}: {str(exc)[:500]}"


def _extract(case_dir: Path, metadata: dict, raster: Raster, client: VisionClient, started: float) -> dict:
    try:
        metadata["raster"] = raster.metadata()
        request_start = perf_counter()
        try:
            response = client.request(raster)
        finally:
            metadata["request_seconds"] = perf_counter() - request_start
        metadata["http_status"] = response.status_code
        body = response.text
        secret = client.settings.api_key
        if secret and secret.get_secret_value() in body:
            body = body.replace(secret.get_secret_value(), "[REDACTED]")
        (case_dir / "response.txt").write_text(body, encoding="utf-8")
        response.raise_for_status()
        envelope = json.loads(body)
        metadata["returned_model"] = envelope.get("model")
        usage = envelope.get("usage") or {}
        metadata["usage"] = usage
        inp, out = usage.get("prompt_tokens"), usage.get("completion_tokens")
        in_rate, out_rate = client.settings.input_usd_per_million, client.settings.output_usd_per_million
        if None not in (inp, out, in_rate, out_rate):
            metadata["estimated_usd"] = (inp * in_rate + out * out_rate) / 1_000_000
        sheet = SheetExtraction.model_validate_json(content_from(envelope))
        write_json(case_dir / "observations.json", sheet.model_dump())
        rows = normalize(sheet, raster.width, raster.height, client.catalog)
        write_json(case_dir / "rows.json", rows)
        metadata.update(status="ok", wells=len(rows["rows"]), issues=len(rows["issues"]))
    except Exception as exc:
        metadata.update(status="failed", error=_error_message(exc))
    metadata["seconds"] = perf_counter() - started
    write_json(case_dir / "meta.json", metadata)
    return metadata


def _stats(items: list[dict], elapsed: float) -> dict:
    durations = sorted(x["seconds"] for x in items)
    costs = [x.get("estimated_usd") for x in items]
    successful = sorted(x["seconds"] for x in items if x["status"] == "ok")
    successes = len(successful)
    return {
        "sheets": len(items), "succeeded": successes, "failed": len(items) - successes,
        "wall_seconds": elapsed, "successful_sheets_per_minute": 60 * successes / elapsed if elapsed else None,
        "p50_seconds": median(durations) if durations else None,
        "p95_seconds": durations[ceil(len(items) * 0.95) - 1] if items else None,
        "p95_success_seconds": successful[ceil(successes * 0.95) - 1] if successes else None,
        "estimated_usd": sum(costs) if costs and None not in costs else None,
    }


def run(sources: ImageSources, cases: list[Source], legend: Source, legend_raster: Raster,
        client: VisionClient, output: Path | None, started: float) -> tuple[Path, dict]:
    if not cases:
        raise ValueError("Нет изображений разрезов в выбранном входе")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = output or Path("runs") / f"{stamp}-{uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=False)
    (root / "cases").mkdir()
    settings = client.settings.model_dump(exclude={"api_key"})
    manifest = {"format_version": 1, "settings": settings, "legend": {**legend.metadata(), **legend_raster.metadata()},
                "catalog": client.catalog, "prompt_sha256": client.signature(),
                "runtime": {"python": platform.python_version(),
                            "packages": {name: version(name) for name in ("geosection-vlm", "pydantic", "httpx", "Pillow", "pypdf")}},
                "cases": [c.key for c in cases]}
    write_json(root / "run.json", manifest)
    print(f"Прогон: {root.resolve()}", flush=True)
    setup_seconds = perf_counter() - started
    results = []

    def report(item: dict):
        results.append(item)
        print(f"{item['case']}: {item['status']} {item['seconds']:.2f} с {item.get('error', '')}", flush=True)

    pending = set()
    with ThreadPoolExecutor(max_workers=client.settings.jobs) as pool:
        for case in cases:
            if len(pending) >= client.settings.jobs:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    report(future.result())
            case_dir = root / "cases" / case.key
            case_dir.mkdir()
            meta = {"case": case.key, "source": case.metadata()}
            begin = perf_counter()
            try:
                raster = sources.read(case)
            except Exception as exc:
                meta.update(status="failed", error=_error_message(exc), seconds=perf_counter() - begin)
                write_json(case_dir / "meta.json", meta)
                report(meta)
                continue
            pending.add(pool.submit(_extract, case_dir, meta, raster, client, begin))
        for future in pending:
            report(future.result())
    stats = _stats(results, perf_counter() - started)
    stats["setup_seconds"] = setup_seconds
    write_json(root / "run.json", {**manifest, "summary": stats})
    return root, stats
