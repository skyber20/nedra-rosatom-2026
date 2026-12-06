"""Read lithology by visual IDs using the provider's multimodal Responses API."""

from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import os
import ssl
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener
from tempfile import NamedTemporaryFile

from PIL import Image
from .legend_reference import SERIES_CATALOGS, request_reference
from .records import read_json
from .records import sha256 as file_hash, write_json

PROMPT = """На первой картинке эталоны геологических узоров с кодами, на второй строки с фрагментами разреза.
Для каждой строки сравни форму, комбинацию, ориентацию и плотность печатных чёрных знаков с эталонами. Игнорируй надписи, окраску, каротаж и технические линии. Один составной узор может содержать несколько разных знаков. Если видны только фон или неполный знак и несколько кодов подходят, верни null. Если внутри слоя отчётливо видны две разные литологии, верни null и mixed=true. Для каждого ID верни один код и короткое наблюдение о видимых знаках."""

OVERVIEW_PROMPT = """Первое изображение — легенда с ID. На втором каждая строка — один интервал скважины.
Фиолетовая А указывает, где ствол входит в слой, Б — где выходит. Определи породу между этими отметками.
Проследи тот же слой вбок между его границами до целых печатных знаков. Сопоставь их форму, ориентацию и сочетание с легендой.
Подписи, ствол, каротаж, цветные линии и пометки А/Б не определяют породу. Верни код и кратко назови видимый признак.
Если по видимым признакам нельзя выбрать один код, верни null. Если внутри интервала явно две породы, верни null и mixed=true."""

LOCAL_MODEL = "OpenCV"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def load_config(path, *, offline=False):
    if offline:
        return {"VLM_MODEL": LOCAL_MODEL, "reader": "local"}
    env = {}
    if path:
        for line in Path(path).read_text().splitlines():
            key, sep, val = line.strip().partition("=")
            if sep and key in {"VLM_BASE_URL", "VLM_MODEL", "VLM_API_KEY"}:
                env[key] = val.strip().strip("\"'")
    for key in ("VLM_BASE_URL", "VLM_MODEL", "VLM_API_KEY"):
        if os.getenv(key):
            env[key] = os.environ[key]
    missing = [
        key for key in ("VLM_BASE_URL", "VLM_MODEL", "VLM_API_KEY") if not env.get(key)
    ]
    if not env and path is None:
        return {"VLM_MODEL": LOCAL_MODEL, "reader": "local"}
    if missing:
        raise ValueError("Для подключения к VLM задайте " + ", ".join(missing))
    return env


def id_legend(directory, legend):
    entries, resource = request_reference(directory, legend)
    if not resource or entries is None:
        raise ValueError("Для сравнения по ID нужен проверенный коллаж")
    path, digest = resource
    if file_hash(path) != digest:
        raise ValueError("Изменились печатные образцы легенды")
    if legend.get("kind") == "combined-id-atlas":
        return path.read_bytes(), [e["code"] for e in entries]
    packaged = SERIES_CATALOGS.get((legend["source_sha256"], legend["page"]))
    if not packaged or read_json(packaged)["swatches"]["sha256"] != digest:
        raise ValueError("Неизвестная компоновка коллажа")
    with Image.open(path) as src:
        rows = (len(entries) + 3) // 4
        if src.size != (1088, 167 * rows):
            raise ValueError("Изменился формат ячеек коллажа")
        out = Image.new("RGB", (1088, 105 * rows), "white")
        for r in range(rows):
            out.paste(src.crop((0, 167 * r, src.width, 167 * r + 105)), (0, 105 * r))
    data = BytesIO()
    out.save(data, format="PNG")
    return data.getvalue(), [entry["code"] for entry in entries]


def row_prompt(prompt, ids):
    return prompt + "\nID строк по порядку: " + ", ".join(ids)


def atomic_record(path, value):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        write_json(temp, value)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def classify(config, reference, fragments, ids, codes, *, prompt=PROMPT, timeout=90):
    # Opaque short row identifiers also keep the generated response small.
    props = {
        "id": {"type": "string", "enum": ids},
        "code": {"type": ["string", "null"], "enum": [*codes, None]},
        "seen": {"type": "string"},
        "mixed": {"type": "boolean"},
    }
    item = {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {"rows": {"type": "array", "items": item}},
        "required": ["rows"],
        "additionalProperties": False,
    }
    prompt = row_prompt(prompt, ids)
    content = [{"type": "input_text", "text": prompt}]
    for data in (reference, fragments):
        content.append(
            {
                "type": "input_image",
                "image_url": "data:image/png;base64," + b64encode(data).decode(),
            }
        )
    def parse(value):
        rows = value["rows"]
        if sorted(r["id"] for r in rows) != sorted(ids) or any(
                r["code"] not in [*codes, None] or not isinstance(r["mixed"], bool)
                or not isinstance(r["seen"], str) for r in rows):
            raise ValueError("Ответ не покрыл переданные строки или содержит посторонний код")
        return rows

    rows, audit = responses(config, content, schema, "lithologies", timeout, parse)
    return {**audit, "rows": rows, "image_hashes": [sha256(img).hexdigest() for img in (reference, fragments)],
            "prompt_sha256": sha256(prompt.encode()).hexdigest()}


def responses(config, content, schema, name, timeout, parse):
    model = config["VLM_MODEL"]
    payload = {
        "model": model,
        "temperature": 0,
        "reasoning": {"effort": "none"},
        "input": [{"role": "user", "content": content}],
        "text": {
            "format": {
                "type": "json_schema",
                "name": name,
                "strict": True,
                "schema": schema,
            }
        },
    }
    base = config["VLM_BASE_URL"].rstrip("/")
    if not base.startswith("https://"):
        raise ValueError("Для API с ключом требуется HTTPS")
    req = Request(
        base + "/responses",
        data=json.dumps(payload, ensure_ascii=False).encode(),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + config["VLM_API_KEY"],
        },
    )
    start = time.perf_counter()
    attempts = []
    context = ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        pass
    else:
        context.load_verify_locations(certifi.where())
    opener = build_opener(NoRedirect, HTTPSHandler(context=context))
    for attempt in range(3):
        try:
            with opener.open(req, timeout=timeout) as response:
                response = json.load(response)
            chunks = [
                c["text"]
                for msg in response["output"]
                for c in msg.get("content", [])
                if c["type"] == "output_text"
            ]
            result = parse(json.loads("".join(chunks)))
            break
        except (HTTPError, URLError, TimeoutError, ValueError, KeyError, TypeError) as error:
            status = getattr(error, "code", None)
            attempts.append({"error": type(error).__name__, "status": status})
            if attempt == 2 or (
                status is not None and status not in {408, 429, 500, 502, 503, 504}
            ):
                raise
            time.sleep(0.5 * (2**attempt))
    return result, {
        "seconds": time.perf_counter() - start,
        "model": response["model"],
        "usage": response["usage"],
        "response_id": response["id"],
        "attempt_errors": attempts,
        "reasoning_effort": "none",
    }


def label_request(directory, output, config, *, workers=4, timeout=30, audit=None):
    from concurrent.futures import ThreadPoolExecutor
    from .legend_vlm import (
        RESULT_SCHEMA,
        _detail_photo,
        _review_internal_lines,
        validate_result,
    )
    from base64 import b64decode

    if workers < 1 or timeout <= 0 or output.exists():
        raise ValueError(
            "Проверьте число исполнителей, тайм-аут и новый путь результата"
        )
    started = time.perf_counter()
    request = read_json(directory / "request.json")
    digest = file_hash(directory / "request.json")
    reference, codes = id_legend(directory, request["legend"])
    if audit:
        audit.mkdir(parents=True, exist_ok=True)
    tasks = [
        (well, batch)
        for well in request["wells"]
        for batch in well["panels"]["batches"]
    ]

    def run(job):
        well, batch = job
        ids = batch["interval_ids"]
        keys = {row.rsplit(":", 1)[1]: row for row in ids}
        calls = []

        def ask(view, short_ids, data, prompt):
            name = Path(batch["image"]).stem + "-" + view + ".json"
            saved = audit / name if audit else None
            signature = {
                "request_sha256": digest,
                "requested_model": config["VLM_MODEL"],
                "provider_url": config.get("VLM_BASE_URL"),
                "reasoning_effort": "none",
                "image_hashes": [
                    sha256(reference).hexdigest(),
                    sha256(data).hexdigest(),
                ],
                "prompt_sha256": sha256(
                    row_prompt(prompt, short_ids).encode()
                ).hexdigest(),
            }
            call = read_json(saved) if saved and saved.exists() else {}
            if all(call.get(k) == v for k, v in signature.items()) and "rows" in call:
                call["cache_hit"] = True
            else:
                call = classify(
                    config,
                    reference,
                    data,
                    short_ids,
                    codes,
                    prompt=prompt,
                    timeout=timeout,
                )
                call.update(
                    signature,
                    retry=view == "detail",
                    ids=[keys[i] for i in short_ids],
                    well=well["number"],
                    cache_hit=False,
                )
                if saved:
                    atomic_record(saved, call)
            calls.append(call)
            return {r["id"]: r for r in call["rows"]}

        primary = batch.get("adaptive", batch)
        path = directory / primary["image"]
        if file_hash(path) != primary["sha256"]:
            raise ValueError("Изменились фрагменты")
        try:
            ans = ask("primary", list(keys), path.read_bytes(), OVERVIEW_PROMPT if batch.get("overview") else PROMPT)
        except (URLError, TimeoutError, ValueError, KeyError) as error:
            if not batch.get("overview"):
                raise
            from .alternate_readers import local_rows, saved_stroke_board
            from .canny_lithology import legend_strokes
            png, observed = saved_stroke_board(directory, request, well, ids)
            rows = local_rows(png, observed, codes, legend_strokes(reference, tuple(codes)))
            failure = type(error).__name__
            for row in rows:
                row["provider_error"] = failure
            return rows, [{"well": well["number"], "ids": ids, "fallback": LOCAL_MODEL,
                           "error": failure, "status": getattr(error, "code", None)}]
        if "adaptive" in batch:
            blank = {
                i["id"]
                for i in well["intervals"]
                if i.get("adaptive_texture_boxes_px") == []
            }
            for short_id, full_id in keys.items():
                if full_id in blank and (
                    ans[short_id]["code"] or ans[short_id]["mixed"]
                ):
                    ans[short_id] = {
                        "id": short_id,
                        "code": None,
                        "mixed": False,
                        "seen": "В безопасных границах интервала фрагмент отсутствует.",
                    }
        detail = batch.get("detail", {})
        pending = [
            i
            for i in keys
            if ans[i]["code"] is None
            and not ans[i]["mixed"]
            and keys[i] in detail.get("interval_ids", [])
        ]
        if pending:
            data_url = _detail_photo(directory, detail, [keys[i] for i in pending])[
                "image_url"
            ]["url"]
            revisited = ask(
                "detail",
                pending,
                b64decode(data_url.split(",", 1)[1]),
                PROMPT
                + "\nКаждая ячейка второй картинки показывает тот же интервал по полной высоте.",
            )
            for i, r in revisited.items():
                if r["code"] or r["mixed"]:
                    ans[i] = r
        result = [
            {
                "interval_id": v,
                "code": None if ans[k]["mixed"] else ans[k]["code"],
                "mixed_lithology": ans[k]["mixed"],
                "geometry_review": ans[k]["mixed"],
                "evidence": ans[k]["seen"].strip() or "Нет различимого знака.",
            }
            for k, v in keys.items()
        ]
        return result, calls

    rows, calls = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result, batch_calls in pool.map(run, tasks):
            rows.extend(result)
            calls.extend(batch_calls)
    _review_internal_lines(directory, request, rows)
    result = validate_result(
        directory,
        {
            "schema": RESULT_SCHEMA,
            "request_sha256": digest,
            "producer": config["VLM_MODEL"],
            "reasoning_effort": "none",
            "legend": request["legend"]["entries"],
            "labels": rows,
        },
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".json", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        write_json(tmp, result)
        if audit:
            atomic_record(
                audit / "batches.json",
                {
                    "request_sha256": digest,
                    "labels_sha256": file_hash(tmp),
                    "provider": config["VLM_MODEL"],
                    "seconds": time.perf_counter() - started,
                    "calls": calls,
                },
            )
        os.link(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    return result
