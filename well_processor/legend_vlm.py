"""VLM для чтения печатной легенды и сопоставления текстур интервалов."""

import base64
from hashlib import sha256 as bytes_hash
from io import BytesIO
import json
from math import ceil
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .legend_reference import (CATALOG_SCHEMA, UnsupportedLegendLayout, check_catalog_entries,
                               compact_swatch_png, legend_codes, read_catalog, request_reference)
from .records import read_json, sha256


RESULT_SCHEMA = "nedra/develop-labels-v1"


class VLMError(ValueError):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind

LEGEND_PROMPT = """Прочитай условные обозначения геологического разреза.
Перепиши только литологии, у которых видны знак и надпись. Сохрани составные названия.
Для разных знаков заведи разные коды L01, L02 и т.д. В поле pattern опиши штриховку
или знаки, видимые в образце. Отметки уровней, каротаж, рудные контуры, границы,
разломы и прочие технические символы не являются литологиями.
Верни JSON вида {"legend":[{"code":"L01","name":"...","pattern":"..."}]}. """


def _object(content):
    value = content.strip()
    if value.startswith("```") and value.endswith("```"):
        value = value.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(value)


class ImageEvidenceError(ValueError):
    """The image identified by the prepared request is missing or has changed."""


def verified_png(root, name, digest):
    try:
        data = (root / name).read_bytes()
    except FileNotFoundError as error:
        raise ImageEvidenceError(f"Нет подготовленного изображения: {name}") from error
    if bytes_hash(data).hexdigest() != digest:
        raise ImageEvidenceError(f"Изображение изменилось после подготовки: {name}")
    return data


def _photo(root, name, digest):
    return _png_content(verified_png(root, name, digest))


def _png_content(data):
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}


def _chat(endpoint, model, key, content, timeout, *, reasoning_effort=None):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0}
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    responses = urlsplit(endpoint).hostname == "api.tf.selcloud.ru"
    if responses:
        converted = [{"type": "input_text", "text": item["text"]} if item["type"] == "text" else
                     {"type": "input_image", "image_url": item["image_url"]["url"]} for item in content]
        body = {"model": model, "input": [{"role": "user", "content": converted}], "temperature": 0,
                "reasoning": {"effort": reasoning_effort or "none"}, "max_output_tokens": 8192,
                "text": {"format": {"type": "json_object"}}}
    request = Request(endpoint.rstrip("/") + ("/responses" if responses else "/chat/completions"),
                      data=json.dumps(body, ensure_ascii=False).encode(), headers=headers, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        raise VLMError("http_error", f"Сервер VLM вернул HTTP {error.code}.") from error
    except (TimeoutError, URLError, ConnectionError) as error:
        raise VLMError("connection_failed", "Соединение с сервером VLM не установлено или прервано по тайм-ауту.") from error
    try:
        if responses:
            aliases = {"deepseek-v4.1-flash-1017", "deepseek-v4-1-flash-1017"} if model in {
                "deepseek-v4.1-flash-1017", "deepseek-v4-1-flash-1017"} else {model}
            if result.get("status") != "completed" or result.get("model") not in aliases:
                raise ValueError("VLM не завершила ответ или вернула другую модель")
            texts = [p["text"] for m in result.get("output", []) if m.get("type") == "message"
                     for p in m.get("content", []) if p.get("type") == "output_text"]
            if len(texts) != 1:
                raise ValueError("Ожидался один JSON-ответ VLM")
            return _object(texts[0])
        return _object(result["choices"][0]["message"]["content"])
    except (IndexError, KeyError, TypeError, AttributeError, ValueError) as error:
        raise VLMError("invalid_response", "VLM вернула неполный или некорректный JSON-ответ.") from error


def _labels(rows, allowed_ids, codes):
    seen = set()
    for row in rows:
        interval = row.get("interval_id")
        if interval not in allowed_ids or interval in seen:
            raise ValueError(f"Неизвестный или повторный интервал в ответе VLM: {interval}")
        code = row.get("code")
        if "code" not in row or (code is not None and (not isinstance(code, str) or code not in codes)):
            raise ValueError(f"Код литологии интервала {interval} отсутствует в прочитанной легенде")
        if not isinstance(row.get("evidence"), str) or not row["evidence"].strip():
            raise ValueError(f"VLM должен указать основание для интервала {interval}")
        if not isinstance(row.get("geometry_review", False), bool):
            raise ValueError(f"geometry_review интервала {interval} должен быть boolean")
        mixed = row.get("mixed_lithology", False)
        if not isinstance(mixed, bool) or (mixed and (code is not None or not row.get("geometry_review"))):
            raise ValueError(f"Смешанный интервал {interval} требует проверки геометрии и пустого кода")
        seen.add(interval)
    if seen != allowed_ids:
        raise ValueError("В VLM-ответе нужны все запрошенные ID интервалов, включая неопределённые")


def _model_labels(rows, ids, codes):
    """An invented code leaves just that interval open for review."""
    checked = []
    for row in rows:
        code = row.get("code")
        if code is not None and (not isinstance(code, str) or code not in codes):
            row = {**row, "code": None, "evidence": "Модель вернула код вне справочника легенды."}
        if "mixed_lithology" in row and not isinstance(row["mixed_lithology"], bool):
            raise ValueError("mixed_lithology интервала должен быть boolean")
        if row.get("mixed_lithology"):
            row = {**row, "code": None, "geometry_review": True}
        checked.append(row)
    _labels(checked, set(ids), codes)
    return checked


def validate_result(root, result):
    path = root / "request.json"
    request = read_json(path)
    if request.get("schema") != "nedra/develop-request-v1":
        raise ValueError("Неизвестный формат запроса develop")
    if result.get("schema") != RESULT_SCHEMA or result.get("request_sha256") != sha256(path):
        raise ValueError("Ответ VLM относится к другому запросу")
    if not isinstance(result.get("producer"), str) or not result["producer"].strip():
        raise ValueError("Укажите модель или источник разбора легенды")
    legend, _ = request_reference(root, request["legend"])
    if legend is None:
        legend = result["legend"]
    else:
        check_catalog_entries(result["legend"], legend)
    codes = legend_codes(legend)
    _labels(result["labels"], {item["id"] for well in request["wells"] for item in well["intervals"]}, codes)
    names = {entry["code"]: entry["name"] for entry in legend}
    return {**result, "legend": legend,
            "labels": [{**row, "name": names.get(row["code"])} for row in result["labels"]]}


def _internal_line(image, shaft_x, roof_y, base_y):
    """Find a long, nearly horizontal dark rule inside an interval on its native raster."""
    import numpy as np

    x = round(shaft_x)
    y0, y1 = max(1, ceil(roof_y) + 8), min(image.height - 1, int(base_y) - 7)
    if y1 <= y0 or x < 110 or x + 111 > image.width:
        return None
    crop = np.asarray(image.crop((x - 110, y0 - 1, x + 111, y1 + 1)).convert("RGB"))
    darkest, brightest = crop.min(axis=2), crop.max(axis=2)
    ink = (brightest < 120) & (brightest - darkest < 35)
    # Exclude the shaft, nearby logging curves and isolated short hatch marks.
    neighbourhood = ink[:-2] | ink[1:-1] | ink[2:]
    coverage = np.minimum(neighbourhood[:, :85].mean(axis=1), neighbourhood[:, -85:].mean(axis=1))
    indices = np.flatnonzero(coverage >= .85)
    for cluster in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
        if 0 < cluster.size <= 7:
            return int(round(float(cluster.mean()))) + y0
    return None


def _review_internal_lines(root, request, rows):
    """A crossing line is grounds for checking the geometry before publishing a single rock."""
    from PIL import Image

    by_id = {row["interval_id"]: row for row in rows}
    for well in request["wells"]:
        panels = well["panels"]
        if not any(batch.get("interval_strips") for batch in panels["batches"]):
            continue
        left, top, right, bottom = panels["context_source_bbox_px"]
        header = panels["context_header_px"]
        with Image.open(BytesIO(verified_png(root, panels["context"], panels["context_sha256"]))) as context:
            source = context.crop((0, header, right - left, header + bottom - top))
            for interval in well["intervals"]:
                x, _ = interval["texture_center_px"]
                roof, base = (interval[key]["source_px"][1] - top for key in ("top", "bottom"))
                line = _internal_line(source, x - left, roof, base)
                if line is None:
                    continue
                row = by_id[interval["id"]]
                if row["code"] is not None:
                    row["vlm_candidate_code"] = row["code"]
                y = top + line
                row.update(code=None, geometry_review=True, internal_line_source_y_px=y,
                           evidence=f"Внутри интервала видна протяжённая линия при Y={y} пикс. "
                                    f"Требуется проверка границы. {row['evidence']}")
    return rows


FOCUS_LIMIT = 4
FOCUS_PROMPT = """Уточни один интервал скважины. Первая картинка — легенда с ID. На второй фиолетовым
отмечен нужный ствол. A — вход в слой, B — выход. Проследи тот же слой влево или вправо между
кровлей и подошвой до целого печатного знака. Боковой пунктир ограничивает область подсказки.
Если есть третья картинка, на ней увеличены исходные пиксели внутри этих границ без разметки.
Соседние стволы, вода, цвет заливки и каротаж не определяют породу. Сравни целые знаки с легендой,
включая мелкие кольца и разрывы штрихов. Выбери код и укажи видимый признак. Если знак неразличим,
верни null. Если через ствол между A и B проходит граница двух разных пород, укажи mixed_lithology=true
и geometry_review=true. Ответ — объект labels с одной строкой для указанного interval_id."""


def _review_focus(args, request, rows, images, legend, codes, key, effort, chat, workers):
    """Keep the batched decision and spend one bounded parallel round on eligible intervals."""
    from concurrent.futures import ThreadPoolExecutor
    by_id = {i["id"]: i["focus"] for w in request["wells"] for i in w["intervals"] if "focus" in i}
    pending = []
    for row in rows:
        card = by_id.get(row["interval_id"])
        if not card:
            continue
        if card["thin"] and not card["readable"]:
            if row["code"] is not None:
                row["vlm_candidate_code"] = row["code"]
            row.update(code=None, focus_status="thin_without_marks",
                       evidence="На стволе слой не толще 3 пикселей. На прослеженных участках не найдено достаточно целых знаков. "
                                + row["evidence"])
            continue
        if row.get("mixed_lithology") or row.get("geometry_review") or row.get("provider_error"):
            continue
        if card["thin"] and row["code"] is not None:
            row["vlm_candidate_code"] = row["code"]
            row.update(code=None, focus_status="thin_pending",
                       evidence="Тонкий интервал требует проверки по видимой части слоя сбоку. "+row["evidence"])
        if row["code"] is None:
            pending.append((row, card))
    if not pending or not images:
        return
    pending.sort(key=lambda pair: (not pair[1]["thin"], "detail" not in pair[1]))
    pending = pending[:FOCUS_LIMIT]
    signs = json.dumps([{"id":e["code"],"знак":e.get("pattern","")} for e in legend], ensure_ascii=False)

    def ask(pair):
        row, card = pair
        prompt = FOCUS_PROMPT+"\ninterval_id="+row["interval_id"]+"\nСправочник: "+signs
        content = [{"type":"text","text":prompt}, *images, _photo(args.request,card["image"],card["sha256"])]
        if "detail" in card:
            zoom = card["detail"]
            content.append(_photo(args.request,zoom["image"],zoom["sha256"]))
        try:
            result = chat(args.endpoint,args.model,key,content,args.timeout,reasoning_effort=effort)
            checked = _model_labels(result["labels"],[row["interval_id"]],codes)[0]
        except (OSError,ValueError,TypeError,KeyError,AttributeError):
            row["focus_status"] = "unavailable"
            return
        row["focus_status"] = "inconclusive"
        if checked["code"] is not None or checked.get("geometry_review"):
            row["primary_evidence"] = row["evidence"]
            row.update(checked, texture_sample="focused_interval")
            if checked.get("geometry_review"):
                if row["code"] is not None:
                    row["vlm_candidate_code"] = row["code"]
                row["code"] = None
            row["focus_status"] = "review" if row["code"] is None else "identified"

    if len(pending) == 1 or workers == 1:
        for pair in pending:
            ask(pair)
    else:
        with ThreadPoolExecutor(max_workers=min(workers,len(pending))) as pool:
            list(pool.map(ask,pending))


def label(args, *, chat=None):
    endpoint = urlsplit(args.endpoint)
    mode = getattr(args, "visual_ids", None)
    effort = getattr(args, "reasoning_effort", None)
    if mode is None and chat is None and endpoint.hostname == "api.tf.selcloud.ru" and effort in (None, "none"):
        from .legend_reference import is_card_layout
        portal = read_json(args.request / "request.json")["legend"]
        mode = (args.model.replace(".", "-") == "deepseek-v4-1-flash-1017"
                and is_card_layout(portal, portal.get("swatches", {}).get("sha256")))
    if mode:
        if effort not in (None, "none"):
            raise ValueError("Для визуальных ID используется reasoning none")
        from .visual_reader import label_request
        workers = getattr(args, "workers", None)
        return label_request(args.request,args.output,{"VLM_BASE_URL":args.endpoint,"VLM_MODEL":args.model,
                            "VLM_API_KEY":getattr(args,"api_key",None) or os.environ.get("VLM_API_KEY") or os.environ["SELECTEL_API_KEY"]},workers=3 if workers is None else workers,timeout=args.timeout)
    chat = _chat if chat is None else chat
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.query or endpoint.fragment:
        raise ValueError("Укажите базовый HTTP(S) URL VLM, обычно с /v1")
    if args.timeout <= 0:
        raise ValueError("Тайм-аут должен быть положительным")
    if args.output.exists():
        raise FileExistsError(f"Файл уже существует: {args.output}")
    path = args.request / "request.json"
    request = read_json(path)
    portal = request["legend"]
    key = getattr(args, "api_key", None) or os.environ.get("VLM_API_KEY") or os.environ.get("SELECTEL_API_KEY")
    effort = getattr(args, "reasoning_effort", None)
    legend, swatch = request_reference(args.request, portal)
    reference_images = []
    reference_hint = ""
    if swatch is not None:
        path_to_swatch, digest = swatch
        png = verified_png(path_to_swatch.parent, path_to_swatch.name, digest)
        try:
            png = compact_swatch_png(portal, len(legend), png, digest)
        except UnsupportedLegendLayout:
            pass  # Keep a project-supplied image intact when its card coordinates are unknown.
        reference_images.append(_png_content(png))
        reference_hint = ("Первое изображение содержит исходные образцы штриховки с кодами. "
                          "Сверяй ориентацию штрихов, плотность точек и сочетания знаков. "
                          "Если видимые признаки подходят нескольким кодам, ставь null.\n")
    elif legend is None:
        image = _photo(args.request, portal["image"], portal["sha256"])
        reference_images.append(image)
        legend = chat(args.endpoint, args.model, key,
                       [{"type": "text", "text": LEGEND_PROMPT}, image], args.timeout, reasoning_effort=effort)["legend"]
    codes = legend_codes(legend)
    legend_text = json.dumps(legend, ensure_ascii=False)

    def read_batch(job):
        well, batch = job
        panels = well["panels"]
        ids = batch["interval_ids"]
        prompt = """Привяжи пиксели по обе стороны ствола к указанной легенде.
На панели iNN соответствует хвосту ID интервала. В высоких интервалах два фрагмента на одной стороне
вырезаны из разных уровней той же области. Сверяй редкие печатные значки и штриховку, обращаясь
к участкам того же слоя на полосе контекста. Номера скважин, отметки воды, каротаж, шкалы и
рудные контуры являются техническими данными. При смешанном или неразличимом узоре поставь null.
Сохрани порядок/границы, даже для тонких интервалов.
Если начало или конец интервала совпадает со знаком уровня воды, рудным контуром или иной
технической линией, отметь geometry_review=true и назови знак. Геометрию оставь без изменений.
Ответь JSON: {"labels":[{"interval_id":"полный ID","code":"точный код из списка или null","evidence":"видимое основание",
"geometry_review":false}]}.
У неопределённого интервала code должен быть JSON null. Верни только код позиции.
Название подставляет программа дословно из справочника.
""" + reference_hint + "Легенда: " + legend_text + "\nID: " + json.dumps(ids)
        strips = batch.get("interval_strips")
        if strips is not None:
            overview = _photo(args.request, strips["image"], strips["sha256"])
            prompt += ("\nНа широкой панели каждая строка подписана своим iNN. Две пары малиновых "
                       "засечек у ствола показывают кровлю и подошву именно этой строки. "
                       "На последней панели тот же интервал увеличен. Определи узор между засечками, "
                       "проследи кровлю и подошву в стороны по наклонным печатным линиям. "
                       "Сверь верхнюю и нижнюю части внутри слоя: если между ними видна граница "
                       "и по разные стороны от неё две разные породы, укажи mixed_lithology=true, "
                       "code=null, geometry_review=true и опиши оба узора. Несколько знаков, "
                       "перемешанных в одном печатном образце легенды, составляют одну литологию. "
                       "Если интервал уходит ниже видимого забоя или в нижний план, верни null "
                       "и geometry_review=true.")
        else:
            overview = _photo(args.request, panels["context"], panels["context_sha256"])
        patches = _photo(args.request, batch["image"], batch["sha256"])
        try:
            result = chat(args.endpoint, args.model, key,
                           [{"type": "text", "text": prompt}, *reference_images, overview, patches], args.timeout,
                           reasoning_effort=effort)
        except VLMError:
            raise
        except (OSError, ValueError) as error:
            raise ValueError(f"VLM, скважина {well['number'] or well['id']}: {error}") from error
        rows = _model_labels(result["labels"], ids, codes)
        details = batch.get("detail")
        if details is not None:
            covered = set(details["interval_ids"])
            pending = [r["interval_id"] for r in rows
                       if r["code"] is None and r["interval_id"] in covered and not r.get("mixed_lithology")
                       and (strips is None or not r.get("geometry_review"))]
            if pending:
                rows = _label_full_height(args, key, effort, reference_images, details,
                                          rows, pending, legend_text, codes, chat=chat)
        return rows

    def run_batch(job):
        try:
            return read_batch(job)
        except ImageEvidenceError:
            raise
        except (OSError, ValueError, KeyError) as error:
            recover = getattr(args, "on_batch_error", None)
            if recover is None:
                raise
            return recover(*job, error)

    jobs = [(well, batch) for well in request["wells"] for batch in well["panels"]["batches"]]
    workers = getattr(args, "workers", None)
    if workers is None:
        workers = 1
    if workers < 1:
        raise ValueError("Число параллельных батчей должно быть положительным")
    if workers == 1 or len(jobs) < 2:
        labels = [row for job in jobs for row in run_batch(job)]
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            labels = [row for batch_rows in pool.map(run_batch, jobs) for row in batch_rows]
    _review_internal_lines(args.request, request, labels)
    if getattr(args, "verify_printed_symbols", False):
        from .legend_reference import uses_first_catalog
        from .printed_symbols import verify_labels
        if uses_first_catalog(portal):
            verify_labels(request["wells"], labels)
    _review_focus(args, request, labels, reference_images, legend, codes, key, effort, chat, workers)
    result = {"schema": RESULT_SCHEMA, "request_sha256": sha256(path), "producer": args.model,
              "legend": legend, "labels": labels}
    if effort is not None:
        result["reasoning_effort"] = effort
    result = validate_result(args.request, result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"Разбор VLM  {args.output}")


def _detail_photo(root, details, pending):
    from PIL import Image

    if "tiles_xyxy" not in details:
        return _photo(root, details["image"], details["sha256"])
    tiles = details["tiles_xyxy"]
    with Image.open(BytesIO(verified_png(root, details["image"], details["sha256"]))) as source:
        boxes = [tiles[interval_id] for interval_id in pending]
        x0, y0, x1, y1 = boxes[0]
        width, height = x1 - x0, y1 - y0
        columns = min(2, len(boxes))
        scale = 2 if len(boxes) <= 2 else 1
        panel = Image.new("RGB", (columns*width*scale, ceil(len(boxes)/columns)*height*scale), "#f3f6f7")
        for i, box in enumerate(boxes):
            tile = source.crop(box)
            if scale > 1:
                tile = tile.resize((width*scale, height*scale), Image.Resampling.NEAREST)
            panel.paste(tile, ((i % columns)*width*scale, (i//columns)*height*scale))
    buffer = BytesIO()
    panel.save(buffer, format="PNG")
    return _png_content(buffer.getvalue())


def _label_full_height(args, key, effort, references, details, rows, pending, legend_text, codes, *, chat=None):
    chat = _chat if chat is None else chat
    prompt = """Проверь только указанные ID. Последнее изображение показывает непрерывные фрагменты
по всей высоте интервала слева и справа от ствола. Сверь редкие печатные знаки в этих фрагментах
с общей легендой. Технические линии воды и каротажа не определяют породу. При отсутствии
различимого литологического знака или неоднозначной связи с интервалом верни JSON null.
Ответь JSON вида {"labels":[{"interval_id":"полный ID","code":"код из легенды или null",
"evidence":"видимый печатный знак","geometry_review":false}]}.
""" + "Легенда: " + legend_text + "\nID: " + json.dumps(pending)
    detail = _detail_photo(args.request, details, pending)
    try:
        review = chat(args.endpoint, args.model, key,
                       [{"type": "text", "text": prompt}, *references, detail],
                       args.timeout, reasoning_effort=effort)["labels"]
        review = _model_labels(review, pending, codes)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"VLM, проверка по полной высоте: {error}", flush=True)
        return rows
    recovered = {row["interval_id"]: row for row in review
                 if row["code"] is not None or row.get("geometry_review")}
    merged = []
    for row in rows:
        detail_row = recovered.get(row["interval_id"])
        if detail_row is not None:
            row = dict(detail_row, texture_sample="full_height",
                       geometry_review=bool(row.get("geometry_review") or detail_row.get("geometry_review")))
        merged.append(row)
    return merged
