"""VLM для чтения печатной легенды и сопоставления текстур интервалов."""

import base64
import json
import os
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .records import read_json, sha256


RESULT_SCHEMA = "nedra/develop-labels-v1"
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


def _photo(root, name, digest):
    path = root / name
    if sha256(path) != digest:
        raise ValueError(f"Изображение изменилось после подготовки: {name}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}


def _chat(endpoint, model, key, content, timeout):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    request = Request(endpoint.rstrip("/") + "/chat/completions",
                      data=json.dumps(body, ensure_ascii=False).encode(), headers=headers, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        raise ValueError(f"VLM вернул HTTP {error.code}") from error
    try:
        return _object(result["choices"][0]["message"]["content"])
    except (IndexError, KeyError, TypeError, AttributeError, ValueError) as error:
        raise ValueError("VLM должен вернуть JSON в choices[0].message.content") from error


def _legend(entries):
    codes = set()
    for entry in entries:
        code = entry.get("code")
        if not isinstance(code, str) or not code.strip() or code in codes:
            raise ValueError("Коды литологий должны быть непустыми и уникальными")
        if any(not isinstance(entry.get(field), str) or not entry[field].strip() for field in ("name", "pattern")):
            raise ValueError(f"Запись {code} должна содержать название и описание печатного знака")
        codes.add(code)
    return codes


def _labels(rows, allowed_ids, codes):
    seen = set()
    for row in rows:
        interval = row.get("interval_id")
        if interval not in allowed_ids or interval in seen:
            raise ValueError(f"Неизвестный или повторный интервал в ответе VLM: {interval}")
        code = row.get("code")
        if "code" not in row or (code is not None and code not in codes):
            raise ValueError(f"Код литологии интервала {interval} отсутствует в прочитанной легенде")
        if not isinstance(row.get("evidence"), str) or not row["evidence"].strip():
            raise ValueError(f"VLM должен указать основание для интервала {interval}")
        if not isinstance(row.get("geometry_review", False), bool):
            raise ValueError(f"geometry_review интервала {interval} должен быть boolean")
        seen.add(interval)
    if seen != allowed_ids:
        raise ValueError("В VLM-ответе нужны все запрошенные ID интервалов, включая неопределённые")


def validate_result(root, result):
    path = root / "request.json"
    request = read_json(path)
    if request.get("schema") != "nedra/develop-request-v1":
        raise ValueError("Неизвестный формат запроса develop")
    if result.get("schema") != RESULT_SCHEMA or result.get("request_sha256") != sha256(path):
        raise ValueError("Ответ VLM относится к другому запросу")
    if not isinstance(result.get("producer"), str) or not result["producer"].strip():
        raise ValueError("Укажите модель или источник разбора легенды")
    codes = _legend(result["legend"])
    _labels(result["labels"], {item["id"] for well in request["wells"] for item in well["intervals"]}, codes)
    return result


def label(args):
    endpoint = urlsplit(args.endpoint)
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.query or endpoint.fragment:
        raise ValueError("Укажите базовый HTTP(S) URL VLM, обычно с /v1")
    if args.timeout <= 0:
        raise ValueError("Тайм-аут должен быть положительным")
    if args.output.exists():
        raise FileExistsError(f"Файл уже существует: {args.output}")
    path = args.request / "request.json"
    request = read_json(path)
    portal = request["legend"]
    image = _photo(args.request, portal["image"], portal["sha256"])
    key = os.environ.get("VLM_API_KEY")
    legend = _chat(args.endpoint, args.model, key,
                   [{"type": "text", "text": LEGEND_PROMPT}, image], args.timeout)["legend"]
    codes = _legend(legend)
    labels = []
    for well in request["wells"]:
        panels = well["panels"]
        context = _photo(args.request, panels["context"], panels["context_sha256"])
        for batch in panels["batches"]:
            ids = batch["interval_ids"]
            prompt = """Привяжи пиксели по обе стороны ствола к указанной легенде.
На панели iNN соответствует хвосту ID интервала. Учитывай соседние текстуры и близость к оси.
Сверяй печатные знаки и штриховку. Один цвет, подписи, линии шкал, каротаж и рудные контуры
недостаточны для определения породы. При смешанном или неразличимом узоре поставь null.
Сохрани порядок/границы, даже для тонких интервалов.
Если начало или конец интервала совпадает со знаком уровня воды, рудным контуром или иной
технической линией, отметь geometry_review=true и назови знак. Геометрию оставь без изменений.
Ответь JSON: {"labels":[{"interval_id":"полный ID","code":"L01 или null","evidence":"видимое основание",
"geometry_review":false}]}.
У неопределённого интервала code должен быть JSON null.
Легенда: """ + json.dumps(legend, ensure_ascii=False) + "\nID: " + json.dumps(ids)
            patches = _photo(args.request, batch["image"], batch["sha256"])
            result = _chat(args.endpoint, args.model, key,
                           [{"type": "text", "text": prompt}, image, context, patches], args.timeout)
            _labels(result["labels"], set(ids), codes)
            labels.extend(result["labels"])
        if panels["batches"]:
            print(f"VLM  {well['number'] or well['id']} — {len(well['intervals'])} интервалов", flush=True)
    result = {"schema": RESULT_SCHEMA, "request_sha256": sha256(path), "producer": args.model,
              "legend": legend, "labels": labels}
    validate_result(args.request, result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"Разбор VLM  {args.output}")
