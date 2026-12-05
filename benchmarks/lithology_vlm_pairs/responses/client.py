"""Strict, single-choice Responses API client for a native legend."""

import base64
import json
from time import perf_counter
from typing import Literal
from urllib.parse import urlsplit

import httpx
from pydantic import ConfigDict, Field, ValidationError, create_model

from ..run import MODEL, scrub

PROMPT = (
    "На первом изображении фрагмент одного слоя, на втором — образцы его легенды с ID. "
    "Выбери образец по форме и составу повторяющихся знаков. Учитывай точки, кружки, "
    "штрихи и углы, допускай различия масштаба, положения и толщины."
)
MODEL_IDS = {MODEL, "deepseek-v4-1-flash-1017"}


def choice_type(ids):
    ids = tuple(ids)
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("A legend needs distinct swatch IDs")
    return create_model(
        "LegendChoice", __config__=ConfigDict(extra="forbid", strict=True),
        id=(Literal[ids], Field(description="Один ID наиболее похожего образца из этой легенды.")),
        evidence=(str, Field(description="Кратко назови один конкретный штрих или деталь, видимую на фрагменте.")),
    )


def payload(model, choice, target, legend):
    content = [{"type": "input_text", "text": PROMPT}]
    for png in (target, legend):
        url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        content.append({"type": "input_image", "image_url": url})
    return {
        "model": model, "temperature": 0, "reasoning": {"effort": "none"},
        "input": [{"role": "user", "content": content}],
        "text": {"format": {"type": "json_schema", "name": "legend_choice", "strict": True,
                            "schema": choice.model_json_schema()}},
    }


def parse_response(body, choice):
    status = body.get("status")
    if status != "completed":
        return {"status": "incomplete" if status == "incomplete" else "response_error",
                "detail": body.get("incomplete_details") or body.get("error") or status}
    parts = [part for message in body.get("output", []) if message.get("type") == "message"
             for part in message.get("content", [])]
    refusals = [p.get("refusal") for p in parts if p.get("type") == "refusal"]
    if refusals:
        return {"status": "refusal", "detail": refusals}
    texts = [p.get("text") for p in parts if p.get("type") == "output_text"]
    if len(texts) != 1 or not isinstance(texts[0], str):
        return {"status": "invalid_output", "detail": "Expected one output_text"}
    try:
        answer = choice.model_validate_json(texts[0], strict=True)
    except ValidationError as exc:
        errors = exc.errors(include_url=False, include_input=False)
        invalid_id = any(e["loc"] == ("id",) and e["type"] == "literal_error" for e in errors)
        return {"status": "invalid_id" if invalid_id else "invalid_output", "detail": errors}
    if not answer.evidence.strip():
        return {"status": "invalid_output", "detail": "Empty visual evidence"}
    return {"status": "valid", **answer.model_dump()}


def post(http, settings, choice, target, legend):
    base = urlsplit(settings.base_url)
    if (base.scheme, base.netloc, base.path.rstrip("/"), base.query, base.fragment) != (
            "https", "api.tf.selcloud.ru", "/v1", "", ""):
        raise ValueError("Unexpected gateway or API prefix")
    body = payload(settings.model, choice, target, legend)
    started = perf_counter()
    secret = settings.api_key.get_secret_value()
    try:
        response = http.post(settings.base_url.rstrip("/") + "/responses", json=body,
                             headers={"Authorization": f"Bearer {secret}"})
    except httpx.RequestError as exc:
        return {"status": "transport_error", "elapsed_s": perf_counter()-started,
                "error": scrub(str(exc), settings.base_url, secret), "http_status": None}
    elapsed = perf_counter() - started
    raw = scrub(response.text, settings.base_url, secret)
    record = {"http_status": response.status_code, "elapsed_s": elapsed, "response": raw}
    if not response.is_success:
        return {**record, "status": "http_error"}
    try:
        result = json.loads(raw)
    except ValueError:
        return {**record, "status": "invalid_envelope"}
    if not isinstance(result, dict):
        return {**record, "status": "invalid_envelope"}
    usage = result.get("usage") or {}
    reasoning = (usage.get("output_tokens_details") or {}).get("reasoning_tokens")
    return {**record, "model": result.get("model"), "model_ok": result.get("model") in MODEL_IDS,
            "usage": usage, "reasoning_tokens": reasoning, **parse_response(result, choice)}
