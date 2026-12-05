import hashlib
import json

import httpx

from geovlm.config import Settings

from .images import Raster
from .prompt import INSTRUCTIONS, task_text
from .schema import SheetExtraction


class VisionClient:
    """One Chat Completions request, with no tool calls or automatic retries."""

    def __init__(self, http: httpx.Client, settings: Settings, legend: Raster, catalog: dict[str, str]):
        self.http = http
        self.settings = settings
        self.catalog = catalog
        self.legend_part = self.image_part(legend)
        self.schema = SheetExtraction.model_json_schema()

    def image_part(self, image: Raster) -> dict:
        url = {"url": image.data_url()}
        if self.settings.image_detail:
            url["detail"] = self.settings.image_detail
        return {"type": "image_url", "image_url": url}

    def request(self, image: Raster) -> httpx.Response:
        mode = self.settings.response_mode
        text = task_text(image.width, image.height, self.catalog, inline_schema=mode != "json_schema")
        messages = [
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": [
                {"type": "text", "text": text}, self.image_part(image), self.legend_part,
            ]},
        ]
        response_format = None
        if mode == "json_schema":
            response_format = {"type": mode, "json_schema": {
                "name": "sheet_extraction", "strict": True, "schema": self.schema,
            }}
        elif mode == "json_object":
            response_format = {"type": mode}
        return self.complete(messages, response_format)

    def complete(self, messages: list[dict], response_format: dict | None = None) -> httpx.Response:
        payload = {"model": self.settings.model, "messages": messages}
        if response_format is not None:
            payload["response_format"] = response_format
        if self.settings.max_output_tokens is not None:
            payload[self.settings.token_limit_field] = self.settings.max_output_tokens
        if self.settings.temperature is not None:
            payload["temperature"] = self.settings.temperature
        if self.settings.reasoning_effort:
            payload["reasoning_effort"] = self.settings.reasoning_effort
        return self.http.post(self.settings.base_url + "/chat/completions", json=payload)

    def signature(self) -> str:
        template = task_text(0, 0, self.catalog, self.settings.response_mode != "json_schema")
        content = json.dumps([INSTRUCTIONS, template, self.schema], ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()


def content_from(response: dict) -> str:
    choices = response.get("choices") or []
    if not choices:
        raise ValueError("Нет choices в ответе провайдера")
    choice = choices[0]
    message = choice.get("message") or {}
    if message.get("refusal"):
        raise ValueError("Провайдер вернул отказ")
    finish = choice.get("finish_reason")
    if finish not in {None, "stop"}:
        raise ValueError(f"Незавершённый ответ, finish_reason={finish}")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Отсутствует текстовый JSON в choices[0].message.content")
    return content
