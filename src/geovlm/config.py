import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator


class Settings(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    base_url: str
    model: str
    api_key: SecretStr | None = None
    response_mode: Literal["json_schema", "json_object", "prompt"] = "json_schema"
    image_detail: Literal["auto", "high", "low"] | None = None
    max_output_tokens: int | None = Field(default=None, gt=0)
    token_limit_field: Literal["max_completion_tokens", "max_tokens"] = "max_completion_tokens"
    temperature: float | None = Field(default=None, ge=0)
    reasoning_effort: str | None = None
    timeout_seconds: float = Field(default=120, gt=0)
    jobs: int = Field(default=2, gt=0)
    input_usd_per_million: float | None = Field(default=None, ge=0)
    output_usd_per_million: float | None = Field(default=None, ge=0)

    @field_validator("base_url")
    @classmethod
    def validate_endpoint(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError("expected an http(s) API base URL")
        if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
            raise ValueError("put credentials in VLM_API_KEY")
        return value.rstrip("/")

    @classmethod
    def load(cls, env_file: Path | None, model: str | None, jobs: int | None) -> "Settings":
        if env_file is not None and not env_file.is_file():
            raise ValueError(f"Файл настроек не найден: {env_file}")
        file_values = dotenv_values(env_file or Path(".env"), interpolate=False)
        values = {**file_values, **os.environ}
        options = {}
        for field in cls.model_fields:
            value = values.get("VLM_" + field.upper())
            if value and value.strip():
                options[field] = value.strip()
        if model:
            options["model"] = model
        if jobs is not None:
            options["jobs"] = jobs
        try:
            return cls.model_validate(options)
        except ValidationError as error:
            fields = ", ".join("VLM_" + str(e["loc"][0]).upper() for e in error.errors())
            raise ValueError(f"Проверьте параметры {fields} в .env") from None
